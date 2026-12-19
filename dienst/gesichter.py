"""Gesichtserkennung für den Türspion (Pi 5, nur CPU, OpenCV YuNet + SFace).

GET  /gesund                      -> ok
POST /erkennen  {"url": "..."}    -> {"gesichter": n, "personen": [{"name", "wert"}], "text": "..."}
POST /neu_lernen                  -> Galerie neu einlesen
POST /lernen?name=Vor_Nach (Bild) -> größtes Gesicht als Lernbild dieser Person ablegen
GET  /verlauf, /zuordnen/<stamm>  -> Bilderseite; Gesichter per Formular einer Person zuordnen (auch neue Namen)
Galerie: /daten/galerie/<Name_mit_Unterstrich>/*.jpg
Jedes Bild wird mit Ergebnis in /daten/verlauf/ abgelegt (die letzten 200), zum Nachlernen.
"""
import os, json, glob, time, threading, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2, numpy as np

GALERIE = '/daten/galerie'
VERLAUF = '/daten/verlauf'
SCHWELLE = float(os.environ.get('SCHWELLE', '0.40'))
# Selbstlernen: sehr sichere Treffer am Türspion als Lernbild ablegen (tuer_*.jpg, höchstens LERN_MAX je Person)
LERN_SCHWELLE = float(os.environ.get('LERN_SCHWELLE', '0.50'))
LERN_ABSTAND = float(os.environ.get('LERN_ABSTAND', '0.08'))
LERN_MAX = int(os.environ.get('LERN_MAX', '30'))   # SFace-Kosinus; 0.363 ist der Wert aus dem Modell-Paper
os.makedirs(VERLAUF, exist_ok=True)
sperre = threading.Lock()
# 0.6 statt 0.8: Türspion-Bilder sind oft dunkel, schräg und am Bildrand (getestet 17.12.)
detektor = cv2.FaceDetectorYN.create('/modelle/yunet.onnx', '', (320, 320), float(os.environ.get('SUCHSCHWELLE', '0.6')))
erkenner = cv2.FaceRecognizerSF.create('/modelle/sface.onnx', '')
galerie = {}   # name -> Matrix der Merkmale


def aufhellen(bild):
    """Dunkle Bilder (Gang, Dämmerung) mit CLAHE auf der Helligkeit aufhellen."""
    if cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY).mean() >= 100:
        return bild
    l, a, b = cv2.split(cv2.cvtColor(bild, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(3.0, (8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def gesichter_finden(bild):
    bild = aufhellen(bild)
    h, w = bild.shape[:2]
    if max(h, w) > 1280:
        f = 1280 / max(h, w)
        bild = cv2.resize(bild, (int(w * f), int(h * f)))
        h, w = bild.shape[:2]
    detektor.setInputSize((w, h))
    _, treffer = detektor.detect(bild)
    return bild, ([] if treffer is None else list(treffer))


def merkmal(bild, gesicht):
    return erkenner.feature(erkenner.alignCrop(bild, gesicht)).flatten()


def galerie_laden():
    neu = {}
    for ordner in sorted(glob.glob(os.path.join(GALERIE, '*'))):
        name = os.path.basename(ordner).replace('_', ' ')
        m = []
        for datei in glob.glob(os.path.join(ordner, '*.jpg')):
            bild = cv2.imread(datei)
            if bild is None:
                continue
            bild, g = gesichter_finden(bild)
            if g:
                groesstes = max(g, key=lambda x: x[2] * x[3])
                m.append(merkmal(bild, groesstes))
        if m:
            m = np.array(m)
            neu[name] = m / np.linalg.norm(m, axis=1, keepdims=True)
    with sperre:
        galerie.clear(); galerie.update(neu)
    print('Galerie:', {k: len(v) for k, v in neu.items()}, flush=True)


def ausschnitt(bild, gesicht, rand=0.35):
    x, y, w, h = [int(z) for z in gesicht[:4]]
    H, W = bild.shape[:2]
    return bild[max(0, int(y - rand * h)):min(H, int(y + h + rand * h)), max(0, int(x - rand * w)):min(W, int(x + w + rand * w))]


def lernen(bild, gesicht, name, v):
    """Gesicht als zusätzliches Lernbild ablegen (älteste Türspion-Bilder fallen bei LERN_MAX heraus)."""
    ordner = os.path.join(GALERIE, name.replace(' ', '_'))
    if not os.path.isdir(ordner):
        return False
    alt = sorted(glob.glob(os.path.join(ordner, 'tuer_*.jpg')))
    for d in alt[:max(0, len(alt) - LERN_MAX + 1)]:
        os.remove(d)
    cv2.imwrite(os.path.join(ordner, 'tuer_' + time.strftime('%Y%m%d-%H%M%S') + f'-{int(time.time() * 1000) % 1000:03d}.jpg'), ausschnitt(bild, gesicht))
    with sperre:
        galerie[name] = np.vstack([galerie[name], v])
    return True


def erkennen(daten):
    bild = cv2.imdecode(np.frombuffer(daten, np.uint8), cv2.IMREAD_COLOR)
    if bild is None:
        return {'gesichter': 0, 'personen': [], 'text': 'Kein Bild', 'fehler': 'Bild nicht lesbar'}
    bild, g = gesichter_finden(bild)
    personen = []
    hoehe, breite = bild.shape[:2]
    for gesicht in g:
        v = merkmal(bild, gesicht); v = v / np.linalg.norm(v)
        werte = []
        with sperre:
            for name, m in galerie.items():
                # Mittel der 3 besten Treffer: robuster als ein Einzeltreffer
                werte.append((float(np.mean(np.sort(m @ v)[-3:])), name))
        werte.sort(reverse=True)
        wert, bester = werte[0] if werte else (0.0, 'Unbekannt')
        zweiter = werte[1][0] if len(werte) > 1 else 0.0
        x, y, gw, gh = [float(z) for z in gesicht[:4]]
        p = {'name': bester if wert >= SCHWELLE else 'Unbekannt', 'wert': round(wert, 3), 'vermutung': bester,
             'abstand': round(wert - zweiter, 3),
             # relative Lage im Bild (0 = oben/links, 1 = unten/rechts) – für spätere Auswertung der Körpergröße
             'kopf_oben': round(y / hoehe, 3), 'mitte_x': round((x + gw / 2) / breite, 3), 'groesse': round(gh / hoehe, 3)}
        if wert >= LERN_SCHWELLE and p['abstand'] >= LERN_ABSTAND:
            p['gelernt'] = lernen(bild, gesicht, bester, v)
        personen.append(p)
    bekannte = sorted({p['name'] for p in personen if p['name'] != 'Unbekannt'})
    fremde = sum(1 for p in personen if p['name'] == 'Unbekannt')
    if not personen:
        text = 'Kein Gesicht erkannt'
    else:
        teile = [n.split(' ')[0] for n in bekannte]
        if fremde:
            teile.append('eine unbekannte Person' if fremde == 1 else f'{fremde} unbekannte Personen')
        text = ' und '.join([', '.join(teile[:-1]), teile[-1]] if len(teile) > 1 else teile)
    stempel = time.strftime('%Y%m%d-%H%M%S')
    with open(os.path.join(VERLAUF, stempel + '.jpg'), 'wb') as f:
        f.write(daten)
    with open(os.path.join(VERLAUF, stempel + '.json'), 'w') as f:
        json.dump(personen, f, ensure_ascii=False)
    for alt in sorted(glob.glob(os.path.join(VERLAUF, '*')))[:-400]:
        os.remove(alt)
    return {'gesichter': len(personen), 'personen': personen, 'bekannte': bekannte, 'text': text}


def verlauf_seite(anzahl=40):
    """Einfache Seite: letzte Türspion-Bilder mit Zeit und Ergebnis (für ein HA-Webseiten-Element)."""
    import html
    tage = ['Mo', 'Di', 'Mi', 'Do', 'Fr', 'Sa', 'So']
    teile = []
    for js in sorted(glob.glob(os.path.join(VERLAUF, '*.json')), reverse=True)[:anzahl]:
        stamm = os.path.basename(js)[:-5]
        try:
            personen = json.load(open(js)); t = time.strptime(stamm, '%Y%m%d-%H%M%S')
        except Exception:
            continue
        namen = [p['name'].split(' ')[0] for p in personen]
        if not personen:
            text, farbe = 'kein Gesicht', '#888'
        elif all(n == 'Unbekannt' for n in namen):
            text, farbe = 'unbekannt', '#d08700'
        else:
            text, farbe = ', '.join(n if n != 'Unbekannt' else '?' for n in namen), '#2e9d4a'
        zeit = f"{tage[t.tm_wday]} {time.strftime('%d.%m. %H:%M', t)}"
        teile.append(f'<a href="/zuordnen/{stamm}"><figure><img loading="lazy" src="/bild/{stamm}.jpg">'
                     f'<figcaption><b style="color:{farbe}">{html.escape(text)}</b><br>{zeit}</figcaption></figure></a>')
    return ('<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<meta http-equiv="refresh" content="60"><title>Türspion-Verlauf</title><style>'
            'body{margin:0;padding:6px;font:13px system-ui,sans-serif;background:transparent;color:#ccc}'
            '.r{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:6px}'
            'figure{margin:0;background:#1c1c1c;border-radius:8px;overflow:hidden}img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover}'
            'figcaption{padding:4px 6px}a{text-decoration:none;color:inherit}.n{display:block;margin:0 0 6px;color:#6cf}</style></head><body>'
            '<a class="n" href="/namen">Namen verwalten</a><div class="r">'
            + (''.join(teile) or 'Noch keine Bilder.') + '</div></body></html>')


def gesichter_im_verlauf(stamm):
    """Gesichter eines gespeicherten Verlaufsbilds (gleiche Reihenfolge wie bei der Erkennung)."""
    bild = cv2.imread(os.path.join(VERLAUF, stamm + '.jpg'))
    if bild is None:
        return None, []
    return gesichter_finden(bild)


def zuordnen_seite(stamm, meldung=''):
    import html
    js = os.path.join(VERLAUF, stamm + '.json')
    personen = json.load(open(js)) if os.path.exists(js) else []
    _, g = gesichter_im_verlauf(stamm)
    namen = sorted(galerie.keys())
    optionen = ''.join(f'<option>{html.escape(n)}</option>' for n in namen)
    karten = []
    for i, _ in enumerate(g):
        jetzt = personen[i]['name'] if i < len(personen) else 'Unbekannt'
        karten.append(f"""<form method="post" action="/zuordnen/{stamm}" class="k">
<img src="/ausschnitt/{stamm}/{i}.jpg"><div>Jetzt: <b>{html.escape(jetzt)}</b></div>
<input type="hidden" name="gesicht" value="{i}">
<select name="name"><option value="">– Person wählen –</option>{optionen}</select>
<input name="neu" placeholder="oder neuer Name, z. B. Postbote">
<button>Das ist …</button></form>""")
    if not g:
        karten.append('<p>Auf diesem Bild wurde kein Gesicht gefunden – zuordnen geht leider nicht.</p>')
    return ('<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>Wer ist das?</title><style>body{margin:0;padding:8px;font:14px system-ui,sans-serif;color:#ddd;background:#111}'
            'a{color:#6cf}img.gross{width:100%;border-radius:8px}.k{display:inline-flex;flex-direction:column;gap:6px;'
            'width:170px;margin:6px 6px 0 0;padding:8px;background:#1c1c1c;border-radius:8px;vertical-align:top}'
            '.k img{width:100%;border-radius:6px}select,input,button{font:inherit;padding:6px;border-radius:6px;border:1px solid #444;'
            'background:#222;color:#ddd}button{background:#2e7d32;border:0;color:#fff}.m{color:#7c7;font-weight:bold}</style></head><body>'
            f'<p><a href="/verlauf">← zurück zum Verlauf</a> · <a href="/namen">Namen verwalten</a></p>'
            + (f'<p class="m">{html.escape(meldung)}</p>' if meldung else '')
            + f'<img class="gross" src="/bild/{stamm}.jpg">' + ''.join(karten) + '</body></html>')


def zuordnen(stamm, idx, name):
    """Gesicht idx des Verlaufsbilds als Person 'name' lernen und Verlauf berichtigen."""
    import re
    name = re.sub(r'\s+', ' ', name).strip()
    if not name or len(name) > 60 or not re.fullmatch(r"[\w .'-]+", name):
        return 'Ungültiger Name.'
    bild, g = gesichter_im_verlauf(stamm)
    if bild is None or idx >= len(g):
        return 'Gesicht nicht gefunden.'
    ordner = os.path.join(GALERIE, name.replace(' ', '_'))
    os.makedirs(ordner, exist_ok=True)
    v = merkmal(bild, g[idx]); v = v / np.linalg.norm(v)
    with sperre:
        if name not in galerie:
            galerie[name] = v[None, :]
            neu = True
        else:
            neu = False
    if neu:
        cv2.imwrite(os.path.join(ordner, 'tuer_' + time.strftime('%Y%m%d-%H%M%S') + f'-{int(time.time() * 1000) % 1000:03d}.jpg'), ausschnitt(bild, g[idx]))
    else:
        lernen(bild, g[idx], name, v)
    js = os.path.join(VERLAUF, stamm + '.json')
    personen = json.load(open(js)) if os.path.exists(js) else []
    while len(personen) <= idx:
        personen.append({'name': 'Unbekannt', 'wert': 0})
    personen[idx]['name'] = name; personen[idx]['bestaetigt'] = True
    json.dump(personen, open(js, 'w'), ensure_ascii=False)
    print('Zugeordnet:', stamm, idx, name, flush=True)
    return f'Gelernt: {name}' + (' (neue Person)' if neu else '')


def namen_seite(meldung=''):
    """Liste der Namen; selbst vergebene (nur Türspion-Lernbilder) lassen sich löschen."""
    import html
    zeilen = []
    for ordner in sorted(glob.glob(os.path.join(GALERIE, '*'))):
        name = os.path.basename(ordner).replace('_', ' ')
        bilder = glob.glob(os.path.join(ordner, '*.jpg'))
        aus_immich = any(not os.path.basename(b).startswith('tuer_') for b in bilder)
        knopf = ('<small>aus Immich – dort umbenennen/löschen</small>' if aus_immich else
                 f'<form method="post" action="/namen/loeschen" onsubmit="return confirm(\'Namen „{html.escape(name)}“ löschen? '
                 f'Die Fotos im Verlauf bleiben, dort steht dann wieder „unbekannt“.\')">'
                 f'<input type="hidden" name="name" value="{html.escape(name)}"><button>Namen löschen</button></form>')
        zeilen.append(f'<tr><td>{html.escape(name)}</td><td>{len(bilder)}</td><td>{knopf}</td></tr>')
    return ('<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>Namen</title><style>body{margin:0;padding:8px;font:14px system-ui,sans-serif;color:#ddd;background:#111}a{color:#6cf}'
            'table{border-collapse:collapse;width:100%}td{padding:6px;border-bottom:1px solid #333}small{color:#888}'
            'button{font:inherit;padding:4px 8px;border-radius:6px;border:0;background:#b3261e;color:#fff}.m{color:#7c7;font-weight:bold}</style></head><body>'
            '<p><a href="/verlauf">← zurück zum Verlauf</a></p>' + (f'<p class="m">{html.escape(meldung)}</p>' if meldung else '')
            + '<table><tr><td><b>Name</b></td><td><b>Lernbilder</b></td><td></td></tr>' + ''.join(zeilen) + '</table></body></html>')


def name_loeschen(name):
    """Selbst vergebenen Namen entfernen: Lernbilder dieser Person weg, Verlaufsfotos bleiben (wieder 'Unbekannt')."""
    import shutil
    ordner = os.path.join(GALERIE, name.replace(' ', '_'))
    if not name or not os.path.isdir(ordner) or os.path.dirname(os.path.abspath(ordner)) != os.path.abspath(GALERIE):
        return 'Name nicht gefunden.'
    if any(not os.path.basename(b).startswith('tuer_') for b in glob.glob(os.path.join(ordner, '*.jpg'))):
        return 'Dieser Name kommt aus Immich – bitte dort ändern.'
    shutil.rmtree(ordner)
    with sperre:
        galerie.pop(name, None)
    n = 0
    for js in glob.glob(os.path.join(VERLAUF, '*.json')):
        personen = json.load(open(js)); geaendert = False
        for p in personen:
            if p.get('name') == name:
                p['name'] = 'Unbekannt'; p.pop('bestaetigt', None); geaendert = True
        if geaendert:
            json.dump(personen, open(js, 'w'), ensure_ascii=False); n += 1
    print('Name gelöscht:', name, n, flush=True)
    return f'„{name}“ gelöscht ({n} Verlaufsbild(er) wieder „unbekannt“).'


class Handler(BaseHTTPRequestHandler):
    def antwort(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def html(self, text):
        b = text.encode()
        self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith('/bild/'):
            name = os.path.basename(self.path[6:].split('?')[0])
            pfad = os.path.join(VERLAUF, name)
            if not (name.endswith('.jpg') and os.path.isfile(pfad)):
                return self.antwort(404, {'fehler': 'unbekannt'})
            b = open(pfad, 'rb').read()
            self.send_response(200); self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'max-age=86400'); self.send_header('Content-Length', str(len(b)))
            self.end_headers(); return self.wfile.write(b)
        if self.path.startswith('/zuordnen/'):
            stamm = os.path.basename(self.path[10:].split('?')[0])
            return self.html(zuordnen_seite(stamm))
        if self.path.startswith('/namen'):
            return self.html(namen_seite())
        if self.path.startswith('/ausschnitt/'):
            teile = self.path[12:].split('/')
            bild, g = gesichter_im_verlauf(os.path.basename(teile[0]))
            i = int(teile[1].split('.')[0]) if len(teile) > 1 and teile[1].split('.')[0].isdigit() else -1
            if bild is None or not 0 <= i < len(g):
                return self.antwort(404, {'fehler': 'unbekannt'})
            b = cv2.imencode('.jpg', ausschnitt(bild, g[i]))[1].tobytes()
            self.send_response(200); self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(b))); self.end_headers(); return self.wfile.write(b)
        if self.path.startswith('/verlauf'):
            b = verlauf_seite().encode()
            self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(b))); self.end_headers(); return self.wfile.write(b)
        if self.path == '/gesund':
            return self.antwort(200, {'ok': True, 'personen': {k: len(v) for k, v in galerie.items()}})
        self.antwort(404, {'fehler': 'unbekannt'})

    def do_POST(self):
        try:
            laenge = int(self.headers.get('Content-Length', 0))
            koerper = self.rfile.read(laenge) if laenge else b''
            if self.path == '/neu_lernen':
                galerie_laden(); return self.antwort(200, {'ok': True})
            if self.path == '/namen/loeschen':
                from urllib.parse import parse_qs
                name = parse_qs(koerper.decode('utf-8')).get('name', [''])[0].strip()
                return self.html(namen_seite(name_loeschen(name)))
            if self.path.startswith('/zuordnen/'):
                from urllib.parse import parse_qs
                stamm = os.path.basename(self.path[10:].split('?')[0])
                f = parse_qs(koerper.decode('utf-8'))
                name = (f.get('neu', [''])[0] or f.get('name', [''])[0]).strip()
                meldung = zuordnen(stamm, int(f.get('gesicht', ['0'])[0]), name)
                return self.html(zuordnen_seite(stamm, meldung))
            if self.path.startswith('/lernen'):
                # POST /lernen?name=Vorname_Nachname  (Bild roh): größtes Gesicht als Lernbild dieser Person
                from urllib.parse import urlparse, parse_qs
                name = parse_qs(urlparse(self.path).query).get('name', [''])[0].replace('_', ' ')
                bild = cv2.imdecode(np.frombuffer(koerper, np.uint8), cv2.IMREAD_COLOR)
                bild, g = gesichter_finden(bild)
                if not g or name not in galerie:
                    return self.antwort(400, {'ok': False, 'fehler': 'kein Gesicht oder unbekannter Name'})
                gesicht = max(g, key=lambda x: x[2] * x[3])
                v = merkmal(bild, gesicht)
                return self.antwort(200, {'ok': lernen(bild, gesicht, name, v / np.linalg.norm(v))})
            if self.path == '/erkennen':
                if self.headers.get('Content-Type', '').startswith('application/json'):
                    url = json.loads(koerper)['url']
                    with urllib.request.urlopen(url, timeout=20) as r:
                        koerper = r.read()
                t = time.time(); e = erkennen(koerper); e['dauer'] = round(time.time() - t, 2)
                print('Erkennung:', e, flush=True)
                return self.antwort(200, e)
            self.antwort(404, {'fehler': 'unbekannt'})
        except Exception as ex:
            print('Fehler:', ex, flush=True)
            self.antwort(500, {'fehler': str(ex), 'text': 'Erkennung fehlgeschlagen', 'gesichter': 0, 'personen': []})

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    galerie_laden()
    ThreadingHTTPServer(('0.0.0.0', 8097), Handler).serve_forever()

"""Gesichtserkennung für den Türspion (Pi 5, nur CPU, OpenCV YuNet + SFace).

GET  /gesund                      -> ok
POST /erkennen  {"url": "..."}    -> {"gesichter": n, "personen": [{"name", "wert"}], "text": "..."}
POST /neu_lernen                  -> Galerie neu einlesen
POST /lernen?name=Vor_Nach (Bild) -> größtes Gesicht als Lernbild dieser Person ablegen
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
        teile.append(f'<a href="/bild/{stamm}.jpg" target="_blank"><figure><img loading="lazy" src="/bild/{stamm}.jpg">'
                     f'<figcaption><b style="color:{farbe}">{html.escape(text)}</b><br>{zeit}</figcaption></figure></a>')
    return ('<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<meta http-equiv="refresh" content="60"><title>Türspion-Verlauf</title><style>'
            'body{margin:0;padding:6px;font:13px system-ui,sans-serif;background:transparent;color:#ccc}'
            '.r{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:6px}'
            'figure{margin:0;background:#1c1c1c;border-radius:8px;overflow:hidden}img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover}'
            'figcaption{padding:4px 6px}a{text-decoration:none;color:inherit}</style></head><body><div class="r">'
            + (''.join(teile) or 'Noch keine Bilder.') + '</div></body></html>')


class Handler(BaseHTTPRequestHandler):
    def antwort(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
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

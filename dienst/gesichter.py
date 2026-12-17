"""Gesichtserkennung für den Türspion (Pi 5, nur CPU, OpenCV YuNet + SFace).

GET  /gesund                      -> ok
POST /erkennen  {"url": "..."}    -> {"gesichter": n, "personen": [{"name", "wert"}], "text": "..."}
POST /neu_lernen                  -> Galerie neu einlesen
Galerie: /daten/galerie/<Name_mit_Unterstrich>/*.jpg
Jedes Bild wird mit Ergebnis in /daten/verlauf/ abgelegt (die letzten 200), zum Nachlernen.
"""
import os, json, glob, time, threading, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2, numpy as np

GALERIE = '/daten/galerie'
VERLAUF = '/daten/verlauf'
SCHWELLE = float(os.environ.get('SCHWELLE', '0.40'))   # SFace-Kosinus; 0.363 ist der Wert aus dem Modell-Paper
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


def erkennen(daten):
    bild = cv2.imdecode(np.frombuffer(daten, np.uint8), cv2.IMREAD_COLOR)
    if bild is None:
        return {'gesichter': 0, 'personen': [], 'text': 'Kein Bild', 'fehler': 'Bild nicht lesbar'}
    bild, g = gesichter_finden(bild)
    personen = []
    for gesicht in g:
        v = merkmal(bild, gesicht); v = v / np.linalg.norm(v)
        bester, wert = 'Unbekannt', 0.0
        with sperre:
            for name, m in galerie.items():
                # Mittel der 3 besten Treffer: robuster als ein Einzeltreffer
                s = float(np.mean(np.sort(m @ v)[-3:]))
                if s > wert:
                    bester, wert = name, s
        personen.append({'name': bester if wert >= SCHWELLE else 'Unbekannt', 'wert': round(wert, 3), 'vermutung': bester})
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


class Handler(BaseHTTPRequestHandler):
    def antwort(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == '/gesund':
            return self.antwort(200, {'ok': True, 'personen': {k: len(v) for k, v in galerie.items()}})
        self.antwort(404, {'fehler': 'unbekannt'})

    def do_POST(self):
        try:
            laenge = int(self.headers.get('Content-Length', 0))
            koerper = self.rfile.read(laenge) if laenge else b''
            if self.path == '/neu_lernen':
                galerie_laden(); return self.antwort(200, {'ok': True})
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

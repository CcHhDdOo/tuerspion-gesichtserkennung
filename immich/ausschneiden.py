#!/usr/bin/env python3
"""Schneidet Gesichter benannter Immich-Personen aus (liest Originale über den immich_server-Container, nur lesend)."""
import sys, os, io, subprocess, re
from PIL import Image, ImageOps
liste, ziel = sys.argv[1], sys.argv[2]
for zeile in open(liste, encoding='utf-8'):
    name, pfad, w, h, x1, y1, x2, y2 = zeile.rstrip('\n').split('\t')
    w, h, x1, y1, x2, y2 = map(int, (w, h, x1, y1, x2, y2))
    ordner = os.path.join(ziel, re.sub(r'[^\w-]+', '_', name))
    os.makedirs(ordner, exist_ok=True)
    n = len(os.listdir(ordner))
    try:
        roh = subprocess.run(['docker', 'exec', 'immich_server', 'cat', pfad], capture_output=True, timeout=60, check=True).stdout
        bild = ImageOps.exif_transpose(Image.open(io.BytesIO(roh))).convert('RGB')
        sx, sy = bild.width / w, bild.height / h
        bw, bh = (x2 - x1) * sx, (y2 - y1) * sy
        r = 0.35
        box = (max(0, x1*sx - r*bw), max(0, y1*sy - r*bh), min(bild.width, x2*sx + r*bw), min(bild.height, y2*sy + r*bh))
        aus = bild.crop(tuple(map(int, box)))
        aus.thumbnail((400, 400))
        aus.save(os.path.join(ordner, f'{n:02d}.jpg'), quality=90)
    except Exception as e:
        print('Fehler', name, os.path.basename(pfad), e, file=sys.stderr)
print('fertig')

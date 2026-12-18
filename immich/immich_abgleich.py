#!/usr/bin/env python3
"""Nächtlicher Abgleich Türspion <-> Immich.

1. Neue Türspion-Bilder mit Gesicht vom Pi holen (nur echte Türspion-Bilder 1920x1080),
   Aufnahmezeit als EXIF eintragen und nach NAS home/Photos/Türspion/JAHR/ legen.
   Immich liest sie beim nächtlichen Bibliotheks-Scan ein -> dort Gesichter benennen
   (z. B. "Postbote").
2. Galerie neu aus Immich bauen (alle benannten Personen, auch neu benannte) und auf den Pi
   übertragen; selbst gelernte Bilder (tuer_*.jpg) bleiben erhalten. Danach /neu_lernen.
"""
import os, io, json, subprocess, tempfile, time, urllib.request
from PIL import Image

PI = os.environ.get('GESICHTER_HOST', 'pi')   # SSH-Name des Rechners mit dem Dienst
PI_VERLAUF = 'dienste/gesichter/daten/verlauf'
PI_GALERIE = 'dienste/gesichter/daten/galerie/'
DIENST = os.environ.get('GESICHTER_URL', 'http://ERKENNUNGS-RECHNER:8097')
NAS = os.environ.get('NAS_FREIGABE', '//NAS/home')   # SMB-Freigabe, die Immich als externe Bibliothek einliest
ZIEL = 'Photos/Türspion'
ZUSTAND = os.path.expanduser('~/.local/state/tuerspion-immich.json')
HIER = os.path.dirname(os.path.abspath(__file__))


def lauf(*a, **k):
    return subprocess.run(a, check=True, capture_output=True, **k)


def bilder_nach_immich():
    zustand = json.load(open(ZUSTAND)) if os.path.exists(ZUSTAND) else {'exportiert': []}
    fertig = set(zustand['exportiert'])
    namen = lauf('ssh', PI, f'ls {PI_VERLAUF}').stdout.decode().split()
    neu = 0
    with tempfile.TemporaryDirectory() as tmp:
        for js in sorted(n for n in namen if n.endswith('.json')):
            stamm = js[:-5]
            if stamm in fertig or stamm + '.jpg' not in namen:
                continue
            personen = json.loads(lauf('ssh', PI, f'cat {PI_VERLAUF}/{js}').stdout)
            fertig.add(stamm)
            if not personen:
                continue
            roh = lauf('ssh', PI, f'cat {PI_VERLAUF}/{stamm}.jpg').stdout
            bild = Image.open(io.BytesIO(roh))
            if bild.size != (1920, 1080):      # Testfotos u. Ä. auslassen
                continue
            t = time.strptime(stamm, '%Y%m%d-%H%M%S')
            exif = Image.Exif()
            exif[0x0132] = time.strftime('%Y:%m:%d %H:%M:%S', t)          # DateTime
            exif.get_ifd(0x8769)[0x9003] = time.strftime('%Y:%m:%d %H:%M:%S', t)  # DateTimeOriginal
            exif[0x010F] = 'EZVIZ'; exif[0x0110] = 'DP2C Türspion'
            datei = os.path.join(tmp, f'tuerspion_{stamm}.jpg')
            bild.convert('RGB').save(datei, quality=92, exif=exif)
            jahr = stamm[:4]
            lauf('smbclient', '-A', os.path.expanduser('~/.smbcredentials'), NAS, '-c',
                 f'mkdir "{ZIEL}"; mkdir "{ZIEL}/{jahr}"; put "{datei}" "{ZIEL}/{jahr}/tuerspion_{stamm}.jpg"')
            neu += 1
    zustand['exportiert'] = sorted(fertig)[-2000:]
    json.dump(zustand, open(ZUSTAND, 'w'))
    return neu


def galerie_aus_immich():
    sql = open(os.path.join(HIER, 'liste.sql')).read()
    liste = lauf('docker', 'exec', '-i', 'immich_postgres', 'sh', '-c',
                 'psql -U ${POSTGRES_USER:-postgres} -d ${POSTGRES_DB:-immich} -At -F"\t"', input=sql.encode()).stdout
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, 'liste.tsv'), 'wb').write(liste)
        lauf('python3', os.path.join(HIER, 'ausschneiden.py'), os.path.join(tmp, 'liste.tsv'), os.path.join(tmp, 'galerie'))
        personen = os.listdir(os.path.join(tmp, 'galerie'))
        # nur die Immich-Bilder (00.jpg …) ersetzen, tuer_*.jpg am Pi behalten
        # Ordner, die nur in HA vergebene Namen haben (nur tuer_*.jpg), bleiben stehen; rsync meldet das mit Code 23/24
        r = subprocess.run(['rsync', '-a', '--delete', '--exclude', 'tuer_*', os.path.join(tmp, 'galerie') + '/', f'{PI}:{PI_GALERIE}'],
                           capture_output=True)
        if r.returncode not in (0, 23, 24):
            raise RuntimeError(r.stderr.decode())
    urllib.request.urlopen(urllib.request.Request(DIENST + '/neu_lernen', method='POST'), timeout=300).read()
    return len(personen)


if __name__ == '__main__':
    print('Neue Türspion-Bilder nach Immich:', bilder_nach_immich())
    print('Personen in der Galerie:', galerie_aus_immich())

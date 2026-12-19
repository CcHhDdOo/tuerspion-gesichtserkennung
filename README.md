# Türspion-Gesichtserkennung für Home Assistant

Sagt an, **wer vor der Tür steht**: Nach dem Klingeln holt Home Assistant das Bild eines
EZVIZ-Türspions (getestet: DP2C, Akku, ohne RTSP), ein kleiner Dienst erkennt die Gesichter,
und HA meldet das Ergebnis per Handy (mit Bild) und Sprachansage.

- **Kein Cloud-KI-Dienst:** Erkennung lokal mit OpenCV (YuNet + SFace), nur CPU.
  Auf einem Raspberry Pi 5 ca. 0,3 s pro Bild, ca. 140 MB RAM.
- **Bekannte Gesichter aus Immich:** Personen, die in Immich schon benannt sind, werden
  übernommen (nur lesend, Immich bleibt unverändert).
- **Wohnung mit Klingel unten:** Nach dem Klingeln wird 5 Minuten lang auf ein neues
  Bewegungsbild gewartet – Zeit für Stiegenhaus oder Lift.

## Aufbau

```
Klingel (z. B. ESP32)  →  HA-Automation  →  wartet auf neues Bild des Türspions (EZVIZ-Cloud)
                                         →  POST /erkennen an den Dienst (Bild-URL von HA)
                                         →  Handy-Meldung + Ansage
```

| Ordner | Inhalt |
|---|---|
| `dienst/` | Erkennungsdienst (Docker): `GET /verlauf` (Bilderseite mit Zeit und Ergebnis, z. B. als Webseiten-Karte in HA; Tippen auf ein Bild → jedes Gesicht einer Person zuordnen oder neuen Namen vergeben, wird sofort gelernt; `/namen` listet alle Namen, selbst vergebene lassen sich löschen – die Verlaufsfotos bleiben), `GET /gesund`, `POST /erkennen` (Bild roh oder JSON `{"url": …}`), `POST /lernen?name=Vor_Nach` (Bild einer Person nachlernen), `POST /neu_lernen` |
| `immich/` | SQL-Abfrage und Skript, die je Person bis zu 20 Gesichtsausschnitte aus Immich erzeugen |
| `homeassistant/` | Skript, Automation und REST-Befehl als Vorlage (Platzhalter in GROSSBUCHSTABEN ersetzen) |

## Einrichtung

1. **Gesichter aus Immich holen** (auf dem Immich-Rechner):
   ```bash
   docker exec -i immich_postgres psql -U postgres -d immich -At -F$'\t' < immich/liste.sql > liste.tsv
   python3 immich/ausschneiden.py liste.tsv galerie
   ```
   Ergebnis: `galerie/<Name>/00.jpg …`. Ordner prüfen und Personen löschen, die nicht erkannt werden sollen.
2. **Dienst starten** (z. B. auf einem Pi):
   ```yaml
   services:
     gesichter:
       build: ./dienst
       container_name: gesichter
       ports: ['8097:8097']
       environment: {TZ: Europe/Vienna}
       volumes: ['./daten:/daten', '/etc/localtime:/etc/localtime:ro']   # galerie/ nach daten/galerie/ kopieren
       mem_limit: 600m
       restart: unless-stopped
   ```
   Schwellen per Umgebungsvariable: `SCHWELLE` (Erkennung, Standard 0.40) und `SUCHSCHWELLE` (Gesichtssuche, Standard 0.6). Dunkle Bilder werden automatisch aufgehellt (CLAHE).
   Jedes geprüfte Bild landet mit Ergebnis in `daten/verlauf/` (die letzten 200), samt Lage des Kopfs im Bild.
   **Selbstlernen:** Sehr sichere Treffer (`LERN_SCHWELLE` 0.50, Vorsprung zum Zweitbesten `LERN_ABSTAND` 0.08)
   werden als `tuer_*.jpg` in der Galerie abgelegt (höchstens `LERN_MAX` 30 je Person). So passt sich die
   Erkennung an Licht und Blickwinkel des Türspions an.
3. **Kreislauf mit Immich (optional):** `immich/immich_abgleich.py` legt neue Türspion-Bilder mit
   Gesicht (mit Aufnahmezeit in EXIF) in einen Ordner, den Immich als externe Bibliothek einliest.
   In Immich benennt man dort unbekannte Gesichter (z. B. „Postbote“); beim nächsten Lauf wird die
   Galerie aus Immich neu gebaut, und die Person wird an der Tür erkannt. Einstellungen per
   Umgebungsvariable (`GESICHTER_HOST`, `GESICHTER_URL`, `NAS_FREIGABE`, SMB-Zugang in `~/.smbcredentials`),
   Zeitplan in `immich/systemd/`.
4. **Home Assistant:** Dateien aus `homeassistant/` übernehmen, Platzhalter ersetzen,
   Konfiguration prüfen und HA neu starten.

Die Handy-Meldung hat Knöpfe „EZVIZ-App“ (öffnet die App über `app://com.ezviz`, Android) und „Verlauf“.

## Grenzen

- Türspione mit IR: dauerhafter Nachtmodus überbelichtet Gesichter bei Ganglicht – „Auto“ ist besser.

- Akku-Türspione liefern kein Livebild an HA, nur das Bewegungsbild über die Cloud – mit einigen
  Sekunden Verzögerung, oft unscharf. Erkennung daher „meistens“, nicht „immer“.
- Ein Livebild für den DP2C ist in HA in Arbeit
  ([home-assistant/core#183036](https://github.com/home-assistant/core/pull/183036)); dann kann das
  Skript statt des Bewegungsbilds die Kamera verwenden.
- Ist die Bildverschlüsselung des Türspions an, muss die EZVIZ-Integration den Verifizierungscode kennen.

## Datenschutz

Gesichtsbilder bleiben lokal. Fremde werden nur als „unbekannt“ gemeldet, nicht gelernt.
`daten/`, `galerie/` und Bilder sind per `.gitignore` vom Repo ausgeschlossen. Ob und wie eine
Kamera den Hausflur filmen darf, regeln Hausordnung und Datenschutzrecht – vorher klären.

## Lizenz

MIT. Modelle: [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (YuNet, SFace) unter deren Lizenzen.

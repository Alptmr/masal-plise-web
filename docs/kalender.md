# Google-Kalender für Aufmaß-Termine anbinden

Die Website schlägt Aufmaß-Termine passend zur Route vor (zuerst Tage, an denen schon ein Termin
im Umkreis von 20 km liegt) und Video-Aufmaß-Termine in jeder freien Zeit. Gebuchte Termine werden
direkt in den Google-Kalender eingetragen. Ohne Anbindung zeigt die Kasse Beispieltermine.

## Einmalige Einrichtung

1. In der Google Cloud Console ein Projekt anlegen und die **Google Calendar API** aktivieren.
2. Unter „IAM & Verwaltung → Dienstkonten“ ein Dienstkonto anlegen und einen **JSON-Schlüssel** erstellen.
3. Im Google-Kalender unter „Einstellungen und Freigabe“ den Kalender für die E-Mail-Adresse des
   Dienstkontos freigeben: **„Änderungen an Terminen vornehmen“**.
4. In Cloudflare Pages (Projekt → Einstellungen → Variablen) eintragen:
   - `GCAL_SA_JSON` – Inhalt der JSON-Datei, als **Secret** (verschlüsselt)
   - `GCAL_ID` – Kalender-ID (steht in den Kalendereinstellungen unter „Kalender integrieren“)

Den JSON-Schlüssel nie in den Code, in GitHub oder in einen Chat kopieren.

## Wichtig für die Routenplanung

Bei Vor-Ort-Terminen muss die **Adresse mit PLZ im Feld „Ort“** stehen. Termine von der Website
tragen sie automatisch ein. Termine ohne PLZ blockieren nur ihre Zeit.

## Einstellungen

In `assets/termine.js` (`CFG`): Arbeitszeiten, Zeitfenster für Kunden (2 Std., Anruf 30 Min. vorher), Dauer Aufmaß (45 min) und Videoanruf (15 min),
Umkreis (20 km), Durchschnittstempo, Puffer, Abfahrtsort (Lager Herne, 44651).

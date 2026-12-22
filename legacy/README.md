# Alter Stand (bis Dezember 2026)

Hier liegt der erste Bot: XGBoost auf Kursmerkmalen, ein paar Nachrichtenquellen, nur Käufe mit Hebel.
Er wurde am 22.12.2026 durch das neue System in `src/` ersetzt und wird von nichts mehr benutzt.
Die Ordner sind gleich aufgebaut wie vorher. Zum Weiterbenutzen die Dateien an ihren alten Platz
zurückkopieren und `pip install` mit der alten `requirements.txt` aus der Git-Historie ausführen
(Commit `ffff605`). Dort steht auch die alte `config.py` mit `load_whitelist` und den API-Schlüsseln,
die nur dieser Code braucht. Das alte Tagebuch liegt weiter in `data/journal/journal.sqlite`.

Warum ersetzt: Im Zeitraum Juni bis Dezember 2026, den die alten Modelle nie gesehen hatten, verloren sie
6,9 % (ETF-Modell) und 15,7 % (Aktienmodell), während der S&P 500 nur 1,0 % verlor
(siehe `ERGEBNISSE_TESTLAUF.md`).

`versuche/freies_lernen.py` gehört nicht zum alten Bot, sondern zum Umbau: Modelle, die ihre Regeln
selbst aus den Daten lernen (Ridge-Regression, XGBoost). Sie waren schlechter als die feste Rangliste
aus der Forschung und sind deshalb nicht eingebaut.

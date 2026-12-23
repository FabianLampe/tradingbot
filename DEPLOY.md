# Betrieb

## Auf dem eigenen PC (Windows)

`start.bat` doppelklicken. Es öffnen sich zwei kleine Fenster in der Taskleiste (Zeitplaner und Dashboard) und die Seite http://localhost:8501. Solange die Fenster offen sind, läuft alles von allein.

| Uhrzeit in Deutschland | Was passiert |
|---|---|
| 14:31, an Börsentagen | **Morgenlauf**, etwa 8 Minuten: Nachrichten der Nacht lesen, 1.500 Firmen bewerten, für alle fünf Strategien die Orders für die Eröffnung um 15:30 Uhr aufschreiben |
| 22:45, an Börsentagen | **Abendlauf**: Orders zu den echten Eröffnungskursen abrechnen, alle Konten bewerten, vorläufigen Plan für morgen machen |
| Samstag, 10:00 | **Wochenlauf**, etwa 10 Minuten: neue Börsenkürzel und Firmen übernehmen, selten gehandelte Aktien nachladen |

- Die Uhrzeiten richten sich nach New York. In den Wochen, in denen die Zeitumstellung in den USA und in Europa auseinanderliegt, ist alles eine Stunde früher.
- Der Rechner muss um 14:31 Uhr an sein. War er aus, holt der Zeitplaner den Lauf beim Start nach, solange die Eröffnung noch erreichbar ist (bis 15:15 Uhr). Danach gilt der vorläufige Plan vom Vorabend.
- Damit der Bot nach jedem Neustart von selbst läuft: Windows-Taste + R, `shell:startup` eingeben und dort eine Verknüpfung zu `start.bat` ablegen.
- Bekommt eine Firma ein neues Börsenkürzel oder kommt sie neu an die Börse, trägt der Wochenlauf das selbst nach, auch im Übungskonto. Neue Firmen kommen dazu, sobald sie zu den 2.000 meistgehandelten gehören und Quartalszahlen gemeldet haben.
- Es läuft immer nur ein Zeitplaner und nur ein Lauf auf einmal. `start.bat` aus Versehen doppelt zu starten schadet also nicht.
- Jeder Lauf ist ein eigenes Programm. Er braucht einige Minuten lang rund 8 GB Arbeitsspeicher und gibt danach alles wieder frei. Hängt ein Lauf, bricht ihn der Zeitplaner nach 70 Minuten ab (Wochenlauf: 5 Stunden).

### Fünf Strategien, fünf Übungskonten

Alle benutzen dieselbe Rangliste und starten mit 1.000 €. Nur beim „Nasdaq-Bot“ zählt darin zusätzlich, wie viele gegen eine Aktie wetten. Im Dashboard schaltet man links unter „Strategie“ um.

| | Einsatz | Einstellungen | Übungskonto |
|---|---|---|---|
| **Bot** | 25 Käufe und 25 Leerverkäufe, je 1 bis 3 % des Kontos, dazu der Index mit Hebel | `config/bot.yaml` | `data/journal/paper.sqlite` |
| **Volles Risiko** | meist 1 bis 4 Käufe, bis zu 100 % des Kontos in einer Aktie, keine Leerverkäufe, dazu der Index mit Hebel, auch auf Kredit | `config/risiko.yaml` | `data/journal/paper_risiko.sqlite` |
| **Bot mit Gold** | wie „Bot“, aber mit bis zu dreifachem statt zweifachem Marktrisiko, dazu Gold auf Kredit, solange es über seinem 200-Tage-Schnitt liegt | `config/gold.yaml` | `data/journal/paper_gold.sqlite` |
| **Langfristig** | 15 Käufe zu je knapp 5 % des Kontos, zusammen rund 70 %, meist über Monate gehalten und bei schlechten Nachrichten verkauft, keine Leerverkäufe, dazu der Index mit Hebel | `config/langfristig.yaml` | `data/journal/paper_langfristig.sqlite` |
| **Nasdaq-Bot** | wie „Bot mit Gold“, aber mit dem Nasdaq-100 statt dem S&P 500 und Daten zu Leerverkäufen, dazu Bitcoin auf Kredit, solange es über seinem 200-Tage-Schnitt liegt, meist um 5 % des Kontos | `config/nasdaq.yaml` | `data/journal/paper_nasdaq.sqlite` |

Wer an einer der fünf Dateien etwas ändert, ändert mitten im Test die Regeln. Das Ergebnis des Übungskontos sagt dann nichts mehr aus.

### Sonnet zum Vergleich

Das Sprachmodell Claude Sonnet hat ein sechstes Übungskonto (`data/journal/paper_sonnet.sqlite`). Der Bot rechnet es jeden Abend mit ab, entscheidet dort aber nichts. Ohne neuen Auftrag bleibt das Depot, wie es ist.

Für eine neue Entscheidung in Claude Code im Ordner des Bots schreiben: „Lass Sonnet mit `scripts/sonnet.py` neu entscheiden.“ Das verbraucht etwas vom eigenen Claude-Kontingent. Dahinter stecken drei Befehle:

| Befehl | Zweck |
|---|---|
| `python scripts/sonnet.py lage` | Konto, Markt, Rangliste und Nachrichten ansehen |
| `python scripts/sonnet.py info NVDA MSFT` | mehr zu einzelnen Firmen |
| `python scripts/sonnet.py handeln auftrag.json` | Entscheidung für die nächste Eröffnung abgeben, spätestens um 15:27 Uhr |

Grenzen: Käufe zusammen höchstens 160 % des Kontos, Leerverkäufe höchstens 100 %, alles zusammen höchstens 300 %, wobei der dreifach gehebelte ETF dreifach zählt.

### Zweitmeinung des Sprachmodells

Dafür muss [Ollama](https://ollama.com) laufen und das Modell einmal geladen sein: `ollama pull gemma4:26b-a4b-it-qat` (passt auf 16 GB Grafikspeicher). Ohne Ollama fehlen nur die Kommentare, die Orders sind dieselben.

### Nachrichten aufs Handy

Bei Telegram @BotFather anschreiben, mit `/newbot` einen Bot anlegen und Token und Chat-Nummer in die Datei `.env` eintragen (Vorlage: `.env.example`). Danach kommen die Orders morgens und der Kontostand abends als Nachricht. Wer auch Fragen stellen will (`/heute`, `/depot`, `/konto`), startet zusätzlich `python -m app.telegram_bot`.

## Auf einem Linux-Server mit Docker

Die Dateien sind an den neuen Bot angepasst, aber **noch nicht auf einem Server ausprobiert**. Nötig sind Docker, der NVIDIA-Treiber und das [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Eine Grafikkarte reicht.

```bash
# 1. Code und Daten kopieren (die Daten vom PC mitzunehmen spart den langen Neuaufbau)
rsync -av --exclude .venv --exclude .git --exclude data/raw ./ user@server:/srv/trading-bot/
ssh user@server
cd /srv/trading-bot
cp -n .env.example .env

# 2. Starten
docker compose build
docker compose up -d                        # Zeitplaner und Dashboard
docker compose --profile telegram up -d     # zusätzlich die Telegram-Antworten
docker compose logs -f scheduler
```

Das Dashboard ist absichtlich nur vom Server selbst erreichbar, denn es hat keine Anmeldung. Vom eigenen Rechner aus geht es durch einen Tunnel: `ssh -L 8501:localhost:8501 user@server`, danach http://localhost:8501 öffnen.

Der Bot darf nur an **einem** Ort laufen. Zwei Kopien führen verschiedene Übungskonten.

## Wichtige Dateien

| Ort | Inhalt | sichern? |
|---|---|---|
| `data/journal/paper.sqlite` | Übungskonto „Bot“: alle Orders, Käufe, Verkäufe, Kontostände, dazu die Noten des Sprachmodells für alle Konten | **ja** |
| `data/journal/paper_risiko.sqlite` | Übungskonto „Volles Risiko“ | **ja** |
| `data/journal/paper_gold.sqlite` | Übungskonto „Bot mit Gold“ | **ja** |
| `data/journal/paper_langfristig.sqlite` | Übungskonto „Langfristig“ | **ja** |
| `data/journal/paper_nasdaq.sqlite` | Übungskonto „Nasdaq-Bot“ | **ja** |
| `data/journal/paper_sonnet.sqlite`, `data/results/sonnet/` | Übungskonto von Sonnet und die nachgespielten sieben Wochen | **ja** |
| `data/news/live.parquet` | selbst gesammelte Schlagzeilen, sonst nirgends zu bekommen | **ja** |
| `config/`, `.env` | Einstellungen und Schlüssel | **ja** |
| `data/journal/bot.log` | was wann gelaufen ist, samt Fehlern | nein |
| der Rest von `data/` | Kurse, Bilanzen, Archive | nein, `python scripts/build_history.py` baut ihn neu |

## Wenn etwas nicht klappt

| Was du siehst | Woran es liegt | Was hilft |
|---|---|---|
| Dashboard zeigt „vorläufig“ | Der Morgenlauf hat noch nicht stattgefunden | bis 14:40 Uhr warten oder `python scripts/run_premarket.py` |
| „Kurse vom … fehlen“ | Yahoo liefert noch nicht oder bremst | der Abendlauf versucht es um 0:00 Uhr noch einmal, sonst später von Hand |
| „es läuft gerade schon ein anderer Lauf“ | Zeitplaner und Handstart gleichzeitig | den ersten zu Ende laufen lassen |
| „Orders … sind noch nicht abgerechnet“ | Der Abendlauf vom Vortag fehlt | `python scripts/run_daily.py`, danach noch einmal |
| Keine Kommentare zu den Aktien | Ollama läuft nicht | Ollama starten, der nächste Morgenlauf füllt sie |
| Alles sehr langsam | PyTorch ohne Grafikkarte installiert | PyTorch wie in der README beschrieben neu installieren |

## Echtes Geld

Der Bot schickt keine Orders an einen Broker, und das ist Absicht: Für einen Vorteil gegenüber einem einfachen Indexfonds gibt es bisher keinen Beweis (siehe [ERGEBNISSE.md](ERGEBNISSE.md)). Wer seine Liste trotzdem von Hand nachbaut, sollte vorher Folgendes wissen:

- **Leerverkäufe und Hebel** gehen für Privatanleger praktisch nur über CFDs. Beim Kauf zahlt man dafür Geldmarktzins plus rund 3 % pro Jahr, beim Leerverkauf bekommt man Geldmarktzins minus rund 3 %. Der Bot rechnet das ein.
- **Kleine Beträge**: Bei 1.000 € ist eine Position der Strategien „Bot“, „Bot mit Gold“ und „Nasdaq-Bot“ 10 bis 30 € groß, bei „Langfristig“ knapp 50 €. Das geht nur mit Bruchstücken von Aktien und ohne feste Gebühr je Order. Schon 1 € Gebühr je Order würde alles auffressen.
- **SPY und UPRO** können Privatanleger in Deutschland in der Regel nicht kaufen, weil das vorgeschriebene Informationsblatt fehlt. Entsprechungen sind ein gewöhnlicher S&P-500-ETF und der WisdomTree S&P 500 3x Daily Leveraged (IE00B7Y34M31) oder der Xtrackers S&P 500 2x Leveraged Daily Swap (LU0411078552). Beim zweiten in `config/bot.yaml` die Zeile `etf_lever: 2` setzen. Die Kosten vorher im Basisinformationsblatt prüfen: Für das dreifache Produkt nennen verschiedene Portale 0,75 bis 3,8 % pro Jahr, der Bot rechnet mit 2,5 %.
- **Nasdaq-100**: Der „Nasdaq-Bot“ benutzt QQQ und TQQQ, für die dasselbe gilt. Entsprechungen sind ein gewöhnlicher Nasdaq-100-ETF und der [WisdomTree NASDAQ 100 3x Daily Leveraged](https://www.justetf.com/en/etf-profile.html?isin=IE00BLRPRL42) (IE00BLRPRL42) oder der [Amundi Nasdaq-100 Daily (2x) Leveraged](https://www.justetf.com/en/etf-profile.html?isin=FR0010342592) (FR0010342592).
- **Gold**: „Bot mit Gold“ und „Nasdaq-Bot“ rechnen mit den Kursen des amerikanischen Gold-ETFs GLD, auf Kredit gekauft zu Geldmarktzins plus 3 %. Von Hand ginge das mit einem CFD auf Gold.
- **Bitcoin**: Der „Nasdaq-Bot“ rechnet mit den Kursen des amerikanischen Bitcoin-ETFs IBIT und mit deutlich teurerem Kredit, Geldmarktzins plus 8 %. Von Hand ginge das mit einem CFD auf Bitcoin.
- **Leihgebühr**: Beliebte Leerverkäufe kosten extra. Nur der „Nasdaq-Bot“ rechnet dafür etwas ein, bei den anderen Strategien fehlt sie. Verlangt der Broker mehr als geschätzt, wird jeder Leerverkauf entsprechend schlechter.
- **Steuern, Wechselkurs und Umtauschgebühren** sind in keiner Zahl enthalten. Der Bot schichtet viel um, deshalb wird fast jeder Gewinn sofort versteuert. Bei „Langfristig“ fällt ein Teil der Steuer später an, weil die Aktien länger im Depot bleiben.
- **Verluste**: Beim Bot waren es im Test zeitweise 25 %, bei „Bot mit Gold“ 31 %, bei „Langfristig“ 34 %, bei „Volles Risiko“ 36 %, beim „Nasdaq-Bot“ 41 %. In einer langen Krise können es auch 50 % und mehr sein, beim „Nasdaq-Bot“ fast 80 %. Steckt alles in einer Aktie und fällt sie über Nacht um 30 %, sind 30 % des Kontos weg, bevor irgendjemand verkaufen kann.

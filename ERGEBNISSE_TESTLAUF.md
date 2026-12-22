# Testlauf 19.12.2026: 1.000 €, bis zu 5x Hebel, letzte 12 Monate

Zeitraum 18.12.2025 bis 18.12.2026, Universum: 33 liquide US-ETFs.
Die Parameter wurden nur auf der ersten Hälfte optimiert (Tuning, bis 18.06.2026).
Die zweite Hälfte (Holdout) hat der Optimierer nie gesehen. Sie ist der ehrliche Test.

| Variante | Tuning | Holdout (blind) | 12 Monate | max. Drawdown 12M |
|---|---|---|---|---|
| Start, ungetunt (Top-3, Vola-Ziel 30 %, bis 5x) | −9,5 % | −29,4 % | **−36,7 % (633 €)** | −49 % |
| Runde 1/2, getunt, Modell v1 (**aktiv**) | +10,4 % | **+2,2 %** | +4,5 % (1.045 €) | −16 % |
| Runde 3, Modell v2 (relatives Ziel + Querschnittsmerkmale) | +12,6 % | −2,2 % | +3,2 % (1.032 €) | −15 % |
| Vergleich: SPY kaufen und halten, ohne Hebel | +12,1 % | −2,0 % | +9,9 % (1.099 €) | −12 % |

## Was das heißt

- **5x Hebel mit diesem Modell vernichtet Geld.** Ungetunt waren nach 12 Monaten 37 % weg.
- Das Tuning hat selbst gelernt, Hebel zu meiden: im Schnitt 0,75x, maximal 3x, 38 % der Zeit Cash.
  Mit Modell v2 hat der Optimierer den Hebel sogar ganz auf 1x gestellt.
- Im Blindtest liegt v1 knapp vor SPY (+2,2 % gegenüber −2,0 %), über 12 Monate aber klar dahinter.
  26 Umschichtungen sind statistisch viel zu wenig, um einen echten Vorteil zu belegen.
- Das Modell hat aktuell **keinen nachweisbaren Vorsprung**, der Hebel rechtfertigt.
  Es fehlt vor allem echte News- und Sentiment-Historie: Ohne Finnhub-Key stehen alle Sentiment-Merkmale auf 0.

## Aktive Einstellungen (`config/strategy.json`)

Horizont 10 Tage, Top-5 ETFs, nur Long, Mindest-Score 0,20, Vola-Ziel 15 % p.a., Hebel maximal 5x.
`run_daily.py` nutzt diese Einstellungen jetzt und gibt zu jeder Empfehlung eine Positionsgröße in € aus.
Die heutige Empfehlung lautet **Cash**, weil kein ETF über dem Mindest-Score liegt.

## Dateien

- Bericht mit Grafik: `data/journal/leverage_runs/20261219_190408/report.html` (v1, aktiv)
- Lauf mit v2: `data/journal/leverage_runs/20261219_190242/report.html`
- Alle getesteten Kombinationen: `grid_round1.csv` und `grid_round2.csv` in diesen Ordnern
- Neu laufen lassen: `.venv\Scripts\python.exe scripts\leverage_sim.py --model v1 --capital 1000 --max-leverage 5`

---

# Runden 4–13 (19.12.2026, Abend): strengeres Verfahren

**Verfahren:** Zeitraum 06/2023–06/2026. Die Parameter werden alle 6 Monate auf den 12 Monaten davor justiert
und dann blind angewendet. Das ergibt 2 Jahre Out-of-Sample (06/2024–06/2026). Die letzten 6 Monate (Tresor)
sind nur für den finalen Test reserviert.

| Runde | Variante | 2J OOS | max. DD | Sharpe |
|---|---|---|---|---|
| R4 | v1 absolutes Ziel | +11,3 % | −32 % | 0,33 |
| R5 | v2 relatives Ziel + Querschnitt | +22,8 % | −53 % | 0,49 |
| R6 | + Momentum-Faktoren | +6,8 % | −29 % | 0,26 |
| R7 | + stark regularisiertes XGBoost | +29,9 % | −23 % | 0,74 |
| R8 | Ranking-Ziel | +13,1 % | −20 % | 0,48 |
| R9 | Ranking + Regularisierung | −1,4 % | −32 % | 0,10 |
| R10 | Ensemble über Horizonte | +18,5 % | −27 % | 0,47 |
| **R11** | **R7 + kleines robustes Raster** | **+42,9 %** | **−12 %** | **1,26** |
| B1 | ohne ML: SPY mit Vola-Hebel | +2,1 % | −37 % | 0,18 |
| B2 | ohne ML: Momentum | +61,1 % | −39 % | 0,79 |
| B3 | ohne ML: Momentum, robustes Raster | +41,8 % | −38 % | 0,71 |
| – | **SPY halten 1x (Vergleich)** | **+38,7 %** | **−19 %** | **1,05** |
| R11 auf S&P 500 + ETFs | | +28,1 % | −23 % | 0,80 |
| B3 auf S&P 500 + ETFs | | +132 % | −16 % | 1,73 → **nicht belastbar** (Survivorship Bias) |

**Tresor-Test R11** (06/2026–12/2026, einmalig): **−6,9 %** gegenüber SPY −1,0 %. Nicht bestanden.
Der Vorsprung auf den Entwicklungsdaten war also zumindest teilweise Auswahl-Glück aus 13 Versuchen.

**Eingesetzt:** R11 (ETFs), Horizont 10 Tage, Top-3, Vola-Ziel 15 %, Stop 7 %, bei SPY unter der 200-Tage-Linie max. 1x Hebel.
Jeden Sonntag um 05:00 justiert der Scheduler automatisch nach (`job_weekly_retune`).

Report: `data/journal/experiments/report_etfs.html`

---

# Einzelaktien (19.12.2026, Nacht): Universum `pit`, aggressives Profil

**Universum:** Tagesgenaue S&P-500-Mitgliedschaft (Quelle: github.com/fja05680/sp500), inkl. 75 inzwischen entfernter Aktien.
54 entfernte Aktien gibt es bei Yahoo nicht mehr, eine kleine Restverzerrung bleibt.
`scripts/clean_prices.py` entfernt Kursdaten von neu vergebenen Tickern (z. B. SBNY, PARA).
**Aggressives Profil:** Vola-Ziel 30–80 % (Hebel real bis 5x), 3–8 Aktien, Short erlaubt, toleriert 40 % Drawdown.

| Runde | 2J OOS (06/2024–06/2026) | max. DD | Sharpe |
|---|---|---|---|
| S1 ML-Modell, aggressiv | 843 € (−16 %), vor der Datenbereinigung noch 5.147 € | −48 % | −0,08 |
| **S2 Momentum ohne ML, aggressiv** | **1.770 € (+77 %)** | −32 % | 1,00 |
| S3 ML-Modell, vorsichtig | 1.224 € (+22 %) | −20 % | 0,68 |
| SPY halten | 1.387 € (+39 %) | −19 % | 1,05 |

**Tresor-Test S2** (06/2026–12/2026): **843 € (−15,7 %)**, max. DD −31 %. SPY: −1,0 %. Nicht bestanden.

**Eingesetzt:** S2, weil Einzelaktien und mehr Risiko ausdrücklich gewünscht sind: 3 Long (stärkstes 12M-Momentum) + 3 Short
(schwächstes), Vola-Ziel 60 %, kein Stop, bei SPY unter der 200-Tage-Linie max. 1x.
Zurück zur ETF-Strategie: `config\strategy_R11_etfs.json` nach `config\strategy.json` kopieren und
`.venv\Scripts\python.exe scripts\experiments.py --finalize R11 --universe etfs` ausführen.

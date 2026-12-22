# Ergebnisse

Stand: 22. Dezember 2026. Alle Zahlen enthalten Handelskosten und Zinsen, aber keine Steuern und keine Wechselkurse.

## Das Wichtigste

- **Im einzigen Jahr, das die Regeln nie gesehen hatten, war der Bot schlechter als der S&P 500**: +6,8 % gegen +9,3 %, bei größeren Schwankungen.
- Von 2015 bis 2025 war er etwas besser: 14,9 % gegen 13,4 % pro Jahr. An diesen Jahren wurde er aber entwickelt, deshalb ist die Zahl geschönt.
- **Ein Beweis, dass er den Index schlägt, ist das nicht.** Der Vorsprung ist so klein und schwankt so stark, dass man ihn von Glück nicht unterscheiden kann.
- Was er wahrscheinlich kann: ähnlich viel verdienen wie der Index, mit etwas kleineren Einbrüchen in Krisen. Von 2015 bis 2025 verlor er im schlimmsten Fall 26 %, der Index 32 %.

## Wie getestet wurde

1. Das letzte Jahr (19.12.2025 bis 18.12.2026) wurde vor Beginn weggeschlossen.
2. An den Jahren 2015 bis 2025 wurden rund 130 Varianten des Depots und 20 der Rangliste ausprobiert.
3. Die Einstellungen wurden in `config/bot.yaml` festgeschrieben.
4. Erst dann lief der Test auf dem weggeschlossenen Jahr, genau einmal. Das ist die ehrliche Zahl.

An jedem Tag kennt der Bot im Test nur, was damals um 08:30 Uhr New Yorker Zeit öffentlich war. Gehandelt wird zur Eröffnung eine Stunde später. Dass Test und echter Morgenlauf dieselben Entscheidungen treffen, wurde an einem Tag im November nachgeprüft: gleiche 50 Aktien, gleiche Gewichte.

## Zahlen

| | pro Jahr | Schwankung | Rendite je Risiko | größter Verlust |
|---|---|---|---|---|
| **Weggeschlossenes Jahr, einmaliger Test** | | | | |
| Bot | +6,8 % | 20,6 % | 0,42 | −18,1 % |
| S&P 500 | +9,3 % | 14,3 % | 0,70 | −11,2 % |
| **Entwicklung 2015 bis 2025** | | | | |
| Bot (Stufe 2,0, eingestellt) | 14,9 % | 19,8 % | 0,80 | −25,6 % |
| Stufe 1,5 | 13,7 % | 17,9 % | 0,81 | −22,8 % |
| Stufe 1,0 | 11,2 % | 15,0 % | 0,78 | −18,1 % |
| S&P 500 | 13,4 % | 17,2 % | 0,82 | −32,0 % |

Aus 1.000 € wären von Januar 2015 bis Dezember 2026 rund 5.050 € geworden, mit dem S&P 500 rund 4.310 €.

| Jahr | Bot | S&P 500 | | Jahr | Bot | S&P 500 |
|---|---|---|---|---|---|---|
| 2015 | 4,7 % | −0,8 % | | 2021 | 62,6 % | 28,6 % |
| 2016 | 14,6 % | 14,7 % | | 2022 | −15,1 % | −18,0 % |
| 2017 | 34,6 % | 21,3 % | | 2023 | 18,5 % | 24,7 % |
| 2018 | −7,9 % | −6,4 % | | 2024 | 41,8 % | 26,4 % |
| 2019 | 18,7 % | 34,0 % | | 2025 | 7,3 % | 17,7 % |
| 2020 | 6,4 % | 18,2 % | | 2026 | 8,3 % | 7,8 % |

In 6 von 12 Jahren lag der Bot vorn. Ohne das Jahr 2021 läge er insgesamt hinter dem Index.

## Wie sicher ist der Vorsprung?

Er beträgt 1,5 Punkte pro Jahr. Mischt man die Jahre zufällig neu, liegt er in 90 % der Fälle zwischen −4,2 und +7,6 Punkten. Die Wahrscheinlichkeit, dass der Bot auf Dauer mehr verdient als der Index, liegt danach bei etwa zwei Dritteln, und das noch ohne Abzug für die 130 Versuche. Um sicher zu sein, bräuchte man bei diesem Vorsprung weit über hundert Jahre.

Auch ein einzelnes Testjahr sagt wenig: Der Abstand zwischen Bot und Index schwankt von Jahr zu Jahr um gut 10 Punkte.

## Was bringt was?

Jeweils ein Teil weggelassen, alles andere gleich, gerechnet mit den berichtigten Daten (siehe unten):

| | 2015 bis 2025 | größter Verlust | weggeschlossenes Jahr |
|---|---|---|---|
| Bot komplett | 14,9 % | −25,6 % | 10,4 % |
| ohne Nachrichten | 13,0 % | −27,4 % | 9,3 % |
| ohne Leerverkäufe | 14,6 % | −34,5 % | 5,2 % |
| nur Index mit Hebel, keine Aktienauswahl | 14,7 % | −32,5 % | 3,6 % |
| nur Aktien aus dem S&P 500 | 14,8 % | −26,9 % | 0,5 % |

- **Nachrichten** brachten in der Entwicklung rund 2 Punkte pro Jahr. Im letzten Jahr ist der Unterschied zu klein für eine Aussage.
- **Leerverkäufe** verdienen selbst nichts, sie kosten sogar etwas. Dafür machen sie die Einbrüche deutlich kleiner.
- **Die Aktienauswahl** erhöht kaum die Rendite, senkt aber das Risiko.
- **Die Rangliste** sagt spätere Kursunterschiede schwach, aber messbar voraus: Der Zusammenhang mit der Rendite der nächsten 20 Tage beträgt 2 % (100 % wäre perfekt). Im weggeschlossenen Jahr war der Wert fast gleich hoch, ein Jahr ist dafür aber zu kurz, um sicher zu sein.

Verdoppelt man die Handelskosten, sinkt der Ertrag um knapp 1 Punkt pro Jahr.

## Was nicht funktioniert hat

- Modelle, die ihre Regeln selbst aus den Daten lernen, waren schlechter als eine feste Rangliste aus bekannten Forschungsergebnissen. Sie liegen in `legacy/versuche/`.
- Noch mehr Hebel: Die Hebelregel wurde auch am S&P 500 seit 1951 geprüft. Mehr als Stufe 2,0 brachte dort kaum zusätzlichen Ertrag, aber viel größere Einbrüche. Ein dauerhafter zweifacher Hebel ohne Bremse hätte zwischendurch 88 % verloren.
- Der alte Bot verlor von Juni bis Dezember 2026 6,9 % (ETF-Modell) und 15,7 % (Aktienmodell), der S&P 500 nur 1,0 %.

## Nachträglich korrigierte Fehler

Nach dem einmaligen Test sind vier Fehler in den Daten aufgefallen. Sie wurden behoben, ohne an den Regeln etwas zu ändern. Nach den ersten drei kam das weggeschlossene Jahr auf +6,4 %, nach dem vierten auf **+10,4 %**. Als Beweis taugt die höhere Zahl nicht: Das Jahr ist nicht mehr ungesehen, und der Sprung kommt nur daher, dass am Rand der Liste ein paar Aktien gewechselt haben. Er zeigt vor allem, wie sehr ein einzelnes Jahr vom Zufall abhängt. Es zählt weiter der einmalige Test. Das ursprüngliche Ergebnis liegt unverändert in `data/results_schlusstest_2026-12-22/`.

1. **Gesenkte Kursziele galten als gute Nachricht.** Das Sprachmodell verstand „auf 52 von 95 Dollar“ nicht. Jetzt entscheiden die Zahlen.
2. **Falsche Firmennummern.** Große Firmen wie Alphabet, Broadcom und Exxon fehlten nach einem Umbau des Konzerns, rund 20 ausländische Aktien hatten die Bilanz einer anderen Firma.
3. **Falsche Kurssprünge.** Dividenden und Aktiensplits passten in alten Archiven nicht zum Kurs. Keine gehaltene Position hat daran verdient.
4. **Verwechselte und fehlende Firmen.** Börsenkürzel werden weitergegeben: GOLD gehörte Barrick, PARA war Paramount. Rund 1.150 Firmen fehlten ganz, einige trugen Kurse, Berichte und Nachrichten verschiedener Firmen. Jetzt prüft der Bot jede Kursreihe daran, ob sie sich an den Berichtstagen ihrer eigenen Firma bewegt.

## Grenzen

- **Größere Verluste sind möglich.** 2015 bis 2026 gab es keine lange Krise. Seit 1951 gerechnet verlor allein der Index-Teil auf Stufe 2,0 zeitweise 51 %, auf Stufe 1,0 waren es 34 %.
- **Verschwundene Firmen**: Von den kleineren Firmen, die vor 2023 pleitegingen oder übernommen wurden, fehlt ein Teil. Das macht Ergebnisse meist etwas zu gut.
- **Nachrichten von 2024**: Dafür gibt es fast keine freien Archive. Ab 2025 fehlen die Nachrichten verschwundener Firmen.
- **Übernahmen**: Die größten Einzelverluste entstanden, wenn eine leerverkaufte Firma über Nacht übernommen wurde.
- **Das Sprachmodell** auf dem eigenen Rechner lässt sich nicht ehrlich an der Vergangenheit testen, weil es sie aus dem Training kennen kann. Es kommentiert deshalb nur. Seine Noten werden gespeichert und mit dem verglichen, was danach passiert.

Was der Bot wirklich kann, zeigt erst das Übungskonto. Es läuft seit dem 22. Dezember 2026 und steht im Dashboard unter „Depot“.

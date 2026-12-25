# Ergebnisse

Stand: 25. Dezember 2026. Alle Zahlen enthalten Handelskosten und Zinsen, aber keine Wechselkurse. Steuern stehen nur im Abschnitt „Nach Steuern“.

## Das Wichtigste

- **Im einzigen Jahr, das die Regeln nie gesehen hatten, war der Bot schlechter als der S&P 500**: +6,8 % gegen +9,3 %, bei größeren Schwankungen.
- Von 2015 bis 2025 war er etwas besser: 15,3 % gegen 13,4 % pro Jahr. An diesen Jahren wurde er aber entwickelt, deshalb ist die Zahl geschönt.
- **Ein Beweis, dass er den Index schlägt, ist das nicht.** Der Vorsprung ist so klein und schwankt so stark, dass man ihn von Glück nicht unterscheiden kann.
- Was er wahrscheinlich kann: ähnlich viel verdienen wie der Index, mit etwas kleineren Einbrüchen in Krisen. Von 2015 bis 2025 verlor er im schlimmsten Fall 25 %, der Index 32 %.
- **Der größte Teil des Gewinns stammt aus dem Index mit Hebel**, nicht aus der Auswahl einzelner Aktien.
- **Große Einsätze machten es von 2015 bis 2025 nicht besser, nur riskanter.** Die zweite Strategie „Volles Risiko“ darf alles in eine einzige Aktie stecken: 14,6 % pro Jahr, im schlimmsten Fall −36 %. Ihr gutes letztes Jahr (+21,1 %) hing an drei Aktien.
- **Die dritte Strategie „Bot mit Gold“ hat in der Rückrechnung mehr verdient als der Bot**: 18,5 % pro Jahr, im schlimmsten Fall −31 %. Dafür nimmt sie mehr Kredit auf. Der Vorteil durch das Gold stammt fast nur aus dem Jahr 2025.
- **Die vierte Strategie „Langfristig“ hält 15 Aktien über Monate und verkauft sie bei schlechten Nachrichten**: 15,4 % pro Jahr, im schlimmsten Fall −34 %. Der Verkauf bei schlechten Nachrichten hat in der Rückrechnung nicht geholfen, ohne ihn wäre es eher etwas mehr gewesen.
- **Die fünfte Strategie „Nasdaq-Bot“ hat in der Rückrechnung mit Abstand am meisten verdient, im letzten Jahr aber weniger als der Index**: 29,0 % pro Jahr von 2015 bis 2025, danach +6,8 % gegen +9,3 %. Sie setzt auf den Nasdaq-100 und etwas Bitcoin. Beide wurden ausgesucht, als schon bekannt war, wie gut sie gelaufen waren. Im schlimmsten Fall verlor sie 41 %.
- **Am meisten Geld kosten die Zinsen für den Hebel und die Leerverkäufe.** Die großen Einbrüche kommen aber vom Index mit Hebel, und die Leerverkäufe machen sie kleiner (siehe „Wo Geld verloren geht“).
- **Das Sprachmodell Sonnet handelte zum Vergleich mit und war nicht besser.** In sieben Wochen verlor es 11,4 %, der Bot 9,9 %, der S&P 500 3,4 %.
- **Mehr Meldungen zu lesen bringt nichts.** Bei 6.000 zufälligen Meldungen über Verträge, Übernahmen und Ähnliches hatte der Kurs schon reagiert, als die Börse öffnete.
- **Der eigene Analyst hat seine Gegenprobe nicht gehalten.** Er liest Pressemitteilungen und sagt über 2012 bis 2021 schwach, aber messbar voraus, welche Aktie danach besser läuft. Bei 7.860 Meldungen, die vorher nicht ausgewertet waren, war der Zusammenhang nur halb so groß und nicht sicher genug. Im Herbst 2020 lag er klar daneben. Deshalb bleiben die Jahre 2022 bis 2026 zu, und kein Konto hört auf ihn (siehe „Eigener Analyst“).
- **Was den Bot verbessern könnte**, steht mit Zahlen im Abschnitt „Vorschläge“. Fünf davon laufen als „Bot mit Gold“ und „Nasdaq-Bot“ in eigenen Übungskonten mit, am Bot selbst ist nichts geändert.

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
| Bot (Stufe 2,0, eingestellt) | 15,3 % | 19,8 % | 0,82 | −24,8 % |
| Stufe 1,5 | 14,0 % | 18,0 % | 0,82 | −22,5 % |
| Stufe 1,0 | 11,6 % | 15,0 % | 0,81 | −18,0 % |
| S&P 500 | 13,4 % | 17,2 % | 0,82 | −32,0 % |

Aus 1.000 € wären von Januar 2015 bis Dezember 2026 rund 5.230 € geworden, mit dem S&P 500 rund 4.310 €.

| Jahr | Bot | S&P 500 | | Jahr | Bot | S&P 500 |
|---|---|---|---|---|---|---|
| 2015 | 5,1 % | −0,8 % | | 2021 | 62,5 % | 28,6 % |
| 2016 | 15,8 % | 14,7 % | | 2022 | −15,9 % | −18,0 % |
| 2017 | 36,6 % | 21,3 % | | 2023 | 19,9 % | 24,7 % |
| 2018 | −7,3 % | −6,4 % | | 2024 | 41,2 % | 26,4 % |
| 2019 | 18,4 % | 34,0 % | | 2025 | 6,2 % | 17,7 % |
| 2020 | 7,6 % | 18,2 % | | 2026 | 8,4 % | 7,8 % |

In 7 von 12 Jahren lag der Bot vorn. Ohne das Jahr 2021 läge er insgesamt hinter dem Index.

## Die einzelnen Entscheidungen

Von 2015 bis zum 18.12.2025 hat der Bot in der Rückrechnung 2.222-mal gekauft und 1.438-mal leerverkauft. Jede Entscheidung steht mit Prognose, Gründen und Ergebnis im Dashboard unter „Rückblick“, dazu das Konto und das Portfolio am Ende jedes Jahres.

| | richtig gelegen | zufällig gewählte Aktien |
|---|---|---|
| Käufe: Aktie lief besser als der S&P 500 in derselben Zeit | 51 % | 47 % |
| Leerverkäufe: Aktie lief schlechter | 52 % | 53 % |

- **Die Käufe sind etwas besser als Raten, die Leerverkäufe nicht.**
- **Häufigster Hauptgrund** waren bei Käufen die Nachrichten (48 %), bei Leerverkäufen die Quartalszahlen (29 %) und die Nachrichten (25 %).
- **Die Reihenfolge der Prognosen stimmt im Mittel, aber der Unterschied ist klein.** Das Zehntel mit der besten Prognose lief in 40 Börsentagen 0,37 % besser als vergleichbare Aktien (Prognose: 0,31 %), das schlechteste 0,68 % schlechter (Prognose: 0,90 %). In drei von elf Jahren war es umgekehrt: 2016, 2020 und 2024.
- **Aus 1.000 € wurden bis zum 18.12.2025 4.735 €, mit dem S&P 500 wären es 3.948 € gewesen.** Davon brachte der Index mit Hebel 4.632 €, die Käufe brachten 1.021 €. Die Leerverkäufe kosteten 649 €, Handelskosten und Zinsen 1.269 €.
- **Im Portfolio lagen am 18.12.2025** 25 gekaufte Aktien für 1.359 €, der S&P-500-ETF mit 3-fachem Hebel für 2.701 € und 2.431 € Bargeld. Davon gehen 1.755 € für 25 leerverkaufte Aktien ab, die der Bot zurückkaufen muss.
- **Mit zusätzlich 100 € im Monat** wären 14.200 € eingezahlt worden und 38.932 € im Konto gewesen, mit dem S&P 500 35.350 €. Zwischendurch waren einmal 9.334 € Gewinn wieder weg.
- **Eine höhere Prognose machte einen einzelnen Kauf nicht treffsicherer.** Von den 445 Käufen mit der höchsten Prognose schlugen 44 % den Index, von den übrigen 52 %. Bei zufällig gewählten Aktien wären es 47 % gewesen.

## Wo Geld verloren geht

Gerechnet für den Bot von Januar 2015 bis zum 18.12.2025 mit 1.000 € Einsatz und 100 € im Monat. Dasselbe für alle Strategien, für einzelne Jahre und für das Übungskonto steht im Dashboard unter „Verluste“.

| | alle Monate mit Verlust | alle Monate mit Gewinn | unterm Strich |
|---|---|---|---|
| Zinsen und Gebühren | −7.152 € | – | **−7.152 €** |
| Leerverkäufe | −25.206 € | +19.758 € | **−5.448 €** |
| Handelskosten | −1.468 € | – | **−1.468 €** |
| Käufe | −8.042 € | +14.643 € | **+6.602 €** |
| Index mit Hebel | −33.443 € | +65.642 € | **+32.199 €** |

Die größten Einbrüche, in Prozent des Kontos beim letzten Höchststand:

| | Index mit Hebel | Käufe | Leerverkäufe | Kosten und Zinsen | zusammen |
|---|---|---|---|---|---|
| Februar bis März 2020 | −29,1 % | −11,3 % | +16,1 % | −0,4 % | **−24,8 %** |
| November 2024 bis April 2025 | −22,2 % | −5,1 % | +5,9 % | −2,7 % | **−24,0 %** |
| Dezember 2021 bis März 2023 | −29,2 % | −1,9 % | +10,6 % | −2,8 % | **−23,3 %** |
| Oktober bis Dezember 2018 | −25,2 % | −7,0 % | +14,3 % | −1,0 % | **−18,8 %** |

- **Über die Jahre kosten die Zinsen am meisten.** Sie sind der Preis für den Hebel, und der Index mit Hebel hat trotzdem den größten Gewinn gebracht.
- **Leerverkäufe verlieren auf Dauer Geld, weil Aktien meistens steigen.** Von 1.438 endeten 777 mit Verlust. Am schlimmsten war 2019 mit −24 % des Kontos, am besten 2015 mit +17 %.
- **Auch die größten Einzelverluste sind Leerverkäufe**: SoFi −513 €, Enovix −484 €, Revolution Medicines −421 €, Bloom Energy −382 €. Steigt der Kurs, ist der Verlust nach oben offen.
- **Weglassen lohnt sich trotzdem nicht.** Ohne Leerverkäufe wären es 14,5 statt 15,3 % pro Jahr gewesen, bei einem größten Einbruch von −34,7 statt −24,8 %. Bei „Bot mit Gold“ brächte das Weglassen etwas mehr Ertrag (19,3 statt 18,5 %), aber Einbrüche bis −46 statt −31 %.

## Zweite Strategie: Volles Risiko

Statt 50 kleiner Positionen kauft sie wenige Aktien, die beste zuerst. Je höher der erwartete Gewinn und je ruhiger der Kurs, desto größer der Einsatz, bis zu 100 % des Kontos in einer Aktie. Meist hält sie zwei oder drei. Die Rangliste ist dieselbe wie beim Bot. Leerverkäufe gibt es nicht, der Index mit Hebel bleibt, auch auf Kredit.

| | pro Jahr | größter Verlust | aus 1.000 € wurden |
|---|---|---|---|
| **Entwicklung 2015 bis 2025** | | | |
| Volles Risiko | 14,6 % | −36,5 % | 4.446 € |
| Bot | 15,3 % | −24,8 % | 4.735 € |
| S&P 500 | 13,4 % | −32,0 % | 3.948 € |
| immer alles in die beste Aktie | −4,9 % | −64,2 % | 579 € |
| **Letztes Jahr, einmaliger Test** | | | |
| Volles Risiko | +21,1 % | −21,9 % | 1.210 € |
| S&P 500 | +9,3 % | −11,2 % | 1.093 € |

Die Regeln standen vor dem Test des letzten Jahres fest, die erste Zahl gilt (Ausgabe in `data/results_schlusstest_risiko_2026-12-22/`). Ganz unberührt war das Jahr trotzdem nicht: Die Rangliste war dort schon mit dem Bot geprüft worden, neu war nur die Regel für die Einsätze.

- **Das gute letzte Jahr ist kein Beweis.** Drei von 37 Käufen (Marathon Petroleum, Johnson & Johnson, Travelers) brachten zusammen 31 % des Kontos, alle anderen zusammen −5 %. Nur 46 % der Käufe schlugen den Index. Mit kaum merklich anderen Punktzahlen wären es 13 bis 55 % gewesen.
- **„Sehr sicher“ gibt es nicht.** Selbst bei der besten Aktie erwartet der Bot in 40 Börsentagen nur rund 2 % Gewinn, üblich sind Schwankungen von 5 bis 15 % nach oben und unten.
- **Große Einsätze lagen nicht öfter richtig.** Von den 112 Einsätzen ab der Hälfte des Kontos schlugen 47 % den Index, bei zufällig gewählten Aktien wären es 48 % gewesen.
- **20 Maße dafür, wie sicher sich der Bot ist, wurden geprüft.** Mit keinem fanden sich Aktien, die verlässlich besser liefen als der Index. Die beste Aktie der Rangliste lief in den 40 Börsentagen danach im Schnitt 1,3 % schlechter.
- **Die 14,6 % sind vermutlich geschönt.** Die Regel wurde aus 31 Einstellungen ausgesucht. Doppelt so große Einsätze brachten 3,8 % pro Jahr, halb so große 10,0 %. Kaum merklich andere Punktzahlen ergeben 11 bis 20 % pro Jahr und Einbrüche bis −44 %.
- **Mit zusätzlich 100 € im Monat** wären aus 14.200 € Einzahlungen 35.235 € geworden, etwas weniger als mit dem S&P 500 (35.350 €) und mit dem Bot (38.932 €). Zwischendurch waren einmal 12.758 € Gewinn wieder weg.
- **Mehr Hebel auf den breiten Bot brachte in der Rückrechnung mehr als große Einzelwetten**: Stufe 2,5 kam auf 16,6 % pro Jahr bei höchstens −26,8 %, Stufe 3,0 auf 17,1 % bei −28,8 %. Seit 1951 gerechnet hat so viel Hebel aber kaum mehr Ertrag und viel größere Einbrüche gebracht (siehe unten).

- **Sie kann etwas mehr Geld einsetzen, als im Konto liegt.** Gehaltene Aktien passt sie erst an, wenn sie deutlich vom Ziel abweichen. An gut einem Viertel der Tage steckten deshalb mehr als 100 % in Aktien, höchstens 126 %. Mit dem Index zusammen waren es im Mittel 121 %, höchstens 142 % des Kontos. Die Zinsen dafür sind eingerechnet.

Ob sie etwas taugt, zeigt ihr eigenes Übungskonto. Es startet am 23. Dezember 2026 mit 1.000 €.

## Dritte Strategie: Bot mit Gold

Sie macht alles wie der Bot, mit zwei Unterschieden:

- **Mehr Marktrisiko.** In ruhigen, steigenden Märkten darf der Index-Teil bis zum Dreifachen des Kontos wirken statt bis zum Zweifachen.
- **Gold als zweites Standbein.** Solange Gold über seinem 200-Tage-Schnitt liegt, kauft sie es auf Kredit dazu, bei ruhigem Goldpreis mehr, bei unruhigem weniger. In der Rückrechnung hielt sie es an zwei von drei Tagen, im Mittel für 44 % des Kontos, höchstens für 79 %.

| | pro Jahr | größter Verlust | aus 1.000 € wurden |
|---|---|---|---|
| **Entwicklung 2015 bis 2025** | | | |
| Bot mit Gold | 18,5 % | −31,2 % | 6.419 € |
| dasselbe ohne Gold | 17,2 % | −27,9 % | 5.665 € |
| dasselbe mit dem Marktrisiko des Bots | 16,9 % | −27,0 % | 5.518 € |
| Bot | 15,3 % | −24,8 % | 4.735 € |
| S&P 500 | 13,4 % | −32,0 % | 3.948 € |
| **Letztes Jahr, einmaliger Test** | | | |
| Bot mit Gold | +14,3 % | −18,5 % | 1.143 € |
| S&P 500 | +9,3 % | −11,2 % | 1.093 € |

Die Regeln standen fest, bevor das letzte Jahr gerechnet wurde (Ausgabe in `data/results_schlusstest_gold_2026-12-22/`). Ganz unberührt war das Jahr nicht: Die Rangliste war dort schon mit dem Bot geprüft worden, neu waren nur das höhere Marktrisiko und das Gold. Der Bot kommt mit denselben berichtigten Daten im selben Jahr auf +10,5 %.

- **Bis Ende 2024 brachte das Gold nichts:** 17,9 % pro Jahr mit Gold, 18,3 % ohne. Erst 2025 half es deutlich (+24,1 statt +5,4 %), im letzten Jahr noch etwas (+14,3 statt +12,4 %).
- **In einer langen Krise wird es teuer.** Seit 1951 gerechnet hätte allein der Index-Teil auf dieser Stufe zeitweise rund 70 % verloren, beim Bot sind es gut 50 %. In der Zeit von 2015 bis 2026 kam so eine Krise nicht vor.
- **Zufall:** Kaum merklich andere Punktzahlen ergeben 17,7 bis 19,2 % pro Jahr für 2015 bis 2025 und 12,7 bis 18,2 % für das letzte Jahr.
- **Gold immer zu halten** sah bis 2025 noch besser aus (20,2 %), im letzten Jahr war es schlechter (+9,1 %).
- **Mit zusätzlich 100 € im Monat** wären aus 14.200 € Einzahlungen 50.862 € geworden, mit dem S&P 500 35.350 €. Zwischendurch waren einmal 10.556 € Gewinn wieder weg.
- **Das Übungskonto startet ohne Gold**, denn Gold liegt im Dezember 2026 rund 16 % unter seinem 200-Tage-Schnitt. Bis sich das ändert, unterscheidet es sich vom Bot nur durch das höhere Marktrisiko.

Auch dieses Konto startet am 23. Dezember 2026 mit 1.000 €.

## Vierte Strategie: Langfristig

Sie kauft die 15 besten Aktien der Rangliste und lässt sie liegen. Sie machen zusammen 70 % des Kontos aus, sind voll bezahlt, und Leerverkäufe gibt es nicht. Das übrige Geld steckt im Index mit Hebel, nach derselben Regel wie beim Bot. Verkauft wird eine Aktie aus zwei Gründen:

- **Sie fällt in die schlechtere Hälfte der Rangliste.**
- **Es gibt eine schlechte Nachricht, und sie gehört nicht mehr zu den besten 20 %.** Als schlechte Nachricht zählt: Analysten stufen die Aktie ab, die Firma senkt ihre Prognose, der Kurs fällt nach den Quartalszahlen um mehr als 10 % gegenüber der Branche, oder ihre Nachrichten gehören insgesamt zu den schlechtesten 2 % aller Firmen.

Was verkauft wurde, kauft sie frühestens nach einem halben Jahr wieder. Fällt der ganze Markt, verkauft sie nur den Hebel, nicht die Aktien.

| | pro Jahr | größter Verlust | aus 1.000 € wurden |
|---|---|---|---|
| **Entwicklung 2015 bis 2025** | | | |
| Langfristig | 15,4 % | −33,8 % | 4.807 € |
| ohne Blick auf die Nachrichten | 17,1 % | −38,9 % | 5.622 € |
| Verkauf bei jeder schlechten Nachricht | 13,1 % | −34,7 % | 3.858 € |
| nie verkaufen | 16,6 % | −33,7 % | 5.365 € |
| nur die Aktien, ohne Hebel | 14,0 % | −30,5 % | 4.187 € |
| Bot | 15,3 % | −24,8 % | 4.735 € |
| S&P 500 | 13,4 % | −32,0 % | 3.948 € |
| **Letztes Jahr** | | | |
| Langfristig, einmaliger Test | +21,0 % | −15,2 % | 1.210 € |
| Langfristig, nach der Korrektur | +8,8 % | −15,1 % | 1.088 € |
| S&P 500 | +9,3 % | −11,2 % | 1.093 € |

Die Regeln standen fest, bevor das letzte Jahr gerechnet wurde (Ausgabe in `data/results_schlusstest_langfristig_2026-12-22/`). Danach fiel ein Fehler auf: Die Archive ordnen jede siebte Abstufung und jede dritte gesenkte Prognose einer Firma zu, um die es gar nicht geht. Walmart wurde verkauft, weil Analysten Target abgestuft hatten. Jetzt zählt eine Schlagzeile nur noch für die Firma, von der sie handelt. Mit dieser Korrektur läuft auch das Übungskonto. Fehlerfrei ist die Erkennung trotzdem nicht: Von 47 Verkäufen nach einer Abstufung oder gesenkten Prognose beruhen 5 weiter auf einer falsch zugeordneten oder missverstandenen Schlagzeile. Bei 6 hatten Nutzer der Plattform Vetr die Aktie abgestuft und keine Analysten, das gab es nur bis 2017.

- **Das letzte Jahr sagt fast nichts.** Eine so kleine Korrektur machte aus +21,0 % nur noch +8,8 %. Die Hälfte des Unterschieds kommt von einer einzigen Aktie, Sterling Infrastructure: Die erste Fassung hatte zufällig mehr davon gekauft, 6,9 statt 4,0 % des Kontos. Kaum merklich andere Punktzahlen ergeben 5 bis 22 %.
- **Bei schlechten Nachrichten zu verkaufen hat bisher nicht geholfen.** 94 Aktien wurden bis 2025 deswegen verkauft. Im halben Jahr danach stiegen sie im Mittel um 5,8 %, der S&P 500 um 7,4 %. 57 % liefen schlechter als der Index, bei zufällig gewählten Aktien wären es 56 % gewesen. Ohne Blick auf die Nachrichten wären im Mittel aus 21 Rechnungen 0,6 Punkte pro Jahr mehr herausgekommen. Das kann auch Zufall sein.
- **Der Grund: Wenn die Börse öffnet, steckt die Nachricht schon im Kurs.** Deshalb verkauft die Strategie nicht blind. Bei jeder schlechten Nachricht zu verkaufen hätte 1,6 Punkte pro Jahr gekostet, und zwar in 20 von 21 Rechnungen.
- **Sie hält lange.** Die Hälfte der Aktien blieb mindestens neun Monate im Depot, ein Drittel länger als ein Jahr. Beim Bot ist es rund ein Monat. Am längsten blieb Cadence Design, sieben Jahre lang mit +643 %.
- **Mehr als die Hälfte des Gewinns kam aus den Aktien**, der Rest aus dem Index mit Hebel. Beim Bot ist es umgekehrt. Besser als der Index liefen trotzdem nur 42 % der Käufe, genauso viele wie bei zufälliger Auswahl. Wenige große Gewinner tragen das Ergebnis.
- **In einer langen Krise fällt sie tiefer als der Bot**, weil die Aktien liegen bleiben. Mit dem S&P 500 nachgerechnet hätte sie von 2007 bis 2009 rund 49 % verloren, der Index-Teil des Bots 37 %.
- **Die 15,4 % sind geschönt.** Die Regeln wurden aus rund 60 Einstellungen ausgesucht. Kaum merklich andere Punktzahlen ergeben 14,2 bis 17,4 % pro Jahr.
- **Mit zusätzlich 100 € im Monat** wären aus 14.200 € Einzahlungen 42.696 € geworden, mit dem S&P 500 35.350 €. Zwischendurch waren einmal 9.093 € Gewinn wieder weg.

Auch dieses Konto startet am 23. Dezember 2026 mit 1.000 €.

## Fünfte Strategie: Nasdaq-Bot

Sie macht alles wie „Bot mit Gold“, mit drei Unterschieden:

- **Nasdaq-100 statt S&P 500.** Der Index-Teil mit Hebel folgt den 100 größten Firmen der Börse Nasdaq ohne Banken. Darunter ist viel Technologie, deshalb schwankt er stärker.
- **Daten zu Leerverkäufen.** Zweimal im Monat veröffentlicht die Börsenaufsicht FINRA, wie viele Aktien jeder Firma leerverkauft sind. Wetten viele gegen eine Firma, rutscht sie in der Rangliste nach unten. Ist schon mehr als jede fünfte Aktie leerverkauft, macht der Bot dort nicht mehr mit. Für beliebte Leerverkäufe zahlt er eine Leihgebühr.
- **Etwas Bitcoin.** Solange Bitcoin über seinem 200-Tage-Schnitt liegt, kauft sie es auf Kredit dazu. In der Rückrechnung war das an gut zwei von drei Tagen so, im Mittel für 5 % des Kontos, höchstens für 13 %.

| | pro Jahr | größter Verlust | aus 1.000 € wurden |
|---|---|---|---|
| **Entwicklung 2015 bis 2025** | | | |
| Nasdaq-Bot | 29,0 % | −41,1 % | 16.298 € |
| dasselbe mit dem S&P 500 | 22,8 % | −32,2 % | 9.502 € |
| dasselbe ohne Bitcoin | 25,5 % | −40,9 % | 11.998 € |
| dasselbe ohne Gold | 27,8 % | −40,3 % | 14.682 € |
| dasselbe ohne Daten zu Leerverkäufen | 28,2 % | −41,7 % | 15.127 € |
| Bot mit Gold | 18,5 % | −31,2 % | 6.419 € |
| Nasdaq-100-ETF ohne Hebel | 18,5 % | −36,7 % | 6.397 € |
| S&P 500 | 13,4 % | −32,0 % | 3.948 € |
| **Letztes Jahr, einmaliger Test** | | | |
| Nasdaq-Bot | +6,8 % | −25,0 % | 1.068 € |
| Nasdaq-100-ETF ohne Hebel | +11,9 % | −18,9 % | 1.118 € |
| S&P 500 | +9,3 % | −11,2 % | 1.093 € |

Die Regeln standen fest, bevor das letzte Jahr gerechnet wurde (Ausgabe in `data/results_schlusstest_nasdaq_2026-12-23/`). Ganz unberührt war das Jahr nicht: Die Rangliste war dort schon mit dem Bot geprüft worden, neu waren nur die drei Unterschiede.

- **Im letzten Jahr hat sie enttäuscht.** Ein einfacher ETF hätte mehr gebracht, bei kleineren Einbrüchen. Allein die Zinsen und Gebühren kosteten 7,4 % des Kontos, und Bitcoin verlor 1,3 %. Kaum merklich andere Punktzahlen ergeben 3 bis 10 %.
- **Die 29,0 % sind stark geschönt.** Dass der Nasdaq-100 und Bitcoin von 2015 bis 2025 so gut laufen, konnte 2015 niemand wissen. Der Nasdaq-100 brachte rund 6 Punkte pro Jahr, Bitcoin 3,5, das Gold gut einen und die Daten zu Leerverkäufen knapp einen.
- **Der Nasdaq-100 kann sehr tief fallen.** Von März 2000 bis Oktober 2002 verlor er 83 % und war erst im November 2015 wieder auf dem alten Stand. Seit 1985 gerechnet hätte allein der Index-Teil dieser Strategie zeitweise 78 % verloren (1987 bis 1990), in den Jahren 2000 bis 2002 waren es 64 %.
- **Bitcoin half vor allem am Anfang.** Von 2015 bis 2017 waren es 32,5 % pro Jahr mit Bitcoin und 22,8 % ohne, seit 2022 nur noch 26,5 und 25,6 %.
- **Die Aktienauswahl ist nicht besser als beim Bot.** 49 % der Käufe schlugen den S&P 500, bei zufällig gewählten Aktien wären es 47 % gewesen. Von den Leerverkäufen lagen 53 % richtig, genauso viele wie bei zufälliger Auswahl.
- **Die Leihgebühr ist geschätzt**: 0,5 % im Jahr für jedes Prozent, das über 5 % leerverkaufte Aktien hinausgeht. Selbst eine doppelt so hohe Gebühr ändert kaum etwas (28,9 %). Die Berichte der FINRA gibt es erst seit Ende 2017, davor fehlen sie in der Rechnung.
- **Mit zusätzlich 100 € im Monat** wären aus 14.200 € Einzahlungen 99.037 € geworden, mit dem Nasdaq-100-ETF 48.163 € und mit dem S&P 500 35.350 €. Zwischendurch waren einmal 24.174 € wieder weg.
- **Das Übungskonto startet ohne Gold und ohne Bitcoin**, denn beide liegen im Dezember 2026 unter ihrem 200-Tage-Schnitt.

Auch dieses Konto startet am 23. Dezember 2026 mit 1.000 €.

## Sonnet zum Vergleich

Das Sprachmodell Claude Sonnet 5.6 bekam jeden Montagmorgen dieselbe Rangliste, dieselben Nachrichten und dieselben Kurse wie der Bot und durfte frei entscheiden. Alle starteten am 2. November 2026 mit 1.000 € und zahlten dieselben Kosten. Weiter zurück wäre der Vergleich unfair, weil Sonnet die Zeit bis Oktober 2026 aus seinem Training kennen kann.

| 2.11. bis 21.12.2026 | Konto am Ende | Ergebnis | größter Einbruch | Orders |
|---|---|---|---|---|
| S&P 500 | 966 € | −3,4 % | −10,2 % | – |
| Bot | 901 € | −9,9 % | −15,7 % | 219 |
| Sonnet | 886 € | −11,4 % | −17,7 % | 78 |
| Volles Risiko | 827 € | −17,3 % | −23,8 % | 40 |

- **Alle drei waren schlechter als der Index.** Der Bot verlor fast alles davon mit dem gehebelten Index, Sonnet und „Volles Risiko“ vor allem mit ihren Käufen.
- **Sonnets Auswahl war nicht besser als Zufall.** Ohne Handelskosten wären es 897 € gewesen. Dieselben Beträge in zufällig gezogenen Aktien hätten im Mittel 968 € ergeben, und 83 % dieser Zufallsdepots waren besser.
- **Sieben Wochen beweisen nichts**, weder gegen Sonnet noch gegen den Bot.

Ab dem 23. Dezember 2026 läuft Sonnet mit einem eigenen Übungskonto weiter: zwei Drittel des Geldes in acht Aktien, ein Drittel im S&P 500, etwas davon mit Hebel, kein Kredit. Entschieden wurde am Abend vorher mit den Kursen vom 21. Dezember. Von allein entscheidet Sonnet nicht neu. Alles dazu steht im Dashboard unter „Sonnet im Vergleich“.

## Eigener Analyst (Gegenprobe nicht gehalten)

Ein Sprachmodell auf diesem Rechner liest die Pressemitteilungen zu Quartalszahlen und füllt einen Fragebogen aus. Ein zweites, kleines Modell lernt Tag für Tag, welche Antworten für den Kurs danach zählen. Es lernt nur mit 2012 bis 2021. Die Jahre 2022 bis 2026 bleiben versteckt. Stand 25. Dezember 2026, 17:11 Uhr: Alle 59.035 Texte sind gelesen, 58.983 davon sind ausgewertet.

**In einem Satz:** Über alle Lernjahre findet er einen schwachen Zusammenhang, aber die Gegenprobe mit frischen Meldungen hat er nicht gehalten. Er bekommt deshalb kein Konto, und die Prüfung mit 2022 bis 2026 fällt aus.

**Warum es überhaupt frische Meldungen gab.** Anders als geplant wurde innerhalb jedes Jahres nicht in zufälliger Reihenfolge gelesen, sondern von Januar an. Bei der ersten Auswertung am Mittag fehlten deshalb noch fast alle Meldungen aus November und Dezember, für 2020 und 2021 auch die meisten aus dem Oktober. Damals waren es 7,5 % Zusammenhang (t-Wert 8,8). Mit allen Texten ist es etwas weniger, siehe Tabelle.

**Woran es gemessen wird.** Zu jeder Meldung gibt es eine Prognose. Nach 20 Börsentagen wird verglichen, ob die Reihenfolge der Prognosen zur Reihenfolge der Renditen passt, jeweils gegenüber Markt und Branche. 0 % ist Raten, 100 % wäre perfekt. Bestanden ist es ab 30.000 Prognosen mit mindestens 1,5 % Zusammenhang und einem t-Wert ab 2,5. Das stand fest, bevor das erste Ergebnis gerechnet war. Jeder Monat zählt dabei gleich viel, auch einer mit wenigen Meldungen. Zählt stattdessen jede Meldung gleich viel, sind es 6,2 statt 6,7 % (t-Wert 8,7).

| | Zusammenhang | t-Wert | bestes Fünftel danach | schlechtestes Fünftel danach |
|---|---|---|---|---|
| **Analyst, Kauf zur Eröffnung** | **6,7 %** | **7,8** | **+0,62 %** | **−0,50 %** |
| Analyst, Kauf erst zum Schlusskurs | 3,1 % | 3,7 | +0,19 % | −0,15 % |
| Antworten vertauscht | 1,0 % | 1,6 | +0,03 % | −0,07 % |
| Rangliste des Bots an denselben Tagen | −0,5 % | −0,5 | −0,03 % | +0,47 % |

- **Was das heißt:** Von zwei Meldungen erkennt er in 51,9 % der Fälle, welche Aktie danach besser läuft. Das ist wenig, aber mehr als die Rangliste des Bots, die an Meldetagen nichts weiß.
- **Es zählt der erste Tag.** Wer erst zum Schlusskurs kauft, verpasst 70 % des Abstands zwischen dem besten und dem schlechtesten Fünftel.
- **Im Bot eingesetzt** hätte er von 2015 bis 2021 im Mittel 19,6 statt 17,3 % pro Jahr gebracht, nach Kosten, bei gleich großem Verlust in der Krise. Mit vertauschten Prognosen wären es 15,4 % gewesen. Der Vorteil schwankt stark: 2019 waren es rund 12 Punkte mehr, 2017 einer weniger. Für einen Beweis ist das zu wenig (t-Wert 0,7).
- **Allein taugt er nicht als Strategie.** Nur die besten Meldungen zu kaufen, brachte 16,7 % pro Jahr, der S&P 500 schaffte im selben Zeitraum 15,8 %. Kauft man erst zum Schlusskurs, ist es weniger als der Index.

**Auf Fehler geprüft.** Weil der Zusammenhang für diese Art von Daten ungewöhnlich hoch ist, wurde nach Wissen aus der Zukunft gesucht. Gefunden wurde keines:

- Uhrzeiten und Sommerzeit der SEC stimmen, Kurse und Meldungen sind nicht gegeneinander verschoben.
- Die Antworten passen zu den später eingereichten Bilanzen: Beim Umsatz stimmt die Richtung zu 92 %, beim Gewinn zu 86 %. Die echten Zahlen sagen den Kurs ähnlich gut voraus wie die Antworten. Dass sich das Sprachmodell an Kurse erinnert, ist deshalb als Erklärung nicht nötig. Ganz ausschließen lässt es sich nur mit Meldungen, die neuer sind als das Sprachmodell.
- Mit den Zahlen des falschen Quartals verschwindet der Zusammenhang.
- Er hängt auch nicht am Gedächtnis des Sprachmodells. Zum Vergleich lernte dasselbe Verfahren nur mit den Zahlen aus den Tabellen, die ein einfaches Programm ausliest und das sich an nichts erinnern kann. Über alle Lernjahre kommt es gleich weit: 7,3 % (t-Wert 9,1), mit dem Sprachmodell 7,2 % (7,1). Für 2019 bis 2021 allein sind es 4,2 % (2,7) gegen 5,6 % (3,0).

**Fehler, die dabei auffielen:**

1. In gut der Hälfte der Texte aus den Lernjahren sind die Tabellen zerfallen, jede Zelle steht in einer eigenen Zeile. Das Sprachmodell kam über den Fließtext trotzdem zurecht. Die genauen Zahlen gingen aber verloren. Jetzt setzt `src/explain/press_figures.py` die Tabellen wieder zusammen. Die gespeicherten Texte bleiben, wie sie sind, sonst müsste alles neu gelesen werden. Ab 2022 sind die Tabellen meist heil. In den Lernjahren war der Analyst mit heilen Tabellen nicht erkennbar besser oder schlechter (6,2 gegen 8,8 %, t-Wert des Unterschieds −1,2).
2. Gab eine Firma zwischendurch eine zusätzliche Meldung heraus, fehlte der Vergleich mit dem Quartal davor (5 % der Texte). Korrigiert ändert sich am Ergebnis nichts, deshalb blieb Fassung 1 unverändert.
3. Gelesen wurde innerhalb jedes Jahres von Januar bis Dezember statt in zufälliger Reihenfolge (siehe oben). Für die Lernjahre macht das nichts mehr aus, sobald alles gelesen ist. Für die versteckten Jahre ist es behoben.
4. Der Leser wäre nie fertig geworden, weil er auf fehlende Texte endlos wartet. In den Lernjahren fehlten 13 Texte, sie sind nachgeladen. In den versteckten Jahren gibt es zu 107 Meldungen von 2026 keinen Text, sie werden jetzt übersprungen.
5. Zwei Anzeigen führten in die Irre: Nach einer Störung von Ollama blieb „antwortet nicht“ stehen, obwohl längst weitergelesen wurde. Und „bestanden“ stand schon da, bevor alles gelesen war. Jetzt steht dort „vorläufig bestanden“.

**Verbesserungsversuch (Fassung 2).** Sie lernt zusätzlich aus den genauen Zahlen: Umsatz, Gewinn, Marge und vor allem Geldzufluss, jeweils gegenüber dem Vorjahr. Ausgesucht wurde sie aus rund 35 Varianten mit den Jahren 2013 bis 2018, danach einmal mit 2019 bis 2021 geprüft (Stand 50.550 Texte, im Dashboard verschieben sich die Werte mit jedem Lernschritt noch etwas):

| Zusammenhang, Kauf zur Eröffnung | 2013 bis 2018 (ausgesucht) | 2019 bis 2021 (geprüft) |
|---|---|---|
| Fassung 1, nur Sprachmodell | 7,2 % | **8,5 %** |
| Fassung 2, mit den genauen Zahlen | **9,6 %** | 7,7 % |

Der Vorsprung hat sich nicht bestätigt. Mit allen Texten sind es 9,4 gegen 7,6 % in den ersten Jahren und 5,8 gegen 5,6 % danach. Es zählt weiter Fassung 1, Fassung 2 läuft zum Vergleich mit. An diesen Jahren wird nichts weiter eingestellt.

**Frische Gegenprobe: nicht gehalten.** Die Meldungen, die am 25. Dezember um 13:39 Uhr noch nicht ausgewertet waren, hatte keine der beiden Fassungen gesehen. Festgelegt wurde um 13:51 Uhr, bevor es dazu ein Ergebnis gab: Jede Meldung zählt gleich viel, gekauft wird zur Eröffnung. Fassung 1 hält, wenn sie auch hier 1,5 % mit einem t-Wert ab 2,5 schafft. Fassung 2 wird nur dann zur Hauptfassung, wenn sie zur Eröffnung und zum Schlusskurs vorn liegt und ihr Vorsprung zur Eröffnung einen t-Wert ab 2 hat. Um 17:11 Uhr stand das Ergebnis fest:

| 7.860 frische Meldungen, fast alle aus Oktober bis Dezember | Zusammenhang | t-Wert |
|---|---|---|
| verlangt | 1,5 % | 2,5 |
| **Fassung 1, Kauf zur Eröffnung (zählt)** | **3,2 %** | **1,2** |
| Fassung 1, Kauf erst zum Schlusskurs | −0,2 % | −0,1 |
| Fassung 2, Kauf zur Eröffnung | 4,3 % | 1,6 |
| Fassung 2, Kauf erst zum Schlusskurs | 0,4 % | 0,2 |

- **Kein Rechenfehler.** Ein zweites, unabhängiges Programm kommt auf dieselben Zahlen.
- **Die Probe war fair.** Ein Analyst, der so gut ist wie bei den schon bekannten Meldungen, hätte sie in 96 von 100 Fällen geschafft, ein halb so guter in 49 und einer ohne jedes Können in 2. Wahrscheinlich ist er also schwächer oder unzuverlässiger, als die erste Auswertung vermuten ließ.
- **Gescheitert ist er am Herbst 2020.** Von Oktober bis Dezember 2020 lag er klar falsch (−14 %), im Januar 2021 noch einmal (−12 %). Ein Fehler in den Daten ist es nicht: Zum Kurssprung am Morgen nach der Meldung passten seine Prognosen wie in jedem anderen Herbst. In diese Wochen fiel die Nachricht vom ersten Corona-Impfstoff, und der Markt drehte. Bei Firmen, die im Oktober Zahlen brachten, verloren die stärksten Aktien des Halbjahrs davor danach 6,4 % gegenüber ähnlichen Aktien, die schwächsten gewannen 4,1 %. Das erklärt seinen Fehlgriff aber nur zum Teil.
- **Ohne diesen Herbst** wären es 7,3 % gewesen (t-Wert 4,9). Das zählt nicht. Wer einen schlechten Zeitraum nachträglich weglässt, kann jede Probe bestehen, und solche Wendungen kommen wieder.

**Die Prüfung mit 2022 bis 2026 fällt aus.** So will es Regel 1. Der Analyst hat ihre Texte nicht gelesen, und für ihn wurde kein Kurs nach einer Pressemitteilung ab 2022 angesehen. Sie bleiben damit für eine bessere Fassung brauchbar. Diese Regeln wurden am 25. Dezember 2026 um 14:14 Uhr festgeschrieben, bevor dafür irgendetwas aus diesen Jahren geladen war. Der Ablauf wurde vorher mit 2019 bis 2021 geprobt.

1. Gelesen wird nur, wenn Fassung 1 die frische Gegenprobe hält. Wie in den Lernjahren kommen nur Meldungen von Aktien dran, die der Bot an dem Tag hätte handeln können, das sind 31.243.
2. Der Analyst geht Tag für Tag durch die Jahre, mit denselben Einstellungen. Aus einer Meldung lernt er erst, wenn ihre 20 Börsentage vorbei sind.
3. Gemessen wird wie bisher. Bestanden ist es ab 1,5 % Zusammenhang mit einem t-Wert ab 2,5, bei mindestens 20.000 Prognosen.
4. Meldungen ab Februar 2025 werden getrennt ausgewiesen. Das Sprachmodell wurde laut Hersteller mit Texten bis Januar 2025 trainiert und kann nicht wissen, was danach geschah.
5. Der Bot wird mit seinen festen Regeln und Kosten je 20-mal nachgerechnet: ohne Analyst, mit Analyst und mit vertauschten Prognosen.
6. Ein eigenes Übungskonto schlage ich nur vor, wenn die Prüfung bestanden ist, die Meldungen ab Februar 2025 ebenfalls mindestens 1,5 % schaffen und der Bot mit Analyst im Mittel mehr verdient als ohne ihn und als mit vertauschten Prognosen.
7. Gerechnet wird genau einmal. Danach wird an den Regeln nichts mehr geändert.

Ganz unberührt sind diese Jahre nicht: Die Rangliste des Bots wurde mit 2015 bis 2025 entwickelt.

**Was nach der Prüfung passiert.** Diese Regeln wurden am 25. Dezember 2026 um 16:20 Uhr festgeschrieben, bevor das Ergebnis der Prüfung feststand. Beides schaltet sich danach von allein ein oder bleibt aus. Fällt der Analyst durch, wird nichts nachgebessert, bis es passt.

Weil schon die Gegenprobe nicht gehalten hat, bleibt beides aus. Die Programme dafür sind fertig und getestet, tun aber nichts.

*Das Live-Protokoll* beginnt, wenn die Prüfung bestanden ist. Bei jedem Morgen- und Abendlauf liest der Analyst die neuen Pressemitteilungen und schreibt seine Prognosen auf.

1. Es zählt nur, was vor der Eröffnung des Tages feststand. Eine Prognose wird danach nie mehr geändert. Was zu spät kam, wird mitgezählt und angezeigt.
2. Gerechnet wird genau wie in der Prüfung, der Analyst lernt mit denselben Einstellungen weiter. Bei einer Probe mit 1.728 Meldungen aus dem zweiten Halbjahr 2021 kamen exakt dieselben Prognosen heraus.
3. Nach 20 Börsentagen wird verglichen. Jede Meldung zählt gleich viel.
4. Das erste Urteil fällt nach 12 vollen Monaten: bestätigt ab 1,5 % Zusammenhang mit einem t-Wert ab 2, nicht bestätigt, wenn der Zusammenhang unter null liegt. Dazwischen läuft es weiter bis zum letzten Urteil nach 24 Monaten.

So oft würde er danach bestätigt, geschätzt aus den Schwankungen der Lernjahre:

| So gut ist er in Wirklichkeit | nach 12 Monaten | nach 24 Monaten |
|---|---|---|
| so gut wie in den Lernjahren | 80 % | 95 % |
| halb so gut | 37 % | 50 % |
| er kann nichts | 3 % | 2 % |

*Das eigene Übungskonto „Bot mit Analyst“* gibt es nur, wenn auch Regel 6 der Prüfung erfüllt ist. Es macht alles wie der Bot und startet mit 1.000 €. Dazu zählen 20 Börsentage lang die Prognosen des Analysten mit, genau so stark wie in der Prüfung (`config/analyst.yaml`).

An den fünf bisherigen Konten ändert der Umbau nichts: Ein kompletter Abendlauf mit altem und mit neuem Programm ergab Zeile für Zeile dieselben Orders. Auch die Generalprobe der Prüfung kam mit dem neuen Programm auf genau dieselben Zahlen.

**Kleine Stichprobe: Lohnt es sich, auch andere Meldungen zu lesen?** Firmen melden der SEC auch Verträge, Übernahmen, Studien, Rückkäufe und Ähnliches. Aus den Lernjahren sind das gut 74.000 Meldungen handelbarer Aktien. Sie alle zu lesen würde die Grafikkarte rund 40 Stunden kosten. Deshalb kommt zuerst eine zufällige Auswahl von 6.000 aus 2013 bis 2021 dran. Das Sprachmodell gibt an, worum es geht, ob es gut oder schlecht für die Aktionäre ist (−2 bis 2) und wie groß die Sache ist (0 bis 3). Der Maßstab stand am 25. Dezember um 15:58 Uhr fest, bevor der erste Text gelesen war: Wirkung mal Größe muss mindestens 3 % Zusammenhang mit der Rendite der nächsten 20 Börsentage haben, mit einem t-Wert ab 2. Sonst wird die Idee fallen gelassen. Gelesen werden sollte nach der Prüfung. Weil sie ausfällt, ging es schon am 25. Dezember um 17:11 Uhr los.

Eine so kleine Auswahl zeigt nur einen deutlichen Nutzen. Beträgt der Zusammenhang in Wirklichkeit 3 %, wird der Maßstab in rund 45 von 100 Fällen erreicht, bei 4 % in 73 und bei 5 % in 89. Gibt es gar keinen, passiert das in 2 von 100 Fällen. Ein „lohnt sich nicht“ heißt also: vermutlich kein großer Nutzen. Dass es gar keinen gibt, wäre damit nicht bewiesen.

*Ergebnis am 25. Dezember um 18:13 Uhr: lohnt sich nicht.* Der Zusammenhang liegt bei −2,2 % (t-Wert −1,5), verlangt waren +3 %. Mit 95 % Sicherheit liegt der wahre Wert zwischen −5,0 und +0,6 %. Ein Nutzen in der verlangten Größe ist damit praktisch ausgeschlossen, und die 40 Stunden Lesen fallen weg.

An den Antworten liegt es nicht, das Sprachmodell hat gute und schlechte Meldungen richtig unterschieden. Der Kurs war nur schneller:

| Meldung laut Sprachmodell | Anzahl | bis zur nächsten Eröffnung | in den 20 Börsentagen danach |
|---|---|---|---|
| gut | 2.270 | +0,3 % | −0,6 % |
| neutral | 3.270 | 0,0 % | −0,3 % |
| schlecht | 453 | −1,3 % | −0,1 % |

Alles gegenüber dem S&P 500 und mit eigenem Code nachgerechnet. Der Bot handelt frühestens zur Eröffnung, und dann steckt die Meldung schon im Kurs.

## Vorschläge

Was den Bot besser machen könnte, gerechnet nur mit den Jahren 2015 bis 2025. Weil dafür noch einmal rund 50 Varianten an denselben Jahren ausprobiert wurden, kann eine gute Zahl hier auch Glück sein. Jede Zahl ist das Mittel aus vier Rechnungen mit kaum merklich anderen Punktzahlen, deshalb steht der Bot hier bei 14,8 statt 15,3 %.

| | pro Jahr | größter Verlust |
|---|---|---|
| S&P 500 | 13,4 % | −32,0 % |
| **Bot, wie er ist** | **14,8 %** | **−24,9 %** |
| Marktrisiko Stufe 3,0 statt 2,0 | 17,0 % | −28,4 % |
| Bot und Gold, wenn es im Aufwärtstrend ist | 17,2 % | −26,6 % |
| Bot und immer Gold | 18,2 % | −25,7 % |
| **Stufe 3,0 und Gold im Aufwärtstrend** | **19,4 %** | **−30,0 %** |
| Stufe 3,0 und immer Gold | 20,4 % | −30,8 % |
| nur einmal pro Woche handeln, je nach Wochentag | 13,5 bis 15,8 % | −26 bis −30 % |
| Stufe 3,0, Gold im Aufwärtstrend, nur montags handeln | 18,4 % | −33,3 % |
| 15 statt 25 Aktien je Seite | 16,5 % | −26,4 % |
| 40 statt 25 Aktien je Seite | 15,7 % | −25,6 % |
| halb so viele Leerverkäufe | 14,8 % | −32,8 % |
| „Volles Risiko“ nur einmal pro Woche | 7,1 % | −44,4 % |

1. **Mehr Marktrisiko.** Das ist der einfachste Weg zu mehr Ertrag, kostet in einer langen Krise aber viel (siehe „Was nicht funktioniert hat“).
2. **Gold als zweites Standbein.** Gold fällt oft nicht gleichzeitig mit Aktien. Fast der ganze Vorteil stammt aber aus dem Jahr 2025. Bei der Gegenprobe mit dem Index half Gold von 2006 bis 2014 (16,1 statt 12,7 % pro Jahr) und schadete von 2011 bis 2018 (13,7 statt 14,8 %).
3. **Bessere Daten.** Nachrichten von 2024 fehlen fast ganz, Gewinnschätzungen von Analysten fehlen überall. Hier liegt vermutlich mehr als in weiteren Einstellungen, ausgerechnet ist es nicht.
4. **Seltener handeln.** Einmal pro Woche brachte im Mittel gleich viel, bei einem Drittel weniger Umschichtungen und etwas tieferen Einbrüchen. Mehr Gewinn bringt es nicht, es lohnt sich nur, wenn jemand die Orders von Hand nachbaut. Für „Volles Risiko“ ist es schlecht.

**Nichts bringen**: Anleihen und Rohstoffe auf Kredit, weniger Leerverkäufe, Aktien doppelt so lange halten (14,5 %). Dass sowohl 15 als auch 40 Aktien besser aussehen als 25, zeigt, wie viel Zufall in solchen Unterschieden steckt.

Die ersten beiden Vorschläge laufen seit dem 22. Dezember 2026 zusammen als eigenes Übungskonto mit (siehe „Dritte Strategie: Bot mit Gold“). Fertig gebaut kamen 18,5 statt der 19,4 % aus dieser Tabelle heraus, weil dort die Zinsen für das Gold zu niedrig angesetzt waren und etwas Sicherheitsabstand beim Kredit fehlte.

Am 23. Dezember kamen drei weitere Vorschläge dazu, für die noch einmal rund 70 Varianten ausprobiert wurden: der Nasdaq-100 statt des S&P 500, Daten zu Leerverkäufen und etwas Bitcoin. Sie laufen zusammen als „Nasdaq-Bot“ mit (siehe „Fünfte Strategie: Nasdaq-Bot“). Für „Volles Risiko“ und „Langfristig“ waren die Daten zu Leerverkäufen schlecht: Seit 2018 hätten sie dort 5,6 und 1,5 Punkte pro Jahr gekostet. Die Regeln der anderen Konten bleiben, wie sie sind, sonst sagt deren Ergebnis nichts mehr aus.

## Nach Steuern

Der Bot muss fast jeden Gewinn im selben Jahr versteuern, ein gewöhnlicher ETF erst beim Verkauf und nur zu 70 %. Vereinfacht gerechnet für Januar 2015 bis Dezember 2025 mit 26,375 % Steuer und 1.000 € Freibetrag im Jahr:

| | vor Steuern | nach Steuern |
|---|---|---|
| **1.000 € und 100 € im Monat, 14.200 € eingezahlt** | | |
| Bot | 38.932 € | 33.245 € |
| Volles Risiko | 35.235 € | 30.334 € |
| Bot mit Gold | 50.862 € | 40.459 € |
| Langfristig | 42.696 € | 35.372 € |
| Nasdaq-Bot | 99.037 € | 66.528 € |
| S&P-500-ETF | 35.350 € | 31.709 € |
| Nasdaq-100-ETF | 48.163 € | 42.156 € |
| **1.000 € auf einmal** | | |
| Bot | 4.735 € | 4.563 € |
| Volles Risiko | 4.446 € | 4.421 € |
| Bot mit Gold | 6.419 € | 6.065 € |
| Langfristig | 4.807 € | 4.694 € |
| Nasdaq-Bot | 16.298 € | 13.352 € |
| S&P-500-ETF | 3.948 € | 3.667 € |
| Nasdaq-100-ETF | 6.397 € | 5.664 € |
| **20.000 € auf einmal** | | |
| Bot | 94.697 € | 70.003 € |
| Volles Risiko | 88.911 € | 65.815 € |
| Bot mit Gold | 128.382 € | 87.418 € |
| Langfristig | 96.146 € | 69.796 € |
| Nasdaq-Bot | 325.969 € | 179.515 € |
| S&P-500-ETF | 78.959 € | 68.337 € |
| Nasdaq-100-ETF | 127.939 € | 108.275 € |

Bei 1.000 € fängt der Freibetrag fast alles ab. Je mehr Geld im Konto ist, desto kleiner wird der Vorsprung des Bots, und „Volles Risiko“ fällt hinter den einfachen ETF zurück. Bei „Langfristig“ bliebe in Wirklichkeit etwas mehr übrig, denn die Steuer auf eine Aktie fällt erst beim Verkauf an, hier ist sie jedes Jahr abgezogen. Nicht enthalten sind die Vorabpauschale beim ETF und die Regel, dass Verluste aus Aktien nur mit Gewinnen aus Aktien verrechnet werden.

## Wie sicher ist der Vorsprung?

Er beträgt 1,9 Punkte pro Jahr. Mischt man die Jahre zufällig neu, liegt er in 90 % der Fälle zwischen −3,8 und +7,5 Punkten. Die Wahrscheinlichkeit, dass der Bot auf Dauer mehr verdient als der Index, liegt danach bei rund 70 %, und das noch ohne Abzug für die 130 Versuche. Um sicher zu sein, bräuchte man bei diesem Vorsprung rund 150 Jahre.

Auch ein einzelnes Testjahr sagt wenig: Der Abstand zwischen Bot und Index schwankt von Jahr zu Jahr um mehr als 10 Punkte.

Wie viel reiner Zufall mitspielt, zeigen 20 Wiederholungen mit kaum merklich anderen Punktzahlen (2 % ihrer üblichen Streuung). Am Rand der Listen kommen dann andere Aktien zum Zug. Heraus kommen 14,1 bis 15,8 % pro Jahr für 2015 bis 2025 und 8 bis 13 % für das letzte Jahr.

## Was bringt was?

Jeweils ein Teil weggelassen, alles andere gleich, gerechnet mit den berichtigten Daten (siehe unten):

| | 2015 bis 2025 | größter Verlust | weggeschlossenes Jahr |
|---|---|---|---|
| Bot komplett | 15,3 % | −24,8 % | 10,5 % |
| ohne Nachrichten | 13,3 % | −28,1 % | 10,0 % |
| ohne Leerverkäufe | 14,5 % | −34,7 % | 5,3 % |
| nur Index mit Hebel, keine Aktienauswahl | 14,7 % | −32,5 % | 3,6 % |
| nur Aktien aus dem S&P 500 | 15,1 % | −27,2 % | −0,2 % |

- **Nachrichten** brachten in der Entwicklung rund 2 Punkte pro Jahr. Im letzten Jahr ist der Unterschied zu klein für eine Aussage.
- **Leerverkäufe** verdienen selbst nichts, sie kosten sogar etwas. Dafür machen sie die Einbrüche deutlich kleiner.
- **Die Aktienauswahl** erhöht kaum die Rendite, senkt aber das Risiko.
- **Die Rangliste** sagt spätere Kursunterschiede schwach, aber messbar voraus: Der Zusammenhang mit der Rendite der nächsten 20 Tage beträgt 2 % (100 % wäre perfekt). Im weggeschlossenen Jahr war der Wert fast gleich hoch, ein Jahr ist dafür aber zu kurz, um sicher zu sein.

Verdoppelt man die Handelskosten, sinkt der Ertrag um knapp 1 Punkt pro Jahr.

**Gebühren eines echten Brokers sind nicht enthalten.** Der Bot gibt rund 650 Orders im Jahr und setzt das Konto dabei etwa 15-mal um. Gerechnet für 2015 bis 2021 käme er statt auf 18,0 % pro Jahr auf 16,6 %, wenn jede Order zusätzlich 0,1 % kostet, auf 14,9 % bei 0,25 % und nur noch auf 5,7 % bei 1 %. Mit 1.000 € stecken in einer Aktie nur rund 12 €. Schon 1 € Gebühr je Order wären dann etwa 8 %.

## Was nicht funktioniert hat

- Modelle, die ihre Regeln selbst aus den Daten lernen, waren schlechter als eine feste Rangliste aus bekannten Forschungsergebnissen. Sie liegen in `legacy/versuche/`.
- Noch mehr Hebel: Die Hebelregel wurde auch am S&P 500 seit 1951 geprüft. Mehr als Stufe 2,0 brachte dort kaum zusätzlichen Ertrag, aber viel größere Einbrüche. Ein dauerhafter zweifacher Hebel ohne Bremse hätte zwischendurch 88 % verloren.
- Der alte Bot verlor von Juni bis Dezember 2026 6,9 % (ETF-Modell) und 15,7 % (Aktienmodell), der S&P 500 nur 1,0 %.

## Nachträglich korrigierte Fehler

Nach dem einmaligen Test sind fünf Fehler in den Daten aufgefallen. Sie wurden behoben, ohne an den Regeln etwas zu ändern. Nach den ersten drei kam das weggeschlossene Jahr auf +6,4 %, nach allen fünf auf **+10,5 %**. Als Beweis taugt die höhere Zahl nicht: Das Jahr ist nicht mehr ungesehen, und ein paar andere Aktien am Rand der Listen verschieben das Ergebnis um mehrere Punkte. Es zählt weiter der einmalige Test. Das ursprüngliche Ergebnis liegt unverändert in `data/results_schlusstest_2026-12-22/`.

1. **Gesenkte Kursziele galten als gute Nachricht.** Das Sprachmodell verstand „auf 52 von 95 Dollar“ nicht. Jetzt entscheiden die Zahlen.
2. **Falsche Firmennummern.** Große Firmen wie Alphabet, Broadcom und Exxon fehlten nach einem Umbau des Konzerns, rund 20 ausländische Aktien hatten die Bilanz einer anderen Firma.
3. **Falsche Kurssprünge.** Dividenden und Aktiensplits passten in alten Archiven nicht zum Kurs. Keine gehaltene Position hat daran verdient.
4. **Verwechselte und fehlende Firmen.** Börsenkürzel werden weitergegeben: GOLD gehörte Barrick, PARA war Paramount. Rund 1.150 Firmen fehlten ganz, einige trugen Kurse, Berichte und Nachrichten verschiedener Firmen. Jetzt prüft der Bot jede Kursreihe daran, ob sie sich an den Berichtstagen ihrer eigenen Firma bewegt.
5. **Doppelt gezählte Firmen.** Nach einem Wechsel des Börsenkürzels stand dieselbe Aktie unter altem und neuem Namen in der Liste, bei fünf Firmen. Jetzt zählt jede Firma genau einmal, und der Wochenlauf übernimmt neue Kürzel von selbst.

## Fehler im täglichen Betrieb

Bei der zweiten Prüfung am 22. Dezember 2026 fielen rund 20 Fehler auf, die den täglichen Lauf betreffen. An der Rückrechnung und an den Regeln ändern sie nichts. Alle wurden behoben, bevor das erste Konto abgerechnet wurde. Die wichtigsten:

- **SEC-Berichte kamen zu spät an.** Der Bot las ihre Uhrzeit als New Yorker Zeit, sie steht aber in Weltzeit. Jedes dritte Quartalsergebnis hätte er erst einen Tag später benutzt.
- **Fehlende Kurse.** Lieferte Yahoo einen Kurs zu spät, verfiel die Order, und eine gehaltene Aktie wäre verkauft worden. Jetzt wartet der Bot.
- **Wiederholte Schlagzeilen** zählten im Alltag anders als in der Rückrechnung.
- **Kleine Zufallsunterschiede.** Zwei Läufe mit denselben Daten ergaben nicht genau dieselben Punktzahlen, weil die Grafikkarte jedes Mal anders rundete. Jetzt sind sie gleich.
- **Abgebrochene Läufe** konnten halb geschriebene Dateien hinterlassen oder wurden nicht nachgeholt.
- **Speicher.** Der Zeitplaner hielt nach jedem Lauf bis zu 9 GB fest. Jetzt läuft jeder Lauf als eigenes Programm und gibt alles wieder frei. Außerdem braucht er nur noch rund 8 GB statt bis zu 15 GB, die Punktzahlen sind dabei exakt gleich geblieben.

## Grenzen

- **Größere Verluste sind möglich.** 2015 bis 2026 gab es keine lange Krise. Seit 1951 gerechnet verlor allein der Index-Teil auf Stufe 2,0 zeitweise 51 %, auf Stufe 1,0 waren es 34 %, auf Stufe 3,0 („Bot mit Gold“) rund 70 %. Mit dem Nasdaq-100 („Nasdaq-Bot“) wären es seit 1985 zeitweise 78 % gewesen.
- **Verschwundene Firmen**: Von den kleineren Firmen, die vor 2023 pleitegingen oder übernommen wurden, fehlt ein Teil. Das macht Ergebnisse meist etwas zu gut.
- **Nachrichten von 2024**: Dafür gibt es fast keine freien Archive. Ab 2025 fehlen die Nachrichten verschwundener Firmen.
- **Übernahmen**: Die größten Einzelverluste entstanden, wenn eine leerverkaufte Firma über Nacht übernommen wurde.
- **Das Sprachmodell** auf dem eigenen Rechner lässt sich nicht ehrlich an der Vergangenheit testen, weil es sie aus dem Training kennen kann. Es kommentiert deshalb nur. Seine Noten werden gespeichert und mit dem verglichen, was danach passiert.

Was die fünf Strategien wirklich können, zeigen erst die Übungskonten. Das des Bots läuft seit dem 22. Dezember 2026, die anderen vier und das von Sonnet starten einen Tag später. Der Vergleich aller Konten mit dem S&P 500 steht im Dashboard unter „Ergebnis“.

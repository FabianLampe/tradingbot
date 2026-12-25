# tradingbot

Every trading day the bot reads the overnight news of about 1,500 US companies, ranks them, buys the best 25, sells the worst 25 short and holds the rest in the S&P 500, with leverage while the market is calm. A second strategy bets on the same ranking with a few big positions, up to the whole account in one share. A third works like the bot with more market exposure, and adds gold while its price trends up. A fourth buys 15 shares, keeps them for months and sells them on bad news. A fifth follows the Nasdaq-100 instead of the S&P 500 and adds data on short sales and a little Bitcoin. Each trades its own paper account at real opening prices; nothing is ever sent to a broker.

> A learning project, not financial advice. In the one year the rules had never seen, the bot made 6.8 % and the S&P 500 made 9.3 %. There is no evidence yet that it beats the index.

## Results

| | Bot | S&P 500 |
|---|---|---|
| **Blind test**, 19 Dec 2025 to 18 Dec 2026, run once | **+6.8 %** | **+9.3 %** |
| largest loss in that year | −18.1 % | −11.2 % |
| Development 2015 to 2025, per year | +15.3 % | +13.4 % |
| largest loss in that period | −24.8 % | −32.0 % |

The development figures are flattering: about 130 variants were tried on those years. Costs are included; taxes and currency are not. Most of the profit came from the leveraged index, not from picking shares. After five errors in the price and company data were fixed, the blind year comes out at +10.5 %. That is not better evidence: the year is no longer unseen, and repeating the test with barely different scores gives anything from 8 % to 13 %. Everything else, including what did not work, is in [ERGEBNISSE.md](ERGEBNISSE.md) (German).

**The second strategy, "Volles Risiko" (full risk),** made 14.6 % a year from 2015 to 2025 with a largest loss of 36.5 %: less than the bot, at more risk. In the last year it made +21.1 %, run once with frozen rules, but three of 37 purchases earned all of it, and barely different scores give anything from 13 % to 55 %. Always putting everything into the top-ranked share would have turned 1,000 € into 579 €.

**The third strategy, "Bot mit Gold" (bot with gold),** made 18.5 % a year from 2015 to 2025 with a largest loss of 31.2 %, and +14.3 % in the last year, run once with frozen rules. Until the end of 2024 gold added nothing; almost all of its advantage comes from 2025. The extra leverage has a price that those years do not show: replayed since 1951, the index part alone would once have lost about 70 %.

**The fourth strategy, "Langfristig" (long term),** holds 15 shares without leverage and lets the rest of the account carry the leveraged index. It made 15.4 % a year from 2015 to 2025 with a largest loss of 33.8 %. In the last year it made +21.0 %, run once with frozen rules, but only +8.8 % after headlines about other companies were sorted out: mostly luck, in other words. Selling on bad news did not pay so far. In the half year after such a sale 57 % of the shares did worse than the index, about as many as among shares picked at random (56 %), because the news is already in the price when the exchange opens.

**The fifth strategy, "Nasdaq-Bot",** is the third with the Nasdaq-100 instead of the S&P 500, reported short positions as another signal, and a little Bitcoin while its price trends up. It made 29.0 % a year from 2015 to 2025 with a largest loss of 41.1 %. In the last year, run once with frozen rules, it made only +6.8 %, less than the S&P 500 (+9.3 %) and a plain Nasdaq-100 fund (+11.9 %). The good years are hindsight: the Nasdaq-100 and Bitcoin were picked because they had done so well. From 2000 to 2002 the Nasdaq-100 lost 83 %, and replayed since 1985 the index part of this strategy would once have lost 78 %.

**Where the money goes.** Over the years, interest on the leverage and the short sales cost the bot most. The big slumps come from the leveraged index, though, and the short sales soften them: without them the largest loss would have been 34.7 % instead of 24.8 %. The dashboard page "Verluste" (losses) shows this for every strategy, year and share.

**A language model as a rival.** Claude Sonnet got the same ranking, news and prices and decided freely once a week. From 2 November to 21 December 2026 it lost 11.4 %, the bot 9.9 %, the second strategy 17.3 % and the S&P 500 3.4 %. Seven weeks prove nothing, so Sonnet now has its own paper account as well.

**Its own analyst.** A language model on this computer fills in a questionnaire for every press release with quarterly results, and a small learner works out day by day which answers matter for the price afterwards. In the learning years 2012 to 2021 its forecasts agree weakly, but measurably, with what happened. A check on 7,860 releases it had not been judged on before failed, though: the relation was half as strong and not certain enough, mostly because the analyst was badly wrong in autumn 2020. By the rules fixed beforehand the test years 2022 to 2026 therefore stay closed, and no account listens to it. A live record of its forecasts and a sixth paper account, "Bot mit Analyst" (bot with analyst), are built but switched off. Reading other company notices as well was tried on 6,000 random ones and brought nothing: by the time the exchange opens, the price has already reacted.

## How a decision is made

1. **News.** Headlines, SEC reports (results, deals, trouble), insider purchases and quarterly accounts are collected up to 08:30 New York time. A finance language model (FinBERT) measures the tone, rules recognise events such as raised guidance, lawsuits or takeovers, and price targets are read by their numbers.
2. **Influence.** From past price moves the bot learns which companies move together and which follow others. News and moves of the neighbours count towards a company's own score.
3. **Ranking.** Eleven groups of signals (trend, results, news, neighbours, quality, value and so on) are combined. The direction of each signal comes from published research; its weight depends on how well it worked up to that day.
4. **Portfolio.** The best 25 are bought and the worst 25 sold short, less of each the more it swings. Market exposure is up to twice the account in calm, rising markets and is cut when volatility rises or the index falls below its 200-day average.
   The second strategy buys the best share first and gives each one a quarter of what the Kelly formula allows (expected gain divided by risk) until the money is spent. It never sells short.
   The third goes up to three times the account in market exposure and buys gold on credit while it is above its 200-day average, less of it the more it swings.
   The fourth puts 70 % of the account into the best 15 shares and keeps them while they rank in the better half. After a downgrade, a lowered forecast, a slump on results or very bad news as a whole, a share has to rank in the best fifth, or it is sold at the next opening.
   The fifth works like the third, but its index part follows the Nasdaq-100. A share many investors bet against ranks lower. If more than a fifth of a company is already sold short, the bot stays out, and it counts a fee for borrowing popular shares. Bitcoin is bought like gold, usually for about 5 % of the account.
   The sixth, if there is one, works like the bot, but for 20 trading days after a press release its ranking also counts what the analyst expects.
5. **Second opinion.** A language model on your own computer comments on the news of every position. It only watches: its marks are recorded and compared with what happens, and they do not influence orders.

## Setup

Needs Python 3.12, about 15 GB of disk space and preferably an NVIDIA graphics card with 8 GB.

```
python -m venv .venv
.venv\Scripts\activate                 # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/build_history.py        # once: downloads the archives and builds the data
python scripts/run_backtest.py         # once: fills the results page
```

No account or API key is needed. Optional settings (phone messages, language model) are listed in `.env.example`.

## Usage

| Command | Purpose |
|---|---|
| `start.bat` | starts scheduler and dashboard on Windows; that is all you need |
| `python scripts/scheduler.py` | runs everything at the right time and catches up on missed runs |
| `streamlit run app/dashboard.py` | dashboard on http://localhost:8501: today's orders, the account, and what your money would have become since 2015, with or without a monthly savings plan: profit, portfolio, every trade with its reasons, and where the losses come from |
| `python scripts/run_premarket.py` | morning run by hand: orders of all strategies for the next opening |
| `python scripts/run_daily.py` | evening run by hand: settles the day at real prices |
| `python scripts/run_weekly.py` | weekly run by hand: new ticker symbols and companies |
| `python scripts/training_status.py` | how far the training of the analyst is |
| `python scripts/try_other_releases.py` | small trial: is it worth reading other company notices, too? (It is not.) |
| `python scripts/sonnet.py lage` | what Sonnet sees before a decision; `handeln file.json` places its orders |
| `python -m app.telegram_bot` | answers questions on Telegram |
| `python -m pytest` | tests |

Risk level, number of shares, short limit and costs are set in `config/bot.yaml`, those of the other strategies in `config/risiko.yaml`, `config/gold.yaml`, `config/langfristig.yaml`, `config/nasdaq.yaml` and `config/analyst.yaml`.

## Project layout

```
src/
  data/        prices, news, SEC reports, accounts, insiders, short sales, trading calendar
  features/    one value per company and day for every signal
  model/       ranking, learner for press releases
  portfolio/   positions, costs, simulation
  runtime/     daily runs, paper account, messages, training and live record of the analyst
  explain/     reasons for every order, comments of the language model, reading of press releases
app/           dashboard, Telegram
scripts/       entry points
config/        settings
tests/
legacy/        the first version of the bot, no longer used
```

Operation on a PC or server is described in [DEPLOY.md](DEPLOY.md) (German).

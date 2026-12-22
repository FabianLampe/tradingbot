# tradingbot

Every trading day the bot reads the overnight news of about 1,500 US companies, ranks them, buys the best 25, sells the worst 25 short and holds the rest in the S&P 500, with leverage while the market is calm. It trades a paper account at real opening prices and never sends orders to a broker.

> A learning project, not financial advice. In the one year the rules had never seen, the bot made 6.8 % and the S&P 500 made 9.3 %. There is no evidence yet that it beats the index.

## Results

| | Bot | S&P 500 |
|---|---|---|
| **Blind test**, 19 Dec 2025 to 18 Dec 2026, run once | **+6.8 %** | **+9.3 %** |
| largest loss in that year | −18.1 % | −11.2 % |
| Development 2015 to 2025, per year | +15.3 % | +13.4 % |
| largest loss in that period | −24.8 % | −32.0 % |

The development figures are flattering: about 130 variants were tried on those years. Costs are included; taxes and currency are not. Most of the profit came from the leveraged index, not from picking shares. After five errors in the price and company data were fixed, the blind year comes out at +10.5 %. That is not better evidence: the year is no longer unseen, and repeating the test with barely different scores gives anything from 8 % to 13 %. Everything else, including what did not work, is in [ERGEBNISSE.md](ERGEBNISSE.md) (German).

## How a decision is made

1. **News.** Headlines, SEC reports (results, deals, trouble), insider purchases and quarterly accounts are collected up to 08:30 New York time. A finance language model (FinBERT) measures the tone, rules recognise events such as raised guidance, lawsuits or takeovers, and price targets are read by their numbers.
2. **Influence.** From past price moves the bot learns which companies move together and which follow others. News and moves of the neighbours count towards a company's own score.
3. **Ranking.** Eleven groups of signals (trend, results, news, neighbours, quality, value and so on) are combined. The direction of each signal comes from published research; its weight depends on how well it worked up to that day.
4. **Portfolio.** The best 25 are bought and the worst 25 sold short, less of each the more it swings. Market exposure is up to twice the account in calm, rising markets and is cut when volatility rises or the index falls below its 200-day average.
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
| `streamlit run app/dashboard.py` | dashboard on http://localhost:8501: today's orders, the account, and what your money would have become since 2015, with or without a monthly savings plan: profit, portfolio, and every trade with its reasons |
| `python scripts/run_premarket.py` | morning run by hand: orders for the next opening |
| `python scripts/run_daily.py` | evening run by hand: settles the day at real prices |
| `python -m app.telegram_bot` | answers questions on Telegram |
| `python -m pytest` | tests |

Risk level, number of shares, short limit and costs are set in `config/bot.yaml`.

## Project layout

```
src/
  data/        prices, news, SEC reports, accounts, insiders, trading calendar
  features/    one value per company and day for every signal
  model/       ranking
  portfolio/   positions, costs, simulation
  runtime/     daily runs, paper account, messages
  explain/     reasons for every order, comments of the language model
app/           dashboard, Telegram
scripts/       entry points
config/        settings
tests/
legacy/        the first version of the bot, no longer used
```

Operation on a PC or server is described in [DEPLOY.md](DEPLOY.md) (German).

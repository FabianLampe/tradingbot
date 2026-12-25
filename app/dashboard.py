"""Dashboard des Trading-Bots.

    streamlit run app/dashboard.py        danach http://localhost:8501 öffnen
"""
from __future__ import annotations

import json
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import fresh  # noqa: E402


@st.cache_resource(show_spinner=False)
def _code() -> dict:
    """Which code is loaded, see app/fresh.py. It stays until the dashboard ends."""
    return {}


if fresh.renew(ROOT, _code()):
    st.cache_data.clear()

import config  # noqa: E402
from app import charts  # noqa: E402
from src.data import calendar, names, prices  # noqa: E402
from src.explain import losses, progress  # noqa: E402
from src.explain.reasons import WHAT  # noqa: E402
from src.explain.review import LATER  # noqa: E402
from src.features.text_rules import LABELS_DE, PATTERNS  # noqa: E402
from src.german import euro, number, percent  # noqa: E402
from src.model.ranking import FAST, SELLERS  # noqa: E402
from src.portfolio import nasdaq, savings, settings, strategies  # noqa: E402
from src.portfolio.backtest import OUT, UNSEEN_FROM  # noqa: E402
from src.portfolio.builder import HORIZON  # noqa: E402
from src.portfolio.strategies import Strategy  # noqa: E402
from src.runtime import paper, training  # noqa: E402
from src.runtime.daily import LIVE, active, history  # noqa: E402
from src.runtime.paper import CORE, LEVERED  # noqa: E402
from src.storage import db as store  # noqa: E402

DAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
TICKER = {CORE: "ETF 1×", LEVERED: "ETF 3×", **nasdaq.BESIDE}
NOTE = {2: "▲▲ klar gut", 1: "▲ eher gut", 0: "● neutral", -1: "▼ eher schlecht", -2: "▼▼ klar schlecht"}
SHORT = "Leerverkäufe"
BAD_NEWS = "wegen schlechter Nachrichten"
IDEA = {strategies.BOT.name: "Viele kleine Positionen, Käufe und Leerverkäufe",
        strategies.RISK.name: "Wenige große Einsätze, bis zu alles in einer Aktie",
        strategies.GOLD.name: "Wie der Bot, dazu mehr Marktrisiko und Gold",
        strategies.HOLD.name: "Aktien über Monate halten, bei schlechten Nachrichten verkaufen",
        strategies.NASDAQ.name: "Wie Bot mit Gold, aber mit Nasdaq-100 und etwas Bitcoin",
        strategies.ANALYST.name: "Wie der Bot, hört aber auch auf den eigenen Analysten"}
WITH = {strategies.BOT.name: "mit dem Bot", strategies.RISK.name: "mit vollem Risiko", strategies.GOLD.name: "mit dem Bot und Gold",
        strategies.HOLD.name: "mit langfristigen Aktien", strategies.NASDAQ.name: "mit dem Nasdaq-Bot", strategies.ANALYST.name: "mit Bot und Analyst"}
# what was new to the untouched year, besides the ranking
NEW = {strategies.RISK.name: "war nur die Regel für die Einsätze", strategies.GOLD.name: "waren nur das höhere Marktrisiko und das Gold",
       strategies.HOLD.name: "waren nur die Regeln zum Halten und Verkaufen",
       strategies.NASDAQ.name: "waren nur der Nasdaq-100, die Daten zu Leerverkäufen und der Bitcoin"}
# what was corrected after that year had been calculated for the first time
AFTERWARDS = {strategies.BOT.name: "wurden fünf Fehler in den Daten berichtigt",
              strategies.HOLD.name: "wurden Schlagzeilen über andere Firmen aussortiert"}
# what makes the years of the backtest look too good, beyond that the rules were developed there
FLATTERED = {strategies.NASDAQ.name: "Nasdaq-100 und Bitcoin gehörten in diesen Jahren zu den größten Gewinnern. Ausgesucht wurden sie erst im "
                                     "Nachhinein, das schönt die Zahlen zusätzlich. Von 2000 bis 2002 verlor der Nasdaq-100 mehr als 80 %.",
             strategies.ANALYST.name: "Dazu kommt: Bis Januar 2025 kann das Sprachmodell aus seinem Training wissen, wie es mit einer Firma weiterging."}
COLOR = {strategies.BOT.name: "blue", strategies.RISK.name: "orange", strategies.GOLD.name: "gold", strategies.HOLD.name: "plum",
         strategies.NASDAQ.name: "violet", strategies.ANALYST.name: "brown", strategies.SONNET.name: "aqua", "S&P 500": "grey"}      # the same on every page
# yearly swing of an index: calm below the first number, a lot above the second (on as many days for both)
SWING = {"SPY": (0.14, 0.20), "QQQ": (0.19, 0.27)}
ALL_IN = "Immer alles in die beste Aktie"          # variant of the backtest
EVERY = "2015 bis 2025"                            # all years in which the rules were developed


# ------------------------------------------------------------------ data ----

@st.cache_data(show_spinner=False)
def _read(path: str, stamp: float):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else pd.read_parquet(p)


def load(path: Path):
    """Content of a file, or None if the bot has not written it yet."""
    return _read(str(path), path.stat().st_mtime) if path.exists() else None


def chosen() -> Strategy:
    """The strategy picked in the sidebar. It stays the same on every page."""
    name = st.session_state.get("strategy")
    return next((s for s in strategies.ALL if s.name == name), strategies.BOT)


def ranking() -> pd.DataFrame | None:
    """Today's ranking; `weight` = part of the chosen account in each share."""
    r = load(LIVE / chosen().ranking)
    return None if r is None else r.assign(weight=r.get(chosen().share, 0.0))


def capital(s: Strategy) -> float:
    """Play money the account starts with."""
    return settings.load(s.config).start_capital


def result(s: Strategy, name: str):
    return load(OUT / s.results / name)


def about_ranking(s: Strategy, name: str):
    """What the backtest says about the ranking a strategy follows: its own one, or the one most of them share."""
    own = result(s, name)
    return load(OUT / name) if own is None else own


@st.cache_data(show_spinner=False, ttl=3600)
def _names() -> dict[str, str]:
    return names.table()


def company_names(s: Strategy | None = None) -> dict[str, str]:
    etf = nasdaq.etf(settings.load((s or chosen()).config).rules)
    return _names() | {CORE: etf, LEVERED: f"{etf} mit 3-fachem Hebel"} | {x: f"{n}, auf Kredit gekauft" for x, n in nasdaq.BESIDE.items()}


def plain(text: str) -> str:
    """Text of a language model or a news site: shown as it is, never as formatting."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>$~:-])", r"\\\1", str(text))


def no_backtest() -> None:
    st.info("Noch keine Rückrechnung vorhanden: `python scripts/run_backtest.py`"
            + (". Was die Prognosen des Analysten dem Bot seit 2022 gebracht hätten, steht auf der Seite „Training“." if chosen() == strategies.ANALYST else ""))


def opinions() -> pd.DataFrame:
    d = paper.table("opinions", strategies.BOT.account)
    if d.empty:
        return pd.DataFrame(columns=["score", "text", "day"])
    return d.sort_values("day").drop_duplicates("symbol", keep="last").set_index("symbol")


def day_name(d) -> str:
    d = pd.Timestamp(d)
    return f"{DAYS[d.day_of_week]}, {d:%d.%m.%Y}"


def tone_label(v: float) -> str:
    if not np.isfinite(v):
        return "–"
    return "▲ gut" if v > 0.3 else "▼ schlecht" if v < -0.3 else "● neutral"


def news_label(points: float) -> str:
    """Verdict of the ranking on the news about a company, with the limits of reasons.explain."""
    return "–" if not np.isfinite(points) else "▲ gut" if points > 0.15 else "▼ schlecht" if points < -0.15 else "● neutral"


def start_equity(a: pd.DataFrame) -> float:
    return float(a["equity"].iloc[0] / (1 + a["ret"].iloc[0]))


def need_plan() -> None:
    st.info("Noch kein Plan vorhanden. Starte einmal den Morgenlauf: `python scripts/run_premarket.py`")
    st.stop()


def fit(*columns: tuple[pd.Series, int], most: int = 7) -> int:
    """The row height at which these texts can be read, given the width of each column in pixels. A click shows what is still cut."""
    need = [np.ceil(t.dropna().str.len().max() * 7.4 / width) for t, width in columns if t.notna().any()]
    return 20 * int(np.clip(max(need, default=0), 3, most)) + 8


def table_view(d: pd.DataFrame, title: str = "Zahlen als Tabelle") -> None:
    with st.expander(title):
        st.dataframe(d)


# ----------------------------------------------------------------- pages ----

def surest(ranked: pd.DataFrame, rules) -> None:
    """The shares with the best forecast and the part of the money each of them deserves."""
    d = ranked[ranked["f:adv"] >= rules.min_adv].head(rules.names)
    if "gain" not in d:
        return
    st.subheader("Wo er heute am sichersten ist")
    show = pd.DataFrame({"rank": d["rank"], "share": d["symbol"] + " – " + d["name"], "gain": d["gain"], "swing": d["swing"],
                         "stake": (rules.bet * d["gain"] / d["swing"] ** 2).clip(0, 1), "part": d["weight"], "pro": d["pro"]})
    st.dataframe(show, hide_index=True, row_height=66, height="content", column_config={
        "rank": st.column_config.NumberColumn("Rang", width=50), "share": st.column_config.TextColumn("Aktie", width=170),
        "gain": st.column_config.NumberColumn("Erwartet", format="percent", width=75, help=f"Kursgewinn in den nächsten {HORIZON} Börsentagen"),
        "swing": st.column_config.NumberColumn("Schwankung ±", format="percent", width=100, help="So weit schwankt der Kurs in dieser Zeit üblicherweise"),
        "stake": st.column_config.NumberColumn("Angemessen", format="percent", width=92,
                                               help="So viel vom Konto erlaubt die Regel: erwarteter Gewinn im Verhältnis zum Risiko"),
        "part": st.column_config.NumberColumn("Im Plan", format="percent", width=70),
        "pro": st.column_config.TextColumn("Dafür", width=418)})
    by = ranked.groupby("sector")["weight"].sum()
    st.caption("Aktien, die er schon hält und die zu den besten 25 gehören, kommen zuerst dran, danach die besten neuen, bis das Geld verteilt ist. "
               "Auch bei der sichersten Aktie ist die übliche Schwankung viel größer als der erwartete Gewinn."
               + (f" Im Moment stecken {percent(by.max(), False, 0)} des Kontos in einer einzigen Branche ({by.idxmax()})." if by.max() > 0.4 else ""))


def page_today() -> None:
    who = chosen()
    rules = settings.load(who.config).rules
    d, ranked = load(LIVE / who.plan), ranking()
    if d is None or ranked is None:
        need_plan()
    st.title(f"Plan für {day_name(d['trade_day'])}")
    made = pd.Timestamp(d["decided_at"])
    st.caption(f"Erstellt am {made:%d.%m.%Y um %H:%M} Uhr aus {number(d['companies'])} Firmen und {number(d['headlines'])} "
               f"neuen Schlagzeilen, Kurse bis {pd.Timestamp(d['prices_until']):%d.%m.%Y}. "
               + ("Vorläufig: Der Morgenlauf kurz vor Börsenstart berücksichtigt noch die Nachrichten der Nacht."
                  if d["provisional"] else ""))
    for w in d["warnings"]:
        st.warning(f"Nicht alles war aktuell. {w}", icon="⚠️")

    a, m = paper.table("account", who.account), d["market"]
    s = paper.load_state(who.account, capital(who))
    index, beside = nasdaq.INDEXES[rules.index], {e.name: m[e.key] for e in rules.extras if e.swing}            # gold and Bitcoin
    c = st.columns(6 if beside else 5)
    c[0].metric("Übungskonto", euro(s.equity), percent(a["ret"].iloc[-1]) + " am letzten Tag" if len(a) else None)
    if len(a):
        own = s.equity / start_equity(a) - 1
        c[1].metric("Seit Start", percent(own), f"{percent(own - (s.benchmark - 1))} zum S&P 500", help="Darunter steht der Abstand zum S&P 500 in derselben Zeit.")
    else:
        c[1].metric("Seit Start", "–", help="Das Konto startet mit der nächsten Eröffnung.")
    c[2].metric("Marktrisiko", f"{m['beta']:.2f}-fach".replace(".", ","),
                help=f"1,00-fach = das Konto schwankt mit dem Markt wie der {index}.")
    part = paper.planned(who.account, capital(who))
    loan = sum(v for x, v in part.items() if x not in nasdaq.BESIDE) - 1
    c[3].metric("Gekaufte Aktien", percent(m["long"], False, 0), f"{percent(loan, False, 0)} auf Kredit" if loan > 0.005 else None,
                delta_color="off", delta_arrow="off")
    if rules.bet:
        part = {x: v for x, v in part.items() if x not in TICKER}
        top = max(part, key=part.get, default=None)
        c[4].metric("Größter Einsatz", top or "–", f"{percent(part[top], False, 0)} des Kontos" if top else None,
                    delta_color="off", delta_arrow="off")
    elif rules.own:
        held = paper.table("trades", who.account)
        held = held[held["closed"].isna() & ~held["symbol"].isin(TICKER)]
        age = (pd.Timestamp(d["trade_day"]) - pd.to_datetime(held["opened"])).dt.days.mean()
        c[4].metric("Im Schnitt gehalten", f"{number(age)} Tag{'' if round(age) == 1 else 'e'}" if len(held) else "–", help="So lange liegen die Aktien schon im Depot.")
    else:
        c[4].metric("Leerverkaufte Aktien", percent(m["short"], False, 0))
    if beside:
        called = " und ".join(beside)
        c[5].metric(called, percent(sum(beside.values()), False, 0),
                    "im Abwärtstrend" if not any(beside.values()) else "auf Kredit" if len(beside) == 1 else
                    ", ".join(f"{n} {percent(v, False, 0)}" for n, v in beside.items()), delta_color="off", delta_arrow="off",
                    help=f"Auf Kredit gekauft. Der Bot hält {called} nur, solange der Kurs über seinem 200-Tage-Schnitt liegt.")

    trend = "über" if m["above_trend"] else "unter"
    calm, wild = SWING[rules.index]
    mood = "ruhig" if m["index_vol"] < calm else "normal" if m["index_vol"] < wild else "stark"
    st.markdown(f"**Marktlage:** Der {index} liegt {trend} seinem 200-Tage-Schnitt und schwankt {mood} "
                f"({percent(m['index_vol'], False, 0)} im Jahr). Der Bot trägt deshalb das "
                f"{str(round(m['market'], 2)).replace('.', ',')}-Fache des normalen Marktrisikos.")
    if rules.bet:
        surest(ranked, rules)

    o = paper.open_orders(who.account)
    if o.empty:
        st.success("Keine Orders offen. Entweder passt alles, oder sie sind schon abgerechnet.", icon="✅")
        done = paper.table("orders", who.account)
        o = done[done["trade_day"] == done["trade_day"].max()] if len(done) else o
        if o.empty:
            return
        st.subheader(f"Zuletzt ausgeführt am {pd.Timestamp(o['trade_day'].iloc[0]):%d.%m.%Y}")
    called, ki = company_names(), opinions()
    ki = ki[pd.to_datetime(ki["day"]) >= pd.Timestamp(d["trade_day"]) - pd.Timedelta(days=4)]      # no stale comments
    core = o["symbol"].isin(TICKER)
    o = o.assign(name=[called.get(x, x) for x in o["symbol"]], symbol=[TICKER.get(x, x) for x in o["symbol"]],
                 euro=o["value"].abs(), shares=o["shares"].round(3), ki=[NOTE.get(ki["score"].get(x), "") for x in o["symbol"]])
    more = [n for n in nasdaq.BESIDE.values() if o["symbol"].eq(n).any()]
    groups = {"Kaufen": o[~core & (o["value"] > 0) & o["action"].isin(["Kaufen", "Aufstocken", "Drehen auf Kauf"])],
              "Leerverkaufen (verdient, wenn der Kurs fällt)":
                  o[~core & (o["value"] < 0) & o["action"].str.contains("Leer")],
              "Schließen oder verkleinern":
                  o[~core & o["action"].isin(["Verkaufen", "Zurückkaufen", "Verkleinern", "Leerverkauf verkleinern"])],
              {0: "Index-Baustein", 1: "Index und " + "".join(more), 2: "Index, " + " und ".join(more)}[len(more)]: o[core]}
    for title, g in groups.items():
        if g.empty:
            continue
        st.subheader(f"{title}: {len(g)}")
        cols = ["symbol", "name", "action", "euro", "shares", "reason"] + ([] if title.startswith("Index") else ["ki"])
        st.dataframe(
            g[cols], hide_index=True, row_height=fit((g["reason"], 460)), height="content", placeholder="–",
            column_config={
                "symbol": st.column_config.TextColumn("Kürzel", width=70), "name": st.column_config.TextColumn("Firma", width=140),
                "action": st.column_config.TextColumn("Was tun", width=110),
                "euro": st.column_config.NumberColumn("Betrag", format="euro", width=75),
                "shares": st.column_config.NumberColumn("Stück ca.", format="localized", width=75),
                "reason": st.column_config.TextColumn("Warum", width=460),
                "ki": st.column_config.TextColumn("Sprachmodell", width=120,
                                                  help="Zweite Meinung zu den Schlagzeilen. Beeinflusst die Orders nicht.")})
        said = [(s, ki["score"][s], ki["text"][s]) for s in g["symbol"] if s in ki.index]
        if said:
            with st.expander("Was das Sprachmodell zu den Nachrichten sagt"):
                st.markdown("\n".join(f"- **{s}** {NOTE.get(n, '')}: {plain(str(t).split(chr(10))[0])}" for s, n, t in said))
    st.caption("Übungskonto ohne echtes Geld. Keine Anlageberatung.")


@st.cache_data(show_spinner="Lade die Kurse des Tages ...", ttl=120, max_entries=200)
def _intraday(symbol: str, day: str) -> pd.DataFrame:
    return prices.intraday(symbol, pd.Timestamp(day))


def opening(day) -> pd.Timestamp:
    """When the stock exchange opens on that day, in German time."""
    return (pd.Timestamp(day).normalize() + pd.Timedelta(hours=9, minutes=30)).tz_localize(calendar.NY).tz_convert("Europe/Berlin").tz_localize(None)


def clicked(table: str, symbols: list[str]) -> None:
    """Remember the share whose row was clicked; its window opens in the same run."""
    rows = st.session_state[table].selection.rows
    if rows:
        st.session_state["open_share"] = symbols[rows[0]]


@st.dialog("Wann der Bot gehandelt hat", width="large")
def share_window(who: Strategy, sym: str) -> None:
    """Price of one share with the moments at which the account traded it."""
    index = getattr(settings.load(who.config).rules, "index", "SPY")
    quoted = index if sym in (CORE, LEVERED) else sym                      # the share whose price is shown
    st.subheader(f"{TICKER.get(sym, sym)} – {company_names(who).get(sym, sym)}")
    o = paper.table("orders", who.account)
    o = o[o["symbol"] == sym].sort_values("trade_day", ascending=False)
    done, plan = o[o["status"] == "ausgeführt"], o[o["status"] == "offen"]
    if sym in (CORE, LEVERED):
        st.caption(f"Gezeigt ist der Kurs des ETFs {index} ohne Hebel." if sym == LEVERED else f"Gezeigt ist der Kurs des ETFs {index}.")
    t = paper.table("trades", who.account)
    t = t[t["symbol"] == sym].sort_values("opened", ascending=False)
    gone = t[t["closed"].notna()].groupby("closed")["pnl"].sum()           # day of the sale -> result
    for x in t.itertuples():
        first, last = ("Gekauft", "verkauft") if x.side == "kauf" else ("Leerverkauft", "zurückgekauft")
        if pd.isna(x.closed):
            st.markdown(f"**{first} am {pd.Timestamp(x.opened):%d.%m.%Y}, noch nicht {last}.** Bisher {euro(x.pnl, True)}")
        else:
            st.markdown(f"**{first} am {pd.Timestamp(x.opened):%d.%m.%Y}, {last} am {pd.Timestamp(x.closed):%d.%m.%Y}.** Ergebnis {euro(x.pnl, True)}")
    for p in plan.itertuples():
        st.info(f"Geplant für {day_name(p.trade_day)}, {opening(p.trade_day):%H:%M} Uhr: {p.action} für etwa {euro(abs(p.value))}")

    def marks(d: pd.DataFrame, within_day: bool) -> pd.DataFrame:
        """The trades that lie in the chart, at the opening price as the chart has it (a later split changes both)."""
        rows = []
        for x in done.itertuples():
            day = pd.Timestamp(x.trade_day)
            at = d.index[d.index >= opening(day)][:1] if within_day else d.index[d.index == day]
            if len(at) and at[0].normalize() == day:
                out = x.trade_day in gone.index and x.action in ("Verkaufen", "Zurückkaufen")
                rows.append({"at": at[0], "price": float(d["open"][at[0]]), "up": x.value > 0, "out": out,
                             "text": f"{x.action}, {euro(abs(x.fill_value))}" + (f" (Ergebnis {euro(gone[x.trade_day], True)})" if out else ""), "why": escape(str(x.reason))})
        return pd.DataFrame(rows, columns=["at", "price", "up", "out", "text", "why"])

    view = st.segmented_control("Ansicht", ["Der Tag", "Letzte Monate"], default="Der Tag", required=True, label_visibility="collapsed", key="share_view")
    if view == "Der Tag":
        now = pd.Timestamp.now(tz=calendar.NY).tz_localize(None)
        last = calendar.last_session().normalize()
        if len(calendar.trading_days(now.normalize(), now.normalize())) and now >= now.normalize() + pd.Timedelta(hours=9, minutes=35):
            last = now.normalize()                                         # the exchange is open right now
        days = sorted({*pd.to_datetime(done["trade_day"]), last}, reverse=True)
        traded = set(pd.to_datetime(done["trade_day"]))
        day = st.selectbox("Tag", days, index=next((i for i, x in enumerate(days) if x in traded), 0), key="share_day",
                           format_func=lambda x: day_name(x) + (" (gehandelt)" if x in traded else ""))
        try:
            d = _intraday(quoted, str(day.date()))
        except Exception:  # noqa: BLE001  Yahoo is not reachable: the window still shows the rest
            d = pd.DataFrame()
        if d.empty:
            st.warning("Für diesen Tag gibt es keine Minutenkurse. Yahoo hebt sie nur rund 60 Tage auf. Unter „Letzte Monate“ siehst du die Tageskurse.")
        else:
            charts.show(charts.candles(d, marks(d, True), True), "share_day_chart")
            st.caption(f"Jede Kerze steht für 5 Minuten, Zeiten in deutscher Zeit. Blau: Kurs gestiegen, rot: gefallen. Der Bot handelt immer zur Eröffnung "
                       f"um {opening(day):%H:%M} Uhr, das Zeichen zeigt den Moment: Dreieck = Einstieg oder geänderte Größe, Quadrat = ganz verkauft.")
    else:
        try:
            d = store.read_prices(quoted)
        except FileNotFoundError:
            d = pd.DataFrame()
        if d.empty:
            st.warning("Für diese Aktie sind keine Tageskurse gespeichert.")
        else:
            first = min(pd.to_datetime(done["trade_day"]).min() - pd.Timedelta(days=30) if len(done) else d.index[-1], d.index[-1] - pd.Timedelta(days=120))
            d = d[d.index >= first]
            charts.show(charts.candles(d, marks(d, False), False), "share_months_chart")
            st.caption("Jede Kerze steht für einen Börsentag. Blau: Kurs gestiegen, rot: gefallen. Dreieck = Einstieg oder geänderte Größe, "
                       "Quadrat = ganz verkauft.")
    if len(done):
        st.markdown("**Alle Orders in dieser Aktie**")
        st.dataframe(pd.DataFrame({"when": [f"{opening(x):%d.%m.%Y, %H:%M} Uhr" for x in done["trade_day"]], "what": done["action"], "value": done["fill_value"].abs(),
                                   "price": done["fill_price"], "cost": done["cost"], "why": done["reason"]}), hide_index=True, placeholder="–",
                     row_height=fit((done["reason"], 330)), column_config={
            "when": st.column_config.TextColumn("Wann", width=140), "what": st.column_config.TextColumn("Was", width=105),
            "value": st.column_config.NumberColumn("Betrag", format="euro", width=75), "price": st.column_config.NumberColumn("Kurs", format="dollar", width=75),
            "cost": st.column_config.NumberColumn("Kosten", format="euro", width=65), "why": st.column_config.TextColumn("Warum", width=330)})


def page_account() -> None:
    st.title("Depot")
    holdings(chosen())


def holdings(who: Strategy) -> None:
    """What an account holds, where its result comes from and what it has sold again."""
    db = who.account
    s, t, a = paper.load_state(db, capital(who)), paper.table("trades", db), paper.table("account", db)
    if not s.positions:
        st.info("Das Übungskonto hält noch nichts. Die ersten Orders werden nach dem nächsten Börsentag abgerechnet.")
        return
    ranked = ranking()
    info = ranked.set_index("symbol") if ranked is not None else pd.DataFrame()
    st.caption(f"Stand nach Börsenschluss am {pd.Timestamp(s.day):%d.%m.%Y}")
    total = losses.settled(db).sum()
    st.subheader("Woher das Ergebnis kommt")
    charts.show(charts.bars(list(total.index), list(total), [f"{k}: {euro(v, True)}" for k, v in total.items()],
                            unit=" €", digits=2), "parts")
    now, called = t[t["closed"].isna()].drop_duplicates("symbol", keep="last").set_index("symbol"), company_names(who)
    rows = pd.DataFrame([{
        "symbol": TICKER.get(x, x), "name": called.get(x, x),
        "side": "Kauf" if v > 0 else "Leer", "value": abs(v), "share": abs(v) / s.equity,
        "pnl": now["pnl"].get(x, np.nan), "ret": now["pnl"].get(x, np.nan) / now["invested"].get(x, np.nan),
        "opened": now["opened"].get(x), "rank": info["rank"].get(x) if len(info) else None,
        "news": news_label(info["g:Nachrichten"].get(x, np.nan)) if len(info) else None}
        for x, v in s.positions.items()]).sort_values("value", ascending=False)
    keys = [list(s.positions)[i] for i in rows.index]                      # the symbols as the account knows them
    rows = rows.assign(opened=pd.to_datetime(rows["opened"]), pnl=rows["pnl"].round(2) + 0.0, ret=rows["ret"].round(4) + 0.0)
    st.subheader(f"{len(rows)} Positionen")
    st.caption("Klick links in das Kästchen einer Zeile, um den Kurs zu sehen und wann der Bot gehandelt hat.")
    st.dataframe(rows, hide_index=True, height="content", placeholder="–", selection_mode="single-row", key=f"held_{who.name}",
                 on_select=lambda: clicked(f"held_{who.name}", keys), column_config={
        "symbol": "Kürzel", "name": "Firma", "side": "Richtung", "value": st.column_config.NumberColumn("Wert", format="euro"),
        "share": st.column_config.NumberColumn("Anteil", format="percent"),
        "pnl": st.column_config.NumberColumn("Ergebnis", format="euro"),
        "ret": st.column_config.NumberColumn("Ergebnis in %", format="percent"),
        "opened": st.column_config.DateColumn("Seit", format="DD.MM.YYYY"), "rank": st.column_config.NumberColumn("Rang heute"),
        "news": st.column_config.TextColumn("Nachrichten", help="So bewertet die Rangliste heute die Nachrichten über die Firma: Analysten, Ton der "
                                                                  "Schlagzeilen, Käufe von Insidern und die gelernte Wirkung ähnlicher Meldungen.")})
    closed = t[t["closed"].notna()].sort_values("closed", ascending=False)
    if len(closed):
        won = (closed["pnl"] > 0).mean()
        st.subheader(f"Abgeschlossen: {len(closed)}, davon {percent(won, False, 0)} mit Gewinn")
        closed = closed.assign(symbol=[TICKER.get(x, x) for x in closed["symbol"]], pnl=closed["pnl"].round(2) + 0.0,
                               side=closed["side"].str.capitalize(),
                               opened=pd.to_datetime(closed["opened"]), closed=pd.to_datetime(closed["closed"]))
        o = paper.table("orders", db)
        o = o[o["status"] == "ausgeführt"].drop_duplicates(["symbol", "trade_day"], keep="last").set_index(["symbol", "trade_day"])["reason"]
        gone = list(t.loc[closed.index, "symbol"])
        closed["exit"] = [o.get(k) for k in zip(t.loc[closed.index, "symbol"], t.loc[closed.index, "closed"])]
        st.dataframe(closed[["symbol", "side", "opened", "closed", "invested", "pnl", "reason", "exit"]], hide_index=True, placeholder="–",
                     selection_mode="single-row", key=f"closed_{who.name}", on_select=lambda: clicked(f"closed_{who.name}", gone),
                     row_height=fit((closed["reason"], 300), (closed["exit"], 300)),
                     column_config={"symbol": "Kürzel", "side": "Richtung",
                                    "opened": st.column_config.DateColumn("Von", format="DD.MM.YYYY"),
                                    "closed": st.column_config.DateColumn("Bis", format="DD.MM.YYYY"),
                                    "invested": st.column_config.NumberColumn("Einsatz", format="euro"),
                                    "pnl": st.column_config.NumberColumn("Ergebnis", format="euro"),
                                    "reason": st.column_config.TextColumn("Grund für den Einstieg", width=300),
                                    "exit": st.column_config.TextColumn("Grund für den Ausstieg", width=300)})
    if sym := st.session_state.pop("open_share", None):
        share_window(who, sym)


def pick_company(ranked: pd.DataFrame, key: str) -> str:
    label = dict(zip(ranked["symbol"], ranked["symbol"] + " – " + ranked["name"] + " (Rang " + ranked["rank"].astype(str) + ")"))
    box, last = f"{key}_{chosen().ranking}", st.session_state.get(f"last_{key}")          # a new box if the ranks in it change
    if box not in st.session_state and last in label:
        st.session_state[box] = last
    st.session_state[f"last_{key}"] = st.selectbox("Aktie", list(label), format_func=label.get, key=box)
    return st.session_state[f"last_{key}"]


def headline_table(n: pd.DataFrame, key: str, height: int | str = "auto") -> None:
    names = list(PATTERNS)
    exact = n["known_at"].dt.tz_convert("Europe/Berlin").dt.strftime("%d.%m. %H:%M")
    show = pd.DataFrame({
        "Zeit": exact.where(~n["date_only"].astype(bool), n["known_at"].dt.strftime("%d.%m.")), "Kürzel": n["symbol"],
        "Ton": [tone_label(v) for v in n["tone"]], "Schlagzeile": n["title"],
        "Ereignis": [", ".join(LABELS_DE[p] for k, p in enumerate(names) if int(b) >> k & 1) for b in n["flags"]],
        "Quelle": n["publisher"]})
    st.dataframe(show, hide_index=True, height=height, key=key,
                 column_config={"Schlagzeile": st.column_config.TextColumn(width="large")})


def page_company() -> None:
    ranked, links, news = ranking(), load(LIVE / "links.parquet"), load(LIVE / "news.parquet")
    if ranked is None:
        need_plan()
    st.title("Aktien und Gründe")
    sym = pick_company(ranked, "company")
    c = ranked.set_index("symbol").loc[sym]
    plan = "gekauft" if c["weight"] > 0 else "leerverkauft" if c["weight"] < 0 else "nicht im Depot"
    if c["weight"]:
        plan += f", {percent(abs(c['weight']), False, 0 if abs(c['weight']) >= 0.1 else 1)} des Kontos"
    k = st.columns(5)
    k[0].metric("Rang", f"{c['rank']} von {number(len(ranked))}", plan, delta_color="off", delta_arrow="off")
    k[1].metric("Kurs", number(c["f:price"], 2) + " $", percent(c["f:day_1"]))
    k[2].metric("1 Monat", percent(c["f:day_21"]))
    k[3].metric("1 Jahr", percent(c["f:year"], digits=0) if np.isfinite(c["f:year"]) else "–")
    k[4].metric("Abstand zum Hoch", percent(c["f:off_high"], digits=0))
    st.caption(f"{c['sector']} · {c['industry']}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Was dafür und dagegen spricht")
        pts = c[[x for x in ranked.columns if x.startswith("g:")]].astype(float).rename(lambda x: x[2:]).sort_values(ascending=False)
        charts.show(charts.bars(list(pts.index), list(pts), [f"{g}: {WHAT[g]}" for g in pts.index], digits=2), "why")
        st.caption("Blau spricht für einen Kauf, Rot für einen Leerverkauf. Die Summe ergibt den Rang.")
        st.markdown(f"**Dafür:** {c['pro']}\n\n**Dagegen:** {c['contra']}")
    with right:
        st.subheader("Verbundene Firmen")
        l = links[links["symbol"] == sym]
        called = company_names()
        st.dataframe(pd.DataFrame({"Kürzel": l["neighbour"], "Firma": [called.get(x, x) for x in l["neighbour"]],
                                   "Stärke": l["weight"], "1 Monat": l["day_21"]}), hide_index=True,
                     column_config={"Kürzel": st.column_config.TextColumn(width=60), "Firma": st.column_config.TextColumn(width=135),
                                    "Stärke": st.column_config.ProgressColumn(format="percent", min_value=0, width=115,
                                                                              max_value=float(links["weight"].quantile(0.99))),
                                    "1 Monat": st.column_config.NumberColumn(format="percent", width=70)})
        ki = opinions()
        if sym in ki.index:
            why, _, risk = str(ki["text"][sym]).partition("\n")
            st.subheader("Meinung des Sprachmodells")
            st.markdown(f"**{NOTE.get(ki['score'][sym], '–')}** (Stand {pd.Timestamp(ki['day'][sym]):%d.%m.})\n\n"
                        f"{plain(why)}\n\n**Risiko:** {plain(risk) or '–'}")
            st.caption("Zweite Meinung, beeinflusst die Orders nicht.")
    own = news[news["symbol"] == sym]
    st.subheader(f"Schlagzeilen der letzten zwei Wochen: {len(own)}")
    headline_table(own, "own_news")

    st.subheader("Alle Aktien")
    sector = st.multiselect("Branche", sorted(ranked["sector"].unique()), placeholder="alle")
    r = ranked[ranked["sector"].isin(sector)] if sector else ranked
    st.dataframe(r[["rank", "symbol", "name", "sector", "weight", "f:day_21", "f:year", "pro", "contra"]], hide_index=True,
                 column_config={"rank": "Rang", "symbol": "Kürzel", "name": "Firma", "sector": "Branche",
                                "weight": st.column_config.NumberColumn("Anteil im Plan", format="percent"),
                                "f:day_21": st.column_config.NumberColumn("1 Monat", format="percent"),
                                "f:year": st.column_config.NumberColumn("1 Jahr", format="percent"),
                                "pro": st.column_config.TextColumn("Dafür", width="large"),
                                "contra": st.column_config.TextColumn("Dagegen", width="large")})


def page_news() -> None:
    ranked, news = ranking(), load(LIVE / "news.parquet")
    if ranked is None or news is None:
        need_plan()
    st.title("Nachrichten")
    st.caption("Jede Schlagzeile bekommt vom Sprachmodell FinBERT einen Ton. Dazu erkennt der Bot Ereignisse wie Hochstufungen "
               "oder Gewinnwarnungen und lernt aus vier Millionen alten Schlagzeilen, welche Themen Kurse danach bewegt haben.")
    f = st.columns([1, 1, 2])
    span = f[0].selectbox("Zeitraum", ["letzte 24 Stunden", "letzte 3 Tage", "letzte 2 Wochen"], index=1)
    which = f[1].selectbox("Aktien", ["alle", "nur im Depot oder Plan", "nur S&P 500"])
    word = f[2].text_input("Suche in Schlagzeilen", placeholder="z. B. Übernahme, upgrade, NVDA")
    hours = {"letzte 24 Stunden": 24, "letzte 3 Tage": 72, "letzte 2 Wochen": 24 * 20}[span]
    n = news[news["known_at"] >= news["known_at"].max() - pd.Timedelta(hours=hours)]
    if which != "alle":
        keep = ranked[ranked["weight"] != 0] if which.startswith("nur im") else ranked[ranked["sp500"]]
        n = n[n["symbol"].isin(keep["symbol"])]
    if word:
        n = n[n["title"].str.contains(word, case=False, regex=False) | (n["symbol"] == word.upper())]
    if n.empty:
        st.info("Keine Schlagzeilen für diese Auswahl.")
        return
    g = n.groupby("symbol")["tone"].agg(["mean", "size"])
    g = g[g["size"] >= 4]
    if len(g):
        g["score"] = g["mean"] * np.sqrt(g["size"].clip(upper=25))
        g = g.sort_values("score", ascending=False)
        k = min(8, len(g) // 2)
        top = (pd.concat([g.head(k), g.tail(k)]) if k else g).sort_values("mean", ascending=False)
        called = company_names()
        st.subheader("Beste und schlechteste Nachrichtenlage")
        charts.show(charts.bars([f"{s}  {called.get(s, '')[:26]}" for s in top.index], list(top["mean"]),
                                [f"{s}: {int(r['size'])} Schlagzeilen, mittlerer Ton {r['mean']:+.2f}" for s, r in top.iterrows()],
                                digits=2), "tone")
        st.caption("Mittlerer Ton von −1 (schlecht) bis +1 (gut), nur Firmen mit mindestens vier Schlagzeilen.")
    st.subheader(f"{number(len(n))} Schlagzeilen")
    headline_table(n.head(2000), "news", 600)


def page_links() -> None:
    ranked, links = ranking(), load(LIVE / "links.parquet")
    if ranked is None or links is None:
        need_plan()
    st.title("Wie sich Aktien gegenseitig beeinflussen")
    st.caption("Zwei Firmen sind verbunden, wenn ihre Kurse sich ähnlich bewegen, wenn sie oft in denselben Nachrichten "
               "vorkommen oder wenn sie zur selben Branche gehören. Nachrichten zu einer Firma wirken so auch auf ihre Nachbarn.")
    mode = st.radio("Ansicht", ["Umfeld einer Aktie", "Alle Positionen im Plan"], horizontal=True)
    info = ranked.set_index("symbol")
    if mode.startswith("Umfeld"):
        sym = pick_company(ranked, "net")
        near = links[links["symbol"] == sym]["neighbour"].tolist()
        second = links[links["symbol"].isin(near) & (links["weight"] > 0.04)].groupby("symbol").head(3)["neighbour"].tolist()
        keep, focus = set([sym, *near, *second]), {sym}
    else:
        focus = set(ranked.loc[ranked["weight"] != 0, "symbol"])
        if len(focus) < 6:                                       # a few big bets: with everything around them
            near = links[links["symbol"].isin(focus)]["neighbour"].tolist()
            keep = focus | set(near)
        else:
            keep = focus
    e = links[links["symbol"].isin(keep) & links["neighbour"].isin(keep)].rename(columns={"symbol": "a", "neighbour": "b"})
    e = e.assign(pair=[tuple(sorted(p)) for p in zip(e["a"], e["b"])]).groupby("pair", as_index=False).agg(
        a=("a", "first"), b=("b", "first"), weight=("weight", "max"))
    keep &= set(info.index)
    e = e[e["a"].isin(keep) & e["b"].isin(keep)]
    nodes = info.loc[sorted(keep), ["name", "f:day_21", "rank", "weight"]].rename(columns={"f:day_21": "move"})
    nodes["move"] = nodes["move"].fillna(0.0)
    nodes["note"] = [f"<b>{s}</b> {r['name']}<br>Kurs in 1 Monat {percent(r['move'])}<br>Rang {r['rank']}"
                     + ("<br>wird gekauft" if r["weight"] > 0 else "<br>wird leerverkauft" if r["weight"] < 0 else "")
                     for s, r in nodes.iterrows()]
    if e.empty:
        st.info("Zwischen diesen Aktien gibt es keine starken Verbindungen.")
    else:
        charts.show(charts.network(nodes, e, focus if len(focus) < 6 else set()), "graph")
        st.caption("Dickere Linie = stärkere Verbindung. Blau = im letzten Monat gestiegen, Rot = gefallen.")
    table_view(e.sort_values("weight", ascending=False)[["a", "b", "weight"]].rename(
        columns={"a": "Aktie", "b": "verbunden mit", "weight": "Stärke"}).reset_index(drop=True), "Verbindungen als Tabelle")


def corrected(who: Strategy) -> str:
    """What the untouched year looks like after the errors found since then."""
    v = (result(who, "summary.json") or {}).get("variants", {})
    year = next((x for k, x in v.items() if k.startswith("Unberührt")), None)
    if who.name not in AFTERWARDS or year is None:
        return ""
    return f" Danach {AFTERWARDS[who.name]}. Damit kommen dieselben Regeln auf **{percent(year[who.name]['cagr'])}**."


def few_shares(who) -> str:
    """On how few purchases the result since UNSEEN_FROM rests."""
    d, g = result(who, "daily.parquet"), result(who, "gains.parquet")
    if d is None or g is None:
        return ""
    start = d["equity"][d.index < UNSEEN_FROM].iloc[-1]
    by = (g[g["since"] >= UNSEEN_FROM].groupby(["symbol", "opened"])["gain"].sum() / start).sort_values(ascending=False)
    return (f" Im letzten Jahr brachten die drei besten von {len(by)} Käufen ({', '.join(by.index.get_level_values(0)[:3])}) zusammen "
            f"{percent(by[:3].sum(), digits=0)} des Kontos, alle anderen zusammen {percent(by[3:].sum(), digits=0)}.")


def page_result() -> None:
    st.title("Ergebnis")
    who = chosen()
    st.subheader("Übungskonten mit echten Kursen")
    st.caption("Der einzige Test, bei dem Schummeln unmöglich ist: Jede Order steht vor der Eröffnung fest.")
    own = {s.name: paper.table("account", s.account) for s in active()}
    own = {name: a for name, a in own.items() if len(a)}
    if own and max(map(len, own.values())) >= 2:
        curve = {}
        for name, a in own.items():
            first, days = start_equity(a), pd.to_datetime(a["day"])
            curve[name] = pd.Series([first, *a["equity"]], [days.iloc[0] - pd.Timedelta(days=1), *days])
        a = max(own.values(), key=len)                           # the index since the start of the older account
        curve["S&P 500"] = pd.Series([start_equity(a), *(a["benchmark"] * start_equity(a))], curve[next(n for n, x in own.items() if x is a)].index)
        d = pd.DataFrame(curve)
        charts.show(charts.lines(d, {x: (COLOR[x], 2) for x in ("S&P 500", *own)}, 320), "paper")
        table_view(d.round(2))
    else:
        st.info("Eine Kurve gibt es ab dem zweiten abgerechneten Börsentag.")

    s, r = result(who, "summary.json"), result(who, "returns.parquet")
    if s is None or r is None:
        no_backtest()
        return
    st.subheader("Rückrechnung: Was aus 1.000 € geworden wäre")
    unseen = next((k for k in s["variants"] if k.startswith("Unberührt")), None)
    if unseen and who.first_look:
        dev, look = s["variants"]["Entwicklung 2015-2025"], who.first_look
        st.markdown(
            f"**Ehrlich gelesen:** Im einzigen Jahr, das für die Entwicklung tabu war, machte {'der Bot' if who.name == 'Bot' else '„' + who.name + '“'} "
            f"beim einmaligen Schlusstest **{percent(look[who.name])}**, der S&P 500 **{percent(look['S&P 500'])}**.{corrected(who)} Von 2015 bis 2025 waren es "
            f"{percent(dev[who.name]['cagr'])} gegen {percent(dev['S&P 500']['cagr'])} im Jahr. An diesen Jahren wurden die Regeln aber "
            "entwickelt, die Zahl ist also geschönt. " + FLATTERED.get(who.name, ""))
        z, z_dev = s["luck"][unseen], s["luck"]["Entwicklung 2015-2025"]
        st.caption(("Die Rangliste war in diesem Jahr vorher schon mit dem normalen Bot geprüft worden, neu " + NEW[who.name] + ". "
                    if who.name in NEW else "")
                   + f"Wie viel Zufall ist, zeigen 20 Wiederholungen mit kaum merklich anderen Punktzahlen: "
                   f"{percent(z['low'])} bis {percent(z['high'])} im letzten Jahr, {percent(z_dev['low'])} bis {percent(z_dev['high'])} "
                   "pro Jahr von 2015 bis 2025." + (few_shares(who) if who.name in (strategies.RISK.name, strategies.HOLD.name) else ""))
    both = pd.DataFrame({x.name: q[x.name] for x in strategies.ALL if (q := result(x, "returns.parquet")) is not None}
                        | {"S&P 500": r["S&P 500"]}).fillna(0)
    style = {x: (COLOR[x], 2) for x in ("S&P 500", *(c for c in both.columns if c != "S&P 500"))}
    growth = 1000 * (1 + both).cumprod()
    charts.show(charts.lines(growth, style, 420, log=True, split=(UNSEEN_FROM, "ab hier unberührt") if unseen else None), "growth")
    st.caption("Alle Kosten eingerechnet (Spanne, Zinsen, ETF-Gebühren), aber keine Steuern und keine Währungsschwankung. "
               "Gleicher Abstand auf der Achse bedeutet gleiche prozentuale Veränderung.")
    st.subheader("Verlust seit dem letzten Höchststand")
    charts.show(charts.lines(growth / growth.cummax() - 1, {x: style[x] for x in ("S&P 500", who.name)}, 260, percent=True), "dd")
    st.subheader("Einzelne Jahre")
    y = (1 + both).groupby(both.index.year).prod() - 1
    pct = {c: st.column_config.NumberColumn(format="percent") for c in y.columns}
    st.dataframe(y.rename_axis("Jahr"), column_config=pct, height="content")
    st.subheader(f"Was die einzelnen Bausteine bringen: {who.name}")
    period = st.radio("Zeitraum", list(s["variants"]), horizontal=True, index=0)
    v = pd.DataFrame(s["variants"][period]).T[["cagr", "vol", "sharpe", "maxdd"]]
    st.dataframe(v.round({"cagr": 4, "vol": 4, "sharpe": 2, "maxdd": 4}), height="content", column_config={
        "_index": st.column_config.TextColumn("Variante", width=230),
        "cagr": st.column_config.NumberColumn("pro Jahr", format="percent"),
        "vol": st.column_config.NumberColumn("Schwankung", format="percent"),
        "sharpe": st.column_config.NumberColumn("Rendite je Risiko", format="localized"),
        "maxdd": st.column_config.NumberColumn("größter Verlust", format="percent")})


def money(v: float, sign: bool = False) -> str:
    return number(v, 0, sign) + " €"


def drop(growth: pd.Series) -> float:
    """Largest loss since the last high."""
    return float((growth / growth.cummax().clip(lower=1) - 1).min())


def ask_money(days: pd.DatetimeIndex) -> tuple[str, int, int, pd.Timestamp, pd.Timestamp] | None:
    """Period and payments, the same on every page: (label, stake, monthly payment, first day, day after the last one)."""
    c = st.columns(4)
    span = c[0].selectbox("Zeitraum", [EVERY, *map(str, sorted(days.year.unique()))], key="span")
    stake = c[1].number_input("Einsatz im Januar 2015 in €", min_value=0, max_value=100_000, step=100, key="stake")
    monthly = c[2].number_input("Jeden Monat dazu in €", min_value=0, max_value=10_000, step=50, key="monthly")
    if not stake + monthly:
        st.info("Trag oben einen Einsatz oder einen monatlichen Betrag ein.")
        return None
    a, b = (days[0], pd.Timestamp(UNSEEN_FROM)) if span == EVERY else (pd.Timestamp(f"{span}-01-01"), pd.Timestamp(f"{int(span) + 1}-01-01"))
    return span, stake, monthly, a, b


def in_euros(who: Strategy, stake: float, monthly: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """The backtest with this money: what every part of the account won or lost per day, the gain of every position in
    pieces, and the euros that one unit of the backtest stands for on each day."""
    daily, gains = result(who, "daily.parquet"), result(who, "gains.parquet")
    paid = savings.payments(daily.index, stake, monthly)
    net = savings.invested(paid, daily, settings.load(who.config).rules.lever)
    whole = savings.account(daily["ret"], net)
    own = whole / daily["equity"]
    flow = losses.played(daily).mul(whole / (1 + daily["ret"]), axis=0)
    flow[losses.TRADING] -= paid - net
    return flow, gains.assign(gain=gains["gain"] * gains["since"].map(own)), own


def compare(value: pd.DataFrame, growth: pd.DataFrame, level: str) -> None:
    """All strategies, the index and the most extreme idea side by side, with the same payments."""
    rows = []
    for name in (*(s.name for s in strategies.ALL), "S&P 500", ALL_IN):
        if name not in value:
            continue
        v, g = value[name], growth[name]
        won, year = v - value[level], g.groupby(g.index.year).last()
        year = year / year.shift(fill_value=1.0) - 1
        rows.append({"": name, "Konto am Ende": money(v.iloc[-1]), "Gewinn": money(won.iloc[-1], True),
                     "pro Jahr": percent(g.iloc[-1] ** (252 / len(g)) - 1) if len(year) > 1 else percent(g.iloc[-1] - 1),
                     "Größter Einbruch": percent(drop(g), digits=0),
                     "in Euro": money(float((won - won.cummax().clip(lower=0)).min())),
                     "Schlechtestes Jahr": f"{percent(year.min())} ({year.idxmin()})"})
    if len(growth.index.year.unique()) == 1:
        rows = [{k: v for k, v in r.items() if k != "Schlechtestes Jahr"} for r in rows]
    st.dataframe(pd.DataFrame(rows), hide_index=True, height="content", column_config={
        "": st.column_config.TextColumn(width=230),
        **{c: st.column_config.TextColumn(alignment="right", width=130) for c in list(rows[0])[1:]}})


def right_moment(sold: pd.DataFrame) -> None:
    """Did the sales pay? What the shares did in the half year after them, compared with the index."""
    known = sold[sold["after"].notna()]
    if known.empty:
        return
    st.subheader("War der Verkauf im richtigen Moment?")
    rows = []
    for name, d in ((BAD_NEWS, known[known["bad_news"]]), ("weil die Aktie insgesamt nicht mehr überzeugte", known[~known["bad_news"]])):
        if d.empty:
            continue
        right = (d["after"] < d["after_index"]).mean()
        rows.append({"Verkauft": name, "Anzahl": number(len(d)), "Aktie im halben Jahr danach": percent(d["after"].mean()),
                     "S&P 500 im halben Jahr danach": percent(d["after_index"].mean()), "Verkauf war richtig": percent(right, False, 0),
                     "zufällig": percent(d["after_guess"].mean(), False, 0)})
    st.markdown("Richtig war ein Verkauf, wenn die Aktie danach schlechter lief als der S&P 500. Entscheidend ist, ob das öfter "
                "vorkam als bei zufällig gewählten Aktien.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, height="content", column_config={
        "Verkauft": st.column_config.TextColumn(width=300), "Anzahl": st.column_config.TextColumn(alignment="right", width=70),
        **{x: st.column_config.TextColumn(alignment="right", width=150) for x in ("Aktie im halben Jahr danach", "S&P 500 im halben Jahr danach", "Verkauf war richtig")},
        "zufällig": st.column_config.TextColumn(alignment="right", width=80, help="So oft liefen zufällig gewählte Aktien in derselben Zeit schlechter als der S&P 500")})
    st.caption(f"Ein halbes Jahr sind hier {LATER} Börsentage. Verkäufe, die noch nicht so lange her sind, fehlen.")


def page_review() -> None:
    who = chosen()
    bold = who.name == strategies.RISK.name
    rules = settings.load(who.config).rules
    longterm, index, etf = rules.own > 0, nasdaq.INDEXES[rules.index], nasdaq.etf(rules)
    st.title(f"Dein Gewinn {WITH[who.name]} seit 2015")
    t, r, daily, held, gains = (result(who, f"{x}.parquet") for x in ("trades", "returns", "daily", "portfolio", "gains"))
    f = about_ranking(who, "forecast.parquet")
    if any(x is None for x in (t, f, r, daily, held, gains)):
        no_backtest()
        return
    text = ("**Zurückgerechnet, kein echtes Geld.** Der heutige Bot entscheidet hier an jedem Tag nur mit dem, was damals um 08:30 Uhr "
            "New Yorker Zeit öffentlich war. Entwickelt wurde er aber an den Jahren 2015 bis 2025, das Ergebnis ist also geschönt. "
            + FLATTERED.get(who.name, ""))
    if who.first_look:
        text += (f" Im einzigen Jahr, das {'er' if who.name == strategies.BOT.name else 'diese Regel'} nicht kannte, machte er **{percent(who.first_look[who.name])}**, "
                 f"der S&P 500 **{percent(who.first_look['S&P 500'])}**.{corrected(who)}")
        z = next((v for k, v in (result(who, "summary.json") or {}).get("luck", {}).items() if k.startswith("Unberührt")), None)
        if z and z["high"] - z["low"] > 0.1:
            text += (f" Darin steckt viel Glück: Mit kaum merklich anderen Punktzahlen wären es {percent(z['low'], False, 0)} bis "
                     f"{percent(z['high'], False, 0)} gewesen.")
    st.markdown(text)
    asked = ask_money(r.index)
    if asked is None:
        return
    (span, stake, monthly, a, b), first = asked, r.index[0]

    # every line of the chart: its returns and what arrives in the account
    r = r.fillna(0)
    paid = savings.payments(r.index, stake, monthly)
    ret, puts, lever = {"S&P 500": r["S&P 500"]}, {"S&P 500": paid}, {s.name: settings.load(s.config).rules.lever for s in strategies.ALL}
    for s in strategies.ALL:
        d = result(s, "daily.parquet")
        if d is not None:
            ret[s.name], puts[s.name] = d["ret"].reindex(r.index).fillna(0), savings.invested(paid, d, lever[s.name])
    if bold and ALL_IN in r:
        ret[ALL_IN], puts[ALL_IN] = r[ALL_IN], paid
    flow, gains, own = in_euros(who, stake, monthly)
    whole = own * daily["equity"]
    begin = float(whole[whole.index < a].iloc[-1]) if a > first else 0.0
    t = t.join(gains.groupby(["symbol", "opened"])["gain"].sum().rename("euro"), on=["symbol", "opened"])
    orders = sum(int(((t[x] >= a) & (t[x] < b)).sum()) for x in ("opened", "closed"))
    sold = t[(t["closed"] >= a) & (t["closed"] < b)]
    t = t[(t["opened"] >= a) & (t["opened"] < b)]
    cut = lambda d: d[(d.index >= a) & (d.index < b)]
    daily, paid, own, flow, ret, puts = cut(daily), cut(paid), cut(own), cut(flow), cut(pd.DataFrame(ret)), cut(pd.DataFrame(puts))
    long, short, last = t[t["long"]], t[~t["long"]], daily.index[-1]
    shorts = bool(len(short) or daily["short"].any())

    level = "Eingezahlt" if a <= first else "Anfangsstand und Einzahlungen"
    value = pd.DataFrame({x: savings.account(ret[x], puts[x], begin) for x in ret} | {level: begin + paid.cumsum()})
    won = value[who.name] - value[level]
    end, growth = value.iloc[-1], (1 + ret).cumprod()
    # over all years the gain is compared with the money paid in, in a single year the return of the account counts
    pct = {x: end[x] / end[level] - 1 if span == EVERY else growth[x].iloc[-1] - 1 for x in growth}
    grey = {"delta_color": "off", "delta_arrow": "off"}
    k = st.columns(5)
    if a <= first:
        rate = f"{(paid > 0).sum()} × {money(monthly)}"
        k[0].metric("Eingezahlt", money(end[level]), (f"{money(stake)} + {rate}" if stake else rate) if monthly else None, **grey)
    else:
        k[0].metric(f"Konto Anfang {span}", money(begin), f"{money(paid.sum(), True)} eingezahlt" if monthly else None, **grey)
    k[1].metric(f"Konto am {last:%d.%m.%Y}", money(end[who.name]))
    k[2].metric("Dein Gewinn", money(won.iloc[-1], True), percent(pct[who.name], digits=0), **grey)
    k[3].metric("Konto nur mit S&P 500", money(end["S&P 500"]), percent(pct["S&P 500"], digits=0), **grey)
    k[4].metric("Größter Einbruch", percent(drop(growth[who.name]), digits=0),
                money(float((won - won.cummax().clip(lower=0)).min())), **grey,
                help="In Prozent: so weit lag das Konto unter seinem letzten Höchststand. In Euro: so viel Gewinn war zwischendurch wieder weg.")
    lines = ["S&P 500", *(s.name for s in strategies.ALL if s.name in value)]
    charts.show(charts.lines(value, {**{x: (COLOR[x], 2) for x in lines}, level: ("soft", 2, "dot")}, 360), "money")
    compare(value, growth, level)
    if stake and monthly and span == EVERY:
        alone = stake * daily["equity"].iloc[-1]
        st.markdown(f"Aus den {money(stake)} vom Januar 2015 wurden {money(alone)}, aus den monatlichen Einzahlungen "
                    f"von zusammen {money(end[level] - stake)} wurden {money(end[who.name] - alone)}.")
    st.caption("Spanne, Zinsen und ETF-Gebühren sind abgezogen, Steuern und feste Ordergebühren nicht. "
               f"Allein die {number(orders)} Ein- und Ausstiege würden bei 1 € je Order {number(orders)} € kosten.")

    st.subheader(f"Was am {last:%d.%m.%Y} im Portfolio liegt")
    h = held[held["date"] == last].drop(columns="gain")
    h = h.assign(value=h["value"] * own.iloc[-1], acts_like=h["acts_like"] * own.iloc[-1])
    h = h.join(gains[gains["since"] <= last].groupby(["symbol", "opened"])["gain"].sum(), on=["symbol", "opened"])
    kind = h.groupby("kind")["value"].agg(["sum", "size"]).reindex(["Kauf", "ETF", "Bargeld", "Leerverkauf", *nasdaq.BESIDE.values()], fill_value=0)
    cash, beside = kind["sum"]["Bargeld"], {n: v for n in nasdaq.BESIDE.values() if (v := kind["sum"][n])}
    k = st.columns(4 + len(beside))
    k[0].metric("1 gekaufte Aktie" if kind["size"]["Kauf"] == 1 else f"{kind['size']['Kauf']} gekaufte Aktien", money(kind["sum"]["Kauf"]))
    k[1].metric(f"{etf}s", money(kind["sum"]["ETF"]), help="Meist der ETF mit 3-fachem Hebel")
    k[2].metric("Bargeld" if cash >= 0 else "Kredit", money(cash))
    if shorts:
        k[3].metric(f"{kind['size']['Leerverkauf']} leerverkaufte Aktien", money(kind["sum"]["Leerverkauf"]))
    for c, (n, v) in zip(k[4:], beside.items()):
        c.metric(n, money(v))
    st.caption(f"Zusammen {money(h['value'].sum())}. "
               + ("Leerverkäufe zählen als Schuld, weil der Bot die geliehenen Aktien zurückkaufen muss. "
                  "Das Geld aus ihrem Verkauf steckt im Bargeld. " if shorts else "")
               + (f"{' und '.join(beside)} {'sind' if len(beside) > 1 else 'ist'} ganz auf Kredit gekauft, die Zinsen sind abgezogen. " if beside else
                  "Der Kredit bringt den Index-Baustein auf sein Ziel, die Zinsen sind abgezogen. " if cash < 0 else "")
               + f"Durch den Hebel wirken die ETFs wie {money(h.loc[h['kind'] == 'ETF', 'acts_like'].sum())} im {index}.")
    d = h[h["symbol"].notna()]
    d = d.assign(size=d["value"].abs(), side=np.where(d["kind"] == "Kauf", "Kauf", "Leer")).sort_values(["side", "size"], ascending=[True, False])
    show = pd.DataFrame({"share": d["symbol"] + " – " + d["name"], "side": d["side"], "value": d["size"].round(2), "part": d["size"] / end[who.name],
                         "gain": d["gain"].round(2) + 0.0, "opened": d["opened"], "move": d["move"], "why": d["why"]})
    st.dataframe(show if shorts else show.drop(columns="side"), hide_index=True, height=620 if len(show) > 6 else "content",
                 row_height=fit((show["why"], 360 if shorts else 410)), column_config={
        "share": st.column_config.TextColumn("Aktie", width=190), "side": st.column_config.TextColumn("Art", width=50),
        "value": st.column_config.NumberColumn("Wert", format="euro", width=80),
        "part": st.column_config.NumberColumn("Anteil", format="percent", width=65, help="Anteil am ganzen Konto"),
        "gain": st.column_config.NumberColumn("Gewinn bisher", format="euro", width=100),
        "opened": st.column_config.DateColumn("Seit", format="DD.MM.YYYY", width=85),
        "move": st.column_config.NumberColumn("Kurs seitdem", format="percent", width=95),
        "why": st.column_config.TextColumn("Warum", width=360 if shorts else 410)})
    st.caption("Eine Aktie bleibt liegen, bis sie verkauft wird. Ihre Größe ändert sich nur, wenn sie zu groß wird, wenn der Aktienteil zu weit "
               "von seinem Ziel abweicht oder wenn du einzahlst." if longterm else
               "Der Bot passt die Größe jeder Position täglich an. Deshalb kann ihr Gewinn in Euro vom Kursverlauf abweichen.")

    if span == EVERY:
        st.subheader("Jahr für Jahr")
        y, year = value.groupby(value.index.year).last(), growth.groupby(growth.index.year).last()
        year = year / year.shift(fill_value=1.0) - 1
        so_far = y[who.name] - y[level]

        def reasons(main: pd.Series) -> str:
            """The two most frequent main reasons."""
            return ", ".join(f"{g} {percent(v, False, 0)}" for g, v in main.value_counts(normalize=True).head(2).items())

        def largest(d: pd.DataFrame) -> str:
            d = d.sort_values("most", ascending=False).drop_duplicates("symbol").head(3)
            return ", ".join(f"{x} {percent(min(v, 1.0), False, 0)}" for x, v in zip(d["symbol"], d["most"]))

        buys = long.groupby(long["opened"].dt.year)
        y = pd.DataFrame({
            "Eingezahlt": y[level].map(money), "Endstand": y[who.name].map(money),
            "Gewinn": (so_far - so_far.shift(fill_value=0.0)).map(lambda v: money(v, True)),
            **{x: year[x].map(percent) for x in (who.name, "S&P 500")},                     # the others: page Ergebnis
            "Käufe vor allem wegen": buys["main"].agg(reasons),
            **({"Leerverkäufe vor allem wegen": short.groupby(short["opened"].dt.year)["main"].agg(reasons)} if shorts else
               {"Größte Einsätze": buys[["symbol", "most"]].apply(largest)}),
            "Marktrisiko": daily["market"].groupby(daily.index.year).mean().map(lambda v: number(v, 1) + "-fach")})
        note = {"Eingezahlt": "Alle Einzahlungen bis zum Jahresende", "Gewinn": "Nur in diesem Jahr",
                "Größte Einsätze": "So viel vom Konto steckte höchstens in der Aktie",
                "Marktrisiko": f"Durchschnitt. Bei 1-fach schwankt das Konto wie der {index}."}
        wide = [x for x in y.columns if "wegen" in x or "Einsätze" in x]
        st.dataframe(y.rename_axis("Jahr"), height="content", column_config={
            x: st.column_config.TextColumn(alignment="left" if x in wide else "right", help=note.get(x),
                                           width=(235 if shorts else 300) if x in wide else 94 if x in IDEA else 80)
            for x in y.columns})
        st.caption(f"2025 bis zum {last:%d.%m.}, danach beginnt das Testjahr.")

    st.subheader("Woher der Gewinn kommt")
    parts = flow.sum()
    charts.show(charts.bars(list(parts.index), list(parts), [f"{x}: {euro(v, True)}" for x, v in parts.items()], unit=" €", digits=0), "from")
    st.caption(("Leerverkäufe kosten in steigenden Märkten Geld, machen dafür die Einbrüche kleiner. " if shorts else "")
               + "Mehr dazu auf der Seite „Verluste“.")

    st.subheader("Wie oft der Bot richtig lag")
    k = st.columns(4)
    big = long[long["most"] >= 0.5]
    what = (("Käufe", long), (SHORT, short) if shorts else ("Verkäufe wegen Nachrichten", sold[sold["bad_news"]]) if longterm
            else ("Einsätze ab der Hälfte des Kontos", big))
    for c, (name, d) in zip(k, what):
        c.metric(name, number(len(d)), f"{percent((d['gain'] > 0).mean(), False, 0)} mit Gewinn" if len(d) else None, **grey)
    k[2].metric("Haltedauer", f"{number(t['days'].median())} Tage" if len(t) else "–",
                f"{percent((t['days'] > 252).mean(), False, 0)} länger als ein Jahr" if longterm and len(t) else None, **grey,
                help="Börsentage, in der Mitte aller Positionen")
    text = ("In steigenden Märkten gewinnt fast jede Aktie, gerechter ist deshalb der Vergleich mit dem S&P 500 in derselben Zeit. "
            f"**{percent(long['right'].mean(), False, 0)}** der Käufe liefen besser als der Index (zufällig gewählte Aktien: "
            f"{percent(long['guess'].mean(), False, 0)})") if len(long) else ""
    if shorts and len(short):
        text += (f", **{percent(short['right'].mean(), False, 0)}** der Leerverkäufe schlechter "
                 f"(zufällig: {percent(short['guess'].mean(), False, 0)})")
    elif len(big):
        text += (f". Bei den {number(len(big))} größten Einsätzen, mindestens der Hälfte des Kontos, waren es "
                 f"**{percent(big['right'].mean(), False, 0)}** (zufällig: {percent(big['guess'].mean(), False, 0)})")
    st.markdown(text + "." if text else "In diesem Zeitraum wurde nichts Neues gekauft.")
    if longterm:
        right_moment(sold)

    st.subheader("Woran er es festgemacht hat")
    points = [x for x in t.columns if x.startswith("g:")]
    sides = (("Käufe", long), (SHORT, short)) if shorts else (("Käufe", long),)
    for col, (name, d) in zip(st.columns(2, gap="large"), sides):
        if d.empty:
            continue
        p = d[points].mean().rename(lambda x: x[2:]).sort_values(ascending=name != "Käufe")
        with col:
            st.markdown(f"**{name}**")
            charts.show(charts.bars(list(p.index), list(p), [f"{g}: {WHAT[g]}" for g in p.index], digits=2), f"why_{name}")
    st.caption("Mittlere Punkte jeder Gruppe am Tag der Entscheidung. Blau sprach für einen Kauf, Rot " + ("für einen Leerverkauf." if shorts else "dagegen."))
    g = pd.DataFrame({"Bedeutung": pd.Series(WHAT)})
    for name, d in sides:
        by = d.groupby("main")["right"]
        g[f"{name}: Hauptgrund"] = by.size() / max(len(d), 1)
        g[f"davon {'besser' if name == 'Käufe' else 'schlechter'} als der Index"] = by.mean()
    with st.expander("Wie oft jede Gruppe der Hauptgrund war"):
        st.dataframe(g.sort_values("Käufe: Hauptgrund", ascending=False).rename_axis("Gruppe"), height="content", placeholder="–", column_config={
            "Bedeutung": st.column_config.TextColumn(width="large"),
            **{x: st.column_config.NumberColumn(format="percent") for x in g.columns[1:]}})

    st.subheader("Jeder Kauf und jeder Leerverkauf" if shorts else "Jeder Kauf")
    label = (t["symbol"] + " – " + t["name"]).groupby(t["symbol"]).first().sort_index()
    c = st.columns([2, 1, 1])
    sym = c[0].selectbox("Aktie", ["", *label.index], format_func=lambda x: label.get(x, "alle"))
    side = c[1].selectbox("Richtung", ["alle", "Käufe", SHORT]) if shorts else \
        c[1].selectbox("Verkauft", ["alle", BAD_NEWS, "aus anderen Gründen", "noch nicht"]) if longterm else \
        c[1].selectbox("Einsatz", ["alle", "ab der Hälfte des Kontos"])
    main = c[2].selectbox("Hauptgrund", ["alle", *WHAT])
    d = {"Käufe": long, SHORT: short, "ab der Hälfte des Kontos": big, BAD_NEWS: t[t["bad_news"]], "noch nicht": t[t["closed"].isna()],
         "aus anderen Gründen": t[t["closed"].notna() & ~t["bad_news"]]}.get(side, t)
    d = d[(d["symbol"] == sym) if sym else (d["main"] == main) if main != "alle" else slice(None)]
    if sym:
        q = history(sym)
        if q is not None:
            near = q["ac"][(q.index >= a - pd.Timedelta(days=60)) & (q.index < b + pd.Timedelta(days=60))]
            charts.show(charts.trades(near, d), "share")
            st.caption("Farbig ist der Kurs, solange der Bot die Aktie hielt. Beim Überfahren der Zeichen steht der Grund. "
                       "Kurse um Splits und Dividenden bereinigt.")
    d = d.sort_values("opened", ascending=False)
    show = pd.DataFrame({"share": d["symbol"] + " – " + d["name"], "side": np.where(d["long"], "Kauf", "Leer"), "most": d["most"], "opened": d["opened"],
                         "why": d["why"], "closed": d["closed"], "why_closed": d["why_closed"], "forecast": d["forecast"].astype(float),
                         "move": d["move"], "gain": d["euro"].round(2) + 0.0}).drop(columns=["most"] if shorts else ["side", "forecast"])
    wide = {"why": 250, "why_closed": 287} if longterm else {"why": 240 if shorts else 312, "why_closed": 225}
    st.dataframe(show, hide_index=True, height=620, row_height=fit(*((show[x], w) for x, w in wide.items())), placeholder="hält noch", column_config={
        "share": st.column_config.TextColumn("Aktie", width=110), "side": st.column_config.TextColumn("Art", width=50),
        "most": st.column_config.NumberColumn("Einsatz", format="percent", width=62, help="So viel vom Konto steckte höchstens in der Aktie. "
                                              "Über 100 % sind möglich, wenn sie schneller stieg als das Konto."),
        "opened": st.column_config.DateColumn("Von", format="DD.MM.YYYY", width=82),
        "why": st.column_config.TextColumn("Warum eingestiegen", width=wide["why"]),
        "closed": st.column_config.DateColumn("Bis", format="DD.MM.YYYY", width=82),
        "why_closed": st.column_config.TextColumn("Warum ausgestiegen", width=wide["why_closed"]),
        "forecast": st.column_config.NumberColumn("Prognose", format="percent", width=72,
                                                  help="Erwartete Kursentwicklung in 40 Börsentagen, verglichen mit ähnlichen Aktien"),
        "move": st.column_config.NumberColumn("Kurs", format="percent", width=65, help="Kursänderung, solange der Bot die Aktie hielt"),
        "gain": st.column_config.NumberColumn("Ergebnis", format="euro", width=70,
                                              help="Gewinn oder Verlust in deinem Konto, vor Kosten")})
    st.caption(f"{number(len(d))} Positionen. Ein Klick auf eine Spalte sortiert.")

    st.subheader("Prognose und Wirklichkeit")
    q = f[f["year"] <= 2025] if span == EVERY else f[f["year"] == int(span)]
    if len(q):
        q = q.assign(forecast=q["forecast"] * q["days"], real=q["real"] * q["days"]).groupby("group")[["forecast", "real", "days"]].sum()
        q = q[["forecast", "real"]].div(q["days"], axis=0)
        names_ = ["schlechteste<br>Prognose", *map(str, range(2, 10)), "beste<br>Prognose"]
        charts.show(charts.forecast(names_, list(q["forecast"]), list(q["real"])), "forecast")
        st.caption("Jeden Tag werden alle rund 1.500 Aktien nach ihrer Prognose in zehn gleich große Gruppen geteilt. Gezeigt ist die "
                   "Kursentwicklung der nächsten 40 Börsentage, verglichen mit Aktien derselben Branche und desselben Marktrisikos."
                   + (" Die beste Gruppe umfasst rund 150 Aktien. Für eine einzelne sagt das wenig." if bold else ""))
        table_view(q.rename(columns={"forecast": "Prognose", "real": "Wirklichkeit"}).rename_axis("Gruppe").style.format("{:+.2%}"))

    st.subheader("Wie viel Marktrisiko, und warum")
    if "market" in daily:
        charts.show(charts.exposure(daily, index), "exposure")
        st.caption(("Den größten Teil des Ergebnisses macht der Index-Baustein. " if parts[losses.INDEX] > parts[losses.LONG] else "")
                   + f"Schwankt der {index} stärker, nimmt der Bot Hebel heraus. "
                   "Fällt der Index unter seinen 200-Tage-Schnitt (grau), halbiert er das Risiko noch einmal.")


OF = {losses.INDEX: "dem Index-Baustein", losses.LONG: "den Käufen", losses.SHORT: "den Leerverkäufen", "Gold": "dem Gold", "Bitcoin": "dem Bitcoin",
      losses.TRADING: "den Handelskosten", losses.INTEREST: "den Zinsen und Gebühren"}


def share(v: float) -> str:
    return "0,0 %" if abs(v) < 5e-4 else percent(v)


def without_shorts(who: Strategy) -> str:
    """What the same account would have done without short sales. Alone they lose money, but they allow a larger index part and soften its falls."""
    v = (result(who, "summary.json") or {}).get("variants", {}).get("Entwicklung 2015-2025", {})
    if "Ohne Leerverkäufe" not in v:
        return ""
    own, other = v[who.name], v["Ohne Leerverkäufe"]
    worse = other["cagr"] < own["cagr"] and other["maxdd"] < own["maxdd"]
    return ((" Trotzdem wäre es ohne Leerverkäufe schlechter gelaufen: " if worse else " Ganz ohne Leerverkäufe wären es gewesen: ")
            + f"{percent(other['cagr'], False)} statt {percent(own['cagr'], False)} im Jahr, größter Einbruch {percent(other['maxdd'])} statt {percent(own['maxdd'])}.")


def slump_name(r: pd.Series, first, last_known) -> str:
    """Two lines: from the high to the low, and when it was made up for."""
    back = f"aufgeholt am {r['back']:%d.%m.%Y}" if pd.notna(r["back"]) else \
        "noch nicht aufgeholt" if last_known else f"bis Ende {r['low']:%Y} nicht aufgeholt"
    return f"{r['high'] if pd.notna(r['high']) else first:%d.%m.%Y} bis {r['low']:%d.%m.%Y}<br><span style='font-size:11px'>{back}</span>"


def page_losses() -> None:
    """Which part of the account loses money, in which slumps, and with which shares."""
    who = chosen()
    st.title("Wo Geld verloren geht")
    grey = {"delta_color": "off", "delta_arrow": "off"}
    real = st.radio("Konto", ["Rückrechnung seit 2015", "Übungskonto"], horizontal=True, label_visibility="collapsed") == "Übungskonto"
    if real:
        flow, a = losses.settled(who.account), paper.table("account", who.account)
        if flow.empty:
            st.info("Im Übungskonto ist noch kein Tag abgerechnet. Nach dem ersten Börsentag stehen hier die Zahlen.")
            return
        parts = flow.div((a["equity"] / (1 + a["ret"])).to_numpy(), axis=0)
        called = company_names()
        p = losses.positions(who.account).assign(name=lambda d: [called.get(x, x) for x in d["symbol"]])
        unit, rows, least, say = "D" if len(flow) < 60 else "M", "D" if len(flow) < 25 else "M", 0.02, lambda v: euro(v, True)
        at_the_end = True
    else:
        daily, t = result(who, "daily.parquet"), result(who, "trades.parquet")
        if daily is None or t is None:
            no_backtest()
            return
        st.markdown("**Zurückgerechnet, kein echtes Geld.** Die Beträge gelten für das Geld, das du hier einträgst.")
        asked = ask_money(daily.index)
        if asked is None:
            return
        span, stake, monthly, a, b = asked
        flow, gains, _ = in_euros(who, stake, monthly)
        cut = lambda d: d[(d.index >= a) & (d.index < b)]
        flow, parts, at_the_end = cut(flow), losses.played(cut(daily)), b > daily.index[-1]
        gains = gains[(gains["since"] >= a) & (gains["since"] < b)].groupby(["symbol", "opened"], as_index=False)["gain"].sum()
        p = gains.rename(columns={"gain": "euro"}).merge(t.drop(columns="gain"), on=["symbol", "opened"])
        unit, rows, least, say = "M", "Y" if span == EVERY else "M", 0.05, lambda v: money(v, True)

    st.subheader("Welcher Teil am meisten kostet")
    d = losses.lost_and_won(flow, unit)
    lost, won = d["rest"][d["rest"] < 0], d["rest"][d["rest"] > 0].iloc[::-1]
    several = lambda x: ", ".join(f"**{n}** ({say(v)})" for n, v in x.items()) or "nichts"
    st.markdown(f"Unterm Strich verloren: {several(lost)}. Gewonnen: {several(won)}."
                + (without_shorts(who) if not real and span == EVERY and SHORT in lost else ""))
    span_name = {"M": "Monate", "D": "Tage"}[unit]
    charts.show(charts.sides(d, say, [f"{n}<br>{span_name} mit Verlust zusammen {say(r['lost'])}<br>{span_name} mit Gewinn zusammen {say(r['won'])}"
                                      for n, r in d.iterrows()]), "sides")
    st.caption(f"Rot sind alle {span_name} mit Verlust zusammengezählt, Blau alle {span_name} mit Gewinn. "
               f"Der Index-Baustein sind die {nasdaq.etf(settings.load(who.config).rules)}s, meist mit 3-fachem Hebel. Zinsen und Gebühren sind der Preis für Hebel und Kredit.")

    st.subheader("Die größten Einbrüche, und was schuld war")
    s = losses.slumps(parts, least=least)
    if s.empty:
        st.info(f"In diesem Zeitraum gab es keinen Einbruch von mehr als {percent(least, False, 0)}.")
    else:
        cause = s[list(parts.columns)]
        main = cause.idxmin(axis=1).value_counts()
        text = f"In {main.iloc[0]} von {len(s)} Fällen kam der größte Teil des Verlusts aus **{OF[main.index[0]]}**."
        if SHORT in cause:
            text += f" Die Leerverkäufe haben in {(cause[SHORT] > 0).sum()} von {len(s)} Fällen geholfen, weil sie an fallenden Kursen verdienen."
        st.markdown(text)
        cause.index = [slump_name(r, parts.index[0], at_the_end) for _, r in s.iterrows()]
        charts.show(charts.matrix(cause, share, s["fall"], row=46), "slumps")
        st.caption("In Prozent des Kontos beim letzten Höchststand. Rot ist Verlust, Blau ist Gewinn, je kräftiger, desto mehr.")

    st.subheader({"Y": "Jahr für Jahr", "M": "Monat für Monat", "D": "Tag für Tag"}[rows])
    y = losses.by_period(parts, rows)
    total = y.sum(axis=1)
    y.index = total.index = y.index.strftime({"Y": "%Y", "M": "%m/%Y", "D": "%d.%m.%Y"}[rows])
    charts.show(charts.matrix(y, share, total), "periods")
    st.caption("In Prozent des Kontos zu Beginn " + {"Y": "des Jahres.", "M": "des Monats.", "D": "des Tages."}[rows]
               + (f" 2025 bis zum {flow.index[-1]:%d.%m.}, danach beginnt das Testjahr." if rows == "Y" else ""))

    st.subheader("Die größten Verluste mit einzelnen Aktien")
    bad = p[p["euro"] < 0].sort_values("euro")
    if bad.empty:
        st.info("Bisher hat keine Aktie Geld verloren.")
        return
    long, short = p[p["long"]], p[~p["long"]]
    kinds = [(n, d) for n, d in (("Käufe", long), (SHORT, short)) if len(d)]
    k = st.columns(4)
    for c, (n, d) in zip(k, kinds):
        c.metric(f"{n} mit Verlust", f"{number((d['euro'] < 0).sum())} von {number(len(d))}", f"zusammen {say(d['euro'].clip(upper=0).sum())}", **grey)
    top = bad.head(10)["euro"]
    k[2].metric("Größter einzelner Verlust", say(top.iloc[0]), f"{bad['symbol'].iloc[0]}, {'Kauf' if bad['long'].iloc[0] else 'Leerverkauf'}", **grey)
    if len(bad) > 10:
        k[3].metric("Die 10 größten zusammen", say(top.sum()), f"{percent(top.sum() / bad['euro'].sum(), False, 0)} aller Verluste", **grey)
    else:
        k[3].metric("Alle Verluste zusammen", say(top.sum()))
    if len(short):
        st.markdown("Bei einem Kauf kann höchstens der Einsatz weg sein. Bei einem Leerverkauf gibt es keine Grenze: "
                    "Je höher der Kurs steigt, desto größer wird der Verlust.")
    side = st.radio("Anzeigen", ["alle", "Käufe", SHORT], horizontal=True) if bad["long"].nunique() == 2 else "alle"
    d = bad[bad["long"] == (side == "Käufe")] if side != "alle" else bad
    d = d.head(50)
    st.dataframe(pd.DataFrame({
        "share": d["symbol"] + " – " + d["name"], "side": np.where(d["long"], "Kauf", "Leer"), "euro": d["euro"].round(2), "move": d["move"],
        "opened": d["opened"], "closed": d["closed"], "why": d["why"], "why_closed": d["why_closed"]}), hide_index=True,
        row_height=fit((d["why"], 270), (d["why_closed"], 250)),
        height=620 if len(d) > 5 else "content", placeholder="hält noch", column_config={
            "share": st.column_config.TextColumn("Aktie", width=130), "side": st.column_config.TextColumn("Art", width=50),
            "euro": st.column_config.NumberColumn("Verlust", format="euro", width=80),
            "move": st.column_config.NumberColumn("Ergebnis in %" if real else "Kurs", format="percent", width=90 if real else 65,
                                                  help="Gemessen am Einsatz" if real else "Kursänderung, solange der Bot die Aktie hielt"),
            "opened": st.column_config.DateColumn("Von", format="DD.MM.YYYY", width=82), "closed": st.column_config.DateColumn("Bis", format="DD.MM.YYYY", width=82),
            "why": st.column_config.TextColumn("Warum eingestiegen", width=270), "why_closed": st.column_config.TextColumn("Warum ausgestiegen", width=250)})
    st.caption(("" if len(d) == 1 else f"Die {len(d)} größten Verluste, der größte zuerst. ")
               + ("Handelskosten sind abgezogen." if real else "Vor Kosten. Gezählt ist nur, was die Position in diesem Zeitraum verlor."))
    if real:
        return

    st.subheader("Bei welchen Branchen und Gründen er danebenlag")
    for col, (key, title) in zip(st.columns(2, gap="large"), (("sector", "Branche"), ("main", "Hauptgrund für den Einstieg"))):
        g = p.groupby([key, "long"])["euro"].sum().unstack(fill_value=0.0).rename(columns={True: "Käufe", False: SHORT})
        total = g.sum(axis=1).sort_values()
        with col:
            st.markdown(f"**{title}**")
            if len(kinds) == 2:
                charts.show(charts.matrix(g.loc[total.index, ["Käufe", SHORT]], lambda v: say(v) if v else "–", total), f"by_{key}")
            else:
                charts.show(charts.bars(list(total.index), list(total), [f"{n}: {say(v)}" for n, v in total.items()], unit=" €", digits=0, room=0.35), f"by_{key}")
    st.caption("Alle Gewinne und Verluste zusammen, das Schlechteste oben. Rückblickend findet man immer etwas, das man besser weggelassen hätte. "
               "Ob es künftig wieder schlecht läuft, sagt das nicht.")


def page_learned() -> None:
    st.title("Was die KI gelernt hat")
    s, trust = about_ranking(chosen(), "summary.json"), load(LIVE / "trust.parquet")
    trust = load(OUT / "trust.parquet") if trust is None else trust
    if s is None or trust is None:
        need_plan()
    st.markdown("Der Bot startet mit elf Gruppen von Signalen, die die Finanzforschung schon lange kennt. Jedes Quartal prüft er, "
                "wie gut jedes Signal bisher wirklich war. Was funktioniert, zählt bis zu doppelt. Was versagt, wird abgeschaltet."
                + (f" Dazu kommt beim {chosen().name} die Gruppe „{SELLERS}“ mit einem festen Gewicht." if SELLERS in s["signals"]["Gesamt"] else ""))
    g = trust[trust["signal"] == ""]
    now = g[g["date"] == g["date"].max()].set_index("group")["trust"]
    st.subheader("Wie gut jede Gruppe vorhersagt")
    period = st.radio("Zeitraum", list(s["signals"]), horizontal=True, index=len(s["signals"]) - 1)
    q = pd.DataFrame(s["signals"][period]).T
    q = q[~q.index.str.startswith("Gesamt")].sort_values("ic", ascending=False)
    charts.show(charts.bars(list(q.index), list(q["ic"] * 100), [
        f"{n}: {WHAT[n]}<br>Sicherheit t = {t:.1f}" for n, t in q["t"].items()], digits=2), "ic")
    st.caption("Korrelation zwischen Vorhersage und späterer Rendite in Prozent: 100 wäre Hellsehen, 0 wäre Würfeln. An der Börse "
               "sind 1 bis 2 schon viel. Beim Überfahren steht die Sicherheit t, ab t = 2 ist Zufall unwahrscheinlich.")
    st.subheader("Wie viel Vertrauen jede Gruppe bekommt")
    h = g.pivot_table(index="group", columns="date", values="trust")
    h = h.loc[now.sort_values(ascending=False).index]
    charts.show(charts.heat(h, 2.0, 430, "%{y}, ab %{x|%m/%Y}: %{z:.2f}-fach<extra></extra>"), "trust")
    st.caption("0 = abgeschaltet, 1 = wie am Anfang, 2 = doppelt. Eine Spalte ist ein Quartal.")
    d = pd.DataFrame({"Bedeutung": [WHAT[x] for x in h.index], "Wirkt": ["1 bis 2 Wochen" if x in FAST else "Monate" for x in h.index],
                      "Vertrauen heute": now.loc[h.index].round(2)}, index=h.index)
    st.dataframe(d.rename_axis("Gruppe"), height="content", column_config={
        "Bedeutung": st.column_config.TextColumn(width="large"),
        "Vertrauen heute": st.column_config.NumberColumn(format="localized")})
    ki = paper.table("opinions", strategies.BOT.account)
    if ki["day"].nunique() >= 25:
        st.subheader("Hätte das Sprachmodell recht gehabt?")
        st.dataframe(shadow(ki).rename_axis("Note"), column_config={
            "Aktien": "Aktien", "danach": st.column_config.NumberColumn("Kurs 20 Tage danach, gegenüber allen", format="percent")})


def shadow(ki: pd.DataFrame) -> pd.DataFrame:
    """What happened after the language model's marks (it never influenced an order)."""
    rows = []
    for r in ki.itertuples():
        h = history(r.symbol)
        if h is None:
            continue
        k = h.index.searchsorted(pd.Timestamp(r.day))
        if k + 20 < len(h):
            rows.append((r.day, r.score, h["ac"].iloc[k + 20] / h["ao"].iloc[k] - 1))
    d = pd.DataFrame(rows, columns=["day", "Note", "ret"])
    d["ret"] -= d.groupby("day")["ret"].transform("mean")
    return d.groupby("Note")["ret"].agg(Aktien="size", danach="mean")


def page_sonnet() -> None:
    """The language model Claude Sonnet as a trader: seven replayed weeks, then its own paper account."""
    who = strategies.SONNET
    st.title("Sonnet handelt zum Vergleich")
    st.markdown("Das Sprachmodell Claude Sonnet sieht dieselbe Rangliste, dieselben Nachrichten und dieselben Kurse wie der Bot, "
                "entscheidet aber frei. Es startet wie die anderen mit 1.000 € Übungsgeld und zahlt dieselben Kosten.")
    value, played = result(who, "vergleich.parquet"), result(who, "vergleich.json")
    if value is not None and played is not None:
        first, last = value.index[1], value.index[-1]                  # the first row is the money before the first opening
        end = value.iloc[-1] / 1000 - 1
        st.subheader(f"Nachgespielt: {first:%d.%m.} bis {last:%d.%m.%Y}")
        order = sorted(value.columns, key=lambda x: -end[x])
        luck, called = played["luck"], {"S&P 500": "der S&P 500", "Bot": "der Bot", "Volles Risiko": "„Volles Risiko“"}
        st.markdown(f"Am besten schnitt **{called.get(order[0], order[0])}** ab ({euro(value[order[0]].iloc[-1])}), Sonnet kam auf "
                    f"**{euro(value['Sonnet'].iloc[-1])}**, ohne Handelskosten {money(luck['own'])}. Mit denselben Beträgen in zufällig gezogenen Aktien "
                    f"wären es ohne Handelskosten im Mittel {money(luck['mean'])} gewesen, meist zwischen {money(luck['low'])} und {money(luck['high'])}. "
                    f"{percent(1 - luck['better'], False, 0)} der Zufallsdepots waren besser als Sonnet. Sieben Wochen sagen aber fast nichts darüber, wer auf Dauer besser ist.")
        charts.show(charts.lines(value, {x: (COLOR[x], 2) for x in ("S&P 500", *(s.name for s in strategies.accounts() if s.name in value))}, 340), "sonnet")
        st.dataframe(pd.DataFrame([{"": x, "Konto am Ende": euro(value[x].iloc[-1]), "Ergebnis": percent(end[x]),
                                    "Größter Einbruch": percent(drop(value[x] / 1000)), "Orders": number(played["orders"][x]) if x in played["orders"] else "–"}
                                   for x in order]), hide_index=True, height="content", column_config={
            "": st.column_config.TextColumn(width=160),
            **{c: st.column_config.TextColumn(alignment="right", width=130) for c in ("Konto am Ende", "Ergebnis", "Größter Einbruch", "Orders")}})
        st.markdown("**Was Sonnet jede Woche entschieden hat**")
        st.dataframe(pd.DataFrame([{
            "day": pd.Timestamp(r["day"]), "own": r["own"], "index": r["index"], "why": r["why"],
            "what": ", ".join(f"{TICKER.get(x, x)} {percent(v, v < 0, 0)}".replace(" ", "\u00a0") for x, v in r["target"].items())}
            for r in played["rounds"]]),
            hide_index=True, height="content", row_height=106, column_config={
                "day": st.column_config.DateColumn("Eröffnung am", format="DD.MM.YYYY", width=95),
                "own": st.column_config.NumberColumn("Woche", format="percent", width=65), "index": st.column_config.NumberColumn("S&P 500", format="percent", width=65),
                "why": st.column_config.TextColumn("Begründung", width=430), "what": st.column_config.TextColumn("Depot (Anteil am Konto)", width=360)})
        st.caption("Sonnet sah jeden Montagmorgen nur, was bis dahin bekannt war, und entschied einmal pro Woche. Der Bot darf jeden Tag "
                   "umschichten. Sonnets Wissen endet im Oktober 2026, deshalb beginnt der Vergleich erst im November. Minus bedeutet Leerverkauf, ETF 3× ist der S&P-500-ETF mit dreifachem Hebel.")

    plan = load(LIVE / who.plan)
    if plan is None:
        return
    st.subheader("Eigenes Übungskonto mit echten Kursen")
    o = paper.open_orders(who.account)
    if len(o):
        st.markdown(f"**Orders für die Eröffnung am {day_name(plan['trade_day'])}.** {plain(plan['why'])}")
        called = company_names(who)
        o = o.assign(name=[called.get(x, x) for x in o["symbol"]], symbol=[TICKER.get(x, x) for x in o["symbol"]], euro=o["value"].abs())
        st.dataframe(o[["symbol", "name", "action", "euro", "reason"]], hide_index=True, height="content", row_height=66, column_config={
            "symbol": st.column_config.TextColumn("Kürzel", width=70), "name": st.column_config.TextColumn("Firma", width=170),
            "action": st.column_config.TextColumn("Was tun", width=120), "euro": st.column_config.NumberColumn("Betrag", format="euro", width=85),
            "reason": st.column_config.TextColumn("Warum", width=560)})
    holdings(who)
    st.caption("Sonnet entscheidet nicht von allein. Ohne neuen Auftrag bleibt sein Depot, wie es ist, und wird jeden Abend bewertet.")


@st.cache_data(show_spinner="Zähle, wie viele Texte es gibt ...", ttl=24 * 3600)
def _texts_to_load() -> dict[int, int]:
    return progress.expected()


def show_step(number_: int, s: progress.Step, waiting: str) -> None:
    """One step with its bar. `waiting`: what to say as long as nothing has happened."""
    if s.done >= s.total:
        state = ":green[**fertig**]"
    elif s.running:
        end = pd.Timestamp.now() + pd.Timedelta(hours=s.hours_left)
        state = f":blue[**läuft**], noch etwa **{progress.duration(s.hours_left)}** (bis {DAYS[end.day_of_week]}, {end:%d.%m., %H:%M} Uhr)"
    elif s.done:
        state = f":orange[**angehalten**], Rest etwa {progress.duration(s.hours_left)}"
    else:
        state = f"{waiting}, dauert etwa {progress.duration(s.hours_left)}"
    st.markdown(f"**{number_}. {s.name}** – {state}")
    st.progress(s.part, text=f"{number(s.done)} von {number(s.total)} Texten ({percent(s.part, False, 1)})")


ANALYST = config.DATA_DIR / "results" / "analyst"


def show_quality(rows: list[tuple[str, dict]]) -> None:
    """How well forecasts matched what happened afterwards: one line per (name, result)."""
    st.dataframe(pd.DataFrame([{"what": n, **{k: x[k] for k in ("ic", "t", "best", "worst")}} for n, x in rows]), hide_index=True, placeholder="–", column_config={
        "what": st.column_config.TextColumn("", width=300), "ic": st.column_config.NumberColumn("Zusammenhang", format="percent"),
        "t": st.column_config.NumberColumn("t-Wert", format="%.1f"), "best": st.column_config.NumberColumn("Bestes Fünftel danach", format="percent"),
        "worst": st.column_config.NumberColumn("Schlechtestes Fünftel danach", format="percent")})


def show_checks() -> None:
    """The stricter look at the learner, and the second version that runs along."""
    c = load(ANALYST / "checks.json")
    if c is None:
        return
    years = {k: f"{a} bis {b}" for k, (a, b) in c["spans"].items()}
    st.markdown("**Härtetest**")
    st.dataframe(pd.DataFrame([{"what": f"Fassung {r['version']}, Kauf {'zur Eröffnung' if r['bought'] == 'opening' else 'erst zum Schlusskurs'}",
                                "t": r["all"]["t"], **{k: r[k]["ic"] for k in years}} for r in c["rows"]]),
                 hide_index=True, placeholder="–", column_order=["what", "all", "t", "chosen_on", "confirmed_on"], column_config={
        "what": st.column_config.TextColumn("", width=260), "all": st.column_config.NumberColumn("Zusammenhang", format="percent"),
        "t": st.column_config.NumberColumn("t-Wert", format="%.1f"), "chosen_on": st.column_config.NumberColumn(f"nur {years['chosen_on']}", format="percent"),
        "confirmed_on": st.column_config.NumberColumn(f"nur {years['confirmed_on']}", format="percent")})
    one, two = (next(r["confirmed_on"]["ic"] or 0 for r in c["rows"] if r["version"] == v and r["bought"] == "opening") for v in (1, 2))
    st.caption("Kauf erst zum Schlusskurs: So viel bleibt übrig, wenn der Bot den ersten Handelstag verpasst. Fassung 2 nutzt zusätzlich die genauen Zahlen "
               f"aus den Tabellen. Ausgesucht wurde sie mit den Jahren {years['chosen_on']}. In den Jahren danach war sie "
               + ("besser. Fassung 1 zählt trotzdem weiter, bis die versteckten Jahre entscheiden." if two > one else "nicht besser, deshalb zählt weiter Fassung 1."))


def show_learning(unread: int) -> None:
    """What the learner has found so far in the learning years. As long as texts are `unread`, no verdict is final."""
    r = load(ANALYST / "status.json")
    if r is None:
        st.markdown("**3. Aus den Lernjahren lernen** – beginnt, sobald genug gelesen ist")
        return
    main, rule = r["horizons"][str(r["horizon"])], r["rule"]
    state = {"zu früh": ":blue[**lernt mit**], für ein Urteil noch zu früh", "bestanden": ":green[**bestanden**]",
             "nicht bestanden": ":red[**nicht bestanden**]"}[r["verdict"]]
    if unread and r["verdict"] != "zu früh":
        state = f"{state.replace('[**', '[**vorläufig ')}, {number(unread)} Texte sind noch nicht gelesen"
    st.markdown(f"**3. Aus den Lernjahren lernen** – {state}")
    st.progress(min(1.0, main["forecasts"] / rule["enough"]), text=f"{number(main['forecasts'])} von {number(rule['enough'])} Prognosen, die für ein Urteil nötig sind")
    with st.expander("Zwischenstand des Lernens"):
        if main["ic"] is None:
            st.markdown("Noch keine Prognosen.")
            return
        st.markdown(f"Stand {pd.Timestamp(r['made']):%d.%m., %H:%M} Uhr aus {number(r['used'])} Texten. Die Prognosen sagen die nächsten {r['horizon']} Börsentage voraus. "
                    f"**Bestanden** ist es mit mindestens {percent(rule['ic'], False)} Zusammenhang und einem t-Wert ab {number(rule['t'], 1)}. "
                    "Der t-Wert sagt, wie sicher es kein Zufall ist. Diese Regel stand fest, bevor das erste Ergebnis gerechnet war.")
        show_quality([("Der Lerner", main), ("Zum Vergleich: Antworten vertauscht", r["mixed_up"])])
        st.caption("Danach heißt: im Vergleich zu ähnlichen Aktien, ohne Handelskosten. Mit vertauschten Antworten darf nichts herauskommen.")
        show_checks()
        w = pd.Series(r["weights"]).sort_values(key=abs, ascending=False).head(10).sort_values(ascending=False)
        st.markdown("**Was für ihn gerade am meisten zählt**")
        charts.show(charts.bars(list(w.index), list(w * 100), [f"{k}: {number(v * 100, 1, True)}" for k, v in w.items()], digits=1), "learned_now")
        st.caption("Blau heißt: danach lief die Aktie eher besser, rot: eher schlechter.")


def show_gate() -> bool:
    """Does the analyst hold on releases of the learning years it was not judged on before? See press_exam. False if it
    does not: then the hidden years stay closed."""
    g = load(ANALYST / "gate.json")
    if g is None:
        st.markdown("**Frische Gegenprobe** – kommt von allein, sobald die Lernjahre gelesen sind")
        return True
    r = g["rows"][0]["fresh"]
    st.markdown("**Frische Gegenprobe** – " + (":green[**gehalten**]" if g["held"] else ":red[**nicht gehalten**], die versteckten Jahre bleiben zu"))
    st.caption(f"{number(g['releases'])} Meldungen, die bei der ersten Auswertung noch nicht gelesen waren. Zusammenhang {percent(r['even'])}, t-Wert {number(r['even_t'], 1)}. "
               f"Nötig waren 1,5 % und 2,5." + (f" Für die Prüfung zählt Fassung {g['main']}." if g["held"] else ""))
    return g["held"]


def show_exam() -> None:
    """The one test on the hidden years. Its rules were fixed before, see press_exam."""
    title, r = "**5. Die Prüfung mit 2022 bis 2026**", load(ANALYST / "hidden.json")
    if r is None:
        st.markdown(f"{title} – kommt von allein, sobald alles gelesen ist. Die Regeln stehen schon fest, gerechnet wird genau einmal.")
        return
    st.markdown(f"{title} – " + (":green[**bestanden**]" if r["verdict"] == "bestanden" else f":red[**{r['verdict']}**]"))
    rows, m, o = {(q["version"], q["bought"]): q for q in r["rows"]}, r["main"], 3 - r["main"]
    show_quality([("Alle Meldungen", rows[m, "opening"]["all"]), ("davon bis Januar 2025", rows[m, "opening"]["known"]),
                  ("davon ab Februar 2025", rows[m, "opening"]["clean"]), ("Alle, Kauf erst zum Schlusskurs", rows[m, "close"]["all"]),
                  (f"Alle, Fassung {o} zum Vergleich", rows[o, "opening"]["all"]), ("Antworten vertauscht", r["mixed_up"])])
    st.caption(f"Gerechnet am {pd.Timestamp(r['made']):%d.%m.%Y um %H:%M} Uhr. Bestanden ist es ab {percent(r['rule']['ic'], False)} Zusammenhang mit einem t-Wert ab {number(r['rule']['t'], 1)}. "
               "Was ab Februar 2025 geschah, kann das Sprachmodell nicht aus seinem Training kennen. Diese Zeile ist deshalb die ehrlichste.")
    if "bot" not in r:
        st.caption("Was der Bot damit verdient hätte, wird noch gerechnet.")
        return
    b, names = r["bot"], {"without": "Bot ohne Analyst", "with": "Bot mit Analyst", "mixed_up": "Bot mit vertauschten Prognosen", "index": "S&P 500"}
    st.dataframe(pd.DataFrame([{"what": n, **{q: b["runs"][k].get(q) for q in ("per_year", "loss", "cost")}} for k, n in names.items()]), hide_index=True, placeholder="–", column_config={
        "what": st.column_config.TextColumn("Was es dem Bot gebracht hätte", width=300), "per_year": st.column_config.NumberColumn("pro Jahr", format="percent"),
        "loss": st.column_config.NumberColumn("Größter Verlust", format="percent"), "cost": st.column_config.NumberColumn("Handelskosten pro Jahr", format="percent")})
    st.caption(f"Vom {pd.Timestamp(b['from']):%d.%m.%Y} bis {pd.Timestamp(b['to']):%d.%m.%Y} nach Kosten, im Mittel aus {b['times']} Rechnungen. "
               + (f"Nach den festen Regeln lohnt sich ein eigenes Übungskonto. Es heißt „{strategies.ANALYST.name}“ und ist ab dem nächsten Lauf dabei."
                  if r["worth_an_account"] else "Nach den festen Regeln lohnt sich kein eigenes Übungskonto."))


def show_record() -> None:
    """What the analyst wrote down before the opening, and what came of it. Runs only once the exam is passed, see runtime/record.py."""
    title, exam, r, d = "**6. Das Live-Protokoll**", load(ANALYST / "hidden.json"), load(ANALYST / "live.json"), load(ANALYST / "live.parquet")
    if exam is None or exam["verdict"] != "bestanden":
        st.markdown(f"{title} – " + ("startet nur, wenn er die Prüfung besteht. Dann schreibt er jede Prognose vor der Eröffnung auf, und 20 Börsentage später "
                                     "wird nachgesehen, ob sie stimmte." if exam is None else "bleibt aus, weil die Prüfung nicht bestanden ist."))
        return
    if r is None or d is None:
        st.markdown(f"{title} – beginnt mit dem nächsten Lauf des Bots.")
        return
    rule, full = r["rule"], r["full_months"]
    st.markdown(f"{title} – " + {
        "läuft": f":blue[**läuft**], erstes Urteil nach {rule['first']} vollen Monaten", "noch offen": f":orange[**noch offen**], letztes Urteil nach {rule['last']} vollen Monaten",
        "bestätigt": f":green[**bestätigt**] nach {r['after']} Monaten", "nicht bestätigt": f":red[**nicht bestätigt**] nach {r['after']} Monaten"}[r["verdict"]])
    if r["problem"]:
        st.warning(r["problem"], icon="⚠️")
    k = st.columns(4)
    k[0].metric("Aufgeschrieben", number(r["forecasts"]), help="Prognosen, die vor der Eröffnung ihres Tages feststanden. Nur sie zählen.")
    k[1].metric("Schon überprüft", number(r["judged"]), help="Bei ihnen sind die 20 Börsentage vorbei.")
    k[2].metric("Verpasst", number(r["too_late"]), help="Meldungen, die nicht oder erst nach der Eröffnung gelesen wurden, zum Beispiel weil der PC aus war.")
    k[3].metric("Volle Monate", f"{full} von {rule['first'] if full < rule['first'] else rule['last']}")
    if r["main"]["ic"] is not None:
        show_quality([(f"Fassung {exam['main']}, sie zählt", r["main"]), (f"Fassung {3 - exam['main']} zum Vergleich", r["other"])])
        if r["verdict"] in ("läuft", "noch offen"):
            st.caption("Nur ein Zwischenstand. In einzelnen Monaten ist fast alles Zufall.")
    st.caption(f"Bestätigt ist er ab {percent(rule['ic'], False)} Zusammenhang mit einem t-Wert ab {number(rule['t'], 1)}, gescheitert, wenn der Zusammenhang nach {rule['first']} Monaten "
               f"unter null liegt. Dazwischen läuft es bis zum letzten Urteil weiter. Diese Regel steht seit dem 25.12.2026 fest, vor dem Ergebnis der Prüfung.")
    if d.empty:
        return
    d = d[d["in_time"] == 1].sort_values(["day", "expected"], ascending=False)
    with st.expander(f"Die neuesten Prognosen ({number(min(len(d), 300))} von {number(len(d))})"):
        called, d = _names(), d.head(300)
        st.dataframe(pd.DataFrame({"day": pd.to_datetime(d["day"]), "symbol": d["symbol"], "name": [called.get(x, x) for x in d["symbol"]],
                                   "expected": d["expected"], "ret": d["ret"]}), hide_index=True, placeholder="noch offen", column_config={
            "day": st.column_config.DateColumn("Eröffnung am", format="DD.MM.YYYY", width=100), "symbol": st.column_config.TextColumn("Kürzel", width=70),
            "name": st.column_config.TextColumn("Firma", width=230), "expected": st.column_config.NumberColumn("Erwartet", format="percent", width=90),
            "ret": st.column_config.NumberColumn("Eingetroffen", format="percent", width=100)})
        st.caption("Beides für die 20 Börsentage ab der Eröffnung und im Vergleich zu ähnlichen Aktien. Eine einzelne Prognose liegt oft daneben, es zählt der Schnitt aus Tausenden.")


def show_trial(place: str) -> None:
    """Would it help to read the other notices of the companies as well? A small sample tells, see scripts/try_other_releases.py."""
    title, r, read = f"**{place}Kleine Stichprobe**", load(ANALYST / "other_releases.json"), load(config.DATA_DIR / "raw" / "press_other" / "answers.parquet")
    if r is not None:
        m = r["main"]
        st.markdown(f"{title} – mehr zu lesen " + (":green[**lohnt sich**]" if r["worth_reading_all"] else ":red[**lohnt sich nicht**]"))
        st.caption(f"Zusammenhang {percent(m['ic'])} mit einem t-Wert von {number(m['t'], 1)} aus {number(m['notices'])} Meldungen über Verträge, Übernahmen, Studien und Ähnliches. "
                   f"Verlangt waren {percent(r['rule']['ic'], False)} mit einem t-Wert ab {number(r['rule']['t'], 1)}. Mit vertauschten Antworten sind es {percent(r['mixed_up']['ic'])}.")
    elif not progress.running("other_releases.lock"):
        st.markdown(f"{title} – angehalten. Weiter geht es mit `python scripts/try_other_releases.py --read`")
    elif read is None:
        st.markdown(f"{title} – 6.000 andere Meldungen, etwa über Verträge, Übernahmen und Studien. Sie werden nach der Prüfung gelesen und zeigen, ob es sich lohnt, mehr zu lesen.")
    else:
        st.markdown(f"{title} – :blue[**liest**] andere Meldungen, etwa über Verträge, Übernahmen und Studien: {number(len(read))} von 6.000")


def something_left(learn: progress.Step) -> bool:
    """Is there anything the training still has to do?"""
    g, r = load(ANALYST / "gate.json"), load(ANALYST / "hidden.json")
    return learn.done < learn.total or g is None or (g["held"] and "bot" not in (r or {}))


def training_button(learn: progress.Step, hidden: progress.Step) -> None:
    """Start or stop the training. It goes on where it was."""
    if learn.running or hidden.running:
        asked = training.stopping()
        if st.button("Wird angehalten ..." if asked else "Training stoppen", icon=":material/stop_circle:", disabled=asked, key="training_stop"):
            with st.spinner("Speichere das Gelesene und halte an ..."):
                training.stop()
            st.rerun(scope="fragment")
        if asked:
            st.caption("Das Training hört auf, sobald der laufende Schritt fertig ist. Während es gerade lernt, kann das etwas dauern.")
    elif something_left(learn):
        if st.button("Training starten", icon=":material/play_circle:", type="primary", key="training_start"):
            with st.spinner("Starte das Training ..."):
                problem = training.start()
            if problem is None:
                st.rerun(scope="fragment")
            st.error(f"Das Training ist nicht gestartet: {problem}")


@st.fragment(run_every=30)
def training_now() -> None:
    load_, years, (learn, hidden) = progress.steps(_texts_to_load())
    training_button(learn, hidden)
    show_step(1, load_, "noch nicht gestartet")
    if load_.running and load_.last:
        st.caption(f"Zuletzt gespeichert um {load_.last:%H:%M} Uhr, Tempo {number(load_.per_hour)} Texte pro Stunde. Gespeichert wird in "
                   "Paketen von bis zu 1.000 Texten, deshalb springt der Balken alle paar Minuten weiter.")
    elif load_.done < load_.total:
        st.warning("Der Abruf läuft gerade nicht. So geht er im Ordner `tradingbot` weiter: `.venv\\Scripts\\python.exe scripts\\fetch_press_releases.py`")
    show_step(2, learn, "noch nicht gestartet")
    if learn.note:
        st.info(learn.note)
    show_learning(max(0, learn.total - learn.done))
    if held := show_gate():
        show_step(4, hidden, "startet nach der Gegenprobe von allein")
        if hidden.note:
            st.info(hidden.note)
        show_exam()
        show_record()
    show_trial("7. " if held else "")
    with st.expander("Geladene Texte nach Jahr"):
        d = years.sort_values("year").assign(part=lambda x: (x["done"] / x["total"]).clip(upper=1), year=lambda x: x["year"].astype(str))
        st.dataframe(d[["year", "part", "done", "total"]], hide_index=True, height="content", column_config={
            "year": st.column_config.TextColumn("Jahr", width=70),
            "part": st.column_config.ProgressColumn("Fortschritt", format="percent", min_value=0, max_value=1, width=260),
            "done": st.column_config.NumberColumn("geladen", width=90), "total": st.column_config.NumberColumn("insgesamt", width=90)})


def page_training() -> None:
    """How far the bot is on its way to become its own analyst."""
    st.title("Training des Analysten")
    st.markdown("Der Bot soll Pressemitteilungen selbst verstehen. Er lernt mit den Jahren **2012 bis 2021**. Die Jahre **2022 bis 2026** "
                "sind die Prüfung, ihre Regeln stehen schon fest. Alles läuft von allein nacheinander. Die Seite aktualisiert sich alle 30 Sekunden.")
    training_now()
    st.caption("Die Zeiten für das Lesen sind geschätzt: rund 1,7 Sekunden pro Text, gemessen auf diesem PC. "
               "Sobald das Lesen läuft, rechnet die Seite mit dem echten Tempo. Bei Spielen und während der täglichen Läufe des Bots macht das Lesen Pause, diese Zeit kommt dazu.")


# ------------------------------------------------------------------- app ----

st.set_page_config(page_title="Trading-Bot", page_icon="📈", layout="wide")
strategies.update()                                # the exam of the analyst may have ended while the dashboard was running
page = st.navigation([
    st.Page(page_today, title="Heute", icon=":material/today:", default=True),
    st.Page(page_account, title="Depot", icon=":material/account_balance_wallet:", url_path="depot"),
    st.Page(page_company, title="Aktien und Gründe", icon=":material/query_stats:", url_path="aktien"),
    st.Page(page_news, title="Nachrichten", icon=":material/newspaper:", url_path="nachrichten"),
    st.Page(page_links, title="Einflussnetz", icon=":material/hub:", url_path="netz"),
    st.Page(page_result, title="Ergebnis", icon=":material/monitoring:", url_path="ergebnis"),
    st.Page(page_review, title="Rückblick", icon=":material/history:", url_path="rueckblick"),
    st.Page(page_losses, title="Verluste", icon=":material/trending_down:", url_path="verluste"),
    st.Page(page_sonnet, title="Sonnet im Vergleich", icon=":material/compare_arrows:", url_path="sonnet"),
    st.Page(page_learned, title="Was die KI gelernt hat", icon=":material/school:", url_path="gelernt"),
    st.Page(page_training, title="Training", icon=":material/hourglass_top:", url_path="training")])
st.sidebar.radio("Strategie", [s.name for s in strategies.ALL], captions=[IDEA[s.name] for s in strategies.ALL], key="strategy")
for key, default in (("span", EVERY), ("stake", 1000), ("monthly", 100)):         # stays the same when the page changes
    st.session_state[key] = st.session_state.get(key, default)
page.run()

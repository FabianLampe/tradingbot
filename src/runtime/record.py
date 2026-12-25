"""The live record of the own analyst: every forecast is written down before the opening and judged 20 trading days later.

The past can flatter: the language model may remember it, and the rules were developed on it. What is written down before
it happens cannot. This runs inside the daily runs of the bot (scripts/read_new_releases.py), but only after the analyst has
passed its one exam (src/model/press_exam.py). Rules, fixed on 2026-12-25 before the result of the exam was known:

  reads      every press release with quarterly results of a share the bot could trade that day
  forecasts  both versions, calculated exactly like in the exam. The learner goes on learning: from a release once its 20
             trading days are over.
  counts     only what was written down before the opening of its decision day. A forecast that is there never changes.
  measures   rank correlation with the return of the next 20 trading days, bought at the opening. Every release counts the
             same. The version that counted in the exam counts here.
  verdict    after FIRST_LOOK full months: confirmed from LEAST_IC with a t-value of LEAST_T on, failed if it is below zero,
             otherwise still open. After LAST_LOOK months for the last time: confirmed or not confirmed.

What this can tell, estimated from the learning years: an analyst as good as in those is confirmed in 8 of 10 cases after
12 months and in 19 of 20 after 24. One that is half as good only in 4 and 5 of 10, one that can do nothing in 1 of 20.

The account "Bot mit Analyst" (config/analyst.yaml) follows the same forecasts, those that came too late included.
"""
from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd

import config
from src.data import calendar, press_releases, sec_events, us_universe
from src.explain import analyst, press_figures, press_reader
from src.explain.progress import HIDDEN, LEARN
from src.model import press_exam, press_model as pm
from src.model.press_model import HORIZON, LEAST_IC
from src.storage import db

FILE = config.JOURNAL_DIR / "analyst.sqlite"
STATUS = pm.OUT / "live.json"                      # for the dashboard
SINCE = pd.Timestamp("2026-12-22")                 # the list of releases for the exam ends here
LEAST_T, FIRST_LOOK, LAST_LOOK = 2.0, 12, 24
READING, BEFORE = 25, 15                           # minutes: longest reading of a run, and when it has to end before the opening
SCHEMA = """
CREATE TABLE IF NOT EXISTS releases (accession_no TEXT PRIMARY KEY, symbol TEXT, known_at TEXT, read_at TEXT, version INTEGER, ok INTEGER,
                                     answers TEXT, figures TEXT);
CREATE TABLE IF NOT EXISTS forecasts (accession_no TEXT PRIMARY KEY, symbol TEXT, day TEXT, made_at TEXT, in_time INTEGER, main INTEGER,
                                      forecast_1 REAL, forecast_2 REAL, expected REAL);
"""


def on() -> bool:
    """Only after the exam is passed. The runs of the bot never fail because of this file."""
    try:
        return (press_exam.load(press_exam.RESULT) or {}).get("verdict") == "bestanden"
    except (OSError, ValueError):
        return False


@contextmanager
def _connect():
    con = sqlite3.connect(str(FILE))
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def table(name: str) -> pd.DataFrame:
    """"releases" or "forecasts"."""
    with _connect() as c:
        return pd.read_sql_query(f"SELECT * FROM {name}", c)


def _keep(name: str, rows: list[dict]) -> None:
    """Adds rows. What is there already stays as it is."""
    if rows:
        with _connect() as c:
            c.executemany(f"INSERT OR IGNORE INTO {name} ({', '.join(rows[0])}) VALUES ({', '.join(':' + k for k in rows[0])})", rows)


def opening(day) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(calendar.NY) + pd.Timedelta(hours=9, minutes=30)


# -------------------------------------------------------------- reading ----

class Blocked(RuntimeError):
    """The SEC does not answer for ten minutes."""


class Hurry(press_releases.Pace):
    """Gives up where the loader would wait for ten minutes: the opening does not wait."""

    def rest(self, seconds: float) -> None:
        raise Blocked("Die SEC lässt gerade keine Abfragen zu")


def text_of(accession: str, ciks: list[str], pace: press_releases.Pace) -> str | None:
    """The press release, "" if there is none, None if the SEC could not be reached. A company may report under several
    numbers, for example after it got a holding on top: only the right one finds the filing."""
    missed = False
    for cik in ciks:
        got = press_releases.fetch(cik, accession, pace)
        if got and got[1]:
            return got[1]
        missed |= got is None
    return None if missed else ""


def read(new: pd.DataFrame, until: pd.Timestamp, log=print) -> str:
    """Let the language model read these releases (accession_no, symbol, known_at), the first ones first. Every answer is
    stored at once. Returns what went wrong, empty if nothing did."""
    if new.empty:
        return ""
    if not analyst.available():
        return "Das Sprachmodell (Ollama) antwortet nicht"
    reg, pace, n, problem = us_universe.registry(), Hurry(), 0, ""
    ciks = pd.read_csv(sec_events.CIK_FILE, dtype=str).groupby("symbol", sort=False)["cik"].agg(list)
    new = new[new["symbol"].isin(ciks.index)]
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(new), 8):
            if pd.Timestamp.now(tz=calendar.NY) >= until:
                problem = f"Die Zeit reichte nur für {n} von {len(new)} neuen Meldungen"
                break
            part = new.iloc[i:i + 8]
            try:
                got = list(pool.map(lambda x: text_of(*x, pace), zip(part["accession_no"], part["symbol"].map(ciks))))
            except Blocked as e:
                problem = str(e)
                break
            for x, raw in zip(part.itertuples(), got):
                age = pd.Timestamp.now(tz="UTC") - x.known_at
                if raw is None or not raw and age < pd.Timedelta(days=1):      # not there yet: tried again with the next run
                    continue
                same = reg[reg["cik"] == reg.at[x.symbol, "cik"]]
                text = press_reader.prepare(raw, list(same["name"]), list(same.index), x.known_at.year)
                a = press_reader.read(text) if len(text) > 200 else {"results": False}
                if a is None and not analyst.available():
                    problem = "Das Sprachmodell (Ollama) antwortet nicht mehr"
                    break
                _keep("releases", [{"accession_no": x.accession_no, "symbol": x.symbol, "known_at": x.known_at.isoformat(),
                                    "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "version": press_reader.VERSION, "ok": int(a is not None),
                                    "answers": json.dumps(a or {}), "figures": json.dumps(press_figures.figures(raw))}])
                n += 1
            if problem:
                break
    analyst.unload()                                       # the ranking needs the graphics card
    log(f"  Eigener Analyst: {n} von {len(new)} neuen Pressemitteilungen gelesen")
    return problem


def said() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All questionnaires filled in so far, those of the exam and the live ones, and the press_figures of the live ones."""
    old, live = pm.answers([*LEARN, *HIDDEN]).drop(columns=["known_at", "cik"], errors="ignore"), table("releases")
    live = live[(live["ok"] == 1) & (live["version"] == press_reader.VERSION)]
    new, figures = (pd.DataFrame([json.loads(v) for v in live[k]], index=live.index).assign(accession_no=live["accession_no"]) for k in ("answers", "figures"))
    return pd.concat([old, new], ignore_index=True).drop_duplicates("accession_no"), figures.reindex(columns=press_figures.COLUMNS)


# ---------------------------------------------------------- forecasting ----

def forecast(p: pm.Prices, known: pd.DataFrame, answers: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """All releases that were read, with what happened and both forecasts, calculated like in press_exam.run(). Releases
    whose 20 days are not over yet have a forecast, but no outcome. `live`: figures of the releases the exam did not have."""
    d = pm.happened(p, known).merge(answers, on="accession_no").sort_values(["t", "accession_no"]).reset_index(drop=True)
    d = d.merge(pm.happened_late(p, known), on="accession_no", how="left")
    first = pm.learn(pm.features(d).to_numpy(), d["t"].to_numpy(), d[f"y_{HORIZON}"].to_numpy(), HORIZON, pm.FEATURES).forecast
    old = press_figures.of(d.loc[~d["accession_no"].isin(live["accession_no"]), "accession_no"], [*LEARN, *HIDDEN])
    figures = old if live.empty else pd.concat([old, live], ignore_index=True)
    return d.assign(forecast_1=first, forecast_2=pm.second(d, first, figures))


def write(d: pd.DataFrame, own: set[str], main: int, swing: np.ndarray, now: pd.Timestamp) -> int:
    """Puts the new forecasts for the releases in `own` into the record. `swing`: usual swing of the share over HORIZON days
    per row of `d`. Returns how many were in time."""
    points = press_exam.in_swings(d, main)
    k = d["accession_no"].isin(own) & np.isfinite(d["forecast_1"]) & np.isfinite(points)
    k &= ~d["accession_no"].isin(table("forecasts")["accession_no"])
    rows = [{"accession_no": x.accession_no, "symbol": x.symbol, "day": str(x.day.date()), "made_at": now.isoformat(timespec="seconds"),
             "in_time": int(now < opening(x.day)), "main": main, "forecast_1": float(x.forecast_1), "forecast_2": float(x.forecast_2), "expected": float(e)}
            for x, e in zip(d[k].itertuples(), (points * swing)[k])]
    _keep("forecasts", rows)
    return sum(r["in_time"] for r in rows)


# -------------------------------------------------------------- judging ----

def over(month: pd.Period, days: pd.DatetimeIndex) -> bool:
    """Are the HORIZON days after the last trading day of this month over? The last entry of `days` is still to come."""
    last = calendar.trading_days(month.start_time.normalize(), month.end_time.normalize())[-1]
    return last <= days[-1] and days.get_loc(last) + HORIZON <= len(days) - 2


def verdict(months: pd.DataFrame) -> dict:
    """`months`: number of releases and rank correlation of every full month, see press_exam.by_month()."""
    for look in (FIRST_LOOK, LAST_LOOK):
        if len(months) < look:
            break
        k = months.iloc[:look]
        mean, t = press_exam.even(k["ic"], k["n"])
        if mean >= LEAST_IC and t >= LEAST_T:
            return {"verdict": "bestätigt", "after": look, "ic": mean, "t": t}
        if look == LAST_LOOK or mean < 0:
            return {"verdict": "nicht bestätigt", "after": look, "ic": mean, "t": t}
    return {"verdict": "läuft" if len(months) < FIRST_LOOK else "noch offen", "after": None}


def _measure(w: pd.DataFrame, f: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Quality of the forecasts `f`, over all and month by month. Empty as long as no month has enough of them."""
    known = np.isfinite(w[f"y_{HORIZON}"].to_numpy(float)) & np.isfinite(f)
    m = press_exam.by_month(w["day"][known], f[known], w[f"y_{HORIZON}"].to_numpy()[known]) if known.any() else pd.DataFrame()
    if m.empty:
        return dict.fromkeys(("ic", "t", "best", "worst")), pd.DataFrame({"n": [], "ic": []})
    mean, t = press_exam.even(m["ic"], m["n"])
    r = pm.judge(w[known], f[known], HORIZON)
    return {"ic": mean, "t": t if len(m) > 1 else None, "best": r["best"], "worst": r["worst"]}, m


def judge(d: pd.DataFrame, written: pd.DataFrame, known: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """How good the forecasts were that were written down in time. `d`: all releases with what happened (see forecast()),
    `known`: all releases that could have been read. Those of the coming day may still be read, so they are not missed yet."""
    w = written[written["in_time"] == 1].merge(d[["accession_no", f"y_{HORIZON}", f"ret_{HORIZON}"]], on="accession_no", how="left")
    w["day"] = pd.to_datetime(w["day"])
    out: dict = {"forecasts": int(len(w)), "since": str(w["day"].min().date()) if len(w) else None,
                 "judged": int(w[f"y_{HORIZON}"].notna().sum()), "rule": {"ic": LEAST_IC, "t": LEAST_T, "first": FIRST_LOOK, "last": LAST_LOOK}}
    all_ = known[(known["day"] >= w["day"].min()) & (known["day"] < days[-1])] if len(w) else known.head(0)
    out["too_late"] = int(len(all_) - all_["accession_no"].isin(w["accession_no"]).sum())
    one, two, first = w["forecast_1"].to_numpy(float), w["forecast_2"].to_numpy(float), (w["main"] == 1).to_numpy()
    out["main"], m = _measure(w, np.where(first, one, two))
    out["other"], _ = _measure(w, np.where(first, two, one))
    full = m[[over(x, days) for x in m.index]]
    out |= {"months": [{"month": str(x), "n": int(n), "ic": float(ic), "full": x in full.index} for x, n, ic in zip(m.index, m["n"], m["ic"])],
            "full_months": int(len(full)), **verdict(full)}
    return out


def same_as_in_the_exam(d: pd.DataFrame) -> float:
    """Rank correlation of today's forecasts for the releases of the exam with those of the exam. Below 0.99 something is
    calculated differently now, or old prices were changed."""
    old = pd.read_parquet(press_exam.FORECASTS, columns=["accession_no", "forecast_1"])
    k = d[["accession_no", "forecast_1"]].merge(old, on="accession_no").dropna()
    return float(k["forecast_1_x"].corr(k["forecast_1_y"], method="spearman"))


# ------------------------------------------------------ the step of a run ----

def step(log=print) -> dict:
    """Read what was published since the last run, forecast, write it down, judge what is over. The orders of all accounts
    wait for this, so it ends in time before the opening."""
    from src.runtime import reading
    main = press_exam.load(press_exam.RESULT)["main"]
    p = pm.prices(None)
    known = pm.decided(p.m, p.ok)
    now, until = pd.Timestamp.now(tz=calendar.NY), opening(calendar.next_open())
    answers = pm.answers(HIDDEN)["accession_no"]
    new = known[(known["day"] >= SINCE) & ~known["accession_no"].isin({*answers, *table("releases")["accession_no"]})]
    new = new.assign(adv=p.m.adv[new["t"], new["j"]]).sort_values(["day", "adv"], ascending=False)
    if len(new) and until - now > pd.Timedelta(hours=3) and reading.game():
        problem = ""
        log("  Eigener Analyst: Es läuft ein Spiel, gelesen wird beim nächsten Lauf")
    else:
        problem = read(new, min(now + pd.Timedelta(minutes=READING), until - pd.Timedelta(minutes=BEFORE)), log)
    answers, live = said()
    d = forecast(p, known, answers, live)
    column = {s: i for i, s in enumerate(p.m.ids)}
    swing = p.ivol[d["t"], d["symbol"].map(column)] * np.sqrt(HORIZON)
    n = write(d, set(live["accession_no"]), main, swing, pd.Timestamp.now(tz=calendar.NY))
    r = {"made": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "problem": problem, "same_as_in_the_exam": same_as_in_the_exam(d),
         **judge(d, table("forecasts"), known, p.m.days)}
    if r["same_as_in_the_exam"] < 0.99:
        r["problem"] = problem or "Die Prognosen für die Prüfungsjahre kommen heute anders heraus als in der Prüfung"
    pm.OUT.mkdir(parents=True, exist_ok=True)
    db.save(table("forecasts").merge(d[["accession_no", f"ret_{HORIZON}"]].rename(columns={f"ret_{HORIZON}": "ret"}), on="accession_no", how="left"),
            STATUS.with_suffix(".parquet"))
    db.save_text(json.dumps(r, ensure_ascii=False, indent=1), STATUS)
    log(f"  Eigener Analyst: {n} neue Prognosen rechtzeitig vor der Eröffnung" + (f". {r['problem']}" if r["problem"] else ""))
    return r


def status() -> dict | None:
    return press_exam.load(STATUS)


# ------------------------------------------------------- for the account ----

def forecasts() -> pd.DataFrame:
    """Every forecast there is, those of the exam and the recorded ones: symbol, day and points in units of the usual swing."""
    main = press_exam.load(press_exam.RESULT)["main"]
    columns = ["symbol", "day", "forecast_1", "forecast_2"]
    live = table("forecasts")
    d = pd.read_parquet(press_exam.FORECASTS, columns=columns)
    if len(live):
        d = pd.concat([d, live.assign(day=pd.to_datetime(live["day"])).sort_values("day", kind="stable")[columns]], ignore_index=True)
    return d.assign(points=press_exam.in_swings(d, main))[["symbol", "day", "points"]]


def grid(f: pd.DataFrame, m) -> np.ndarray:
    """What comes on top of the scores of the bot, [day, company]. The same rule as in the exam, see press_exam.add_to()."""
    column = {s: i for i, s in enumerate(m.ids)}
    t = m.days.get_indexer(f["day"])
    k = (t >= 0) & f["symbol"].isin(column).to_numpy()
    return press_exam.add_to(np.zeros(m.shape, np.float32), t[k], f.loc[k, "symbol"].map(column).to_numpy(int), f.loc[k, "points"].to_numpy(float))


def latest(f: pd.DataFrame, x, t: int) -> pd.DataFrame:
    """For the reasons on the screen, one row per company with a forecast that still counts on day `t`: what the analyst
    expects within HORIZON days and how many trading days ago that was."""
    column = {s: i for i, s in enumerate(x.m.ids)}
    d = f.assign(t=x.m.days.get_indexer(f["day"]))
    d = d[(d["t"] > t - HORIZON) & (d["t"] >= 0) & (d["t"] <= t) & d["symbol"].isin(column) & np.isfinite(d["points"])]
    d = d.sort_values("t", kind="stable").drop_duplicates("symbol", keep="last").set_index("symbol")
    swing = x.ivol[t, d.index.map(column).to_numpy(int)] * np.sqrt(HORIZON) if len(d) else np.zeros(0)
    return pd.DataFrame({"analyst": d["points"] * swing, "analyst_age": (t - d["t"]).astype(float)}, index=d.index)

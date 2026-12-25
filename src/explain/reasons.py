"""Explains in plain German why a share is ranked high or low.

The ranking is a sum of about a dozen groups of signals. Each contributes a known number,
so the explanation is not a guess about a black box but the calculation itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.german import percent
from src.model.ranking import ANALYST, CLIP, FAST_REACH, SELLERS, SLOW_RATE, Ranking, speed
from src.portfolio import hold
from src.portfolio.builder import HORIZON, SMALLEST_BET

WHAT = {
    "Trend": "läuft seit Monaten besser oder schlechter als der Markt",
    "Quartalszahlen": "Reaktion auf die letzten Zahlen und Gewinnüberraschung",
    "Nachrichten": "Ton der Schlagzeilen, Analysten, Insiderkäufe, gelernte Wirkung ähnlicher Meldungen",
    "Nachbarn": "was gerade bei verbundenen Firmen passiert",
    "Umkehr": "kurzfristige Übertreibung ohne Nachricht",
    "Qualität": "Ertragskraft und saubere Bilanz im Vergleich zur Branche",
    "Bewertung": "günstig oder teuer im Vergleich zur Branche",
    "Ruhe": "ruhige Aktien werden unterschätzt, wilde überschätzt",
    "Substanz": "Gewinn, Kassenzufluss und Schulden",
    "Verwässerung": "neue Aktien ausgegeben oder zurückgekauft, Alter der Firma",
    "Saison & Umsatz": "gleicher Monat in früheren Jahren, ungewöhnlicher Handel",
    SELLERS: "wie viele Anleger mit Leerverkäufen gegen die Firma wetten",
    ANALYST: "was er nach dem Lesen der letzten Pressemitteilung erwartet",
}


FACTS = ("off_high", "res_5", "earn_age", "ear", "surprise", "tone_21", "tone_change", "n_upgrade", "n_target_up", "n_downgrade",
         "n_target_down", "ins_buy", "peer_ret_21", "q_roe", "q_gross", "val_fcf", "s_profit", "s_cash", "issuance", "age", "short_part", "short_days")  # read by facts()


def contributions(r: Ranking, t: int, horizon: int = 40) -> dict[str, np.ndarray]:
    """Points per group and company on row `t`; 1 point = one standard deviation of the total."""
    raw = {g: np.nan_to_num(v[t]) * (1.0 if g == ANALYST else SLOW_RATE * horizon if speed(g) == "slow" else FAST_REACH)
           for g, v in r.parts.items()}
    total = SLOW_RATE * horizon * np.clip(r.slow[t], -CLIP, CLIP) + FAST_REACH * np.clip(r.fast[t], -CLIP, CLIP)
    if r.extra is not None:
        total = total + r.extra[t]
    unit = float(np.nanstd(total)) or 1.0
    return {g: v / unit for g, v in raw.items()}


def _pct(v: float, digits: int = 0) -> str:
    return f"{v * 100:+.{digits}f} %".replace(".", ",")


def _count(n: float, one: str, many: str) -> str:
    n = int(round(n))
    return f"{n} {one if n == 1 else many}"


def facts(x, t, j=None) -> pd.DataFrame:
    """The numbers behind the explanation: one row per company on day `t`, or per pair of `t` and company `j`."""
    m, f = x.m, x.feats
    j = np.arange(len(m.ids)) if j is None else np.asarray(j)
    t = np.broadcast_to(t, j.shape)
    c = pd.DataFrame(m.ac).ffill(limit=5).to_numpy(np.float32)
    back = lambda n: c[t - 1, j] / c[np.maximum(t - 1 - n, 0), j] - 1
    at = lambda k: f[k][t, j]
    age = at("earn_age")
    return pd.DataFrame({
        "price": m.px[t - 1, j], "day_1": back(1), "day_5": back(5), "day_21": back(21), "year": back(252),
        "off_high": at("off_high"), "own_5": at("res_5"), "vol": x.ivol[t, j], "adv": m.adv[t, j], "beta": x.beta[t, j],
        "earn_age": age, "reaction": at("ear") / np.maximum(0.5 ** (age / 30), 1e-3), "surprise": at("surprise"),
        "tone": at("tone_21"), "tone_change": at("tone_change"),
        "up": at("n_upgrade") + at("n_target_up"), "down": at("n_downgrade") + at("n_target_down"),
        "insiders": np.expm1(at("ins_buy")), "peers_21": at("peer_ret_21"), "roe": at("q_roe"),
        "gross": at("q_gross"), "fcf": at("val_fcf"), "profit": at("s_profit"), "cash": at("s_cash"),
        "issued": at("issuance"), "age": at("age"), "sold_short": at("short_part"), "cover": at("short_days")}, index=np.array(m.ids)[j])


def phrase(g: str, up: bool, v: pd.Series, friends: list[str]) -> str:
    ok = lambda k: np.isfinite(v.get(k, np.nan))
    if g == "Trend":
        if ok("year"):
            return f"Kurs {_pct(v.year)} in einem Jahr" + (f", {abs(v.off_high) * 100:.0f} % unter dem Hoch"
                                                          if ok("off_high") else "")
        return "starker Trend" if up else "schwacher Trend"
    if g == "Quartalszahlen":
        if ok("earn_age") and v.earn_age < 63 and ok("reaction") and (v.reaction > 0) == up:
            return f"Kurs nach den letzten Zahlen {_pct(v.reaction, 1)} gegenüber der Branche"
        return "Gewinn wächst stärker als in der Branche" if up else "Gewinn entwickelt sich schlechter als in der Branche"
    if g == "Nachrichten":
        if up and v.up > v.down:
            return f"Analysten zuversichtlicher ({_count(v.up, 'Anhebung', 'Anhebungen')} in zwei Wochen)"
        if not up and v.down > v.up:
            return f"Analysten skeptischer ({_count(v.down, 'Senkung', 'Senkungen')} in zwei Wochen)"
        if up and v.insiders >= 1:
            return f"{_count(v.insiders, 'Insider kauft', 'Insider kaufen')} eigene Aktien"
        return "Nachrichten freundlicher als üblich" if up else "Nachrichten schlechter als üblich"
    if g == "Nachbarn":
        who = f" ({', '.join(friends)})" if friends else ""
        if ok("peers_21") and (v.peers_21 > 0) == up:
            return f"verbundene Firmen{who} {_pct(v.peers_21, 1)} im letzten Monat"
        return f"gute Signale bei verbundenen Firmen{who}" if up else f"schlechte Signale bei verbundenen Firmen{who}"
    if g == "Umkehr":
        if ok("own_5") and (v.own_5 < 0) == up and abs(v.own_5) > 0.01:
            return f"in 5 Tagen {_pct(v.own_5, 1)} gegenüber Markt und Branche, Gegenbewegung wahrscheinlich"
        return "zuletzt zu stark gefallen" if up else "zuletzt zu stark gestiegen"
    if g == ANALYST:
        text = f"Analyst: Pressemitteilung {'gut' if up else 'schlecht'}"
        if ok("analyst") and (v["analyst"] > 0) == up:
            when = "von heute" if v["analyst_age"] < 1 else f"vor {_count(v['analyst_age'], 'Börsentag', 'Börsentagen')}"
            text += f" ({when}, {_pct(v['analyst'], 1)} in einem Monat erwartet)"
        return text
    if g == SELLERS:
        part = f"{percent(v.sold_short, False)} der Aktien leerverkauft" if ok("sold_short") else ""
        if not up and ok("cover") and v.cover >= 2:
            part += f"{', ' if part else ''}Rückkauf würde {v.cover:.0f} Tage dauern"
        return f"{'wenige' if up else 'viele'} wetten gegen die Firma" + (f" ({part})" if part else "")
    return {
        ("Qualität", True): "verdient mehr als die Branche", ("Qualität", False): "verdient weniger als die Branche",
        ("Bewertung", True): "günstig im Vergleich zur Branche", ("Bewertung", False): "teuer im Vergleich zur Branche",
        ("Ruhe", True): f"ruhiger Kurs (eigene Schwankung {v.vol * 100:.1f} % am Tag)".replace(".", ","),
        ("Ruhe", False): f"unruhiger Kurs (eigene Schwankung {v.vol * 100:.1f} % am Tag)".replace(".", ","),
        ("Substanz", True): "macht Gewinn und nimmt Geld ein",
        ("Substanz", False): "schwache Ertrags- und Kassenlage",
        ("Verwässerung", True): "gibt kaum neue Aktien aus", ("Verwässerung", False): "gibt viele neue Aktien aus oder ist jung an der Börse",
        ("Saison & Umsatz", True): "um diese Jahreszeit meist stark", ("Saison & Umsatz", False): "um diese Jahreszeit meist schwach",
    }[(g, up)]


def bet(part: float, gain: float, risk: float) -> str:
    """Why a big bet is as big as it is. `gain` and `risk` (a variance) as in builder.outlook."""
    return (f"{min(part, 1.0) * 100:.0f} % des Kontos: erwartet {_pct(gain, 1)} in {HORIZON} Börsentagen, "
            f"üblich sind Schwankungen von ±{np.sqrt(risk) * 100:.0f} %")


def bet_ended(stake: float) -> str:
    """Why a bet ends although the share still ranks well. `stake` = part of the account it would deserve today."""
    return "erwarteter Gewinn ist für das Risiko zu klein geworden" if stake < SMALLEST_BET else \
        "Geld wird für noch besser bewertete Aktien gebraucht"


def too_crowded(part: float) -> str:
    """Why a short sale ends or never begins although the share ranks badly. `part` of the shares sold short by all investors."""
    return f"schon {percent(part, False, 0)} der Aktien sind leerverkauft, das Leihen ist dann teuer oder gar nicht möglich"


def bad_news(code: int, v: pd.Series, headline: str = "") -> str:
    """The bad news behind the sale of a share held for the long run (codes in src/portfolio/hold.py). `v`: see facts()."""
    text = [t for c, t in ((hold.DOWNGRADE, "Analysten stufen die Aktie ab"), (hold.OUTLOOK, "Prognose gesenkt"),
                           (hold.SLUMP, f"Kurs nach den Quartalszahlen {_pct(v['reaction'], 1)} gegenüber der Branche")) if code & c]
    if code & hold.GLOOM:
        n = _count(v["down"], "Senkung", "Senkungen") if v["down"] > v["up"] and not code & hold.DOWNGRADE else ""
        text.append(f"Nachrichten insgesamt unter den schlechtesten {percent(hold.GLOOMY, False, 0)} aller Firmen"
                    + (f" ({n} durch Analysten in zwei Wochen)" if n else ""))
    return f"Schlechte Nachricht: {', '.join(text)}" + (f": „{headline}“" if headline else "")


def explain(points: pd.Series, v: pd.Series, friends: list[str], long: bool, n: int = 3) -> str:
    """The strongest arguments for buying (long=True) or selling short, in one line."""
    s = points.sort_values(ascending=not long)
    s = s[s > 0.15] if long else s[s < -0.15]
    return "; ".join(phrase(g, long, v, friends) for g in s.index[:n]) or "viele kleine Gründe, keiner sticht heraus"

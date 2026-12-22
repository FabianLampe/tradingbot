"""What finance research already knew before our test period began.

With a signal this weak, a model that starts from zero mostly learns the noise
of the last few years. This one starts from effects that were documented before
2012-2014, each with the sign the literature gives it. Data only decide how much
each effect still counts (see ranking.py), never its direction.

Signs and groups were written down before looking at the combined result and are
not tuned. Every group starts with the same say, however many features it contains.
"""
from __future__ import annotations

# group -> {feature: weight within the group}
PRIOR: dict[str, dict[str, float]] = {
    # Winners of the past year keep winning (Jegadeesh/Titman 1993; residual version:
    # Blitz et al. 2011; distance to the 52-week high: George/Hwang 2004)
    "Trend": {"mom_12_1": 1.0, "res_mom_12_1": 1.0, "mom_6_1": 0.5, "off_high": 0.5},
    # Prices react too slowly to earnings news (Ball/Brown 1968; Chan et al. 1996)
    "Quartalszahlen": {"ear": 1.0, "ear_fresh": 0.5, "surprise": 1.0, "q_margin_chg": 0.5, "earn_net": 0.5},
    # Analysts, the tone of the news, managers buying their own shares (Womack 1996;
    # Tetlock et al. 2008; Lakonishok/Lee 2001)
    "Nachrichten": {"analyst_net": 1.0, "tone_21": 0.5, "tone_change": 0.5, "news_alpha_20": 1.0,
                    "news_alpha_5": 0.5, "ins_buy": 0.5},
    # News about linked companies arrives late (Moskowitz/Grinblatt 1999; Cohen/Frazzini 2008)
    "Nachbarn": {"peer_res_21": 1.0, "peer_ret_21": 1.0, "peer_res_mom_12_1": 0.5, "peer_ear_fresh": 0.5,
                 "peer_tone_5": 0.25, "peer_news_alpha_20": 0.5, "gap_5": 0.5},
    # Short-term exaggerations without news are corrected (Lehmann 1990; Chan 2003)
    "Umkehr": {"res_5": -1.0, "res_21": -0.5, "res_quiet_5": -0.5, "res_quiet_21": -0.5},
    # Profitable, soundly accounting, frugal companies (Sloan 1996; Cooper 2008; Novy-Marx 2013)
    "Qualität": {"q_gross": 1.0, "q_roe": 1.0, "q_accruals": -1.0, "g_assets": -1.0, "buyback": 0.5},
    # Cheap relative to the sector (Fama/French 1992; Lakonishok et al. 1994)
    "Bewertung": {"val_fcf": 1.0, "val_cash": 1.0, "val_earn": 0.5, "val_book": 0.5, "val_sales": 0.5},
    # Calm shares are underrated, lottery tickets overpriced (Ang 2006; Frazzini/Pedersen; Bali 2011)
    "Ruhe": {"beta": -1.0, "ivol_63": -1.0, "max_21": -1.0},
    # Losses, cash burn and debt: distressed companies disappoint (Campbell et al. 2008)
    "Substanz": {"s_profit": 1.0, "s_cash": 1.0, "leverage": -0.5},
    # Companies that print shares and young listings disappoint (Loughran/Ritter 1995;
    # Pontiff/Woodgate 2008)
    "Verwässerung": {"issuance": -1.0, "age": 0.5},
    # Same calendar month in earlier years (Heston/Sadka 2008); unusual volume (Gervais 2001)
    "Saison & Umsatz": {"season": 1.0, "volume_21": 0.5},
}


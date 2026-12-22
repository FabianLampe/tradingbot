"""Charts of the dashboard, all in one look, for light and dark mode.

Blue is the bot, grey the comparison. Blue and red mark for/against and gain/loss
(readable with red-green colour blindness), always together with a sign or a label.
"""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

LIGHT = dict(blue="#257de0", orange="#f47230", aqua="#00b894", red="#ec4647", ink="#191919", soft="#666666",
             grid="#e7e7e7", axis="#c2c2c2", grey="#8a8a8a", surface="#ffffff", mid="#efefef",
             ramp=["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DARK = dict(blue="#338ced", orange="#e76624", aqua="#00a888", red="#eb6263", ink="#efefef", soft="#9c9c9c",
            grid="#303030", axis="#474747", grey="#8a8a8a", surface="#191919", mid="#383838",
            ramp=["#191919", "#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#cce3fd"])
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def colors() -> dict:
    return DARK if getattr(st.context.theme, "type", "light") == "dark" else LIGHT


def _base(height: int, **kw) -> go.Figure:
    c = colors()
    f = go.Figure()
    f.update_layout(
        height=height, margin=dict(l=8, r=16, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=c["soft"]), separators=",.", bargap=0.35,
        hoverlabel=dict(bgcolor=c["surface"], bordercolor=c["axis"], font=dict(family=FONT, color=c["ink"])),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=c["soft"])), **kw)
    f.update_xaxes(showgrid=False, linecolor=c["axis"], zeroline=False, automargin=True)
    f.update_yaxes(gridcolor=c["grid"], gridwidth=1, zeroline=False, automargin=True)
    return f


def show(f: go.Figure, key: str) -> None:
    st.plotly_chart(f, key=key, theme=None, config={"displayModeBar": False, "locale": "de"})


def lines(d: pd.DataFrame, style: dict[str, tuple], height: int = 380, percent: bool = False,
          log: bool = False, split: tuple[str, str] | None = None) -> go.Figure:
    """`style`: column -> (colour name, line width[, dash]). `split` = (day, label) of a vertical marker."""
    c = colors()
    f = _base(height, hovermode="x unified", showlegend=len(style) > 1)
    form = "%{y:+.1%}" if percent else "%{y:,.0f} €"
    for name, (col, width, *dash) in style.items():
        f.add_scatter(x=d.index, y=d[name], name=name, mode="lines", line=dict(color=c[col], width=width, dash=dash[0] if dash else None),
                      hovertemplate=form)
        s = d[name].dropna()
        f.add_scatter(x=[s.index[-1]], y=[s.iloc[-1]], mode="markers", showlegend=False, hoverinfo="skip",
                      marker=dict(size=8, color=c[col]))
    f.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikedash="solid", spikecolor=c["axis"],
                   hoverformat="%d.%m.%Y", tickformatstops=[
                       dict(dtickrange=[None, 27 * 86_400_000], value="%d.%m."),
                       dict(dtickrange=[27 * 86_400_000, "M11"], value="%m/%Y"),
                       dict(dtickrange=["M12", None], value="%Y")])
    if (d.index[-1] - d.index[0]).days <= 10:                 # in the first days: never two labels for the same day
        f.update_xaxes(dtick=86_400_000)
    f.update_yaxes(tickformat=".0%" if percent else ",.0f", ticksuffix="" if percent else " €",
                   type="log" if log else "linear")
    if log:
        lo, hi = float(d[list(style)].min().min()), float(d[list(style)].max().max())
        ticks = [v for v in (500, 1000, 2000, 3000, 5000, 10000, 20000) if lo * 0.8 <= v <= hi * 1.3]
        f.update_yaxes(tickvals=ticks)
    if split:
        f.add_vline(x=pd.Timestamp(split[0]).timestamp() * 1000, line=dict(color=c["soft"], width=1.5, dash="6px,4px"),
                    annotation=dict(text=split[1], font=dict(color=c["soft"], size=12), xanchor="right", xshift=-6))
    return f


def bars(names: list[str], values: list[float], hover: list[str], percent: bool = False, unit: str = "",
         digits: int = 1) -> go.Figure:
    """Horizontal bars around zero: blue to the right, red to the left."""
    c = colors()
    v = np.asarray(values, float)
    f = _base(34 * len(names) + 40, showlegend=False)
    text = [(f"{x:+.{digits}%}" if percent else f"{x:+,.{digits}f}{unit}").replace(",", "X").replace(".", ",")
            .replace("X", ".").replace("%", " %") for x in v]
    f.add_bar(y=names, x=v, orientation="h", width=0.6, text=text, textposition="outside", cliponaxis=False,
              textfont=dict(color=c["ink"]), customdata=hover, hovertemplate="%{customdata}<extra></extra>",
              marker=dict(color=[c["blue"] if x >= 0 else c["red"] for x in v], cornerradius=4))
    lo, hi = min(float(v.min(initial=0)), 0.0), max(float(v.max(initial=0)), 0.0)
    room = 0.16 * max(hi - lo, 1e-9)                       # space for the numbers beside the bars
    f.update_xaxes(range=[lo - room if lo < 0 else 0, hi + room if hi > 0 else 0], showticklabels=False, showline=False)
    f.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=c["ink"]), ticklabelstandoff=6)
    f.add_vline(x=0, line=dict(color=c["axis"], width=1))
    return f


def _wrap(text: str, width: int = 70) -> str:
    return "<br>".join(textwrap.wrap(str(text), width))


def forecast(groups: list[str], said: list[float], came: list[float]) -> go.Figure:
    """Grey columns = what happened, blue points = what the bot had expected."""
    c = colors()
    f = _base(360, hovermode="x unified")
    f.add_bar(x=groups, y=came, name="Wirklichkeit", width=0.6, marker=dict(color=c["grey"], cornerradius=4),
              hovertemplate="%{y:+.2%}")
    f.add_scatter(x=groups, y=said, name="Prognose", mode="lines+markers", line=dict(color=c["blue"], width=2),
                  marker=dict(size=10, color=c["blue"], line=dict(color=c["surface"], width=2)), hovertemplate="%{y:+.2%}")
    f.update_xaxes(type="category")
    f.update_yaxes(tickformat="+.1%", zeroline=True, zerolinecolor=c["axis"], zerolinewidth=1)
    return f


def exposure(d: pd.DataFrame) -> go.Figure:
    """Planned market risk per day; shaded while the S&P 500 is below its 200-day average."""
    c = colors()
    f = _base(300, hovermode="x unified")
    below = ~d["above_trend"].astype(bool)
    for _, run in d[below].groupby((below != below.shift()).cumsum()[below]):
        f.add_vrect(x0=run.index[0], x1=run.index[-1] + pd.Timedelta(days=1), fillcolor=c["grid"], line_width=0, layer="below")
    f.add_scatter(x=d.index[:1], y=[None], name="S&P 500 unter seinem 200-Tage-Schnitt", mode="markers",
                  marker=dict(symbol="square", size=12, color=c["grid"]))
    f.add_scatter(x=d.index, y=d["market"], name="Marktrisiko", mode="lines", line=dict(color=c["blue"], width=2),
                  customdata=d["index_vol"], hovertemplate="%{y:.2f}-fach (Schwankung des S&P 500: %{customdata:.0%} im Jahr)")
    f.update_xaxes(hoverformat="%d.%m.%Y")
    f.update_yaxes(range=[0, 1.05 * float(d["market"].max())], tickformat=".1f", ticksuffix="-fach")
    return f


def trades(close: pd.Series, t: pd.DataFrame) -> go.Figure:
    """Price of one share, coloured while the bot held it, with a mark and the reason at every step."""
    c = colors()
    f = _base(420)
    f.add_scatter(x=close.index, y=close, name="Kurs", mode="lines", line=dict(color=c["axis"], width=1.5),
                  hovertemplate="%{x|%d.%m.%Y}: %{y:,.2f} $<extra></extra>")
    for long, name, col, mark in ((True, "gekauft", "blue", "triangle-up"), (False, "leerverkauft", "red", "triangle-down")):
        own = t[t["long"] == long]
        if own.empty:
            continue
        xs, ys = [], []
        for a, b in zip(own["opened"], own["closed"].fillna(close.index[-1])):
            part = close[(close.index >= a) & (close.index <= b)]
            xs += [*part.index, None]
            ys += [*part, None]
        f.add_scatter(x=xs, y=ys, name=name, legendgroup=name, mode="lines", line=dict(color=c[col], width=3), hoverinfo="skip")
        f.add_scatter(x=own["opened"], y=close.reindex(own["opened"], method="nearest"), name=name, legendgroup=name, showlegend=False,
                      mode="markers", marker=dict(symbol=mark, size=13, color=c[col], line=dict(color=c["surface"], width=2)),
                      customdata=[_wrap(w) for w in own["why"]],
                      hovertemplate=f"<b>%{{x|%d.%m.%Y}} {name}</b><br>%{{customdata}}<extra></extra>")
    done = t[t["closed"].notna()]
    f.add_scatter(x=done["closed"], y=close.reindex(done["closed"], method="nearest"), name="geschlossen", mode="markers",
                  marker=dict(symbol="circle", size=10, color=c["surface"], line=dict(color=c["ink"], width=2)),
                  customdata=[_wrap(w) for w in done["why_closed"]],
                  hovertemplate="<b>%{x|%d.%m.%Y} geschlossen</b><br>%{customdata}<extra></extra>")
    lo, hi = float(close.min()), float(close.max())
    if hi > 4 * lo:
        ticks = [m * 10.0 ** e for e in range(-3, 6) for m in (1, 2, 5) if lo * 0.8 <= m * 10.0 ** e <= hi * 1.2]
        f.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{v:g} $".replace(".", ",") for v in ticks])
    else:
        f.update_yaxes(tickformat=",.0f" if hi - lo > 5 else ",.2f", ticksuffix=" $")
    return f


def heat(d: pd.DataFrame, top: float, height: int, hover: str) -> go.Figure:
    """Rows = names, columns = dates, darker = more."""
    c = colors()
    f = _base(height)
    f.add_heatmap(x=d.columns, y=d.index, z=d.to_numpy(), zmin=0, zmax=top, xgap=1, ygap=2, hovertemplate=hover,
                  colorscale=[[i / 5, col] for i, col in enumerate(c["ramp"])],
                  colorbar=dict(thickness=10, len=0.9, outlinewidth=0, tickfont=dict(color=c["soft"])))
    f.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=c["ink"]), ticklabelstandoff=6)
    return f


def network(nodes: pd.DataFrame, edges: pd.DataFrame, focus: set[str], height: int = 620) -> go.Figure:
    """nodes: index symbol, [name, move, note]; edges: [a, b, weight]. Colour = move of the last month."""
    import networkx as nx
    c = colors()
    g = nx.Graph()
    g.add_nodes_from(nodes.index)
    g.add_weighted_edges_from(edges[["a", "b", "weight"]].itertuples(index=False))
    pos = nx.spring_layout(g, weight="weight", seed=4, k=2.2 / np.sqrt(max(len(nodes), 1)), iterations=200)
    f = _base(height, showlegend=False)
    for lo, hi, width in ((0, 0.05, 0.6), (0.05, 0.1, 1.4), (0.1, 9, 2.6)):         # thicker = stronger link
        e = edges[(edges["weight"] > lo) & (edges["weight"] <= hi)]
        xs, ys = [], []
        for a, b in zip(e["a"], e["b"]):
            xs += [pos[a][0], pos[b][0], None]
            ys += [pos[a][1], pos[b][1], None]
        f.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=c["axis"], width=width), hoverinfo="skip")
    n = nodes.loc[list(g.nodes)]
    f.add_scatter(x=[pos[s][0] for s in n.index], y=[pos[s][1] for s in n.index], mode="markers+text",
                  text=n.index, textposition="top center", textfont=dict(color=c["ink"], size=12),
                  customdata=n["note"], hovertemplate="%{customdata}<extra></extra>",
                  marker=dict(size=[20 if s in focus else 13 for s in n.index], color=n["move"].clip(-0.2, 0.2),
                              cmin=-0.2, cmax=0.2, colorscale=[[0, c["red"]], [0.5, c["mid"]], [1, c["blue"]]],
                              line=dict(color=[c["ink"] if s in focus else c["axis"] for s in n.index], width=1.5),
                              colorbar=dict(title=dict(text="Kurs in<br>1 Monat", font=dict(size=12)), thickness=10, len=0.5,
                                            tickformat="+.0%", outlinewidth=0)))
    f.update_xaxes(visible=False)
    f.update_yaxes(visible=False)
    return f

"""Interactive Plotly views for the Streamlit GUI (screen only; exports use matplotlib)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import to_hex

from hc2.models import HP_PER_K, Context, get_model
from hc2.plotting import OKABE_ITO, discrete_colors

SOURCE_SYMBOL = {"RT": "circle", "RH": "square"}
CHANNEL_OPEN = ["", "-open", "-dot", "-open-dot"]
DASHES = ["solid", "dash", "dashdot", "dot", "longdash", "longdashdot"]
LAYOUT = dict(template="simple_white", margin=dict(l=60, r=20, t=30, b=50), height=480,
              legend=dict(font=dict(size=11)))


def _stepped_scale(colors: list[str]):
    n = len(colors)
    scale = []
    for i, c in enumerate(colors):
        scale += [[i / n, c], [(i + 1) / n, c]]
    return scale


def curves_figure(a, channel: str, normalized=False, logy=False, hide_hold=True, show_levels=True,
                  hidden=(), branches=None, show_kinks=True, show_artefacts=True):
    curves = [c for c in a.curves[channel] if c.id not in set(hidden) and (not branches or c.branch in branches)]
    fig = go.Figure()
    if not curves:
        return fig
    _, _, colors, vals = discrete_colors([c.setpoint for c in curves])
    hexc = {v: to_hex(colors[v]) for v in vals}
    unit = "T" if a.kind == "RT" else "K"
    crit = a.criteria
    for c in curves:
        m = c.analysis_mask(drop_hold=hide_hold)
        rn = a.rn[channel][c.id].value
        y = c.R[m] / rn if normalized else c.R[m]
        dash = "solid" if c.branch.startswith(("cool", "up+", "down-", "sym-inc")) else "dash"
        fig.add_trace(go.Scattergl(x=c.x[m], y=y, mode="lines", line=dict(color=hexc[c.setpoint], width=1.5, dash=dash),
                                   name=f"{c.setpoint:g} {unit} {c.branch}",
                                   customdata=np.array([[c.id]] * int(m.sum())),
                                   hovertemplate="%{x:.4g}, %{y:.4g}<extra>" + c.id + "</extra>"))
        if show_levels:
            row = crit[(crit["channel"] == channel) & (crit["curve_id"] == c.id)]
            if len(row):
                row = row.iloc[0]
                xs, ys, labs = [], [], []
                o = np.argsort(c.x[m])
                for lab in a.settings.criteria.labels():
                    xv = row.get(lab, np.nan)
                    if np.isfinite(xv):
                        xs.append(xv)
                        ys.append(np.interp(xv, c.x[m][o], y[o]))
                        labs.append(lab)
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(symbol="line-ew", size=10,
                                         line=dict(width=2, color="black")), text=labs, showlegend=False,
                                         hovertemplate="%{text}: %{x:.4g}<extra>" + c.id + "</extra>"))
    if show_kinks and len(a.kinks):
        k = a.kinks[(a.kinks["channel"] == channel) & (~a.kinks["curve_id"].isin(set(hidden)))]
        if len(k):
            rn = np.array([a.rn[channel][cid].value for cid in k["curve_id"]])
            fig.add_trace(go.Scatter(x=k["x"], y=k["R"] / rn if normalized else k["R"], mode="markers",
                                     marker=dict(symbol=["triangle-down" if t == "upturn" else "x" for t in k["type"]],
                                                 size=9, color="black"),
                                     text=k["type"] + " " + k["curve_id"], name="kinks / upturns",
                                     hovertemplate="%{text}<br>%{x:.4g}, %{y:.4g}<extra></extra>"))
    if show_artefacts and len(a.artefacts):
        r = a.artefacts[(a.artefacts["channel"] == channel) & (~a.artefacts["curve_id"].isin(set(hidden)))]
        if len(r):
            rn = np.array([a.rn[channel][cid].value for cid in r["curve_id"]])
            fig.add_trace(go.Scatter(x=r["x"], y=r["R"] / rn if normalized else r["R"], mode="markers",
                                     marker=dict(symbol="line-ns", size=12, line=dict(width=2, color="#D55E00")),
                                     text=r["type"] + ": " + r["detail"], name="artefact flags",
                                     hovertemplate="%{text}<extra></extra>"))
    # discrete colour bar, one bin per setpoint
    cols = [hexc[v] for v in vals]
    lo, hi = (vals[0] - 0.5, vals[0] + 0.5) if len(vals) == 1 else (vals[0], vals[-1])
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale=_stepped_scale(cols), cmin=lo - (hi - lo) / (2 * max(len(vals) - 1, 1)),
                                         cmax=hi + (hi - lo) / (2 * max(len(vals) - 1, 1)), color=[lo], showscale=True,
                                         colorbar=dict(title="H (T)" if a.kind == "RT" else "T (K)", tickvals=vals))))
    fig.update_layout(**LAYOUT, showlegend=False,
                      xaxis_title="T (K)" if a.kind == "RT" else "μ0H (T)",
                      yaxis_title="R/Rn" if normalized else "R (Ω)")
    if logy:
        fig.update_yaxes(type="log")
    return fig


def ht_figure(points: pd.DataFrame, criteria=None, channels=None, channel_names=None, hp_tc=None, fits=()):
    channel_names = channel_names or {}
    p = points
    if criteria:
        p = p[p["criterion"].isin(criteria)]
    if channels:
        p = p[p["channel"].isin(channels)]
    crits = list(dict.fromkeys(criteria or p["criterion"].tolist()))
    chans = list(dict.fromkeys(channels or p["channel"].tolist()))
    fig = go.Figure()
    for ci, crit in enumerate(crits):
        for hi, ch in enumerate(chans):
            for src, sym in SOURCE_SYMBOL.items():
                q = p[(p["criterion"] == crit) & (p["channel"] == ch) & (p["source"] == src)]
                if q.empty:
                    continue
                fig.add_trace(go.Scatter(x=q["T"], y=q["H"], mode="markers",
                                         marker=dict(symbol=sym + CHANNEL_OPEN[hi % len(CHANNEL_OPEN)], size=8,
                                                     color=OKABE_ITO[ci % len(OKABE_ITO)]),
                                         name=f"{channel_names.get(ch, ch)} {crit} ({src})",
                                         customdata=q["point_id"],
                                         hovertemplate="T=%{x:.4g} K, H=%{y:.4g} T<br>%{customdata}<extra></extra>"))
    for f in fits:
        fig.add_trace(go.Scatter(x=f.curve["T"], y=f.curve["H"], mode="lines", line=dict(color="gray", width=1),
                                 name=f"fit {f.config.model} {f.config.criterion}"))
    if hp_tc:
        fig.add_hline(y=HP_PER_K * hp_tc, line=dict(dash="dot", color="gray"),
                      annotation_text="H_P = 1.84 Tc", annotation_position="top left")
    fig.update_layout(**LAYOUT, xaxis_title="T (K)", yaxis_title="μ0Hc2 (T)")
    fig.update_xaxes(rangemode="tozero")
    fig.update_yaxes(rangemode="tozero")
    return fig


def fit_figure(points: pd.DataFrame, used: np.ndarray, previews: list, results: list, show_hp=True):
    """Fit tab: data (clickable), preview curves (dashed) and fitted curves (solid).

    previews: list of (label, colour, T, H); results: list of (label, colour, dash, FitResult)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=points["T"][used], y=points["H"][used], mode="markers", name="used",
                             marker=dict(symbol="circle-open", size=9, color="black", line=dict(width=1.5)),
                             customdata=points["point_id"][used],
                             hovertemplate="T=%{x:.4g} K, H=%{y:.4g} T<br>%{customdata}<extra></extra>"))
    if (~used).any():
        fig.add_trace(go.Scatter(x=points["T"][~used], y=points["H"][~used], mode="markers", name="excluded / out of range",
                                 marker=dict(symbol="x", size=8, color="#999999"),
                                 customdata=points["point_id"][~used],
                                 hovertemplate="T=%{x:.4g} K, H=%{y:.4g} T<br>%{customdata}<extra></extra>"))
    tcmax = 0.0
    for label, col, T, H in previews:
        fig.add_trace(go.Scatter(x=T, y=H, mode="lines", line=dict(color=col, dash="dot", width=1.5),
                                 name=f"preview {label}", hoverinfo="skip"))
        tcmax = max(tcmax, float(np.nanmax(T)) if len(T) else 0)
    for label, col, dash, r in results:
        fig.add_trace(go.Scatter(x=r.curve["T"], y=r.curve["H"], mode="lines", line=dict(color=col, dash=dash, width=2.5),
                                 name=f"fit {label}"))
        tcmax = max(tcmax, r.pdict.get("Tc", 0))
    if show_hp and tcmax > 0:
        hp = HP_PER_K * tcmax
        hmax = float(np.nanmax(points["H"])) if len(points) else 1.0
        if hp < 1.6 * hmax:
            fig.add_hline(y=hp, line=dict(dash="dot", color="gray"), annotation_text="H_P",
                          annotation_position="top left")
    fig.update_layout(**LAYOUT, xaxis_title="T (K)", yaxis_title="μ0Hc2 (T)", dragmode="select")
    fig.update_xaxes(rangemode="tozero")
    fig.update_yaxes(rangemode="tozero")
    return fig


def residual_figure(results: list):
    fig = go.Figure()
    for label, col, dash, r in results:
        u = r.points[r.points["used"]]
        fig.add_trace(go.Scatter(x=u["H"], y=u["T_resid"] * 1e3, mode="markers", marker=dict(color=col, size=7),
                                 name=label))
    fig.add_hline(y=0, line=dict(color="gray", width=1))
    fig.update_layout(**{**LAYOUT, "height": 240}, xaxis_title="μ0H (T)", yaxis_title="T_data − T_fit (mK)")
    return fig


def preview_curve(model_key: str, values: dict, ctx: Context, n: int = 200):
    m = get_model(model_key)
    Tc = values.get("Tc", np.nan)
    if not np.isfinite(Tc) or Tc <= 0:
        return np.array([]), np.array([])
    T = np.linspace(1e-3 * Tc, Tc, n)
    try:
        return T, m.hc2(T, values, ctx)
    except Exception:
        return np.array([]), np.array([])


def gamma_figure(aniso: dict):
    g = aniso["gamma_T"]
    fig = go.Figure(go.Scatter(x=g["T"], y=g["gamma"], mode="lines", line=dict(color=OKABE_ITO[0])))
    fig.update_layout(**{**LAYOUT, "height": 300}, xaxis_title="T (K)", yaxis_title="γ = Hc2∥ / Hc2⊥")
    return fig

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
# A click selects the point under the cursor (shift+click adds more). Box and lasso are in the
# toolbar: in plotly's "select" drag mode a plain click clears the selection instead.
CLICK_SELECT = dict(clickmode="event+select", dragmode="zoom")
LAYOUT = dict(template="simple_white", margin=dict(l=60, r=20, t=30, b=50), height=480,
              legend=dict(font=dict(size=11)))


def _stepped_scale(colors: list[str]):
    n = len(colors)
    scale = []
    for i, c in enumerate(colors):
        scale += [[i / n, c], [(i + 1) / n, c]]
    return scale


def curves_figure(a, channel: str, normalized=False, logy=False, hide_hold=True, show_levels=True,
                  hidden=(), branches=None, show_kinks=True, show_artefacts=True, markers=False, kink_window=None,
                  upturn_level=None):
    """R(x) of one channel. ``markers``: draw the data points (so they can be clicked or box
    selected). ``kink_window`` (lo, hi) and ``upturn_level``: fractions of Rn, drawn as the
    band where kinks are searched and the level below which upturns are searched."""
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
        # SVG traces when points are to be clicked: a single click does not select WebGL points
        trace = go.Scatter if markers else go.Scattergl
        fig.add_trace(trace(x=c.x[m], y=y, mode="lines+markers" if markers else "lines",
                                   line=dict(color=hexc[c.setpoint], width=1.5, dash=dash),
                                   marker=dict(size=4, color=hexc[c.setpoint]),
                                   name=f"{c.setpoint:g} {unit} {c.branch}",
                                   customdata=np.array([["curve", c.id]] * int(m.sum())),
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
        if "used" not in k:
            k = k.assign(used=True)
        for used, part in k.groupby(k["used"].astype(bool)):
            rn = np.array([a.rn[channel][cid].value for cid in part["curve_id"]])
            sym = ["triangle-down" if t == "upturn" else "x" for t in part["type"]]
            fig.add_trace(go.Scatter(
                x=part["x"], y=part["R"] / rn if normalized else part["R"], mode="markers",
                marker=dict(symbol=sym if used else [s_ + "-open" for s_ in sym], size=11 if used else 10,
                            color="black" if used else "#999999", line=dict(width=1.5, color="#999999")),
                customdata=np.array([["kink", kid] for kid in part["kink_id"]]),
                text=part["type"] + " " + part["curve_id"] + ("" if used else " (not used)"),
                name="kinks / upturns" if used else "not used",
                hovertemplate="%{text}<br>%{x:.4g}, %{y:.4g}<extra></extra>"))
    if show_artefacts and len(a.artefacts):
        r = a.artefacts[(a.artefacts["channel"] == channel) & (~a.artefacts["curve_id"].isin(set(hidden)))]
        if len(r):
            rn = np.array([a.rn[channel][cid].value for cid in r["curve_id"]])
            fig.add_trace(go.Scatter(x=r["x"], y=r["R"] / rn if normalized else r["R"], mode="markers",
                                     marker=dict(symbol="line-ns", size=12, line=dict(width=2, color="#D55E00")),
                                     text=r["type"] + ": " + r["detail"], name="artefact flags",
                                     hovertemplate="%{text}<extra></extra>"))
    if markers:
        # kink markers first: a click on a kink that sits on a data point then selects the kink
        is_kink = [t.name in ("kinks / upturns", "not used") for t in fig.data]
        fig.data = tuple(t for t, k_ in zip(fig.data, is_kink) if k_) + tuple(
            t for t, k_ in zip(fig.data, is_kink) if not k_)
    if kink_window is not None or upturn_level is not None:
        rn_ch = float(np.median([a.rn[channel][c.id].value for c in curves]))
        scale = 1.0 if normalized else rn_ch
        if kink_window is not None:
            fig.add_hrect(y0=kink_window[0] * scale, y1=kink_window[1] * scale, fillcolor="#56B4E9", opacity=0.12,
                          line_width=0, annotation_text="kink search window", annotation_position="top left")
        if upturn_level is not None:
            fig.add_hline(y=upturn_level * scale, line=dict(dash="dot", color="#CC79A7", width=1),
                          annotation_text="upturn search below", annotation_position="bottom right")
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
    if markers:
        fig.update_layout(**CLICK_SELECT)
    if logy:
        fig.update_yaxes(type="log")
    return fig


def _err(q: pd.DataFrame, col: str, show: bool):
    """Plotly error-bar spec from a sigma column, or None."""
    if not show or col not in q or not q[col].fillna(0).any():
        return None
    return dict(type="data", array=q[col].fillna(0).to_numpy(float), visible=True, thickness=1, width=2)


def ht_figure(points: pd.DataFrame, criteria=None, channels=None, channel_names=None, hp_tc=None, fits=(),
              error_bars: bool = False):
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
                                         error_x=_err(q, "sigma_T", error_bars), error_y=_err(q, "sigma_H", error_bars),
                                         name=f"{channel_names.get(ch, ch)} {crit} ({src})",
                                         customdata=_hover(q),
                                         hovertemplate=HOVER_ERR))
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


HOVER_ERR = "T=%{x:.4g} ± %{customdata[1]:.2g} K, H=%{y:.4g} ± %{customdata[2]:.2g} T<br>%{customdata[0]}<extra></extra>"


def _hover(q: pd.DataFrame) -> np.ndarray:
    """customdata [point id, sigma_T, sigma_H]: the point id stays first, for selections."""
    sT = q["sigma_T"] if "sigma_T" in q else pd.Series(np.nan, index=q.index)
    sH = q["sigma_H"] if "sigma_H" in q else pd.Series(np.nan, index=q.index)
    return np.column_stack([q["point_id"].astype(str).to_numpy(), sT.to_numpy(float), sH.to_numpy(float)]).astype(object)


def fit_figure(points: pd.DataFrame, used: np.ndarray, previews: list, results: list, show_hp=True,
               error_bars: bool = False):
    """Fit tab: data (clickable), preview curves (dashed) and fitted curves (solid).

    previews: list of (label, colour, T, H); results: list of (label, colour, dash, FitResult)."""
    fig = go.Figure()
    u = points[used]
    fig.add_trace(go.Scatter(x=u["T"], y=u["H"], mode="markers", name="used",
                             marker=dict(symbol="circle-open", size=9, color="black", line=dict(width=1.5)),
                             error_x=_err(u, "sigma_T", error_bars), error_y=_err(u, "sigma_H", error_bars),
                             customdata=_hover(u), hovertemplate=HOVER_ERR))
    if (~used).any():
        fig.add_trace(go.Scatter(x=points["T"][~used], y=points["H"][~used], mode="markers", name="excluded / out of range",
                                 marker=dict(symbol="x", size=8, color="#999999"),
                                 customdata=_hover(points[~used]), hovertemplate=HOVER_ERR))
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
    fig.update_layout(**LAYOUT, xaxis_title="T (K)", yaxis_title="μ0Hc2 (T)", **CLICK_SELECT)
    fig.update_xaxes(rangemode="tozero")
    fig.update_yaxes(rangemode="tozero")
    return fig


def residual_figure(results: list, error_bars: bool = False):
    fig = go.Figure()
    for label, col, dash, r in results:
        u = r.points[r.points["used"]]
        ey = _err(u, "sigma_T", error_bars)
        if ey:
            ey["array"] = ey["array"] * 1e3
        fig.add_trace(go.Scatter(x=u["H"], y=u["T_resid"] * 1e3, mode="markers", marker=dict(color=col, size=7),
                                 error_y=ey, name=label))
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


def derivative_figure(diag: dict, kinks: pd.DataFrame, kind: str, curve_id: str):
    """The kink search for one curve: dR/dx (clickable) with the resistance window shaded and
    the kinks found; a kink is a dip of dR/dx deeper than ``min_dip``."""
    xl = "T (K)" if kind == "RT" else "μ0H (T)"
    fig = go.Figure()
    if diag.get("x_window"):
        fig.add_vrect(x0=diag["x_window"][0], x1=diag["x_window"][1], fillcolor="#56B4E9", opacity=0.12,
                      line_width=0, annotation_text="R inside the window", annotation_position="top left")
    x, dR = diag["x"], diag["dR"]
    fig.add_trace(go.Scatter(x=x, y=dR, mode="lines+markers", line=dict(color="#0072B2", width=1.5),
                               marker=dict(size=4, color="#0072B2"), name="dR/d" + ("T" if kind == "RT" else "H"),
                               customdata=np.array([["curve", curve_id]] * len(x)),
                               hovertemplate="%{x:.4g}, %{y:.4g}<extra>click to add a kink here</extra>"))
    if len(kinks):
        for used, part in kinks.groupby(kinks["used"].astype(bool)):
            y = np.interp(part["x"], x, dR)
            fig.add_trace(go.Scatter(x=part["x"], y=y, mode="markers",
                                     marker=dict(symbol="x" if used else "x-open", size=12,
                                                 color="black" if used else "#999999"),
                                     customdata=np.array([["kink", kid] for kid in part["kink_id"]]),
                                     text=part["type"], name="found" if used else "not used",
                                     hovertemplate="%{text}<br>%{x:.4g}<extra></extra>"))
    unit = "Ω/K" if kind == "RT" else "Ω/T"
    fig.update_layout(**{**LAYOUT, "height": 360}, xaxis_title=xl, yaxis_title=f"dR/d{'T' if kind == 'RT' else 'H'} ({unit})",
                      showlegend=True, **CLICK_SELECT,
                      title=dict(text=f"slope noise {diag['slope_noise']:.3g} {unit}; a kink needs a dip deeper than "
                                      f"{diag['min_dip']:.3g} {unit}", font=dict(size=12)))
    return fig

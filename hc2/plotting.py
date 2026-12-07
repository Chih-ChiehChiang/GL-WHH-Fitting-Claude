"""Publication figures (matplotlib). No GUI code; the Streamlit app draws its own Plotly views.

Sizes: single column 3.5 in, full page 7.2 in; smallest font 7 pt.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

from .models import HP_PER_K  # noqa: E402

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]
SOURCE_MARKERS = {"RT": "o", "RH": "s"}
CHANNEL_FILL = ["full", "none", "left", "bottom", "right", "top"]
SIZES = {"single": 3.5, "full": 7.2}
MIN_FONT = 7
HP_SHOW_FACTOR = 1.6  # draw the Pauli line only below this factor x the highest field


def style(size: str = "single") -> dict:
    base = 8 if size == "single" else 9
    return {
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "xtick.labelsize": max(MIN_FONT, base - 1),
        "ytick.labelsize": max(MIN_FONT, base - 1),
        "legend.fontsize": max(MIN_FONT, base - 1),
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "mathtext.default": "regular",
    }


def figsize(size: str = "single", aspect: float = 0.8) -> tuple[float, float]:
    w = SIZES.get(size, 3.5)
    return w, w * aspect


def viridis_cut(n: int, cut: float = 0.88) -> ListedColormap:
    base = plt.get_cmap("viridis")
    return ListedColormap(base(np.linspace(0, cut, max(n, 2)))[:max(n, 1)])


def discrete_colors(values: list[float], cut: float = 0.88):
    """Colormap, norm and colours for a discrete set of setpoints (one bin per value)."""
    vals = sorted(set(values))
    n = len(vals)
    cmap = viridis_cut(n, cut)
    if n == 1:
        bounds = [vals[0] - 0.5, vals[0] + 0.5]
    else:
        mids = [(a + b) / 2 for a, b in zip(vals, vals[1:])]
        bounds = [vals[0] - (mids[0] - vals[0])] + mids + [vals[-1] + (vals[-1] - mids[-1])]
    norm = BoundaryNorm(bounds, cmap.N)
    colors = {v: cmap(i) for i, v in enumerate(vals)}
    return cmap, norm, colors, vals


def plot_curves(analysis, channel: str, size: str = "single", normalized: bool = False, logy: bool = False,
                hide_hold: bool = True, show_levels: bool = True, hidden: list[str] | None = None,
                branches: list[str] | None = None, show_artefacts: bool = True, show_kinks: bool = True):
    """R vs T (or R vs H) of one channel, one line per setpoint, discrete viridis colour bar."""
    hidden = set(hidden or [])
    curves = [c for c in analysis.curves[channel] if c.id not in hidden and (not branches or c.branch in branches)]
    kind = analysis.kind
    with plt.rc_context(style(size)):
        fig, ax = plt.subplots(figsize=figsize(size, 0.75))
        if not curves:
            ax.text(0.5, 0.5, "no curves", transform=ax.transAxes, ha="center")
            return fig
        cmap, norm, colors, vals = discrete_colors([c.setpoint for c in curves])
        crit = analysis.criteria
        for c in curves:
            m = c.analysis_mask(drop_hold=hide_hold)
            rn = analysis.rn[channel][c.id].value
            y = c.R[m] / rn if normalized else c.R[m]
            ls = "-" if c.branch.startswith(("cool", "up+", "sym-inc", "down-")) else "--"
            ax.plot(c.x[m], y, color=colors[c.setpoint], ls=ls, lw=0.9)
            if show_levels:
                row = crit[(crit["channel"] == channel) & (crit["curve_id"] == c.id)]
                if len(row):
                    row = row.iloc[0]
                    for lab in analysis.settings.criteria.labels():
                        xv = row.get(lab, np.nan)
                        if np.isfinite(xv):
                            o = np.argsort(c.x[m])
                            yv = np.interp(xv, c.x[m][o], y[o])
                            ax.plot([xv], [yv], marker="_", ms=4, mew=1.2, color="k", alpha=0.7)
        if show_kinks and len(analysis.kinks):
            k = analysis.kinks[analysis.kinks["channel"] == channel]
            k = k[~k["curve_id"].isin(hidden)]
            for _, r in k.iterrows():
                rn = analysis.rn[channel][r["curve_id"]].value
                ax.plot(r["x"], r["R"] / rn if normalized else r["R"], marker="v" if r["type"] == "upturn" else "x",
                        color="k", ms=4, mew=0.8, ls="none")
        if show_artefacts and len(analysis.artefacts):
            a = analysis.artefacts[(analysis.artefacts["channel"] == channel)]
            a = a[~a["curve_id"].isin(hidden)]
            for _, r in a.iterrows():
                rn = analysis.rn[channel][r["curve_id"]].value
                ax.plot(r["x"], r["R"] / rn if normalized else r["R"], marker="|", color="#D55E00", ms=6,
                        ls="none")
        ax.set_xlabel("T (K)" if kind == "RT" else "$\\mu_0$H (T)")
        ax.set_ylabel("R/R$_n$" if normalized else "R (Ω)")
        if logy:
            ax.set_yscale("log")
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cb = fig.colorbar(sm, ax=ax, ticks=vals, pad=0.02)
        cb.set_label("H (T)" if kind == "RT" else "T (K)")
        if len(vals) > 12:
            cb.set_ticks(vals[:: int(np.ceil(len(vals) / 12))])
        ax.set_title(analysis.channel_name(channel), loc="left")
    return fig


def plot_ht(points: pd.DataFrame, criteria: list[str] | None = None, channels: list[str] | None = None,
            size: str = "single", channel_names: dict | None = None, hp_tc: float | None = None, ax=None):
    """H-T phase diagram: x = T, y = mu0 H (T). Marker shape = source, colour = criterion,
    fill style = channel."""
    channel_names = channel_names or {}
    p = points
    if criteria:
        p = p[p["criterion"].isin(criteria)]
    if channels:
        p = p[p["channel"].isin(channels)]
    crits = list(dict.fromkeys(criteria or p["criterion"].tolist()))
    chans = list(dict.fromkeys(channels or p["channel"].tolist()))
    with plt.rc_context(style(size)):
        own = ax is None
        if own:
            fig, ax = plt.subplots(figsize=figsize(size, 0.8))
        else:
            fig = ax.figure
        for ci, crit in enumerate(crits):
            for hi, ch in enumerate(chans):
                for src, mk in SOURCE_MARKERS.items():
                    q = p[(p["criterion"] == crit) & (p["channel"] == ch) & (p["source"] == src)]
                    if q.empty:
                        continue
                    col = OKABE_ITO[ci % len(OKABE_ITO)]
                    ax.plot(q["T"], q["H"], ls="none", marker=mk, color=col, mec=col,
                            fillstyle=CHANNEL_FILL[hi % len(CHANNEL_FILL)],
                            label=f"{channel_names.get(ch, ch)} {crit} ({src})")
        hmax = float(np.nanmax(p["H"])) if len(p) else 1.0
        if hp_tc and HP_PER_K * hp_tc <= HP_SHOW_FACTOR * hmax:
            ax.axhline(HP_PER_K * hp_tc, ls=":", color="0.4", lw=0.8, label="$H_P$ = 1.84 $T_c$")
        elif hp_tc:
            ax.plot([], [], ls=":", color="0.4", label=f"$H_P$ = {HP_PER_K * hp_tc:.1f} T (off scale)")
        ax.set_xlabel("T (K)")
        ax.set_ylabel("$\\mu_0H_{c2}$ (T)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=MIN_FONT, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return fig


def plot_fits(fits: list, size: str = "single", show_hp: bool = True, panel: str = "both",
              channel_names: dict | None = None):
    """Data + fit curves extrapolated to T = 0, and a residual panel (T_data - T_fit vs H).

    Colour = model (Okabe-Ito), line style = criterion. ``panel``: "both", "main" or "resid".
    """
    channel_names = channel_names or {}
    models = list(dict.fromkeys(f.config.model for f in fits))
    crits = list(dict.fromkeys(f.config.criterion for f in fits))
    with plt.rc_context(style(size)):
        if panel == "both":
            fig, (ax, axr) = plt.subplots(2, 1, figsize=figsize(size, 1.05), sharex=False,
                                          gridspec_kw={"height_ratios": [3, 1], "hspace": 0.35})
        else:
            fig, ax = plt.subplots(figsize=figsize(size, 0.75 if panel == "main" else 0.35))
            axr = ax
        seen_pts = set()
        tc_max = 0.0
        for f in fits:
            col = OKABE_ITO[models.index(f.config.model) % len(OKABE_ITO)]
            ls = LINESTYLES[crits.index(f.config.criterion) % len(LINESTYLES)]
            pts = f.points
            key = (f.config.channel, f.config.criterion, f.config.source)
            tc_max = max(tc_max, f.pdict.get("Tc", 0))
            if panel in ("both", "main"):
                if key not in seen_pts:
                    seen_pts.add(key)
                    u = pts[pts["used"]]
                    x = pts[~pts["used"]]
                    ax.plot(u["T"], u["H"], ls="none", marker="o", mfc="none", mec="k", ms=3.5, mew=0.7)
                    if len(x):
                        ax.plot(x["T"], x["H"], ls="none", marker="x", color="0.6", ms=3.5)
                lab = f"{f.config.model} {f.config.criterion}"
                if len({fi.config.channel for fi in fits}) > 1:
                    lab = f"{channel_names.get(f.config.channel, f.config.channel)} " + lab
                ax.plot(f.curve["T"], f.curve["H"], color=col, ls=ls, label=lab)
            if panel in ("both", "resid"):
                u = pts[pts["used"]]
                axr.plot(u["H"], u["T_resid"] * 1e3, ls="none", marker="o", ms=2.5, color=col)
        if panel in ("both", "main"):
            hmax = max([float(np.nanmax(f.curve["H"])) for f in fits] + [float(np.nanmax(f.points["H"])) for f in fits]
                       + [0.1])
            hp = HP_PER_K * tc_max
            top = hmax * 1.08
            if show_hp and tc_max > 0 and hp <= HP_SHOW_FACTOR * hmax:
                ax.axhline(hp, ls=":", color="0.4", lw=0.8, label="$H_P$ = 1.84 $T_c$")
                top = max(top, hp * 1.05)
            elif show_hp and tc_max > 0:
                ax.plot([], [], ls=":", color="0.4", label=f"$H_P$ = {hp:.1f} T (off scale)")
            ax.set_xlabel("T (K)")
            ax.set_ylabel("$\\mu_0H_{c2}$ (T)")
            ax.set_xlim(left=0)
            ax.set_ylim(0, top)
            ax.legend(frameon=False, fontsize=MIN_FONT)
        if panel in ("both", "resid"):
            axr.axhline(0, color="0.5", lw=0.6)
            axr.set_xlabel("$\\mu_0$H (T)")
            axr.set_ylabel("$T_{data}-T_{fit}$ (mK)")
    return fig


def plot_anisotropy(aniso: dict, size: str = "single"):
    with plt.rc_context(style(size)):
        fig, ax = plt.subplots(figsize=figsize(size, 0.7))
        g = aniso["gamma_T"]
        ax.plot(g["T"], g["gamma"], color=OKABE_ITO[0])
        ax.set_xlabel("T (K)")
        ax.set_ylabel("$\\gamma = H_{c2\\parallel}/H_{c2\\perp}$")
        ax.set_xlim(left=0)
    return fig

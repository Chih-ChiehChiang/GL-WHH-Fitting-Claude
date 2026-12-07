"""Kink / shoulder / upturn detection on R(T) and R(H) curves.

Both curve kinds are analysed as R(x) with x ascending (x = T or |H|); in both cases
R rises with x through the transition, and the superconducting side is at low x.

Kink    local minimum of dR/dx (a step in the slope) between two resistance bounds
        (default 0.01 Rn .. 0.5 Rn), with prominence > k x slope noise; the position is
        refined with a 3-point parabola. Slope > 0 there: shoulder; slope < 0: upturn.
Upturn  after R has dropped below a level (default 0.5 Rn): a local R minimum followed by
        a rise on cooling (on decreasing |H|). Onset = the R minimum, peak = the following
        R maximum.

Each detection can be deleted, or kept but not used as an H-T point (``excluded``); missed
kinks can be added by hand (``added``). All three are stored in the session.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter

from .blocks import Curve

KINK_COLUMNS = ["kink_id", "channel", "curve_id", "source", "setpoint", "branch", "type", "x", "R", "slope",
                "prominence", "T", "H", "x_peak", "R_peak", "manual", "used"]

# What each detection setting does (shown in the GUI and the README)
KINK_PARAM_HELP = {
    "enabled": "Run the automatic kink and upturn search.",
    "sg_window": "Savitzky-Golay window (points, odd) used to smooth R and compute dR/dT (or dR/dH). Larger: "
                 "less noise but broad or close kinks merge; smaller: finds sharper kinks but more false ones.",
    "sg_order": "Polynomial order of the Savitzky-Golay filter (2 is usual). Higher keeps sharper features "
                "but smooths less.",
    "r_lo_frac": "Lower end of the resistance window, as a fraction of Rn: kinks with R below this are ignored "
                 "(avoids noise near R = 0).",
    "r_hi_frac": "Upper end of the resistance window, as a fraction of Rn: kinks with R above this are ignored "
                 "(avoids the onset of the transition).",
    "k": "A kink is a dip in the slope dR/dT. It must be deeper (prominence) than k times the slope noise. "
         "Lower k finds weaker kinks but also more noise.",
    "upturn_level": "Upturns (R rising again on cooling) are searched only where R is below this fraction of Rn.",
    "upturn_k": "An upturn must rise by more than this many times the point-to-point R noise.",
}


@dataclass
class KinkSettings:
    enabled: bool = True
    sg_window: int = 11  # points, odd
    sg_order: int = 2
    r_lo_frac: float = 0.01
    r_hi_frac: float = 0.5
    k: float = 5.0  # prominence in units of the slope noise
    upturn_level: float = 0.5  # fraction of Rn
    upturn_k: float = 5.0  # rise in units of the R noise
    deleted: list[str] = field(default_factory=list)  # kink ids removed by hand
    excluded: list[str] = field(default_factory=list)  # kink ids kept in the table but not used as H-T points
    added: list[dict] = field(default_factory=list)  # {"channel", "curve_id", "x"} added by hand

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "KinkSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        s.deleted, s.added, s.excluded = list(s.deleted or []), list(s.added or []), list(s.excluded or [])
        return s


def kink_id(channel: str, curve_id: str, kind: str, x: float) -> str:
    return f"{channel}|{curve_id}|{kind}|{x:.4f}"


@dataclass
class Derivative:
    x: np.ndarray  # uniform grid, ascending
    R: np.ndarray  # smoothed R
    dR: np.ndarray  # smoothed dR/dx
    slope_noise: float
    r_noise: float
    Rg: np.ndarray  # unsmoothed R on the grid


def smoothed_derivative(curve: Curve, window: int = 11, order: int = 2) -> Derivative | None:
    m = curve.analysis_mask(drop_hold=True)
    x, R = curve.x[m], curve.R[m]
    if len(x) < 5:
        return None
    o = np.argsort(x, kind="stable")
    x, R = x[o], R[o]
    # merge duplicate x
    ux, inv = np.unique(x, return_inverse=True)
    uR = np.bincount(inv, weights=R) / np.bincount(inv)
    if len(ux) < 5:
        return None
    dx = float(np.median(np.diff(ux)))
    if dx <= 0:
        return None
    grid = np.arange(ux[0], ux[-1] + 0.5 * dx, dx)
    Rg = np.interp(grid, ux, uR)
    win = int(window) | 1
    win = max(win, order + 2 | 1)
    if len(grid) <= win:
        return None
    Rs = savgol_filter(Rg, win, order)
    dR = savgol_filter(Rg, win, order, deriv=1, delta=dx)
    heavy_win = (3 * win) | 1
    if heavy_win >= len(grid):
        heavy_win = len(grid) - 1 if len(grid) % 2 == 0 else len(grid) - 2
    if heavy_win > win:
        dR_heavy = savgol_filter(Rg, heavy_win, order, deriv=1, delta=dx)
    else:
        dR_heavy = np.full_like(dR, np.median(dR))
    slope_noise = 1.4826 * float(np.median(np.abs(dR - dR_heavy)))
    # point-to-point scatter of the raw data (robust to the transition itself)
    r_noise = 1.4826 * float(np.median(np.abs(np.diff(uR) - np.median(np.diff(uR))))) / np.sqrt(2)
    tiny = 1e-12 * max(float(np.max(np.abs(Rg))), 1e-30)
    return Derivative(grid, Rs, dR, max(slope_noise, tiny), max(r_noise, tiny), Rg)


def _parabola_vertex(x3, y3) -> float:
    x0, x1, x2 = x3
    y0, y1, y2 = y3
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if den == 0:
        return float(x1)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    B = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / den
    if A == 0:
        return float(x1)
    xv = -B / (2 * A)
    return float(np.clip(xv, min(x0, x2), max(x0, x2)))


def _record(curve: Curve, typ: str, x: float, R: float, slope: float, prom: float, x_peak=np.nan, R_peak=np.nan,
            manual=False) -> dict:
    T, H = (x, curve.fixed_mean) if curve.kind == "RT" else (curve.fixed_mean, x)
    return {"kink_id": kink_id(curve.channel, curve.id, typ, x), "channel": curve.channel, "curve_id": curve.id,
            "source": curve.kind, "setpoint": curve.setpoint, "branch": curve.branch, "type": typ, "x": x, "R": R,
            "slope": slope, "prominence": prom, "T": T, "H": H, "x_peak": x_peak, "R_peak": R_peak,
            "manual": manual, "used": True}


def detect(curve: Curve, rn: float, s: KinkSettings) -> list[dict]:
    if not s.enabled or not np.isfinite(rn) or rn <= 0:
        return []
    d = smoothed_derivative(curve, s.sg_window, s.sg_order)
    if d is None:
        return []
    out: list[dict] = []
    # --- kinks: local minima of dR/dx
    peaks, props = find_peaks(-d.dR, prominence=s.k * d.slope_noise)
    for i, prom in zip(peaks, props["prominences"]):
        if i == 0 or i >= len(d.x) - 1:
            continue
        xv = _parabola_vertex(d.x[i - 1 : i + 2], d.dR[i - 1 : i + 2])
        Rv = float(np.interp(xv, d.x, d.R))
        if not (s.r_lo_frac * rn <= Rv <= s.r_hi_frac * rn):
            continue
        slope = float(np.interp(xv, d.x, d.dR))
        typ = "shoulder" if slope > 0 else "upturn-kink"
        out.append(_record(curve, typ, xv, Rv, slope, float(prom / d.slope_noise)))
    # --- upturn / re-entrance: local R minimum on the superconducting side, followed by a rise.
    # A running median is used here (a Savitzky-Golay filter rings at the sharp foot of a
    # transition and would create false minima).
    Rm = median_filter(d.Rg, size=max(int(s.sg_window) | 1, 3), mode="nearest")
    below = np.flatnonzero(Rm < s.upturn_level * rn)
    if len(below):
        x_level = d.x[below[-1]]
        sel = d.x <= x_level  # the superconducting side is at low x
        if sel.sum() >= 5:
            xs, Rs = d.x[sel], Rm[sel]
            thr = s.upturn_k * d.r_noise
            mins, mp = find_peaks(-Rs, prominence=thr)
            for i, prom in zip(mins, mp["prominences"]):
                left = Rs[:i]  # rise on the low-x side (on cooling / decreasing |H|)
                if len(left) == 0 or left.max() - Rs[i] < thr:
                    continue
                # peak: the nearest significant maximum on the low-x side
                maxs, _ = find_peaks(Rs[: i + 1], prominence=thr)
                j = int(maxs[-1]) if len(maxs) else int(np.argmax(left))
                out.append(_record(curve, "upturn", float(xs[i]), float(Rs[i]),
                                   float(np.interp(xs[i], d.x, d.dR)), float(prom / d.r_noise),
                                   x_peak=float(xs[j]), R_peak=float(Rs[j])))
    return out


def detect_all(curves_by_ch: dict[str, list[Curve]], rn_values: dict[str, dict[str, float]],
               s: KinkSettings) -> pd.DataFrame:
    rows: list[dict] = []
    lookup = {}
    for ch, curves in curves_by_ch.items():
        for c in curves:
            lookup[(ch, c.id)] = c
            rows += detect(c, rn_values[ch][c.id], s)
    # manual edits
    rows = [r for r in rows if r["kink_id"] not in set(s.deleted)]
    for a in s.added:
        c = lookup.get((a.get("channel"), a.get("curve_id")))
        if c is None:
            continue
        x = float(a["x"])
        d = smoothed_derivative(c, s.sg_window, s.sg_order)
        if d is not None:
            R, slope = float(np.interp(x, d.x, d.R)), float(np.interp(x, d.x, d.dR))
        else:
            o = np.argsort(c.x)
            R, slope = float(np.interp(x, c.x[o], c.R[o])), np.nan
        rows.append(_record(c, "manual", x, R, slope, np.nan, manual=True))
    excluded = set(s.excluded)
    for r in rows:
        r["used"] = r["kink_id"] not in excluded
    return pd.DataFrame(rows, columns=KINK_COLUMNS)


def diagnostics(curve: Curve, rn: float, s: KinkSettings) -> dict | None:
    """What the kink search sees for one curve: smoothed R and dR/dx on the uniform grid,
    the slope noise, the dip depth needed (k x noise), the resistance window and the
    x range where R lies inside it."""
    d = smoothed_derivative(curve, s.sg_window, s.sg_order)
    if d is None or not np.isfinite(rn) or rn <= 0:
        return None
    lo, hi = s.r_lo_frac * rn, s.r_hi_frac * rn
    inside = (d.R >= lo) & (d.R <= hi)
    xs = d.x[inside]
    return {"x": d.x, "R": d.R, "dR": d.dR, "slope_noise": d.slope_noise, "min_dip": s.k * d.slope_noise,
            "R_window": (lo, hi), "x_window": (float(xs.min()), float(xs.max())) if len(xs) else None,
            "r_noise": d.r_noise, "upturn_R": s.upturn_level * rn}


def kink_points(kinks: pd.DataFrame, channel_names: dict[str, str] | None = None) -> pd.DataFrame:
    """Kink positions as H-T points (criterion 'kink'), for the phase diagram and for fitting."""
    channel_names = channel_names or {}
    k = kinks[kinks["type"].isin(["shoulder", "upturn-kink", "manual"])]
    if "used" in k:
        k = k[k["used"].astype(bool)]
    return pd.DataFrame({
        "channel": k["channel"], "channel_name": k["channel"].map(lambda c: channel_names.get(c, c)),
        "source": k["source"], "criterion": "kink", "T": k["T"], "H": k["H"], "setpoint": k["setpoint"],
        "branch": k["branch"], "curve_id": k["curve_id"], "point_id": k["kink_id"], "resolution": np.nan,
        "flags": "",
    })

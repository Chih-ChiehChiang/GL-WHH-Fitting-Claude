"""Uncertainty (error bar) of every H-T point.

Each point comes from one curve: a crossing (or kink) at position x of the swept variable
(T for R(T), |H| for R(H)), at the measured value of the fixed variable (H, or T). Its
uncertainty is built from independent parts, each a 1-sigma estimate in its own unit:

interp   the crossing is interpolated linearly between two measured points dx apart; the
         error is the shift to the crossing of a quadratic through the four nearest points
         (how much the curvature of R between the points matters), at most dx/sqrt(12).
         Kinks (found on a smoothed derivative): dx/sqrt(12)
noise    resistance noise sigma_R moves the crossing by sigma_R / |dR/dx|, with dR/dx the
         slope between the bracketing points. sigma_R is the point-to-point noise of the
         normal state (robust: from second differences), or of the zero-resistance floor
         for the R=0 criterion
rn       fraction criteria (f Rn): the noise of Rn shifts the level by f sigma_Rn, so the
         crossing by f sigma_Rn / |dR/dx|. Zero for absolute levels, R=0, kinks, manual Rn
fixed    spread (standard deviation) of the fixed variable during the sweep: H during an
         R(T) sweep, T during an R(H) sweep
branch   half the difference between the cooling and warming (or up and down) curves at
         the same setpoint and criterion: thermal lag or hysteresis. Off by default

sigma(swept) = sqrt(interp^2 + noise^2 + rn^2 + branch^2) for the chosen parts,
sigma(fixed) = the fixed part. Then each is combined in quadrature with a systematic part
(e.g. thermometer accuracy), multiplied by a coverage factor and raised to a minimum.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COMPONENTS: dict[str, str] = {
    "interp": "Interpolation: the crossing is interpolated linearly between two measured points Δx apart; the "
              "error is the shift to the crossing of a quadratic through the 4 nearest points (curvature of R), "
              "at most Δx/√12. Kinks: Δx/√12.",
    "noise": "Resistance noise: σ_R / |dR/dx| at the crossing (σ_R from the normal state, or from the "
             "zero-resistance floor for R=0).",
    "rn": "Normal-state resistance: for f·Rn criteria, the noise of Rn shifts the level by f·σ_R, "
          "so the crossing by f·σ_R / |dR/dx|.",
    "fixed": "Fixed variable: standard deviation of H during an R(T) sweep (or of T during an R(H) sweep).",
    "branch": "Branches: half the difference between cooling and warming (or up and down) curves at the same "
              "setpoint: thermal lag or hysteresis. Only where both branches exist.",
}
DEFAULT_COMPONENTS = ["interp", "noise", "rn", "fixed"]
COMP_COLS = {c: f"e_{c}" for c in COMPONENTS}  # point-table columns (swept unit; 'fixed' in the fixed unit)
SIG_T, SIG_H = "sigma_T", "sigma_H"  # final 1-sigma errors, K and T

ERROR_PARAM_HELP = {
    "mode": "estimate: from the data (parts below); fixed: the same σ for every point; none: no errors.",
    "components": "Parts added in quadrature; open 'How the error of each point is estimated' for what each means.",
    "scale": "Coverage factor: 1 = 1σ (68 %), 2 = 2σ (95 %). Multiplies the total.",
    "sys_T": "Systematic temperature error added in quadrature to every point, e.g. thermometer calibration "
             "or thermal lag (K).",
    "sys_H": "Systematic field error added in quadrature to every point, e.g. magnet remanence or "
             "calibration (T).",
    "min_T": "Smallest temperature error allowed (K).",
    "min_H": "Smallest field error allowed (T).",
    "fixed_T": "Temperature error of every point in 'fixed' mode (K).",
    "fixed_H": "Field error of every point in 'fixed' mode (T).",
}


@dataclass
class ErrorSettings:
    mode: str = "estimate"  # "estimate", "fixed" or "none"
    components: list[str] = field(default_factory=lambda: list(DEFAULT_COMPONENTS))
    scale: float = 1.0
    sys_T: float = 0.0  # K
    sys_H: float = 0.0  # T
    min_T: float = 0.0
    min_H: float = 0.0
    fixed_T: float = 0.02
    fixed_H: float = 0.02

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["components"] = list(self.components)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "ErrorSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        s.components = [c for c in (s.components or []) if c in COMPONENTS]
        return s

    def is_default(self) -> bool:
        return self.to_dict() == ErrorSettings().to_dict()


# --- parts per point --------------------------------------------------------------------


def robust_noise(R: np.ndarray) -> float:
    """Point-to-point noise of R from second differences (median absolute deviation, so a
    transition or a step does not inflate it). For white noise sd(d2) = sqrt(6) sigma."""
    R = np.asarray(R, float)
    R = R[np.isfinite(R)]
    if len(R) < 5:
        return np.nan
    d2 = R[2:] - 2 * R[1:-1] + R[:-2]
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6))


def _fraction(criterion: str) -> float:
    if criterion.endswith("%Rn"):
        try:
            return float(criterion[:-3]) / 100
        except ValueError:
            return 0.0
    return 0.0


def _bracket(x: np.ndarray, xc: float) -> int:
    """Index i with xc between x[i] and x[i+1] (the nearest such pair), or -1."""
    lo = np.minimum(x[:-1], x[1:])
    hi = np.maximum(x[:-1], x[1:])
    idx = np.flatnonzero((lo <= xc) & (xc <= hi))
    if len(idx) == 0:
        return -1
    mid = 0.5 * (x[idx] + x[idx + 1])
    return int(idx[np.argmin(np.abs(mid - xc))])


def _interp_error(xs: np.ndarray, Rs: np.ndarray, j: int, xc: float, dx: float) -> float:
    """|crossing of a quadratic through points j-1..j+2 - linear crossing xc|, capped at dx/sqrt(12)."""
    cap = dx / np.sqrt(12)
    lo, hi = max(j - 1, 0), min(j + 3, len(xs))
    xw, Rw = xs[lo:hi], Rs[lo:hi]
    if len(xw) < 3 or dx <= 0 or np.ptp(xw) <= 0:
        return cap
    level = Rs[j] + (xc - xs[j]) * (Rs[j + 1] - Rs[j]) / (xs[j + 1] - xs[j]) if xs[j + 1] != xs[j] else Rs[j]
    x0 = xs[j]
    try:
        a, b, c = np.polyfit(xw - x0, Rw, 2)
    except (np.linalg.LinAlgError, ValueError):
        return cap
    roots = np.roots([a, b, c - level]) if abs(a) > 0 else np.array([-(c - level) / b]) if b else np.array([])
    roots = np.real(roots[np.abs(np.imag(roots)) < 1e-12]) + x0
    roots = roots[(roots >= min(xs[j], xs[j + 1]) - dx) & (roots <= max(xs[j], xs[j + 1]) + dx)]
    if len(roots) == 0:
        return cap
    return float(min(np.min(np.abs(roots - xc)), cap))


def components(points: pd.DataFrame, curves: dict, rns: dict, floors: dict | None = None) -> pd.DataFrame:
    """Copy of ``points`` with the columns e_interp, e_noise, e_rn, e_branch (swept unit)
    and e_fixed (fixed unit). Points without a curve (pasted) get NaN."""
    floors = floors or {}
    p = points.copy()
    for c in COMP_COLS.values():
        p[c] = np.nan
    if p.empty:
        return p
    by_id = {(ch, c.id): c for ch, cs in curves.items() for c in cs}
    cache: dict = {}
    for i, row in p.iterrows():
        c = by_id.get((row["channel"], row["curve_id"]))
        if c is None:
            continue
        key = (row["channel"], c.id)
        if key not in cache:
            m = c.analysis_mask()
            xs, Rs = c.x[m], c.R[m]
            rn = rns.get(row["channel"], {}).get(c.id)
            prof = rn.profile[m] if rn is not None else np.full(len(Rs), np.nan)
            normal = Rs >= 0.8 * prof if np.isfinite(prof).any() else np.zeros(len(Rs), bool)
            sig_n = robust_noise(Rs[normal]) if normal.sum() >= 5 else robust_noise(Rs)
            fl = floors.get(row["channel"])
            sig_f = float(fl.sd) if fl is not None and np.isfinite(getattr(fl, "sd", np.nan)) else sig_n
            fx = c.fixed[np.isfinite(c.fixed)] if len(c.fixed) else np.array([])
            sd_fixed = float(np.std(fx, ddof=1)) if len(fx) > 1 else 0.0
            manual_rn = rn is not None and rn.method == "manual"
            cache[key] = (xs, Rs, sig_n, sig_f, sd_fixed, manual_rn)
        xs, Rs, sig_n, sig_f, sd_fixed, manual_rn = cache[key]
        xc = row["T"] if c.kind == "RT" else row["H"]
        crit = str(row["criterion"])
        j = _bracket(xs, xc) if len(xs) > 1 else -1
        if j < 0:
            p.at[i, COMP_COLS["fixed"]] = sd_fixed
            continue
        dx = abs(xs[j + 1] - xs[j])
        res = row.get("resolution", np.nan)
        if np.isfinite(res) and res > 0:
            dx = float(res)
        slope = abs(Rs[j + 1] - Rs[j]) / dx if dx > 0 else 0.0
        sig_R = sig_f if crit == "R=0" else sig_n
        cap = 10 * dx  # a flat stretch would give an unbounded error
        noise = min(sig_R / slope, cap) if slope > 0 and np.isfinite(sig_R) else cap
        f = 0.0 if manual_rn else _fraction(crit)
        p.at[i, COMP_COLS["interp"]] = dx / np.sqrt(12) if crit == "kink" else _interp_error(xs, Rs, j, xc, dx)
        p.at[i, COMP_COLS["noise"]] = noise
        p.at[i, COMP_COLS["rn"]] = min(f * sig_n / slope, cap) if slope > 0 and np.isfinite(sig_n) else 0.0
        p.at[i, COMP_COLS["fixed"]] = sd_fixed
    # branches: half the difference between branches at the same setpoint and criterion
    p[COMP_COLS["branch"]] = 0.0
    has_curve = p["curve_id"].isin({cid for (_, cid) in by_id})
    q = p[has_curve & p["setpoint"].notna()]
    for _, g in q.groupby(["channel", "source", "criterion", "setpoint"]):
        if g["branch"].nunique() < 2:
            continue
        x = np.where(g["source"] == "RT", g["T"], g["H"])
        p.loc[g.index, COMP_COLS["branch"]] = 0.5 * (np.nanmax(x) - np.nanmin(x))
    return p


# --- combine -----------------------------------------------------------------------------


def apply(points: pd.DataFrame, s: ErrorSettings | None) -> pd.DataFrame:
    """Copy of ``points`` with sigma_T (K) and sigma_H (T) from the parts and the settings.
    Points with given errors (pasted columns sigma_T_in / sigma_H_in) use those instead of
    the parts; systematic part, coverage factor and minimum apply to all."""
    s = s or ErrorSettings()
    p = points.copy()
    n = len(p)
    if s.mode == "none" or n == 0:
        p[SIG_T] = np.nan
        p[SIG_H] = np.nan
        return p
    if s.mode == "fixed":
        p[SIG_T] = float(s.fixed_T)
        p[SIG_H] = float(s.fixed_H)
        return p

    def col(name):
        return p[name].to_numpy(float) if name in p else np.full(n, np.nan)

    swept2 = np.zeros(n)
    for c in s.components:
        if c != "fixed":
            v = col(COMP_COLS[c])
            swept2 += np.where(np.isfinite(v), v, 0.0) ** 2
    fixed = col(COMP_COLS["fixed"]) if "fixed" in s.components else np.zeros(n)
    fixed = np.where(np.isfinite(fixed), fixed, 0.0)
    swept = np.sqrt(swept2)
    rt = (p["source"] == "RT").to_numpy() if "source" in p else np.zeros(n, bool)
    rh = (p["source"] == "RH").to_numpy() if "source" in p else np.zeros(n, bool)
    eT = np.where(rt, swept, np.where(rh, fixed, 0.0))
    eH = np.where(rh, swept, np.where(rt, fixed, 0.0))
    gT, gH = col("sigma_T_in"), col("sigma_H_in")  # given (pasted) errors
    eT = np.where(np.isfinite(gT), np.abs(gT), eT)
    eH = np.where(np.isfinite(gH), np.abs(gH), eH)
    sT = s.scale * np.sqrt(eT**2 + s.sys_T**2)
    sH = s.scale * np.sqrt(eH**2 + s.sys_H**2)
    p[SIG_T] = np.maximum(sT, s.min_T)
    p[SIG_H] = np.maximum(sH, s.min_H)
    return p


def has_errors(points: pd.DataFrame) -> bool:
    return (SIG_T in points and SIG_H in points
            and bool(((points[SIG_T] > 0) | (points[SIG_H] > 0)).fillna(False).any()))


def recommend(points: pd.DataFrame, channel_names: dict | None = None) -> pd.DataFrame:
    """Recommended errors (default parts, 1 sigma) per channel and criterion: median and
    10-90 % range of sigma_T and sigma_H, and the largest part."""
    channel_names = channel_names or {}
    p = apply(points, ErrorSettings())
    rows = []
    for (ch, crit), g in p.groupby(["channel", "criterion"], sort=False):
        parts = {c: float(np.nanmedian(g[COMP_COLS[c]])) if g[COMP_COLS[c]].notna().any() else np.nan
                 for c in COMPONENTS if COMP_COLS[c] in g}
        swept = {c: v for c, v in parts.items() if c not in ("fixed", "branch") and np.isfinite(v)}
        rows.append({
            "channel": channel_names.get(ch, ch), "criterion": crit, "n": len(g),
            "σ_T median (mK)": 1e3 * float(np.nanmedian(g[SIG_T])),
            "σ_T 10–90 % (mK)": _range(g[SIG_T], 1e3),
            "σ_H median (mT)": 1e3 * float(np.nanmedian(g[SIG_H])),
            "σ_H 10–90 % (mT)": _range(g[SIG_H], 1e3),
            "largest part": max(swept, key=swept.get) if swept else "",
            "branch difference (median)": parts.get("branch", np.nan),
        })
    return pd.DataFrame(rows)


def _range(v: pd.Series, f: float) -> str:
    v = v.dropna()
    if v.empty:
        return ""
    a, b = np.percentile(v, [10, 90]) * f
    return f"{a:.3g} – {b:.3g}"


def scale_hint(chi2_red: float) -> float:
    """For a fit weighted by the error bars: the factor that would bring the reduced chi^2
    to 1 (the scatter about the fit is this many times the error bars)."""
    return float(np.sqrt(chi2_red)) if np.isfinite(chi2_red) and chi2_red > 0 else np.nan

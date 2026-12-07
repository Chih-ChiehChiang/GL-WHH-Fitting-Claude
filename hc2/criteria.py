"""Resistance criteria (fractions of Rn, absolute levels) and the zero-resistance criterion.

Crossing definitions
--------------------
R(T): first crossing on cooling, coming from the normal state.
R(H): first crossing on increasing |H|, coming from the superconducting state.
Both use linear interpolation between the two bracketing points; the spacing of those
points (dT or dH) is reported as the resolution.

Zero resistance: threshold = mean + k*sd of the noise floor (base-T hold points, or a
window), or an absolute threshold. T(R=0) is the crossing after the *last* point above the
threshold (on cooling); points that rise above the threshold again after R first reached
the floor are counted as a re-entrant tail.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .blocks import Curve
from .normal import RnResult

ZERO_LABEL = "R=0"


@dataclass
class ZeroSettings:
    enabled: bool = True
    method: str = "hold"  # "hold", "window" or "absolute"
    k: float = 5.0
    window: tuple[float, float] | None = None  # sweep-variable window for method "window"
    absolute: float | None = None  # ohm, for method "absolute"

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["window"] = list(self.window) if self.window else None
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "ZeroSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        if s.window is not None:
            s.window = (float(s.window[0]), float(s.window[1]))
        return s


@dataclass
class CriteriaSettings:
    fractions: list[float] = field(default_factory=lambda: [0.9, 0.5, 0.1])
    absolute: list[float] = field(default_factory=list)  # ohm
    zero: ZeroSettings = field(default_factory=ZeroSettings)

    def to_dict(self) -> dict:
        return {"fractions": list(self.fractions), "absolute": list(self.absolute), "zero": self.zero.to_dict()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "CriteriaSettings":
        d = d or {}
        return cls(
            fractions=[float(f) for f in d.get("fractions", [0.9, 0.5, 0.1])],
            absolute=[float(a) for a in d.get("absolute", [])],
            zero=ZeroSettings.from_dict(d.get("zero")),
        )

    def labels(self) -> list[str]:
        out = [frac_label(f) for f in sorted(self.fractions, reverse=True)]
        out += [abs_label(a) for a in sorted(self.absolute, reverse=True)]
        if self.zero.enabled:
            out.append(ZERO_LABEL)
        return out


def frac_label(f: float) -> str:
    return f"{100 * f:g}%Rn"


def abs_label(v: float) -> str:
    return f"{v:g}Ohm"


@dataclass
class Crossing:
    x: float = np.nan
    resolution: float = np.nan
    index: int = -1  # index of the point before the crossing (normal side)


def crossing(x: np.ndarray, y: np.ndarray, level, mode: str = "first") -> Crossing:
    """Crossing of ``y`` downward through ``level`` along the array order.

    ``x, y`` are ordered normal -> superconducting. ``mode='first'`` returns the first
    downward crossing (R(T) on cooling); ``mode='last'`` the last one (= the first upward
    crossing on increasing |H| for R(H)). ``level`` may be a scalar or an array.
    """
    level = np.broadcast_to(np.asarray(level, float), y.shape)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(level)
    xs, ys, ls = x[ok], y[ok], level[ok]
    if len(xs) < 2:
        return Crossing()
    d = ys - ls
    idx = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0))
    if len(idx) == 0:
        return Crossing()
    i = int(idx[0] if mode == "first" else idx[-1])
    frac = d[i] / (d[i] - d[i + 1]) if d[i] != d[i + 1] else 0.0
    xc = xs[i] + frac * (xs[i + 1] - xs[i])
    orig = np.flatnonzero(ok)[i]
    return Crossing(float(xc), float(abs(xs[i + 1] - xs[i])), int(orig))


@dataclass
class NoiseFloor:
    threshold: float
    mean: float = np.nan
    sd: float = np.nan
    n: int = 0
    source: str = ""


def noise_floor(curves: list[Curve], rns: dict[str, RnResult], z: ZeroSettings) -> NoiseFloor:
    """Zero-resistance threshold for one channel."""
    if z.method == "absolute":
        thr = z.absolute if z.absolute is not None else np.nan
        return NoiseFloor(threshold=float(thr), source="absolute")
    vals: list[np.ndarray] = []
    source = ""
    if z.method == "hold":
        for c in curves:
            if c.hold.any():
                vals.append(c.R[c.hold & np.isfinite(c.R)])
        source = "base-T hold"
    if not vals or sum(len(v) for v in vals) < 3:
        # window: user window, or the lowest 0.3 K / lowest 10 % of |H| of each curve,
        # keeping only curves that are actually superconducting there
        for c in curves:
            m = c.analysis_mask()
            if m.sum() < 3:
                continue
            if z.window is not None:
                lo, hi = sorted(z.window)
            else:
                xmin, xmax = np.nanmin(c.x[m]), np.nanmax(c.x[m])
                lo = xmin
                hi = xmin + (0.3 if c.kind == "RT" else 0.1 * (xmax - xmin))
            w = m & (c.x >= lo) & (c.x <= hi)
            if w.sum() < 3:
                continue
            rn = rns[c.id].value
            if np.isfinite(rn) and np.median(c.R[w]) > 0.05 * abs(rn):
                continue
            vals.append(c.R[w])
        source = "window" if z.window is not None else "auto low-end window"
    if not vals:
        return NoiseFloor(threshold=np.nan, source="none (no floor points)")
    v = np.concatenate(vals)
    mu, sd = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return NoiseFloor(threshold=mu + z.k * sd, mean=mu, sd=sd, n=len(v), source=source)


@dataclass
class ZeroCrossing:
    x: float = np.nan
    resolution: float = np.nan
    n_reentrant: int = 0
    index: int = -1


def zero_crossing(x: np.ndarray, R: np.ndarray, threshold: float) -> ZeroCrossing:
    ok = np.isfinite(x) & np.isfinite(R)
    xs, rs = x[ok], R[ok]
    if len(xs) < 2 or not np.isfinite(threshold):
        return ZeroCrossing()
    above = rs > threshold
    below_idx = np.flatnonzero(~above)
    n_re = 0
    if len(below_idx):
        first_zero = below_idx[0]
        n_re = int(above[first_zero:].sum())
    up_idx = np.flatnonzero(above)
    if len(up_idx) == 0 or up_idx[-1] == len(xs) - 1:
        return ZeroCrossing(n_reentrant=n_re)
    L = int(up_idx[-1])
    d0, d1 = rs[L] - threshold, rs[L + 1] - threshold
    frac = d0 / (d0 - d1) if d0 != d1 else 0.0
    xc = xs[L] + frac * (xs[L + 1] - xs[L])
    return ZeroCrossing(float(xc), float(abs(xs[L + 1] - xs[L])), n_re, int(np.flatnonzero(ok)[L]))


def point_id(channel: str, curve_id: str, criterion: str) -> str:
    return f"{channel}|{curve_id}|{criterion}"


def evaluate(
    curves_by_ch: dict[str, list[Curve]],
    rns: dict[str, dict[str, RnResult]],
    floors: dict[str, NoiseFloor],
    s: CriteriaSettings,
    channel_names: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Criteria table (one row per curve) and long points table (one row per curve x criterion).

    Points table columns: channel, channel_name, source (RT/RH), criterion, T (K), H (T),
    setpoint, branch, curve_id, point_id, resolution, flags.
    """
    channel_names = channel_names or {}
    wide_rows, points = [], []
    fr = sorted(s.fractions, reverse=True)
    ab = sorted(s.absolute, reverse=True)
    for ch, curves in curves_by_ch.items():
        thr = floors[ch].threshold if ch in floors else np.nan
        for c in curves:
            rn = rns[ch][c.id]
            mode = "first" if c.kind == "RT" else "last"
            row = {
                "channel": ch,
                "channel_name": channel_names.get(ch, ch),
                "curve_id": c.id,
                "source": c.kind,
                "setpoint": c.setpoint,
                "branch": c.branch,
                "fixed_mean": c.fixed_mean,
                "Rn (Ohm)": rn.value,
                "Rn method": rn.method,
            }
            flags = list(rn.warnings)
            results: list[tuple[str, float, float, float]] = []  # label, x, res, level/Rn
            for f in fr:
                cr = crossing(c.x, c.R, f * rn.profile, mode)
                results.append((frac_label(f), cr.x, cr.resolution, f))
                if f >= 0.85 and cr.index >= 0 and cr.index < 3 and c.kind == "RT":
                    flags.append(f"{frac_label(f)} crossing within the first 3 points")
            for a in ab:
                cr = crossing(c.x, c.R, a, mode)
                results.append((abs_label(a), cr.x, cr.resolution, a / rn.value if rn.value else np.nan))
            n_re = 0
            if s.zero.enabled:
                # (for R(H) in normal->SC order, the last point above the floor is the
                # first point above it on increasing |H|)
                zc = zero_crossing(c.x, c.R, thr)
                n_re = zc.n_reentrant
                results.append((ZERO_LABEL, zc.x, zc.resolution, 0.0))
                if n_re:
                    flags.append(f"re-entrant tail: {n_re} points above the zero threshold after reaching it")
            # ordering check: x must increase with level
            valid = [(lv, x) for _, x, _, lv in results if np.isfinite(x) and np.isfinite(lv)]
            valid.sort()
            for (l1, x1), (l2, x2) in zip(valid, valid[1:]):
                if x2 < x1 - 1e-12:
                    flags.append("criteria out of order")
                    break
            for label, x, res, _ in results:
                row[label] = x
                row[f"{label} res"] = res
            row["n re-entrant"] = n_re
            row["flags"] = "; ".join(flags)
            wide_rows.append(row)
            for label, x, res, _ in results:
                if not np.isfinite(x):
                    continue
                T, H = (x, c.fixed_mean) if c.kind == "RT" else (c.fixed_mean, x)
                points.append(
                    {
                        "channel": ch,
                        "channel_name": channel_names.get(ch, ch),
                        "source": c.kind,
                        "criterion": label,
                        "T": T,
                        "H": H,
                        "setpoint": c.setpoint,
                        "branch": c.branch,
                        "curve_id": c.id,
                        "point_id": point_id(ch, c.id, label),
                        "resolution": res,
                        "flags": "",
                    }
                )
    table = pd.DataFrame(wide_rows)
    pts = pd.DataFrame(points, columns=["channel", "channel_name", "source", "criterion", "T", "H", "setpoint",
                                        "branch", "curve_id", "point_id", "resolution", "flags"])
    _monotonic_flags(table, pts, s.labels())
    return table, pts


def _monotonic_flags(table: pd.DataFrame, pts: pd.DataFrame, labels: list[str]) -> None:
    """Flag points that are not monotonic in the setpoint (T_c must fall with H; H_c2 with T)."""
    if table.empty:
        return
    for (ch, src, br), grp in table.groupby(["channel", "source", "branch"]):
        grp = grp.sort_values("setpoint")
        for lab in labels:
            if lab not in grp:
                continue
            v = grp[lab].to_numpy()
            res = grp[f"{lab} res"].fillna(0).to_numpy()
            idx = grp.index.to_numpy()
            for k in range(1, len(v)):
                if np.isfinite(v[k]) and np.isfinite(v[k - 1]) and v[k] > v[k - 1] + max(res[k], res[k - 1]):
                    msg = f"{lab} not monotonic in setpoint"
                    for j in (idx[k - 1], idx[k]):
                        old = table.at[j, "flags"]
                        if msg not in old:
                            table.at[j, "flags"] = f"{old}; {msg}" if old else msg
                    for cid in (table.at[idx[k - 1], "curve_id"], table.at[idx[k], "curve_id"]):
                        sel = (pts["channel"] == ch) & (pts["curve_id"] == cid) & (pts["criterion"] == lab)
                        pts.loc[sel, "flags"] = "not monotonic"

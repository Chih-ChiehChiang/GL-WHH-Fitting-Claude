"""Normal-state resistance Rn, selectable per channel.

Methods
-------
first          R at the first point of the curve (highest T, or highest |H|)  [default]
window_mean    mean R in a window of the sweep variable (T in K, or |H| in T)
window_linear  straight-line fit R(x) in a window, extrapolated over the whole curve
manual         a value typed in, per channel or per curve (curve id -> ohm)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .blocks import Curve

RN_METHODS = ("first", "window_mean", "window_linear", "manual")


@dataclass
class RnSettings:
    method: str = "first"
    window: tuple[float, float] | None = None  # (lo, hi) in sweep units
    manual_value: float | None = None  # ohm, whole channel
    manual_per_curve: dict[str, float] = field(default_factory=dict)  # curve id -> ohm
    rounding_span: float = 0.3  # K (RT) or T (RH) from the first point ...
    rounding_frac: float = 0.02  # ... within which R may change by at most this fraction of Rn

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["window"] = list(self.window) if self.window else None
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "RnSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        if s.window is not None:
            s.window = (float(s.window[0]), float(s.window[1]))
        s.manual_per_curve = dict(s.manual_per_curve or {})
        return s


@dataclass
class RnResult:
    method: str
    value: float  # representative Rn (at the first point for window_linear)
    profile: np.ndarray  # Rn at every point of the curve
    warnings: list[str]


def compute_rn(curve: Curve, s: RnSettings) -> RnResult:
    x, R = curve.x, curve.R
    m = curve.analysis_mask()
    warnings: list[str] = []
    method = s.method
    if method == "manual":
        v = s.manual_per_curve.get(curve.id, s.manual_value)
        if v is None or not np.isfinite(v):
            warnings.append("manual Rn not set; used R at the first point")
            method = "first"
        else:
            return RnResult("manual", float(v), np.full(len(x), float(v)), warnings)

    if method in ("window_mean", "window_linear"):
        if s.window is None:
            warnings.append("no Rn window set; used R at the first point")
            method = "first"
        else:
            lo, hi = sorted(s.window)
            w = m & (x >= lo) & (x <= hi)
            if w.sum() < (2 if method == "window_mean" else 3):
                warnings.append(f"fewer than 3 points in Rn window [{lo:g}, {hi:g}]; used R at the first point")
                method = "first"
            elif method == "window_mean":
                v = float(np.mean(R[w]))
                return RnResult(method, v, np.full(len(x), v), warnings)
            else:
                a, b = np.polyfit(x[w], R[w], 1)
                prof = a * x + b
                v = float(prof[np.flatnonzero(m)[0]]) if m.any() else np.nan
                return RnResult(method, v, prof, warnings)

    # first point
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return RnResult("first", np.nan, np.full(len(x), np.nan), ["curve has no valid points"])
    v = float(R[idx[0]])
    # rounding check: R must be flat near the first point
    x0 = x[idx[0]]
    near = m & (np.abs(x - x0) <= s.rounding_span)
    if near.sum() >= 3 and v > 0:
        a, _ = np.polyfit(x[near], R[near], 1)
        change = abs(a) * s.rounding_span / v
        if change > s.rounding_frac:
            warnings.append(
                f"R changes by {100 * change:.1f}% of Rn within {s.rounding_span:g} of the first point: "
                "data may stop too close above the transition"
            )
    return RnResult("first", v, np.full(len(x), v), warnings)

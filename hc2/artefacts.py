"""Instrumental artefact checks.

* Excitation / range switches: points where the bridge excitation changes. Wiggles that
  sit at the same R in every curve are usually range switches, not physics.
* Temperature overshoot: on an R(T) branch, T going back up by more than a tolerance
  while the branch is cooling (or the reverse on warming).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .blocks import Curve

ARTEFACT_COLUMNS = ["channel", "curve_id", "source", "setpoint", "branch", "type", "x", "R", "detail"]


def excitation_switches(c: Curve, rel_tol: float = 0.01) -> list[dict]:
    if c.exc is None:
        return []
    e = c.exc
    ok = np.isfinite(e)
    idx = np.flatnonzero(ok)
    out = []
    if len(idx) < 2:
        return out
    scale = max(float(np.nanmax(np.abs(e))), 1e-30)
    for a, b in zip(idx[:-1], idx[1:]):
        if abs(e[b] - e[a]) > rel_tol * scale:
            x = 0.5 * (c.x[a] + c.x[b])
            R = 0.5 * (c.R[a] + c.R[b])
            out.append({"channel": c.channel, "curve_id": c.id, "source": c.kind, "setpoint": c.setpoint,
                        "branch": c.branch, "type": "excitation change", "x": float(x), "R": float(R),
                        "detail": f"{e[a]:g} -> {e[b]:g}"})
    return out


def temperature_overshoot(c: Curve, tol: float = 0.02) -> list[dict]:
    """In normal->SC order T should decrease. Report T rising back by more than ``tol``."""
    if c.kind != "RT":
        return []
    m = c.analysis_mask(drop_hold=True)
    x = c.x[m]
    if len(x) < 3:
        return []
    run_min = np.minimum.accumulate(x)
    over = x - run_min
    bad = over > tol
    if not bad.any():
        return []
    i = int(np.argmax(over))
    return [{"channel": c.channel, "curve_id": c.id, "source": c.kind, "setpoint": c.setpoint, "branch": c.branch,
             "type": "T non-monotonic", "x": float(x[i]), "R": float(c.R[m][i]),
             "detail": f"{int(bad.sum())} points, max overshoot {over.max() * 1e3:.0f} mK"}]


def check_all(curves_by_ch: dict[str, list[Curve]], exc_rel_tol: float = 0.01, t_tol: float = 0.02) -> pd.DataFrame:
    rows: list[dict] = []
    for curves in curves_by_ch.values():
        for c in curves:
            rows += excitation_switches(c, exc_rel_tol)
            rows += temperature_overshoot(c, t_tol)
    return pd.DataFrame(rows, columns=ARTEFACT_COLUMNS)

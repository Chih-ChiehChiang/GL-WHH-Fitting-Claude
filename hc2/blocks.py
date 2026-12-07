"""File-type detection, setpoint/block detection, base-T hold and sweep branches.

Vocabulary
----------
kind      "RT" (R vs T at fixed fields) or "RH" (R vs H at fixed temperatures)
setpoint  the fixed value of a block: field in T for RT, temperature in K for RH
block     one contiguous run of rows at one setpoint
branch    one monotonic piece of a block: "cool"/"warm" (RT),
          "up+", "down+", "down-", "up-" (RH; sign = sign of H), or "sym-inc"/"sym-dec"
          for symmetrised R(H) = [R(+H) + R(-H)]/2
curve     one branch of one block for one channel

Every curve is stored ordered from the normal state to the superconducting state
(decreasing T for RT, decreasing |H| for RH).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .io import OE_PER_T, PPMSData

H_STEP_CANDIDATES_OE = (10000, 5000, 2500, 2000, 1000, 500, 250, 200, 100, 50, 20, 10, 5, 1)
T_STEP_CANDIDATES_K = (1.0, 0.5, 0.25, 0.2, 0.1, 0.05, 0.02, 0.01)


@dataclass
class BlockSettings:
    kind: str = "auto"  # "auto", "RT" or "RH"
    field_tol_oe: float = 50.0  # |H - setpoint| tolerance, Oe
    temp_tol_k: float = 0.1  # |T - setpoint| tolerance, K
    field_step_oe: float | None = None  # None = auto-detect
    temp_step_k: float | None = None  # None = auto-detect
    min_points: int = 5  # shorter runs are treated as transit points
    hold_tol_k: float = 0.05  # base-T hold: |T - T_end| below this ...
    hold_min_points: int = 10  # ... for at least this many points
    branch_delta_k: float = 0.2  # T reversal larger than this starts a new RT branch
    branch_delta_oe: float = 500.0  # H reversal larger than this starts a new RH branch
    symmetrize: bool = False  # RH only: average R(+H) and R(-H)

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "BlockSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


@dataclass
class Block:
    index: int
    kind: str
    setpoint: float  # T (tesla) for RT, K for RH
    rows: np.ndarray  # integer positions into PPMSData.df
    hold: np.ndarray  # bool, same length as rows
    repeat: int = 0  # >0 if the same setpoint occurs in more than one block

    @property
    def n(self) -> int:
        return len(self.rows)


@dataclass
class Curve:
    channel: str
    kind: str
    setpoint: float
    branch: str
    block: int
    x: np.ndarray  # T (K) for RT, |H| (T) for RH; normal -> SC order
    R: np.ndarray  # ohm
    rows: np.ndarray  # positions into df (-1 for symmetrised points)
    hold: np.ndarray  # bool: base-temperature hold point
    fixed: np.ndarray  # measured value of the fixed variable at each point (H for RT, T for RH)
    exc: np.ndarray | None = None  # excitation, if recorded
    signed_h: np.ndarray | None = None  # RH: signed field

    @property
    def id(self) -> str:
        return curve_id(self.kind, self.setpoint, self.branch, self.block_repeat_suffix)

    block_repeat_suffix: str = ""

    @property
    def fixed_mean(self) -> float:
        return float(np.nanmean(self.fixed)) if len(self.fixed) else float(self.setpoint)

    def analysis_mask(self, drop_hold: bool = False) -> np.ndarray:
        m = np.isfinite(self.R) & np.isfinite(self.x)
        if drop_hold:
            m &= ~self.hold
        return m


def curve_id(kind: str, setpoint: float, branch: str, suffix: str = "") -> str:
    unit = "T" if kind == "RT" else "K"
    return f"{kind}|{setpoint:.6g}{unit}|{branch}{suffix}"


@dataclass
class BlockResult:
    kind: str
    step: float  # setpoint step in internal units (T or K)
    tol: float  # tolerance in internal units
    blocks: list[Block]
    n_transit: int  # rows not assigned to any block
    warnings: list[str] = field(default_factory=list)
    kind_scores: dict = field(default_factory=dict)

    @property
    def setpoints(self) -> list[float]:
        return sorted({b.setpoint for b in self.blocks})

    @property
    def count_ok(self) -> bool:
        return len(self.blocks) == len(self.setpoints)


# --------------------------------------------------------------------------------------
# helpers


def anchored_runs(x: np.ndarray, tol: float) -> list[tuple[int, int]]:
    """Split ``x`` into runs in which every value is within ``tol`` of the run's first value.

    Returns half-open index ranges (start, stop).
    """
    runs = []
    n = len(x)
    if n == 0:
        return runs
    start = 0
    ref = x[0]
    for i in range(1, n):
        if abs(x[i] - ref) > tol:
            runs.append((start, i))
            start = i
            ref = x[i]
    runs.append((start, n))
    return runs


def monotonic_segments(x: np.ndarray, delta: float) -> list[tuple[int, int, int]]:
    """Split ``x`` into monotonic pieces, ignoring reversals smaller than ``delta``.

    Returns (start, stop_inclusive, sign) with sign +1 (increasing), -1 (decreasing)
    or 0 (no net change). Adjacent segments share their turning point.
    """
    n = len(x)
    if n == 0:
        return []
    segs: list[tuple[int, int, int]] = []
    start, ext, direction = 0, 0, 0
    for i in range(1, n):
        if direction == 0:
            if x[i] - x[start] > delta:
                direction, ext = 1, i
            elif x[start] - x[i] > delta:
                direction, ext = -1, i
            else:
                # remember the extreme so far in either direction
                continue
            # pick the true extreme reached so far
            if direction == 1:
                ext = start + int(np.argmax(x[start : i + 1]))
            else:
                ext = start + int(np.argmin(x[start : i + 1]))
        elif direction == 1:
            if x[i] >= x[ext]:
                ext = i
            elif x[ext] - x[i] > delta:
                segs.append((start, ext, 1))
                start, direction = ext, -1
                ext = start + int(np.argmin(x[start : i + 1]))
        else:
            if x[i] <= x[ext]:
                ext = i
            elif x[i] - x[ext] > delta:
                segs.append((start, ext, -1))
                start, direction = ext, 1
                ext = start + int(np.argmax(x[start : i + 1]))
    segs.append((start, n - 1, direction))
    return segs


def _long_run_fraction(x: np.ndarray, tol: float, min_len: int) -> float:
    runs = anchored_runs(x, tol)
    long = sum(b - a for a, b in runs if b - a >= min_len)
    return long / max(len(x), 1)


def detect_kind(df: pd.DataFrame, s: BlockSettings) -> tuple[str, dict]:
    """RT if the field is held constant in long runs, RH if the temperature is."""
    min_len = max(10, s.min_points)
    fh = _long_run_fraction(df["H"].to_numpy(), s.field_tol_oe / OE_PER_T, min_len)
    ft = _long_run_fraction(df["T"].to_numpy(), s.temp_tol_k, min_len)
    scores = {"field_constant_fraction": fh, "temperature_constant_fraction": ft}
    return ("RT" if fh >= ft else "RH"), scores


def detect_step(values: np.ndarray, candidates, tol: float) -> float:
    """Largest candidate step such that every value is close to a multiple of it."""
    values = np.asarray(values, float)
    for step in candidates:
        dev = np.abs(values - np.round(values / step) * step)
        if np.all(dev <= min(tol, 0.2 * step)):
            return float(step)
    return float(candidates[-1])


# --------------------------------------------------------------------------------------
# main entry points


def detect_blocks(data: PPMSData, s: BlockSettings | None = None) -> BlockResult:
    s = s or BlockSettings()
    df = data.df
    warnings: list[str] = []
    if s.kind in ("RT", "RH"):
        kind, scores = s.kind, {}
    else:
        kind, scores = detect_kind(df, s)

    if kind == "RT":
        fixed = df["H"].to_numpy()
        tol = s.field_tol_oe / OE_PER_T
        cands = tuple(c / OE_PER_T for c in H_STEP_CANDIDATES_OE)
        user_step = s.field_step_oe / OE_PER_T if s.field_step_oe else None
    else:
        fixed = df["T"].to_numpy()
        tol = s.temp_tol_k
        cands = T_STEP_CANDIDATES_K
        user_step = s.temp_step_k or None

    # pass 1: anchored runs of the fixed variable -> provisional block medians
    runs = [r for r in anchored_runs(fixed, tol) if r[1] - r[0] >= s.min_points]
    if not runs:
        raise ValueError("No blocks found: the fixed variable never stays within tolerance.")
    medians = np.array([np.median(fixed[a:b]) for a, b in runs])
    step = user_step or detect_step(medians, cands, tol)

    # pass 2: label every point with its nearest grid setpoint (if within tolerance)
    sp = np.round(fixed / step) * step
    ok = np.abs(fixed - sp) <= tol
    label = np.where(ok, sp, np.nan)
    blocks: list[Block] = []
    i, n = 0, len(label)
    assigned = np.zeros(n, bool)
    while i < n:
        if np.isnan(label[i]):
            i += 1
            continue
        j = i + 1
        while j < n and label[j] == label[i]:
            j += 1
        if j - i >= s.min_points:
            rows = np.arange(i, j)
            blocks.append(Block(index=len(blocks), kind=kind, setpoint=float(label[i]) + 0.0, rows=rows,
                                hold=np.zeros(j - i, bool)))
            assigned[i:j] = True
        i = j

    # repeated setpoints
    counts: dict[float, int] = {}
    for b in blocks:
        b.repeat = counts.get(b.setpoint, 0)
        counts[b.setpoint] = b.repeat + 1
    n_set = len(counts)
    if len(blocks) != n_set:
        rep = [f"{k:g}" for k, v in counts.items() if v > 1]
        warnings.append(
            f"{len(blocks)} contiguous blocks but {n_set} distinct setpoints "
            f"(repeated: {', '.join(rep)}). Check the step/tolerance."
        )

    # base-temperature hold (RT only): trailing points that stay at the final T
    if kind == "RT":
        T = df["T"].to_numpy()
        for b in blocks:
            tb = T[b.rows]
            t_end = tb[-1]
            k = len(tb)
            while k > 0 and abs(tb[k - 1] - t_end) <= s.hold_tol_k:
                k -= 1
            if len(tb) - k >= s.hold_min_points and t_end <= np.nanmin(tb) + s.hold_tol_k:
                b.hold[k:] = True

    return BlockResult(kind=kind, step=step, tol=tol, blocks=blocks, n_transit=int((~assigned).sum()),
                       warnings=warnings, kind_scores=scores)


def block_table(data: PPMSData, res: BlockResult) -> pd.DataFrame:
    """One row per block: setpoint, n points, start/end, min/max, max deviation."""
    df = data.df
    rows = []
    for b in res.blocks:
        sub = df.iloc[b.rows]
        if res.kind == "RT":
            fixed, sweep, sp_disp, unit = sub["H"], sub["T"], b.setpoint, "T"
        else:
            fixed, sweep, sp_disp, unit = sub["T"], sub["H"], b.setpoint, "K"
        rows.append(
            {
                "block": b.index,
                f"setpoint ({unit})": sp_disp,
                "repeat": b.repeat,
                "n points": b.n,
                "hold points": int(b.hold.sum()),
                "first row": int(sub["row"].iloc[0]),
                "last row": int(sub["row"].iloc[-1]),
                "sweep start": float(sweep.iloc[0]),
                "sweep end": float(sweep.iloc[-1]),
                "sweep min": float(sweep.min()),
                "sweep max": float(sweep.max()),
                f"max |dev| ({unit})": float(np.max(np.abs(fixed - b.setpoint))),
            }
        )
    return pd.DataFrame(rows)


def _rt_branches(T: np.ndarray, hold: np.ndarray, delta: float) -> list[tuple[str, np.ndarray]]:
    """Index arrays (into the block) for cooling/warming branches, in normal->SC order."""
    idx = np.flatnonzero(~hold)
    out: list[tuple[str, np.ndarray]] = []
    if len(idx) < 2:
        return out
    segs = monotonic_segments(T[idx], delta)
    names: dict[str, int] = {}
    hold_idx = np.flatnonzero(hold)
    for k, (a, b, sign) in enumerate(segs):
        seg = idx[a : b + 1]
        if sign == 0:
            sign = -1 if T[seg[-1]] <= T[seg[0]] else 1
        name = "cool" if sign < 0 else "warm"
        c = names.get(name, 0)
        names[name] = c + 1
        if c:
            name = f"{name}{c + 1}"
        if sign < 0:
            # cooling: time order is already normal -> SC; append the hold if it follows
            if len(hold_idx) and hold_idx[0] == seg[-1] + 1:
                seg = np.concatenate([seg, hold_idx])
            out.append((name, seg))
        else:
            out.append((name, seg[::-1]))
    return out


def _rh_branches(H: np.ndarray, delta: float) -> list[tuple[str, np.ndarray]]:
    """Index arrays for RH branches (split at reversals and at H = 0), normal->SC order."""
    out: list[tuple[str, np.ndarray]] = []
    segs = monotonic_segments(H, delta)
    names: dict[str, int] = {}
    for a, b, sign in segs:
        seg = np.arange(a, b + 1)
        if sign == 0:
            continue
        for pos in (True, False):
            part = seg[H[seg] >= 0] if pos else seg[H[seg] < 0]
            if len(part) < 3:
                continue
            name = ("up" if sign > 0 else "down") + ("+" if pos else "-")
            c = names.get(name, 0)
            names[name] = c + 1
            if c:
                name = f"{name}{c + 1}"
            # |H| increasing for up+ and down-: reverse to get normal (high |H|) first
            increasing_abs = (sign > 0) == pos
            out.append((name, part[::-1] if increasing_abs else part))
    return out


def _symmetrize(curves: list[Curve]) -> list[Curve]:
    """Pair +H and -H branches with the same |H| sweep direction and average them."""
    out = []
    by_dir: dict[str, dict[str, Curve]] = {"inc": {}, "dec": {}}
    for c in curves:
        base = c.branch.rstrip("0123456789")
        direction = "inc" if base in ("up+", "down-") else "dec"
        sign = "+" if base.endswith("+") else "-"
        by_dir[direction].setdefault(sign, c)
    for direction, pair in by_dir.items():
        if "+" in pair and "-" in pair:
            cp, cm = pair["+"], pair["-"]
            mp, mm = cp.analysis_mask(), cm.analysis_mask()
            xp, rp = cp.x[mp], cp.R[mp]
            xm, rm = cm.x[mm], cm.R[mm]
            lo, hi = max(xp.min(), xm.min()), min(xp.max(), xm.max())
            grid = np.sort(xp[(xp >= lo) & (xp <= hi)])[::-1]
            if len(grid) < 3:
                continue
            op, om = np.argsort(xp), np.argsort(xm)
            r = 0.5 * (np.interp(grid, xp[op], rp[op]) + np.interp(grid, xm[om], rm[om]))
            fixed = np.full(len(grid), 0.5 * (cp.fixed_mean + cm.fixed_mean))
            out.append(
                Curve(channel=cp.channel, kind="RH", setpoint=cp.setpoint, branch=f"sym-{direction}",
                      block=cp.block, x=grid, R=r, rows=np.full(len(grid), -1), hold=np.zeros(len(grid), bool),
                      fixed=fixed, exc=None, signed_h=grid.copy(), block_repeat_suffix=cp.block_repeat_suffix)
            )
        else:
            out.extend(pair.values())
    return out


def build_curves(data: PPMSData, res: BlockResult, s: BlockSettings | None = None) -> dict[str, list[Curve]]:
    """All curves, per channel key."""
    s = s or BlockSettings()
    df = data.df
    T_all, H_all = df["T"].to_numpy(), df["H"].to_numpy()
    out: dict[str, list[Curve]] = {k: [] for k in data.channels}
    for b in res.blocks:
        suffix = f"#{b.repeat + 1}" if b.repeat else ""
        Tb, Hb = T_all[b.rows], H_all[b.rows]
        if res.kind == "RT":
            branches = _rt_branches(Tb, b.hold, s.branch_delta_k)
        else:
            branches = _rh_branches(Hb, s.branch_delta_oe / OE_PER_T)
        for key in data.channels:
            Rb = df[f"R_{key}"].to_numpy()[b.rows]
            Ib = df[f"I_{key}"].to_numpy()[b.rows] if f"I_{key}" in df else None
            block_curves = []
            for name, sel in branches:
                if res.kind == "RT":
                    x, fixed, signed = Tb[sel], Hb[sel], None
                else:
                    x, fixed, signed = np.abs(Hb[sel]), Tb[sel], Hb[sel]
                block_curves.append(
                    Curve(channel=key, kind=res.kind, setpoint=b.setpoint, branch=name, block=b.index,
                          x=x, R=Rb[sel], rows=b.rows[sel], hold=b.hold[sel].copy(), fixed=fixed,
                          exc=None if Ib is None else Ib[sel], signed_h=signed, block_repeat_suffix=suffix)
                )
            if res.kind == "RH" and s.symmetrize:
                block_curves = _symmetrize(block_curves)
            out[key].extend(block_curves)
    return out

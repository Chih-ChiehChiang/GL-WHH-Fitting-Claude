"""Synthetic PPMS-like data with known Tc, Hc2(T) and kink positions (for tests and demos).

Channel 2 (Bridge 2): one WHH transition, Tc = 6.0 K, S = 1.5 T/K, sloped normal state.
Channel 3 (Bridge 3): two components (65 % with Tc = 5.5 K, 35 % with Tc = 5.1 K, both
S = 2.5 T/K) -> a shoulder (kink) between the two steps, plus a fake excitation range
switch at R = 0.2 Rn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .models import Context, WHH

_WHH = WHH()
_CTX = Context()


@dataclass
class Truth:
    tc_a: float = 6.0
    s_a: float = 1.5
    rn_a: float = 100.0
    tc_b1: float = 5.5
    tc_b2: float = 5.1
    s_b: float = 2.5
    w_b1: float = 0.65
    rn_b: float = 50.0
    width_T: float = 0.06  # K
    width_H: float = 0.06  # T
    width_b: float = 0.1  # K, channel 3 (R(T))
    noise_frac: float = 2e-4
    slope_n: float = 0.002  # relative normal-state slope per K
    hall_frac: float = 0.01  # odd-in-H term per tesla (relative to Rn), RH files
    switch_frac: float = 0.2  # Ch3 excitation switches below this R/Rn
    fields: list[float] = field(default_factory=lambda: [round(0.5 * i, 3) for i in range(11)])  # T
    temps: list[float] = field(default_factory=lambda: [2.0, 3.0, 4.0, 5.0])  # K
    t_base: float = 1.8
    t_top: float = 8.0

    def hc2_a(self, T):
        return _WHH.hc2(np.asarray(T, float), {"Tc": self.tc_a, "S": self.s_a}, _CTX)

    def tc_a_of_h(self, H):
        return _t_of_h_unique(H, {"Tc": self.tc_a, "S": self.s_a})

    def tc_b_of_h(self, H, which: int):
        tc = self.tc_b1 if which == 1 else self.tc_b2
        return _t_of_h_unique(H, {"Tc": tc, "S": self.s_b})

    def hc2_b(self, T, which: int):
        tc = self.tc_b1 if which == 1 else self.tc_b2
        return _WHH.hc2(np.asarray(T, float), {"Tc": tc, "S": self.s_b}, _CTX)


def _t_of_h_unique(H, p: dict) -> np.ndarray:
    """WHH Tc(H), solved once per distinct field value."""
    H = np.atleast_1d(np.asarray(H, float))
    u, inv = np.unique(H, return_inverse=True)
    return _WHH.t_of_h(u, p, _CTX)[inv].reshape(H.shape)


def _step(u):
    return 0.5 * (1 + np.tanh(u))


def r_a_T(T, H, tr: Truth):
    rn = tr.rn_a * (1 + tr.slope_n * (T - tr.t_top))
    return rn * _step((T - tr.tc_a_of_h(H)) / tr.width_T)


def r_b_T(T, H, tr: Truth):
    rn = tr.rn_b * (1 + tr.slope_n * (T - tr.t_top))
    f = tr.w_b1 * _step((T - tr.tc_b_of_h(H, 1)) / tr.width_b) + (1 - tr.w_b1) * _step(
        (T - tr.tc_b_of_h(H, 2)) / tr.width_b)
    return rn * f


def true_kink_T(H: float, tr: Truth) -> float:
    """Position of the local minimum of dR/dT of channel 3 between its two steps."""
    t1, t2 = float(tr.tc_b_of_h([H], 1)[0]), float(tr.tc_b_of_h([H], 2)[0])
    T = np.linspace(t2, t1, 20001)
    R = r_b_T(T, np.full_like(T, H), tr)
    d = np.gradient(R, T)
    return float(T[np.argmin(d)])


def make_rt(tr: Truth | None = None, seed: int = 1, n_cool: int = 310, n_hold: int = 40) -> pd.DataFrame:
    tr = tr or Truth()
    rng = np.random.default_rng(seed)
    cols = ["time", "T", "H", "Ra", "Rb", "Ia", "Ib"]
    parts = []
    prev_H = None
    for H in tr.fields:
        if prev_H is not None:  # field ramp at base temperature (transit points, no R)
            h = np.linspace(prev_H, H, 6)[1:-1]
            parts.append(pd.DataFrame({"T": tr.t_base, "H": h, "Ra": np.nan, "Rb": np.nan, "Ia": 100.0,
                                       "Ib": 100.0}))
        Tset = np.concatenate([np.linspace(tr.t_top, tr.t_base, n_cool), np.full(n_hold, tr.t_base)])
        n = len(Tset)
        T = Tset + rng.normal(0, 1e-3, n)
        Hm = H + rng.normal(0, 0.5e-4, n)
        Hc = np.full(n, H)
        ra = r_a_T(T, Hc, tr) + rng.normal(0, tr.noise_frac * tr.rn_a, n)
        rb_clean = r_b_T(T, Hc, tr)
        low = rb_clean < tr.switch_frac * tr.rn_b
        rb = rb_clean + rng.normal(0, tr.noise_frac * tr.rn_b, n) + np.where(low, 1e-4 * tr.rn_b, 0.0)
        parts.append(pd.DataFrame({"T": T, "H": Hm, "Ra": ra, "Rb": rb, "Ia": 100.0,
                                   "Ib": np.where(low, 30.0, 100.0)}))
        prev_H = H
    df = pd.concat(parts, ignore_index=True)
    df["time"] = 5.0 * np.arange(len(df))
    return df[cols]


def make_rh(tr: Truth | None = None, seed: int = 2, dH: float = 0.025, Hmax: float = 8.0) -> pd.DataFrame:
    tr = tr or Truth()
    rng = np.random.default_rng(seed)
    up1 = np.arange(0, Hmax + dH / 2, dH)
    down = np.arange(Hmax, -Hmax - dH / 2, -dH)
    up2 = np.arange(-Hmax, dH / 2, dH)
    sweep = np.concatenate([up1, down[1:], up2[1:]])
    rows = []
    t = 0.0
    prev_T = None
    for Ts in tr.temps:
        if prev_T is not None:
            for tt in np.linspace(prev_T, Ts, 6)[1:-1]:
                rows.append((t, tt, 0.0, np.nan, np.nan, 100.0, 100.0))
                t += 5
        hc_a = float(tr.hc2_a([Ts])[0])
        hc_b1, hc_b2 = float(tr.hc2_b([Ts], 1)[0]), float(tr.hc2_b([Ts], 2)[0])
        for H0 in sweep:
            T = Ts + rng.normal(0, 2e-3)
            H = H0 + rng.normal(0, 0.5e-4)
            ra = tr.rn_a * _step((abs(H) - hc_a) / tr.width_H) * (1 + tr.hall_frac * H)
            ra += rng.normal(0, tr.noise_frac * tr.rn_a)
            fb = tr.w_b1 * _step((abs(H) - hc_b1) / tr.width_H) + (1 - tr.w_b1) * _step((abs(H) - hc_b2) / tr.width_H)
            rb = tr.rn_b * fb + rng.normal(0, tr.noise_frac * tr.rn_b)
            rows.append((t, T, H, ra, rb, 100.0, 100.0))
            t += 2
        prev_T = Ts
    return pd.DataFrame(rows, columns=["time", "T", "H", "Ra", "Rb", "Ia", "Ib"])


def to_ppms(df: pd.DataFrame) -> pd.DataFrame:
    """Rename to PPMS column names; field in Oe."""
    return pd.DataFrame({
        "Time Stamp (sec)": df["time"],
        "Temperature (K)": df["T"],
        "Magnetic Field (Oe)": df["H"] * 1e4,
        "Bridge 2 Resistance (Ohms)": df["Ra"],
        "Bridge 3 Resistance (Ohms)": df["Rb"],
        "Bridge 2 Excitation (uA)": df["Ia"],
        "Bridge 3 Excitation (uA)": df["Ib"],
    })


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    to_ppms(df).to_csv(path, index=False, float_format="%.7g")
    return path


def write_dat(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a PPMS-style .dat file ([Header] ... [Data])."""
    path = Path(path)
    p = to_ppms(df)
    p.insert(0, "Comment", "")
    header = "[Header]\nTITLE,Synthetic Hc2 test data\nBYAPP,hc2 synth\nINFO,Synthetic,SAMPLE\n[Data]\n"
    path.write_text(header + p.to_csv(index=False, float_format="%.7g"), encoding="latin-1")
    return path


def write_examples(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return [write_csv(make_rt(), folder / "synthetic_RT.csv"),
            write_csv(make_rh(), folder / "synthetic_RH.csv"),
            write_dat(make_rt(seed=3), folder / "synthetic_RT.dat")]

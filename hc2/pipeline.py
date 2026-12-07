"""Run the whole analysis of one file with one set of settings."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import artefacts as _art
from . import criteria as _crit
from . import errors as _err
from . import kinks as _kinks
from .blocks import BlockResult, Curve, block_table, build_curves, detect_blocks
from .fit import FitConfig, FitResult, fit
from .io import PPMSData, load_ppms
from .normal import RnResult, compute_rn
from .session import Settings


@dataclass
class Analysis:
    data: PPMSData
    settings: Settings
    blocks: BlockResult
    block_table: pd.DataFrame
    curves: dict[str, list[Curve]]
    rn: dict[str, dict[str, RnResult]]
    floors: dict[str, _crit.NoiseFloor]
    criteria: pd.DataFrame
    points: pd.DataFrame  # criteria points + kink points (criterion "kink")
    kinks: pd.DataFrame
    artefacts: pd.DataFrame
    fits: list[FitResult] = field(default_factory=list)
    fit_errors: list[str] = field(default_factory=list)

    @property
    def tag(self) -> str:
        return self.settings.tag or self.data.tag

    @property
    def kind(self) -> str:
        return self.blocks.kind

    def channel_name(self, key: str) -> str:
        return self.settings.channel_names.get(key) or self.data.channels[key].name

    @property
    def channel_names(self) -> dict[str, str]:
        return {k: self.channel_name(k) for k in self.data.channels}

    def curve(self, channel: str, curve_id: str) -> Curve | None:
        for c in self.curves.get(channel, []):
            if c.id == curve_id:
                return c
        return None

    def warnings(self) -> list[str]:
        w = list(self.data.notes) + list(self.blocks.warnings) + list(self.fit_errors)
        for ch, fl in self.floors.items():
            if not np.isfinite(fl.threshold):
                w.append(f"{self.channel_name(ch)}: no zero-resistance threshold ({fl.source})")
        return w


def analyse_data(data: PPMSData, settings: Settings | None = None, do_fits: bool = True) -> Analysis:
    s = settings or Settings()
    data.rename_channels(s.channel_names)
    br = detect_blocks(data, s.blocks)
    bt = block_table(data, br)
    curves = build_curves(data, br, s.blocks)
    rn = {ch: {c.id: compute_rn(c, s.rn_for(ch)) for c in cs} for ch, cs in curves.items()}
    floors = {ch: _crit.noise_floor(cs, rn[ch], s.criteria.zero) for ch, cs in curves.items()}
    names = {k: s.channel_names.get(k) or data.channels[k].name for k in data.channels}
    crit_table, points = _crit.evaluate(curves, rn, floors, s.criteria, names)
    kinks = _kinks.detect_all(curves, {ch: {cid: r.value for cid, r in d.items()} for ch, d in rn.items()}, s.kinks)
    kp = _kinks.kink_points(kinks, names)
    if len(kp):
        points = pd.concat([points, kp], ignore_index=True)
    # error bars: the parts are always computed; the settings combine them (cheap to redo)
    points = _err.apply(_err.components(points, curves, rn, floors), s.errors)
    arte = _art.check_all(curves, s.artefacts.get("exc_rel_tol", 0.01), s.artefacts.get("t_tol", 0.02))
    a = Analysis(data=data, settings=s, blocks=br, block_table=bt, curves=curves, rn=rn, floors=floors,
                 criteria=crit_table, points=points, kinks=kinks, artefacts=arte)
    if do_fits:
        run_fits(a)
    return a


def analyse_file(path: str | Path, settings: Settings | None = None, do_fits: bool = True) -> Analysis:
    return analyse_data(load_ppms(path), settings, do_fits)


def fit_configs(a: Analysis) -> list[FitConfig]:
    """The fits to run: those stored in the session, or the automatic ones."""
    s = a.settings
    if s.fits:
        return [f for f in s.fits if f.enabled]
    af = s.auto_fit
    if not af.get("enabled", True):
        return []
    crits = af.get("criteria") or ["50%Rn"]
    if crits == "all":
        crits = s.criteria.labels()
    mode = af.get("mode", "auto")
    if mode == "auto":
        mode = "T" if a.kind == "RT" else "H"
    out = []
    for ch in a.curves:
        for crit in crits:
            for m in af.get("models", ["whh"]):
                out.append(FitConfig(channel=ch, criterion=crit, model=m, source="both", mode=mode))
    return out


def run_fits(a: Analysis) -> None:
    a.fits, a.fit_errors = [], []
    for cfg in fit_configs(a):
        try:
            r = fit(a.points, cfg, a.settings.context)
            if r.n == 0:
                a.fit_errors.append(f"{a.channel_name(cfg.channel)} {cfg.criterion} {cfg.model}: no points")
                continue
            a.fits.append(r)
        except Exception as exc:  # report, do not stop the batch
            a.fit_errors.append(f"{a.channel_name(cfg.channel)} {cfg.criterion} {cfg.model}: {exc}")

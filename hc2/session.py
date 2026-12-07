"""All analysis settings, saved and loaded as a JSON "session" file.

Loading a session plus the same data file reproduces every result exactly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .blocks import BlockSettings
from .criteria import CriteriaSettings
from .errors import ErrorSettings
from .fit import FitConfig
from .kinks import KinkSettings
from .models import Context
from .normal import RnSettings

SESSION_VERSION = 1


def _default_plot() -> dict:
    return {"size": "single", "logy": False, "normalized": False, "hide_hold": True, "show_levels": True,
            "hidden_curves": []}


def _default_auto_fit() -> dict:
    return {"enabled": True, "models": ["whh", "gl3d"], "criteria": ["50%Rn"], "mode": "auto"}


@dataclass
class Settings:
    tag: str | None = None  # dataset tag; None = from the file name
    blocks: BlockSettings = field(default_factory=BlockSettings)
    channel_names: dict[str, str] = field(default_factory=dict)
    rn_default: RnSettings = field(default_factory=RnSettings)
    rn: dict[str, RnSettings] = field(default_factory=dict)  # per channel overrides
    criteria: CriteriaSettings = field(default_factory=CriteriaSettings)
    context: Context = field(default_factory=Context)
    kinks: KinkSettings = field(default_factory=KinkSettings)
    errors: ErrorSettings = field(default_factory=ErrorSettings)  # error bars of the H-T points
    fits: list[FitConfig] = field(default_factory=list)
    auto_fit: dict = field(default_factory=_default_auto_fit)
    plot: dict = field(default_factory=_default_plot)
    artefacts: dict = field(default_factory=lambda: {"exc_rel_tol": 0.01, "t_tol": 0.02})
    export: dict = field(default_factory=lambda: {"formats": ["png", "pdf", "svg"], "dpi": 400,
                                                              "curve_points": 300})

    def rn_for(self, channel: str) -> RnSettings:
        return self.rn.get(channel, self.rn_default)

    def to_dict(self) -> dict:
        return {
            "version": SESSION_VERSION,
            "tag": self.tag,
            "blocks": self.blocks.to_dict(),
            "channel_names": dict(self.channel_names),
            "rn_default": self.rn_default.to_dict(),
            "rn": {k: v.to_dict() for k, v in self.rn.items()},
            "criteria": self.criteria.to_dict(),
            "context": self.context.to_dict(),
            "kinks": self.kinks.to_dict(),
            "errors": self.errors.to_dict(),
            "fits": [f.to_dict() for f in self.fits],
            "auto_fit": dict(self.auto_fit),
            "plot": dict(self.plot),
            "artefacts": dict(self.artefacts),
            "export": dict(self.export),
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "Settings":
        d = d or {}
        s = cls()
        s.tag = d.get("tag")
        s.blocks = BlockSettings.from_dict(d.get("blocks"))
        s.channel_names = dict(d.get("channel_names", {}))
        s.rn_default = RnSettings.from_dict(d.get("rn_default"))
        s.rn = {k: RnSettings.from_dict(v) for k, v in d.get("rn", {}).items()}
        s.criteria = CriteriaSettings.from_dict(d.get("criteria"))
        s.context = Context.from_dict(d.get("context"))
        s.kinks = KinkSettings.from_dict(d.get("kinks"))
        s.errors = ErrorSettings.from_dict(d.get("errors"))
        s.fits = [FitConfig.from_dict(f) for f in d.get("fits", [])]
        s.auto_fit = {**_default_auto_fit(), **d.get("auto_fit", {})}
        s.plot = {**_default_plot(), **d.get("plot", {})}
        s.artefacts = {**s.artefacts, **d.get("artefacts", {})}
        s.export = {**s.export, **d.get("export", {})}
        return s

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Settings":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

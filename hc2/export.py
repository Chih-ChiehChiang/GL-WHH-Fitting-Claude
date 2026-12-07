"""Export: figures (PNG 400 dpi, PDF, SVG), CSV tables, Origin-ready CSV, session JSON, report.

Every output file name starts with the dataset tag, so outputs from different files never
overwrite each other.
"""
from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plotting
from .criteria import ZERO_LABEL
from .pipeline import Analysis

FORMATS = ("png", "pdf", "svg")


def safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_.=" else "_" for ch in str(s)).strip("_")


def save_figure(fig, base: Path, formats=FORMATS, dpi: int = 400) -> list[Path]:
    out = []
    for fmt in formats:
        p = base.with_suffix(f".{fmt}")
        fig.savefig(p, dpi=dpi if fmt == "png" else None, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out


def figure_bytes(fig, fmt: str = "png", dpi: int = 400) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------------------
# tables


def fit_params_table(a: Analysis) -> pd.DataFrame:
    return pd.DataFrame([f.row(a.settings.context, a.tag) for f in a.fits])


def fit_curves_table(a: Analysis) -> pd.DataFrame:
    parts = []
    for f in a.fits:
        c = f.curve.copy()
        c.insert(0, "model", f.config.model)
        c.insert(0, "criterion", f.config.criterion)
        c.insert(0, "channel", a.channel_name(f.config.channel))
        parts.append(c.rename(columns={"T": "T (K)", "H": "H (T)"}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def residuals_table(a: Analysis) -> pd.DataFrame:
    parts = []
    for f in a.fits:
        p = f.points.copy()
        p.insert(0, "model", f.config.model)
        p.insert(0, "fit criterion", f.config.criterion)
        parts.append(p)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def criteria_table(a: Analysis) -> pd.DataFrame:
    t = a.criteria.copy()
    unit = "K" if a.kind == "RT" else "T"
    ren = {lab: f"{lab} ({unit})" for lab in a.settings.criteria.labels()}
    ren.update({f"{lab} res": f"{lab} resolution ({unit})" for lab in a.settings.criteria.labels()})
    t = t.rename(columns=ren)
    t = t.rename(columns={"setpoint": "setpoint (T)" if a.kind == "RT" else "setpoint (K)",
                          "fixed_mean": "measured H (T)" if a.kind == "RT" else "measured T (K)"})
    return t


def block_files(a: Analysis) -> dict[str, bytes]:
    """One CSV per setpoint (all channels), keyed by file name."""
    df = a.data.df
    out: dict[str, bytes] = {}
    for b in a.blocks.blocks:
        sub = df.iloc[b.rows].copy()
        sub.insert(1, "base-T hold", b.hold)
        cols = {"row": "file row", "T": "T (K)", "H": "H (T)", "time": "time (s)"}
        for k in a.data.channels:
            cols[f"R_{k}"] = f"{a.channel_name(k)} R (Ohm)"
            cols[f"I_{k}"] = f"{a.channel_name(k)} excitation"
        sub = sub.rename(columns=cols)
        sp = f"H={b.setpoint:g}T" if a.kind == "RT" else f"T={b.setpoint:g}K"
        rep = f"_{b.repeat + 1}" if b.repeat else ""
        out[f"{a.tag}_{sp}{rep}.csv"] = sub.to_csv(index=False).encode()
    return out


def curves_zip_bytes(a: Analysis) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in block_files(a).items():
            z.writestr(name, data)
    return buf.getvalue()


def origin_columns(a: Analysis, channel: str) -> list[tuple[str, str, np.ndarray]]:
    """(long name, unit, values) columns: points per criterion as (T, H) pairs, kink T*, fit curves."""
    cols: list[tuple[str, str, np.ndarray]] = []
    p = a.points[a.points["channel"] == channel]
    crits = a.settings.criteria.labels() + (["kink"] if (p["criterion"] == "kink").any() else [])
    for crit in crits:
        for src in ("RT", "RH"):
            q = p[(p["criterion"] == crit) & (p["source"] == src)].sort_values("H")
            if q.empty:
                continue
            cols.append((f"T {crit} ({src})", "K", q["T"].to_numpy()))
            cols.append((f"H {crit} ({src})", "T", q["H"].to_numpy()))
    for f in a.fits:
        if f.config.channel != channel:
            continue
        nm = f"{f.config.model} {f.config.criterion}"
        cols.append((f"T fit {nm}", "K", f.curve["T"].to_numpy()))
        cols.append((f"H fit {nm}", "T", f.curve["H"].to_numpy()))
    return cols


def origin_csv_text(a: Analysis, channel: str) -> str:
    cols = origin_columns(a, channel)
    n = max((len(c[2]) for c in cols), default=0)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([c[0] for c in cols])  # long name
    w.writerow([c[1] for c in cols])  # units
    w.writerow([a.channel_name(channel)] * len(cols))  # comments
    for i in range(n):
        w.writerow(["" if i >= len(c[2]) or not np.isfinite(c[2][i]) else f"{c[2][i]:.7g}" for c in cols])
    return buf.getvalue()


def report_text(a: Analysis) -> str:
    s = a.settings
    L = [f"Hc2 analysis report: {a.tag}", "=" * 60, f"file: {a.data.path}",
         f"type: {'R(T) at fixed fields' if a.kind == 'RT' else 'R(H) at fixed temperatures'}",
         f"sample: {s.context.sample or '-'}   orientation: "
         f"{'in-plane (H || film)' if s.context.orientation == 'in' else 'out-of-plane (H perp film)'}   "
         f"d = {s.context.d_nm:g} nm",
         f"blocks: {len(a.blocks.blocks)}, distinct setpoints: {len(a.blocks.setpoints)}, "
         f"step: {a.blocks.step:g} {'T' if a.kind == 'RT' else 'K'}, transit rows: {a.blocks.n_transit}", ""]
    w = a.warnings()
    if w:
        L += ["Warnings:"] + [f"  - {x}" for x in w] + [""]
    L.append("Criteria: " + ", ".join(s.criteria.labels()))
    L.append("Rn methods: " + ", ".join(f"{a.channel_name(ch)}={s.rn_for(ch).method}" for ch in a.curves))
    for ch, fl in a.floors.items():
        L.append(f"  {a.channel_name(ch)} zero threshold: {fl.threshold:.4g} Ohm ({fl.source}; "
                 f"mean {fl.mean:.3g}, sd {fl.sd:.3g}, n {fl.n}, k {s.criteria.zero.k:g})")
    flagged = a.criteria[a.criteria["flags"].astype(str) != ""]
    L.append(f"Curves with flags: {len(flagged)} of {len(a.criteria)}")
    for _, r in flagged.iterrows():
        L.append(f"  {r['channel_name']} {r['curve_id']}: {r['flags']}")
    L.append("")
    L.append("Fits:")
    for f in a.fits:
        cfg = f.config
        L.append(f"  [{a.channel_name(cfg.channel)} | {cfg.criterion} | {cfg.model} | fit on {cfg.mode}] "
                 f"n={f.n}, chi2_red={f.chi2_red:.3g}, rms T={f.rms_T * 1e3:.2f} mK, success={f.success}")
        for p in f.params:
            e = f.errors.get(p.name, np.nan)
            L.append(f"      {p.name:6s} = {p.value:.5g} ± {e:.2g} {p.unit}{' (fixed)' if p.fixed else ''}")
        for k, v in f.derived.items():
            e = f.derived_err.get(k)
            L.append(f"      {k} = {v:.5g}" + (f" ± {e:.2g}" if e is not None and np.isfinite(e) else ""))
        for x in f.warnings:
            L.append(f"      ! {x}")
    L.append("")
    n_k = (a.kinks["type"] != "upturn").sum() if len(a.kinks) else 0
    n_u = (a.kinks["type"] == "upturn").sum() if len(a.kinks) else 0
    L.append(f"Kinks/shoulders: {n_k}, upturns: {n_u}, artefact flags: {len(a.artefacts)}")
    L.append("")
    L.append("Definitions: fractions of Rn = first crossing on cooling (R(T)) or on increasing |H| (R(H)), "
             f"linear interpolation; {ZERO_LABEL} = crossing after the last point above mean + k sd of the noise floor.")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------
# everything


def export_all(a: Analysis, outdir: str | Path, figures: bool = True) -> list[Path]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tag = safe(a.tag)
    fmts = tuple(a.settings.export.get("formats", FORMATS))
    dpi = int(a.settings.export.get("dpi", 400))
    size = a.settings.plot.get("size", "single")
    written: list[Path] = []

    def wcsv(df: pd.DataFrame, name: str):
        p = out / f"{tag}_{name}.csv"
        df.to_csv(p, index=False)
        written.append(p)

    wcsv(a.block_table, "blocks")
    wcsv(criteria_table(a), "criteria")
    wcsv(a.points, "HT_points")
    wcsv(a.kinks, "kinks")
    wcsv(a.artefacts, "artefacts")
    wcsv(fit_params_table(a), "fit_parameters")
    wcsv(fit_curves_table(a), "fit_curves")
    wcsv(residuals_table(a), "fit_residuals")
    p = out / f"{tag}_curves_per_setpoint.zip"
    p.write_bytes(curves_zip_bytes(a))
    written.append(p)
    for ch in a.curves:
        p = out / f"{tag}_{safe(a.channel_name(ch))}_origin.csv"
        p.write_text(origin_csv_text(a, ch), encoding="utf-8")
        written.append(p)
    p = out / f"{tag}_session.json"
    a.settings.save(p)
    written.append(p)
    p = out / f"{tag}_report.txt"
    p.write_text(report_text(a), encoding="utf-8")
    written.append(p)

    if figures:
        pl = a.settings.plot
        hp_tc = max([f.pdict.get("Tc", 0) for f in a.fits], default=0) or None
        for ch in a.curves:
            cn = safe(a.channel_name(ch))
            fig = plotting.plot_curves(a, ch, size=size, normalized=pl.get("normalized", False),
                                       logy=pl.get("logy", False), hide_hold=pl.get("hide_hold", True),
                                       show_levels=pl.get("show_levels", True), hidden=pl.get("hidden_curves"))
            written += save_figure(fig, out / f"{tag}_{cn}_R{'T' if a.kind == 'RT' else 'H'}", fmts, dpi)
            fits = [f for f in a.fits if f.config.channel == ch]
            if fits:
                names = a.channel_names
                for panel, suffix in (("both", "fits"), ("main", "fits_main"), ("resid", "fits_residuals")):
                    fig = plotting.plot_fits(fits, size=size, panel=panel, channel_names=names)
                    written += save_figure(fig, out / f"{tag}_{cn}_{suffix}", fmts, dpi)
        if len(a.points):
            fig = plotting.plot_ht(a.points, size=size, channel_names=a.channel_names, hp_tc=hp_tc)
            written += save_figure(fig, out / f"{tag}_HT_diagram", fmts, dpi)
    return written

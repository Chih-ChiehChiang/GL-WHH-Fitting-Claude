"""Export: figures (PNG 400 dpi, PDF, SVG), CSV tables, Origin-ready CSV, session JSON, report.

Every output file name starts with the dataset tag, so outputs from different files never
overwrite each other. Outputs go to ``<data folder>/Exported results/<tag>/``, sorted into
the subfolders ``Figures``, ``Extracted data`` and ``Fits``; the report and the session file
stay at the top of the dataset folder.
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
from .fit import model_curve
from .models import Context, get_model
from .pipeline import Analysis

FORMATS = ("png", "pdf", "svg")
EXPORT_DIR = "Exported results"
FIG_DIR, DATA_DIR, FIT_DIR = "Figures", "Extracted data", "Fits"


def subfolder(file_name: str) -> str:
    """Subfolder of the dataset's output folder that a file belongs in ('' = top level)."""
    name = Path(file_name).name.lower()
    if name.endswith((".png", ".pdf", ".svg")):
        return FIG_DIR
    if name.endswith(("_session.json", "_report.txt")):
        return ""
    if "fit" in name or "parameter_meanings" in name or "anisotropy" in name:
        return FIT_DIR
    return DATA_DIR


def output_path(outdir: str | Path, file_name: str) -> Path:
    """Where a file goes in a dataset's output folder (the subfolder is created)."""
    d = Path(outdir) / subfolder(file_name)
    d.mkdir(parents=True, exist_ok=True)
    return d / file_name


def default_outdir(data_path: str | Path, tag: str) -> Path:
    """``<folder of the data file>/Exported results/<tag>`` (a long tag is shortened)."""
    return Path(data_path).parent / EXPORT_DIR / short(tag, 40)


def safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_.=" else "_" for ch in str(s)).strip("_")


def short(s: str, n: int = 40) -> str:
    """``safe(s)`` cut to at most ``n`` characters; a cut name ends in a 6-character hash of
    the full name so that different long names stay different (Windows paths are limited to
    260 characters, and zip files are often extracted into a folder named after the zip)."""
    s = safe(s)
    if len(s) <= n:
        return s
    import hashlib
    return s[: n - 7].rstrip("_.-") + "~" + hashlib.sha1(s.encode()).hexdigest()[:6]


def save_figure(fig, base: Path, formats=FORMATS, dpi: int = 400) -> list[Path]:
    out = []
    for fmt in formats:
        p = base.parent / f"{base.name}.{fmt}"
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


# --- fit results (usable for any list of FitResult, e.g. the fits shown in the GUI) ----


def _curve(f, n_points: int | None) -> pd.DataFrame:
    """The fit curve from T ~ 0 to Tc; recomputed on ``n_points`` points if given."""
    if n_points and n_points != len(f.curve):
        return model_curve(f.config.model, f.pdict, f.context, int(n_points))
    return f.curve


def _fit_label(f, names: dict | None) -> str:
    names = names or {}
    return f"{names.get(f.config.channel, f.config.channel)} {f.config.criterion} {f.config.model}"


def fits_params_df(fits: list, ctx: Context, tag: str = "", names: dict | None = None) -> pd.DataFrame:
    """One row per fit: parameters with 1-sigma errors and fixed flags, fit statistics,
    derived quantities (Hc2(0), slope, coherence lengths, Hc2(0)/Hp) and warnings."""
    names = names or {}
    rows = []
    for f in fits:
        r = f.row(ctx, tag)
        r["channel name"] = names.get(f.config.channel, f.config.channel)
        rows.append(r)
    return pd.DataFrame(rows)


def fits_curves_df(fits: list, names: dict | None = None, n_points: int | None = None) -> pd.DataFrame:
    """Fit curves in long format: channel, criterion, model, T (K), H (T)."""
    names = names or {}
    parts = []
    for f in fits:
        c = _curve(f, n_points).copy()
        c.insert(0, "model", f.config.model)
        c.insert(0, "criterion", f.config.criterion)
        c.insert(0, "channel", names.get(f.config.channel, f.config.channel))
        parts.append(c.rename(columns={"T": "T (K)", "H": "H (T)"}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fits_curves_origin_text(fits: list, names: dict | None = None, n_points: int | None = None,
                            with_points: bool = True) -> str:
    """Origin-ready CSV: (T, H) column pairs for the fitted points and every fit curve,
    with long-name, unit and comment header rows."""
    cols: list[tuple[str, str, str, np.ndarray]] = []
    seen = set()
    for f in fits:
        lab = _fit_label(f, names)
        key = (f.config.channel, f.config.criterion, f.config.source)
        if with_points and key not in seen:
            seen.add(key)
            u = f.points[f.points["used"]].sort_values("H")
            pl = f"{(names or {}).get(f.config.channel, f.config.channel)} {f.config.criterion} points"
            cols += [(f"T {pl}", "K", "data", u["T"].to_numpy()), (f"H {pl}", "T", "data", u["H"].to_numpy())]
            if "sigma_T" in u and "sigma_H" in u and (u["sigma_T"].notna().any() or u["sigma_H"].notna().any()):
                cols += [(f"sigma T {pl}", "K", "error", u["sigma_T"].to_numpy(float)),
                         (f"sigma H {pl}", "T", "error", u["sigma_H"].to_numpy(float))]
        c = _curve(f, n_points)
        cols += [(f"T fit {lab}", "K", "fit", c["T"].to_numpy()), (f"H fit {lab}", "T", "fit", c["H"].to_numpy())]
    return _origin_text(cols)


def fits_residuals_df(fits: list, names: dict | None = None) -> pd.DataFrame:
    """Every point of every fit (used and excluded) with T_fit, H_fit and residuals."""
    names = names or {}
    parts = []
    for f in fits:
        p = f.points.copy()
        p.insert(0, "model", f.config.model)
        p.insert(0, "fit criterion", f.config.criterion)
        p.insert(0, "fit channel", names.get(f.config.channel, f.config.channel))
        parts.append(p)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fits_result_text(fits: list, names: dict | None = None, ctx: Context | None = None,
                     glossary: bool = True) -> str:
    """Human-readable fit results: parameters ± 1 sigma (with their names), statistics,
    derived values, warnings, and (``glossary``) the physical meaning of every parameter."""
    L = []
    if ctx is not None:
        L.append(f"sample: {ctx.sample or '-'}   orientation: "
                 f"{'in-plane (H || film)' if ctx.orientation == 'in' else 'out-of-plane (H perp film)'}   "
                 f"d = {ctx.d_nm:g} nm")
    for f in fits:
        cfg = f.config
        m = get_model(cfg.model)
        rng = ", ".join(f"{k} = {v:g}" for k, v in (("H min", cfg.Hmin), ("H max", cfg.Hmax), ("T min", cfg.Tmin),
                                                     ("T max", cfg.Tmax)) if v is not None)
        L.append("")
        L.append(f"[{_fit_label(f, names)}]  {m.name}, least squares on {cfg.mode}, points from {cfg.source}"
                 + (f", range {rng}" if rng else "") + (f", {len(cfg.excluded)} excluded" if cfg.excluded else ""))
        L.append(f"  n = {f.n}, dof = {f.dof}, reduced chi2 = {f.chi2_red:.4g}, RMS residual "
                 f"{f.rms_T * 1e3:.4g} mK / {f.rms_H * 1e3:.4g} mT, converged = {f.success}")
        for p in f.params:
            e = f.errors.get(p.name, np.nan)
            L.append(f"  {p.name:6s} = {p.value:.6g} ± {e:.2g} {p.unit}{'  (fixed)' if p.fixed else ''}"
                     f"   [{m.describe(p.name)[0]}: {m.describe(p.name)[1]}]")
        for k, v in f.derived.items():
            e = f.derived_err.get(k)
            L.append(f"  {k} = {v:.6g}" + (f" ± {e:.2g}" if e is not None and np.isfinite(e) else ""))
        for w in f.warnings:
            L.append(f"  ! {w}")
    text = "\n".join(L).lstrip("\n") + "\n"
    if glossary and fits:
        text += "\n" + glossary_text(fits)
    return text


def parameter_glossary(fits: list) -> pd.DataFrame:
    """Name, symbol, unit and physical meaning of every fit parameter and derived quantity
    of the given fits."""
    from .fit import DERIVED_INFO

    rows, seen = [], set()
    for f in fits:
        m = get_model(f.config.model)
        for p in f.params:
            if (m.key, p.name) in seen:
                continue
            seen.add((m.key, p.name))
            sym, full, meaning = m.describe(p.name)
            rows.append({"model": m.name, "kind": "fit parameter", "parameter": p.name, "symbol": sym,
                         "unit": p.unit, "name": full, "meaning": meaning})
    for f in fits:
        for k in f.derived:
            if ("derived", k) in seen:
                continue
            seen.add(("derived", k))
            rows.append({"model": "all", "kind": "derived quantity", "parameter": k, "symbol": "", "unit": "",
                         "name": k, "meaning": DERIVED_INFO.get(k, "")})
    return pd.DataFrame(rows)


def glossary_text(fits: list) -> str:
    """The parameter glossary as plain text."""
    g = parameter_glossary(fits)
    if g.empty:
        return ""
    L = ["Parameter meanings", "------------------"]
    for model, part in g[g["kind"] == "fit parameter"].groupby("model", sort=False):
        L.append(f"{model}:")
        for _, r in part.iterrows():
            unit = f" [{r['unit']}]" if r["unit"] else ""
            L.append(f"  {r['parameter']} = {r['symbol']}{unit}: {r['name']}. {r['meaning']}".rstrip())
    L.append("Derived quantities:")
    for _, r in g[g["kind"] == "derived quantity"].iterrows():
        L.append(f"  {r['parameter']}: {r['meaning']}")
    return "\n".join(L) + "\n"


def fits_zip_bytes(fits: list, ctx: Context, tag: str, names: dict | None = None, n_points: int | None = None,
                   figures: bool = True, size: str = "single", formats=FORMATS, dpi: int = 400,
                   fig_style: dict | None = None, error_bars: bool = False) -> bytes:
    """Everything about a set of fits in one zip: parameters, curves (long and Origin),
    residuals, the text result and the fit figure. Files inside have short fixed names
    (fit_parameters.csv, ...): the zip's own name says which data set they belong to, and
    repeating it inside made paths too long for Windows once the zip was extracted."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("fit_parameters.csv", fits_params_df(fits, ctx, tag, names).to_csv(index=False))
        z.writestr("fit_curves.csv", fits_curves_df(fits, names, n_points).to_csv(index=False))
        z.writestr("fit_curves_origin.csv", fits_curves_origin_text(fits, names, n_points))
        z.writestr("fit_residuals.csv", fits_residuals_df(fits, names).to_csv(index=False))
        z.writestr("fit_results.txt", fits_result_text(fits, names, ctx))
        z.writestr("parameter_meanings.csv", parameter_glossary(fits).to_csv(index=False))
        if figures and fits:
            for fmt in formats:
                z.writestr(f"fit_figure.{fmt}",
                           figure_bytes(plotting.plot_fits(fits, size=size, channel_names=names,
                                                           fig_style=fig_style, error_bars=error_bars), fmt, dpi))
    return buf.getvalue()


def _origin_text(cols: list[tuple[str, str, str, np.ndarray]]) -> str:
    n = max((len(c[3]) for c in cols), default=0)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow([c[0] for c in cols])  # long name
    w.writerow([c[1] for c in cols])  # units
    w.writerow([c[2] for c in cols])  # comments
    for i in range(n):
        w.writerow(["" if i >= len(c[3]) or not np.isfinite(c[3][i]) else f"{c[3][i]:.7g}" for c in cols])
    return out.getvalue()


# --- whole analysis ---------------------------------------------------------------------


def curves_table(a: Analysis, channel: str | None = None, drop_hold: bool = False) -> pd.DataFrame:
    """Extracted curves in long format (one row per point): channel, curve, branch, sweep
    variable, measured fixed variable, R, Rn at that point, R/Rn and the base-T hold flag."""
    parts = []
    for ch, curves in a.curves.items():
        if channel is not None and ch != channel:
            continue
        for c in curves:
            m = c.analysis_mask(drop_hold=drop_hold)
            rn = a.rn[ch][c.id].profile[m]
            d = {"channel": a.channel_name(ch), "curve_id": c.id, "setpoint": c.setpoint, "branch": c.branch}
            if a.kind == "RT":
                d.update({"T (K)": c.x[m], "H (T)": c.fixed[m]})
            else:
                d.update({"|H| (T)": c.x[m], "H (T)": c.signed_h[m] if c.signed_h is not None else c.x[m],
                          "T (K)": c.fixed[m]})
            d.update({"R (Ohm)": c.R[m], "Rn (Ohm)": rn, "R/Rn": c.R[m] / rn, "base-T hold": c.hold[m]})
            parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def noise_floor_table(a: Analysis) -> pd.DataFrame:
    return pd.DataFrame([{"channel": a.channel_name(k), "threshold (Ohm)": f.threshold, "mean (Ohm)": f.mean,
                          "sd (Ohm)": f.sd, "n": f.n, "source": f.source,
                          "k": a.settings.criteria.zero.k} for k, f in a.floors.items()])


def fit_params_table(a: Analysis) -> pd.DataFrame:
    return fits_params_df(a.fits, a.settings.context, a.tag, a.channel_names)


def fit_curves_table(a: Analysis) -> pd.DataFrame:
    return fits_curves_df(a.fits, a.channel_names)


def residuals_table(a: Analysis) -> pd.DataFrame:
    return fits_residuals_df(a.fits, a.channel_names)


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
            # the zip name carries the tag; inside, "H=1T.csv" keeps extracted paths short
            z.writestr(name[len(a.tag) + 1:] if name.startswith(f"{a.tag}_") else name, data)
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
            if "sigma_T" in q and (q["sigma_T"].notna().any() or q["sigma_H"].notna().any()):
                cols.append((f"sigma T {crit} ({src})", "K", q["sigma_T"].to_numpy(float)))
                cols.append((f"sigma H {crit} ({src})", "T", q["sigma_H"].to_numpy(float)))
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
    if a.fits:
        L += ["  " + line if line else "" for line in fits_result_text(a.fits, a.channel_names).splitlines()]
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

    styles = a.settings.plot.get("fig_styles", {}) or {}

    def wcsv(df: pd.DataFrame, name: str):
        p = output_path(out, f"{tag}_{name}.csv")
        df.to_csv(p, index=False)
        written.append(p)

    def wfig(fig, name: str):
        """``name``: the file name without the tag, also the key of its saved figure style."""
        nonlocal written
        written += save_figure(fig, output_path(out, f"{tag}_{name}.png").with_suffix(""), fmts, dpi)

    wcsv(a.block_table, "blocks")
    wcsv(criteria_table(a), "criteria")
    wcsv(a.points, "HT_points")
    wcsv(a.kinks, "kinks")
    wcsv(a.artefacts, "artefacts")
    wcsv(fit_params_table(a), "fit_parameters")
    if a.fits:
        wcsv(parameter_glossary(a.fits), "parameter_meanings")
    wcsv(fit_curves_table(a), "fit_curves")
    wcsv(residuals_table(a), "fit_residuals")
    p = output_path(out, f"{tag}_curves_per_setpoint.zip")
    p.write_bytes(curves_zip_bytes(a))
    written.append(p)
    for ch in a.curves:
        p = output_path(out, f"{tag}_{safe(a.channel_name(ch))}_origin.csv")
        p.write_text(origin_csv_text(a, ch), encoding="utf-8")
        written.append(p)
    p = output_path(out, f"{tag}_session.json")
    a.settings.save(p)
    written.append(p)
    p = output_path(out, f"{tag}_report.txt")
    p.write_text(report_text(a), encoding="utf-8")
    written.append(p)

    if figures:
        pl = a.settings.plot
        hp_tc = max([f.pdict.get("Tc", 0) for f in a.fits], default=0) or None
        for ch in a.curves:
            cn = safe(a.channel_name(ch))
            name = f"{cn}_R{'T' if a.kind == 'RT' else 'H'}"
            fig = plotting.plot_curves(a, ch, size=size, normalized=pl.get("normalized", False),
                                       logy=pl.get("logy", False), hide_hold=pl.get("hide_hold", True),
                                       show_levels=pl.get("show_levels", True), hidden=pl.get("hidden_curves"),
                                       fig_style=styles.get(name))
            wfig(fig, name)
            fits = [f for f in a.fits if f.config.channel == ch]
            if fits:
                names = a.channel_names
                for panel, suffix in (("both", "fits"), ("main", "fits_main"), ("resid", "fits_residuals")):
                    name = f"{cn}_{suffix}"
                    fig = plotting.plot_fits(fits, size=size, panel=panel, channel_names=names,
                                             fig_style=styles.get(name), error_bars=pl.get("error_bars", False))
                    wfig(fig, name)
        if len(a.points):
            fig = plotting.plot_ht(a.points, size=size, channel_names=a.channel_names, hp_tc=hp_tc,
                                   fig_style=styles.get("HT_diagram"), error_bars=pl.get("error_bars", False))
            wfig(fig, "HT_diagram")
    return written

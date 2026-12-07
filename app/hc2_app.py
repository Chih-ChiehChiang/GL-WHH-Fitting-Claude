"""Streamlit GUI for the hc2 package (localhost only, no network calls).

Run:  python -m hc2 gui      (or: streamlit run app/hc2_app.py)
"""
from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402


def _refresh_hc2() -> bool:
    """Streamlit re-runs this script on every interaction but keeps imported packages in
    memory. If a file of the hc2 package (or plotly_views) changed since it was imported,
    drop the old modules so the imports below load the current code. Returns True if so."""
    import time

    files = list((ROOT / "hc2").glob("*.py")) + [Path(__file__).resolve().parent / "plotly_views.py"]
    newest = max(p.stat().st_mtime for p in files)
    pkg = sys.modules.get("hc2")
    stale = pkg is not None and newest > getattr(pkg, "_loaded_at", 0.0)
    if stale:
        for name in [n for n in sys.modules if n == "hc2" or n.startswith("hc2.") or n == "plotly_views"]:
            del sys.modules[name]
        st.cache_data.clear()
    t0 = time.time()
    import hc2

    if not hasattr(hc2, "_loaded_at"):
        hc2._loaded_at = t0
    return stale


_HC2_RELOADED = _refresh_hc2()

import plotly_views as pv  # noqa: E402
from hc2 import export as ex  # noqa: E402
from hc2 import plotting  # noqa: E402
from hc2.criteria import ZERO_LABEL, abs_label, frac_label  # noqa: E402
from hc2.fit import DERIVED_INFO, FitConfig, anisotropy, auto_params, fit, select_points  # noqa: E402
from hc2 import kinks as kinks_mod  # noqa: E402
from hc2 import errors as err_mod  # noqa: E402
from hc2.io import FIELD_UNITS, TEMP_UNITS, default_tag, list_data_files, parse_text_table, points_from_table  # noqa: E402
from hc2.models import MODELS, Context, Param, get_model  # noqa: E402
from hc2.normal import RN_METHODS, RnSettings  # noqa: E402
from hc2.pipeline import Analysis, analyse_file, fit_configs  # noqa: E402
from hc2.plotting import OKABE_ITO  # noqa: E402
from hc2.session import Settings  # noqa: E402

st.set_page_config(page_title="Hc2 analysis", layout="wide")
ss = st.session_state
if "settings" not in ss:
    ss.settings = Settings()
elif _HC2_RELOADED:
    # rebuild the stored objects with the reloaded classes (keeps every setting)
    ss.settings = Settings.from_json(ss.settings.to_json())
    ss.pins = []
    st.toast("Program files changed: reloaded the analysis code.")
ss.setdefault("dirty", False)
ss.setdefault("fit_live", set())  # fits refitted automatically after the first Fit press
ss.setdefault("pins", [])
ss.setdefault("downloads", {})
S: Settings = ss.settings

COMMON_FRACTIONS = [0.9, 0.8, 0.5, 0.1, 0.01]
PASTE_EXAMPLE = "\n".join(["T (K)\tmu0H (T)", "7.05\t0", "6.62\t1", "6.15\t2", "..."])
MODEL_KEYS = [k for k, m in MODELS.items() if m.available]


# --------------------------------------------------------------------------------------
# helpers


def sync(obj, attr: str, value) -> None:
    """Store a widget value in the settings; rerun once at the end if anything changed."""
    old = obj.get(attr) if isinstance(obj, dict) else getattr(obj, attr)
    if old != value:
        if isinstance(obj, dict):
            obj[attr] = value
        else:
            setattr(obj, attr, value)
        ss.dirty = True


def reset_widgets() -> None:
    for k in list(ss.keys()):
        if isinstance(k, str) and k.startswith("w_"):
            del ss[k]


def parse_floats(text: str) -> list[float]:
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part:
            try:
                out.append(float(part))
            except ValueError:
                st.warning(f"ignored '{part}' (not a number)")
    return out


def base_json(s: Settings) -> str:
    d = s.to_dict()
    for k in ("fits", "plot", "export", "auto_fit", "context", "tag", "errors"):
        d.pop(k, None)
    return json.dumps(d, sort_keys=True)


@st.cache_data(show_spinner="Analysing ...", max_entries=6)
def base_analysis(path: str, mtime: float, settings_json: str) -> Analysis:
    s = Settings.from_dict(json.loads(settings_json))
    return analyse_file(path, s, do_fits=False)


@st.cache_data(show_spinner="Fitting ...", max_entries=512)
def fit_cached(path: str, mtime: float, settings_json: str, cfg_json: str, ctx_json: str, errors_json: str):
    a = base_analysis(path, mtime, settings_json)
    pts = err_mod.apply(a.points, err_mod.ErrorSettings.from_dict(json.loads(errors_json)))
    return fit(pts, FitConfig.from_dict(json.loads(cfg_json)), Context.from_dict(json.loads(ctx_json)))


@st.cache_data(show_spinner="Fitting ...", max_entries=256)
def fit_points_cached(points_json: str, cfg_json: str, ctx_json: str):
    pts = pd.read_json(io.StringIO(points_json), orient="split", dtype=False)
    return fit(pts, FitConfig.from_dict(json.loads(cfg_json)), Context.from_dict(json.loads(ctx_json)))


def cfg_json(cfg: FitConfig) -> str:
    return json.dumps(cfg.to_dict(), sort_keys=True)


def save_to_folder(file_name: str, data) -> Path:
    """Write one file to the output folder, in its subfolder (Figures, Extracted data, Fits)."""
    p = ex.output_path(ss.out_dir, file_name)
    data = data() if callable(data) else data
    if isinstance(data, str):
        p.write_text(data, encoding="utf-8")
    else:
        p.write_bytes(data)
    return p


def save_widget(label: str, data, file_name: str, key: str) -> None:
    """A download button (browser) and a 'save to the output folder' button for one file.

    ``data`` may be a function, so the file is only built when a button is pressed."""
    c1, c2 = st.columns([3, 2])
    c1.download_button(f"⬇ {label}", data, file_name=file_name, key=f"dl_{key}", on_click="ignore",
                       width="stretch")
    if c2.button("💾 Save to folder", key=f"sv_{key}", width="stretch",
                 help=f"Write {file_name} to {Path(ss.out_dir) / ex.subfolder(file_name)}"):
        p = save_to_folder(file_name, data)
        st.toast(f"Saved {p}")


def style_key(base_name: str) -> str:
    """Figure styles are stored under the file name without the dataset tag, so they carry
    over to other files and to the full export."""
    return base_name[len(tag) + 1:] if base_name.startswith(f"{tag}_") else base_name


def fig_style_editor(make_fig, skey: str, key: str) -> None:
    """Form to change the title, axis labels and legend of a publication figure."""
    styles = S.plot.setdefault("fig_styles", {})
    fs = styles.get(skey) or {}
    f0 = make_fig(None)
    texts = plotting.figure_texts(f0)
    t_loc0 = next((loc for loc in ("left", "center", "right") if f0.axes[0].get_title(loc)), "center")
    plt.close(f0)
    gen = ss.get(f"fsgen_{key}", 0)
    k = f"w_fs_{key}_{gen}"
    with st.form(f"form_{key}_{gen}", border=False):
        c1, c2 = st.columns([3, 1])
        title = c1.text_input("Title (empty = no title)", fs.get("title", texts["title"]), key=f"{k}_t")
        locs = ["left", "center", "right"]
        tloc = c2.selectbox("Title position", locs, index=locs.index(fs.get("title_loc", t_loc0)), key=f"{k}_tl")
        c1, c2, c3 = st.columns(3)
        xl = c1.text_input("x-axis label", fs.get("xlabel") or texts["xlabel"], key=f"{k}_x")
        yl = c2.text_input("y-axis label", fs.get("ylabel") or texts["ylabel"], key=f"{k}_y")
        cbl = None
        if texts["cbar_label"] is not None:
            cbl = c3.text_input("Colour-bar label", fs.get("cbar_label") or texts["cbar_label"], key=f"{k}_cb")
        led = None
        if texts["legend"]:
            c1, c2, c3, c4 = st.columns(4)
            loc = c1.selectbox("Legend position", plotting.LEGEND_LOCS,
                               index=plotting.LEGEND_LOCS.index(fs.get("legend_loc", "auto")), key=f"{k}_ll",
                               help="auto = as drawn by default; outside right / top = next to the axes; none = no legend")
            ncol = c2.number_input("Legend columns", 1, 8, int(fs.get("legend_ncol", 1)), key=f"{k}_lc")
            lfs = c3.number_input("Legend font size (pt)", 5.0, 16.0, float(fs.get("legend_fontsize", plotting.MIN_FONT)),
                                  step=0.5, key=f"{k}_lf")
            frame = c4.checkbox("Legend frame", bool(fs.get("legend_frame", False)), key=f"{k}_fr")
            mapping = fs.get("legend_labels") or {}
            led = st.data_editor(pd.DataFrame({"entry (as drawn)": texts["legend"],
                                               "shown as": [mapping.get(x, x) for x in texts["legend"]]}),
                                 disabled=["entry (as drawn)"], hide_index=True, key=f"{k}_le", width="stretch")
        st.caption("Math goes between dollar signs, e.g. `$\\mu_0H_{c2}$ (T)` or `$T_c$`. "
                   "Clear a 'shown as' cell to hide that entry.")
        applied = st.form_submit_button("Apply", type="primary")
    if applied:
        new = {}
        if title != texts["title"] or tloc != t_loc0:
            new.update(title=title, title_loc=tloc)
        if xl != texts["xlabel"]:
            new["xlabel"] = xl
        if yl != texts["ylabel"]:
            new["ylabel"] = yl
        if cbl is not None and cbl != texts["cbar_label"]:
            new["cbar_label"] = cbl
        if led is not None:
            m = {r["entry (as drawn)"]: ("" if pd.isna(r["shown as"]) else str(r["shown as"]))
                 for _, r in led.iterrows()}
            m = {a: b for a, b in m.items() if a != b}
            if m:
                new["legend_labels"] = m
            if loc != "auto" or m:
                new["legend_loc"] = loc
            if ncol != 1:
                new["legend_ncol"] = int(ncol)
            if lfs != plotting.MIN_FONT:
                new["legend_fontsize"] = float(lfs)
            if frame:
                new["legend_frame"] = True
        if new != fs:
            if new:
                styles[skey] = new
            else:
                styles.pop(skey, None)
            ss.dirty = True
    if fs and st.button("Reset title, labels and legend", key=f"rst_{key}"):
        styles.pop(skey, None)
        ss[f"fsgen_{key}"] = gen + 1
        ss.dirty = True


def fig_downloads(make_fig, base_name: str, key: str) -> None:
    """Render a matplotlib figure on request and offer PNG/PDF/SVG downloads and saving.

    ``make_fig(fig_style)`` draws the figure; the title, labels and legend can be edited."""
    if st.button("Render publication figure", key=f"btn_{key}"):
        ss.downloads[key] = True
    if not ss.downloads.get(key):
        return
    skey = style_key(base_name)
    with st.expander("✏ Title, axis labels and legend", expanded=bool(S.plot.get("fig_styles", {}).get(skey))):
        fig_style_editor(make_fig, skey, key)
    fs = S.plot.get("fig_styles", {}).get(skey)
    try:
        fig = make_fig(fs)
        st.pyplot(fig, width="content")
    except Exception as exc:  # usually a typo in $...$ math text
        st.error(f"Could not draw the figure: {exc}. Check the $...$ math in the title, labels or legend.")
        return
    dpi = int(S.export.get("dpi", 400))
    cols = st.columns(4)
    for col, fmt in zip(cols, ("png", "pdf", "svg")):
        col.download_button(f"⬇ {fmt.upper()}", lambda fmt=fmt: ex.figure_bytes(make_fig(fs), fmt, dpi),
                            file_name=f"{base_name}.{fmt}", key=f"dl_{key}_{fmt}", on_click="ignore")
    if cols[3].button("💾 Save all formats to folder", key=f"sv_{key}"):
        for fmt in S.export.get("formats", ["png", "pdf", "svg"]):
            p = save_to_folder(f"{base_name}.{fmt}", ex.figure_bytes(make_fig(fs), fmt, dpi))
        st.toast(f"Saved {base_name} to {p.parent}")


def errors_json() -> str:
    return json.dumps(S.errors.to_dict(), sort_keys=True)


def error_bar_toggle(container, where: str) -> bool:
    """'Show error bars' checkbox; one setting shared by every plot (the key follows the value,
    so several of these checkboxes never undo each other)."""
    v = bool(S.plot.get("error_bars", False))
    new = container.checkbox("Show error bars", v, key=f"w_eb_{where}_{v}",
                             help="Draw ±σ_T and ±σ_H of every point on the plots and on the publication figures. "
                                  "The size of the error bars is set under 'Error bars of the H–T points'.")
    if new != v:
        S.plot["error_bars"] = new
        ss.dirty = True
    return new


def error_controls(points: pd.DataFrame, key: str, given: bool = False) -> None:
    """Settings that turn the estimated parts into error bars, and the recommended values.
    ``given``: the points carry their own errors (pasted columns)."""
    e = S.errors
    EH = err_mod.ERROR_PARAM_HELP
    gen = ss.get("err_gen", 0)
    k = f"w_err_{key}_{gen}"
    modes = ["estimate", "fixed", "none"]
    c1, c2, c3 = st.columns([1, 3, 1])
    sync(e, "mode", c1.radio("Error bars", modes, index=modes.index(e.mode), key=f"{k}_m", help=EH["mode"],
                             format_func={"estimate": "estimated from the data" if not given else
                                          "pasted errors (+ settings)", "fixed": "same for every point",
                                          "none": "none"}.get))
    if e.mode == "estimate":
        if not given:
            comps = c2.multiselect("Parts to include", list(err_mod.COMPONENTS), default=e.components,
                                   key=f"{k}_c", help=EH["components"])
            sync(e, "components", list(comps))
        sync(e, "scale", float(c3.number_input("Coverage factor (×σ)", 0.01, 100.0, float(e.scale), step=0.5,
                                               key=f"{k}_s", help=EH["scale"])))
        c1, c2, c3, c4 = st.columns(4)
        sync(e, "sys_T", float(c1.number_input("+ systematic σ_T (K)", 0.0, None, float(e.sys_T), step=0.005,
                                               format="%.4f", key=f"{k}_sT", help=EH["sys_T"])))
        sync(e, "sys_H", float(c2.number_input("+ systematic σ_H (T)", 0.0, None, float(e.sys_H), step=0.005,
                                               format="%.4f", key=f"{k}_sH", help=EH["sys_H"])))
        sync(e, "min_T", float(c3.number_input("minimum σ_T (K)", 0.0, None, float(e.min_T), step=0.005,
                                               format="%.4f", key=f"{k}_mT", help=EH["min_T"])))
        sync(e, "min_H", float(c4.number_input("minimum σ_H (T)", 0.0, None, float(e.min_H), step=0.005,
                                               format="%.4f", key=f"{k}_mH", help=EH["min_H"])))
    elif e.mode == "fixed":
        sync(e, "fixed_T", float(c2.number_input("σ_T of every point (K)", 0.0, None, float(e.fixed_T), step=0.005,
                                                 format="%.4f", key=f"{k}_fT", help=EH["fixed_T"])))
        sync(e, "fixed_H", float(c3.number_input("σ_H of every point (T)", 0.0, None, float(e.fixed_H), step=0.005,
                                                 format="%.4f", key=f"{k}_fH", help=EH["fixed_H"])))
    with st.popover("ℹ How the error of each point is estimated"):
        st.markdown("Each H–T point is a crossing (or kink) found on one curve. Its error is built from "
                    "independent parts, added in quadrature (1σ each):")
        for c, txt in err_mod.COMPONENTS.items():
            st.markdown(f"- **{c}** — {txt}")
        st.markdown("The parts in the swept variable (T for R(T), H for R(H)) make σ of that variable; *fixed* "
                    "makes σ of the other one. Then a systematic part is added in quadrature, the total is "
                    "multiplied by the coverage factor and raised to the minimum.\n\n"
                    "**Recommended**: the default parts (interp, noise, rn, fixed) at 1σ. After a fit weighted by "
                    "the error bars, a reduced χ² near 1 means the error bars match the scatter of the points; "
                    "the Fits tab then suggests a factor.")
    if not given:
        rec = err_mod.recommend(points, names)
        if len(rec):
            st.markdown("**Recommended error bars** (default parts, 1σ; median and 10–90 % range over the points)")
            st.dataframe(rec, hide_index=True)
    c1, c2 = st.columns([1, 3])
    if c1.button("Use recommended", key=f"err_rec_{key}", disabled=S.errors.is_default(),
                 help="Back to the default: estimated from the data, parts interpolation + noise + Rn + fixed, 1σ, "
                      "no systematic part or minimum."):
        S.errors = err_mod.ErrorSettings()
        ss.err_gen = gen + 1
        ss.dirty = True
    shown = points
    if err_mod.has_errors(shown):
        c2.caption(f"Now: σ_T median {1e3 * np.nanmedian(shown[err_mod.SIG_T]):.3g} mK, "
                   f"σ_H median {1e3 * np.nanmedian(shown[err_mod.SIG_H]):.3g} mT over {len(shown)} points.")


def fits_panel(points: pd.DataFrame, channels: list, default_mode: str, fit_one, sources=("both", "RT", "RH"),
               store=None, crit_label: str = "Criterion (points to fit)") -> None:
    """The fitting page: choose points and models, edit starting values, fit, exclude points,
    export. ``fit_one(cfg)`` returns the FitResult of one FitConfig; ``store.fits`` holds the
    fit configurations (the session settings for a data file)."""
    store = store if store is not None else S
    ctx = S.context
    st.caption(f"Orientation: {'in-plane (H ∥ film)' if ctx.orientation == 'in' else 'out-of-plane (H ⊥ film)'}, "
               f"d = {ctx.d_nm:g} nm (set in the sidebar).")
    crit_opts = list(dict.fromkeys(points["criterion"].tolist()))
    c1, c2, c3, c4 = st.columns(4)
    fch = c1.selectbox("Channel", channels, format_func=lambda k: names[k], key="w_fit_ch")
    fcrit = c2.selectbox(crit_label, crit_opts,
                         index=crit_opts.index("50%Rn") if "50%Rn" in crit_opts else 0, key="w_fit_crit")
    fsrc = c3.selectbox("Points from", sources, key="w_fit_src") if len(sources) > 1 else sources[0]
    group = [f for f in store.fits if f.channel == fch and f.criterion == fcrit and f.source == fsrc]
    g0 = group[0] if group else FitConfig(channel=fch, criterion=fcrit, model="whh", source=fsrc,
                                          mode=default_mode)
    models = c4.multiselect("Models", MODEL_KEYS, default=[f.model for f in group] or ["whh"],
                            format_func=lambda k: MODELS[k].name, key=f"w_fit_models_{fch}_{fcrit}_{fsrc}")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    modes = ["T", "H", "ODR"]
    mode = c1.selectbox("Least squares on", modes, index=modes.index(g0.mode), key=f"w_fit_mode_{fch}_{fcrit}_{fsrc}",
                        format_func={"T": "temperature (H exact)", "H": "field (T exact)",
                                     "ODR": "orthogonal distance"}.get)
    Hmin = c2.number_input("H min (T)", value=g0.Hmin, key=f"w_fit_hmin_{fch}_{fcrit}_{fsrc}")
    Hmax = c3.number_input("H max (T)", value=g0.Hmax, key=f"w_fit_hmax_{fch}_{fcrit}_{fsrc}")
    Tmin = c4.number_input("T min (K)", value=g0.Tmin, key=f"w_fit_tmin_{fch}_{fcrit}_{fsrc}")
    Tmax = c5.number_input("T max (K)", value=g0.Tmax, key=f"w_fit_tmax_{fch}_{fcrit}_{fsrc}")
    pts_all = points[(points["channel"] == fch) & (points["criterion"] == fcrit)]
    br_opts = sorted(pts_all["branch"].unique().tolist())
    fbr = c6.multiselect("Branches", br_opts, default=g0.branches or br_opts, key=f"w_fit_br_{fch}_{fcrit}_{fsrc}")
    sT, sH = g0.sigma_T, g0.sigma_H
    have_err = err_mod.has_errors(pts_all)
    c1, c2 = st.columns(2)
    show_eb = error_bar_toggle(c1, "fit")
    weighted = c2.checkbox("Weight fit by error bars", g0.weighted, key=f"w_fit_w_{fch}_{fcrit}_{fsrc}",
                           disabled=not have_err,
                           help="Divide each residual by the point's own error bar (σ_T when fitting on temperature, "
                                "σ_H on field, both for ODR). Points with small errors then count more, and the reduced "
                                "χ² tells whether the error bars match the scatter (≈ 1).")
    if mode == "ODR" and not weighted:
        c3, c4, _ = st.columns([1, 1, 2])
        sT = float(c3.number_input("σ_T (K)", value=float(g0.sigma_T), format="%.4f", key=f"w_fit_sT_{fch}",
                                   help="ODR scale of the temperature errors (the same for every point)"))
        sH = float(c4.number_input("σ_H (T)", value=float(g0.sigma_H), format="%.4f", key=f"w_fit_sH_{fch}",
                                   help="ODR scale of the field errors (the same for every point)"))
    if have_err:
        med_T = 1e3 * float(np.nanmedian(pts_all[err_mod.SIG_T]))
        med_H = 1e3 * float(np.nanmedian(pts_all[err_mod.SIG_H]))
    where = "in the H–T diagram tab" if len(sources) > 1 else "above"
    if have_err:
        st.caption(f"Error bars of these points: median σ_T = {med_T:.3g} mK, σ_H = {med_H:.3g} mT "
                   f"(set them under 'Error bars of the H–T points' {where}).")
    else:
        st.caption(f"These points have no error bars (set them under 'Error bars of the H–T points' {where}).")

    # rebuild the group: one config per selected model, shared options
    new_group = []
    excluded = list(g0.excluded)
    for mk in models:
        old = next((f for f in group if f.model == mk), None)
        cfg = FitConfig(channel=fch, criterion=fcrit, model=mk, source=fsrc,
                        branches=None if set(fbr) == set(br_opts) else list(fbr), mode=mode, sigma_T=sT, sigma_H=sH,
                        weighted=bool(weighted and have_err),
                        Hmin=Hmin, Hmax=Hmax, Tmin=Tmin, Tmax=Tmax, excluded=excluded,
                        params=None if old is None else old.params)
        if cfg.params is None:
            p0, use0 = select_points(points, cfg)
            cfg.params = auto_params(mk, p0["T"].to_numpy()[use0], p0["H"].to_numpy()[use0], ctx)
        new_group.append(cfg)
    others = [f for f in store.fits if not (f.channel == fch and f.criterion == fcrit and f.source == fsrc)]
    if [cfg_json(c) for c in new_group] != [cfg_json(c) for c in group]:
        ss.dirty = True
    store.fits = others + new_group  # always: later edits (exclusions, parameters) act on these objects

    pts, use = select_points(points, new_group[0]) if new_group else (pts_all.reset_index(drop=True),
                                                                         np.ones(len(pts_all), bool))
    previews, results = [], []
    plot_slot = st.container()
    # no repeated parts, each part capped: a long data-file name made extracted paths too long
    fbase = "_".join(dict.fromkeys([ex.short(tag, 32), ex.short(names[fch], 16), ex.short(fcrit, 16)]))
    npts = int(S.export.get("curve_points", 300))
    for i, cfg in enumerate(new_group):
        m = get_model(cfg.model)
        col = OKABE_ITO[i % len(OKABE_ITO)]
        with st.expander(f"{m.name}", expanded=True):
            st.latex(m.latex)
            with st.popover("ℹ What do the parameters mean?"):
                for pn in m.param_names:
                    sym, full, meaning = m.describe(pn)
                    st.markdown(f"**{pn}**" + (f" ({sym})" if sym != pn else "") + f" — *{full}*. {meaning}")
            w = m.applicability(ctx)
            if w:
                st.warning(w)
            df = pd.DataFrame([{"parameter": p.name, "value": p.value, "fixed": p.fixed,
                                "lower": p.lo if np.isfinite(p.lo) else None,
                                "upper": p.hi if np.isfinite(p.hi) else None, "unit": p.unit,
                                "name": m.describe(p.name)[1]} for p in cfg.params])
            ekey = f"w_par_{cfg.key}_{ss.get('par_gen', 0)}"
            ed = st.data_editor(df, hide_index=True, disabled=["parameter", "unit", "name"], key=ekey,
                                column_config={"value": st.column_config.NumberColumn(format="%.5g"),
                                               "lower": st.column_config.NumberColumn(format="%.5g"),
                                               "upper": st.column_config.NumberColumn(format="%.5g")})
            newp = [Param(name=r["parameter"], value=float(r["value"]), fixed=bool(r["fixed"]),
                          lo=-np.inf if pd.isna(r["lower"]) else float(r["lower"]),
                          hi=np.inf if pd.isna(r["upper"]) else float(r["upper"]), unit=r["unit"],
                          label=next((p.label for p in cfg.params if p.name == r["parameter"]), ""))
                    for _, r in ed.iterrows()]
            if [p.to_dict() for p in newp] != [p.to_dict() for p in cfg.params]:
                cfg.params = newp
                ss.dirty = True
            T_, H_ = pv.preview_curve(cfg.model, {p.name: p.value for p in cfg.params}, ctx)
            previews.append((m.name, col, T_, H_))
            b1, b2, b3, b4 = st.columns(4)
            live = cfg.key in ss.fit_live
            if b1.button("Fit" if not live else "Stop auto-refit", key=f"fit_{cfg.key}",
                         type="primary" if not live else "secondary"):
                (ss.fit_live.discard if live else ss.fit_live.add)(cfg.key)
                st.rerun()
            r = fit_one(cfg) if live else None
            if r is not None:
                results.append((m.name, col, "solid", r))
                if b2.button("Use fitted values as start", key=f"adopt_{cfg.key}"):
                    cfg.params = [Param(**p.__dict__) for p in r.params]
                    ss.par_gen = ss.get("par_gen", 0) + 1
                    ss.dirty = True
                if b3.button("Pin for anisotropy", key=f"pin_{cfg.key}"):
                    ss.pins.append({"label": f"{tag} · {names[fch]} · {fcrit} · {m.name}",
                                    "orientation": ctx.orientation, "d": ctx.d_nm, "result": r})
                    st.toast("Pinned.")
                rows = [{"parameter": p.name, "value": p.value, "± 1σ": r.errors.get(p.name, np.nan),
                         "unit": p.unit, "fixed": p.fixed, "name": m.describe(p.name)[1]} for p in r.params]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
                d = pd.DataFrame([{"quantity": k, "value": v, "± 1σ": r.derived_err.get(k, np.nan),
                                   "meaning": DERIVED_INFO.get(k, "")} for k, v in r.derived.items()])
                st.dataframe(d, hide_index=True)
                with st.popover("ℹ What do the derived quantities mean?"):
                    for k in r.derived:
                        st.markdown(f"**{k}** — {DERIVED_INFO.get(k, '')}")
                st.caption(f"n = {r.n}, dof = {r.dof}, reduced χ² = {r.chi2_red:.3g}"
                           f"{' (weighted by the error bars)' if cfg.weighted else ''}, RMS residual "
                           f"{r.rms_T * 1e3:.3g} mK / {r.rms_H * 1e3:.3g} mT · {r.message}")
                if cfg.weighted and r.dof > 0:
                    f_ = err_mod.scale_hint(r.chi2_red)
                    if np.isfinite(f_):
                        verdict = ("the error bars match the scatter" if 0.7 <= f_ <= 1.4 else
                                   "the error bars are smaller than the scatter" if f_ > 1.4 else
                                   "the error bars are larger than the scatter")
                        c1_, c2_ = st.columns([3, 1])
                        c1_.info(f"√χ²_red = {f_:.2g}: {verdict}. Error bars × {f_:.2g} would give χ²_red = 1 "
                                 "(recommended coverage factor from this fit; parameter errors are already scaled "
                                 "by √χ²_red).")
                        if S.errors.mode != "none" and not 0.95 <= f_ <= 1.05:
                            if c2_.button(f"Scale error bars × {f_:.2g}", key=f"esc_{cfg.key}",
                                          help="Multiply the coverage factor (or the fixed errors) by this factor"):
                                if S.errors.mode == "fixed":
                                    S.errors.fixed_T *= f_
                                    S.errors.fixed_H *= f_
                                else:
                                    S.errors.scale = float(S.errors.scale * f_)
                                ss.err_gen = ss.get("err_gen", 0) + 1
                                ss.dirty = True
                for wmsg in r.warnings:
                    st.warning(wmsg)
                mb = f"{fbase}_{cfg.model}"
                save_widget("Parameters & derived values (CSV)",
                            lambda r=r: ex.fits_params_df([r], ctx, tag, names).to_csv(index=False),
                            f"{mb}_parameters.csv", f"fp_{cfg.key}")
                save_widget(f"Fit curve (CSV, {npts} points)",
                            lambda r=r: ex.fits_curves_df([r], names, npts).to_csv(index=False),
                            f"{mb}_curve.csv", f"fc_{cfg.key}")
                save_widget("Points, fit values & residuals (CSV)",
                            lambda r=r: ex.fits_residuals_df([r], names).to_csv(index=False),
                            f"{mb}_residuals.csv", f"fr_{cfg.key}")
            else:
                st.caption("Dotted line = preview with these values. Press Fit to fit (it then refits automatically after every change).")
            if b4.button("Reset to automatic start", key=f"reset_{cfg.key}"):
                p0, use0 = select_points(points, cfg)
                cfg.params = auto_params(cfg.model, p0["T"].to_numpy()[use0], p0["H"].to_numpy()[use0], ctx)
                ss.par_gen = ss.get("par_gen", 0) + 1
                ss.dirty = True

    with plot_slot:
        ev = st.plotly_chart(theme=None, figure_or_data=pv.fit_figure(pts, use, previews, results, error_bars=show_eb),
                             key="fit_plot", on_select="rerun", selection_mode=("points", "box", "lasso"))
        sel = [cd[0] if isinstance(cd, (list, tuple)) else cd
               for cd in (p.get("customdata") for p in (ev.selection.points if ev and ev.selection else []))
               if cd]
        c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
        if c1.button(f"Exclude selected ({len(sel)})", key="excl", disabled=not sel):
            for cfg in new_group:
                cfg.excluded = sorted(set(cfg.excluded) | set(sel))
            ss.dirty = True
        if c2.button("Include selected", key="incl", disabled=not sel):
            for cfg in new_group:
                cfg.excluded = sorted(set(cfg.excluded) - set(sel))
            ss.dirty = True
        if c3.button(f"Clear exclusions ({len(excluded)})", key="clr", disabled=not excluded):
            for cfg in new_group:
                cfg.excluded = []
            ss.dirty = True
        c4.caption("Click a point to select it (shift+click for more), or pick Box / Lasso select in the "
                   "plot toolbar; then exclude or include them.")
        if results:
            st.plotly_chart(theme=None, figure_or_data=pv.residual_figure(results, error_bars=show_eb), key="resid_plot")
        if results:
            fl = [r for *_, r in results]
            with st.expander(f"Export fits ({len(fl)} model{'s' if len(fl) > 1 else ''}: curves, parameters, results)",
                             expanded=True):
                n_in = st.number_input("Points per fit curve (T from ~0 to Tc)", 20, 20000, npts, step=50,
                                       key="w_curve_pts")
                sync(S.export, "curve_points", int(n_in))
                save_widget("Everything (zip: parameters, curves, Origin, residuals, results, figures)",
                            lambda: ex.fits_zip_bytes(fl, ctx, fbase, names, npts,
                                                      size=S.plot.get("size", "single"),
                                                      formats=S.export.get("formats", ["png", "pdf", "svg"]),
                                                      dpi=int(S.export.get("dpi", 400)),
                                                      fig_style=S.plot.get("fig_styles", {}).get(
                                                          style_key(f"{fbase}_fits")), error_bars=show_eb),
                            f"{fbase}_fits.zip", "fz")
                save_widget("Fit results (text)", lambda: ex.fits_result_text(fl, names, ctx),
                            f"{fbase}_fit_results.txt", "ft")
                save_widget("Parameters of all models (CSV)",
                            lambda: ex.fits_params_df(fl, ctx, tag, names).to_csv(index=False),
                            f"{fbase}_fit_parameters.csv", "fpa")
                save_widget("Fit curves of all models (CSV, long format)",
                            lambda: ex.fits_curves_df(fl, names, npts).to_csv(index=False),
                            f"{fbase}_fit_curves.csv", "fca")
                save_widget("Parameter names and meanings (CSV)",
                            lambda: ex.parameter_glossary(fl).to_csv(index=False),
                            f"{fbase}_parameter_meanings.csv", "fg")
                save_widget("Points + fit curves for Origin (CSV, column pairs)",
                            lambda: ex.fits_curves_origin_text(fl, names, npts),
                            f"{fbase}_fit_curves_origin.csv", "fco")
                with st.popover("Preview results text"):
                    st.code(ex.fits_result_text(fl, names, ctx), language=None)
            with st.expander("Publication figure"):
                fig_downloads(lambda fs=None: plotting.plot_fits(fl, S.plot.get("size", "single"),
                                                                 channel_names=names, fig_style=fs,
                                                                 error_bars=show_eb),
                              f"{fbase}_fits", f"fits_{fch}_{fcrit}")

    with st.expander(f"Anisotropy (pinned fits: {len(ss.pins)})"):
        st.caption("Pin one in-plane and one out-of-plane fit of the same sample (load the other dataset, set its "
                   "orientation in the sidebar, fit, pin).")
        if ss.pins:
            labels = [f"{i}: {p['label']} ({'∥' if p['orientation'] == 'in' else '⊥'})" for i, p in enumerate(ss.pins)]
            c1, c2 = st.columns(2)
            ip = c1.selectbox("In-plane fit (H ∥ film)", range(len(labels)), format_func=lambda i: labels[i],
                              key="w_pin_in")
            op = c2.selectbox("Out-of-plane fit (H ⊥ film)", range(len(labels)), format_func=lambda i: labels[i],
                              index=min(1, len(labels) - 1), key="w_pin_out")
            if ss.pins[ip]["orientation"] != "in" or ss.pins[op]["orientation"] != "out":
                st.warning("Check the orientations of the selected fits.")
            if ip != op:
                an = anisotropy(ss.pins[ip]["result"], ss.pins[op]["result"], ss.pins[ip]["d"])
                st.dataframe(pd.DataFrame([{k: v for k, v in an.items() if k != "gamma_T"}]), hide_index=True)
                st.caption("ξ∥ = [Φ0/(2π μ0Hc2⊥(0))]^½,  ξ⊥ = Φ0/(2π ξ∥ μ0Hc2∥(0)); compare ξ⊥ with d.")
                st.plotly_chart(theme=None, figure_or_data=pv.gamma_figure(an), key="gamma_plot")
                st.download_button("γ(T) CSV", an["gamma_T"].to_csv(index=False), file_name=f"{tag}_anisotropy.csv",
                                   key="dl_gamma")
            if st.button("Clear pins", key="clr_pins"):
                ss.pins = []
                st.rerun()


# --------------------------------------------------------------------------------------
# sidebar: data, session, sample

with st.sidebar:
    st.header("Data")
    src = st.radio("Source", ["Path on this computer", "Upload a file", "Paste H–T points"], key="d_src",
                   help="Paste H–T points: fit Hc2(T) points copied from Excel, Origin or a text file")
    path: Path | None = None
    paste_mode = src.startswith("Paste")
    if paste_mode:
        paste_tag = st.text_input("Dataset tag (output file prefix)", "pasted", key="w_paste_tag").strip() or "pasted"
        ss.out_dir = st.text_input("Output folder (for 💾 Save buttons)",
                                   str(Path.home() / "Documents" / ex.EXPORT_DIR / ex.safe(paste_tag)),
                                   key=f"w_out_paste_{paste_tag}")
    elif src.startswith("Path"):
        p = st.text_input("File or folder", key="d_path", placeholder=r"D:\data\film1")
        if p:
            P = Path(p.strip().strip('"'))
            if P.is_dir():
                files = list_data_files(P)
                if files:
                    name = st.selectbox("File", [f.name for f in files], key="d_file")
                    path = P / name
                else:
                    st.error("No .csv or .dat files in this folder.")
            elif P.is_file():
                path = P
            else:
                st.error("Path not found.")
    else:
        up = st.file_uploader("PPMS .csv or .dat", type=["csv", "dat"], key="d_upload")
        if up is not None:
            tmp = Path(ss.setdefault("tmpdir", tempfile.mkdtemp(prefix="hc2_")))
            path = tmp / up.name
            data = up.getvalue()
            if not path.exists() or path.stat().st_size != len(data):
                path.write_bytes(data)

    st.header("Session")
    sess = st.file_uploader("Load session (.json)", type=["json"], key="d_session")
    if sess is not None and ss.get("sess_loaded") != (sess.name, sess.size):
        ss.settings = Settings.from_json(sess.getvalue().decode("utf-8"))
        ss.sess_loaded = (sess.name, sess.size)
        ss.fit_live = set()
        reset_widgets()
        st.rerun()

    st.header("Sample")
    sync(S.context, "sample", st.text_input("Sample name", S.context.sample, key="w_sample"))
    sync(S.context, "orientation",
         st.radio("Field orientation", ["out", "in"], index=0 if S.context.orientation == "out" else 1,
                  format_func=lambda o: "out-of-plane (H ⊥ film)" if o == "out" else "in-plane (H ∥ film)",
                  key="w_orient"))
    sync(S.context, "d_nm", float(st.number_input("Film thickness d (nm)", min_value=0.1, value=float(S.context.d_nm),
                                                  key="w_d")))

if paste_mode:
    tag = paste_tag
    st.title(f"{tag}: fit pasted H–T points")
    st.caption("Paste two or more columns copied from Excel, Origin or a text file (tab, comma, semicolon or "
               "space separated; the first row may be a header). Choose which column is T and which is H, then "
               "fit as for a data file. Orientation and thickness are set in the sidebar.")
    text = st.text_area("Points", key="w_paste_text", height=220,
                        placeholder=PASTE_EXAMPLE)
    if not text.strip():
        st.info("Paste your points above.")
        st.stop()
    try:
        tbl = parse_text_table(text)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    num_cols = [c for c in tbl.columns if pd.api.types.is_numeric_dtype(tbl[c])]
    if len(num_cols) < 2:
        st.error("Need at least two numeric columns (temperature and field).")
        st.dataframe(tbl.head(20), hide_index=True)
        st.stop()
    guess_t = next((i for i, c in enumerate(num_cols) if str(c).strip().lower().startswith("t")), 0)
    guess_h = next((i for i, c in enumerate(num_cols) if i != guess_t), 1)
    c1, c2, c3, c4, c5 = st.columns(5)
    tcol = c1.selectbox("Temperature column", num_cols, index=guess_t, key="w_p_t")
    hcol = c2.selectbox("Field column", num_cols, index=guess_h, key="w_p_h")
    tunit = c3.selectbox("T unit", list(TEMP_UNITS), key="w_p_tu")
    hunit = c4.selectbox("Field unit", list(FIELD_UNITS), key="w_p_hu", help="μ0H in T or mT, or H in kOe or Oe")
    others = [c for c in tbl.columns if c not in (tcol, hcol)]
    gcol = c5.selectbox("Group column (optional)", ["(none)"] + others, key="w_p_g",
                        help="e.g. a criterion or sample name: each group is fitted separately")
    gcol = None if gcol == "(none)" else gcol
    num_others = ["(none)"] + [c for c in num_cols if c not in (tcol, hcol)]
    c1, c2, _ = st.columns([1, 1, 3])
    tecol = c1.selectbox("σ_T column (optional)", num_others, key="w_p_te",
                         help="Error of each temperature, in the T unit chosen above")
    hecol = c2.selectbox("σ_H column (optional)", num_others, key="w_p_he",
                         help="Error of each field, in the field unit chosen above")
    tecol = None if tecol == "(none)" else tecol
    hecol = None if hecol == "(none)" else hecol
    pts = err_mod.apply(points_from_table(tbl, tcol, hcol, tunit, hunit, gcol, tag, tecol, hecol), S.errors)
    if tcol == hcol:
        st.error("Choose different columns for temperature and field.")
        st.stop()
    if len(pts) < 2:
        st.error("Fewer than two complete (T, H) rows.")
        st.stop()
    with st.expander(f"{len(pts)} points read ({len(tbl) - len(pts)} rows skipped: empty or not numbers)"):
        st.dataframe(pts[["criterion", "T", "H", "sigma_T", "sigma_H", "point_id"]].rename(
            columns={"criterion": "group", "T": "T (K)", "H": "μ0H (T)", "sigma_T": "σ_T (K)",
                     "sigma_H": "σ_H (T)"}), hide_index=True)
        save_widget("Points as read (CSV)", lambda: pts.to_csv(index=False), f"{tag}_HT_points.csv", "p_pts")
    with st.expander("Error bars of the H–T points"):
        if not (tecol or hecol):
            st.caption("No error columns chosen: pasted points have no estimate from the data. Choose σ columns above, "
                       "or use 'same for every point', or a systematic part / minimum.")
        error_controls(pts, "paste", given=True)
    names = {"pasted": tag}
    if "paste_store" not in ss or _HC2_RELOADED:
        ss.paste_store = SimpleNamespace(fits=[])
    pj = pts.to_json(orient="split")
    cj = json.dumps(S.context.to_dict(), sort_keys=True)
    fits_panel(pts, ["pasted"], "T", lambda cfg: fit_points_cached(pj, cfg_json(cfg), cj), sources=("both",),
               store=ss.paste_store, crit_label="Group (points to fit)" if gcol else "Points to fit")
    if ss.dirty:
        ss.dirty = False
        st.rerun()
    st.stop()

if path is None:
    st.title("Hc2 analysis")
    st.info("Choose a PPMS data file in the sidebar (a path on this computer, or upload), or paste H–T points. "
            "Everything runs locally; no data leave this computer.")
    st.stop()

mtime = path.stat().st_mtime
default_t = default_tag(path)
if ss.get("current_path") != str(path):  # new file: tag from its name, fresh per-file widgets
    if ss.get("current_path") is not None:
        S.tag = None
    ss.current_path = str(path)
FK = default_t  # suffix for widgets whose options depend on the file
with st.sidebar:
    tag = st.text_input("Dataset tag (output file prefix)", S.tag or default_t, key=f"w_tag_{FK}")
    sync(S, "tag", None if tag == default_t else tag)
    in_tmp = "tmpdir" in ss and str(path).startswith(ss.tmpdir)
    default_out = (Path.home() / "Documents" / ex.EXPORT_DIR / ex.safe(tag) if in_tmp
                   else ex.default_outdir(path, tag))
    ss.out_dir = st.text_input("Output folder (for 💾 Save buttons)", str(default_out), key=f"w_out_{FK}_{tag}")
    st.download_button("Save session (.json)", S.to_json(), file_name=f"{tag}_session.json", key="dl_session")

try:
    A = base_analysis(str(path), mtime, base_json(S))
except Exception as exc:
    st.error(f"Could not analyse {path.name}: {exc}")
    st.stop()

A.settings = S
A.points = err_mod.apply(A.points, S.errors)  # error bars follow the settings without re-analysing
names = {k: S.channel_names.get(k) or k for k in A.data.channels}
unit_x = "K" if A.kind == "RT" else "T"
st.title(f"{tag}")
st.caption(f"{path} · {'R(T) at fixed fields' if A.kind == 'RT' else 'R(H) at fixed temperatures'} · "
           f"{len(A.blocks.blocks)} blocks · channels: {', '.join(names.values())}")
for w in A.warnings():
    st.warning(w)

tabs = st.tabs(["1 Blocks", "2 Curves", "3 Rn & criteria", "4 H–T diagram", "5 Fits", "6 Kinks & artefacts",
                "7 Export"])

# --------------------------------------------------------------------------------------
# 1 blocks
with tabs[0]:
    b = S.blocks
    c1, c2, c3, c4 = st.columns(4)
    sync(b, "kind", c1.selectbox("File type", ["auto", "RT", "RH"], index=["auto", "RT", "RH"].index(b.kind),
                                 key="w_kind"))
    sync(b, "field_step_oe", c2.number_input("Field step (Oe), empty = auto", value=b.field_step_oe, min_value=0.0,
                                             key="w_fstep"))
    sync(b, "field_tol_oe", float(c3.number_input("Field tolerance (Oe)", value=float(b.field_tol_oe), min_value=0.0,
                                                  key="w_ftol")))
    sync(b, "min_points", int(c4.number_input("Min points per block", value=int(b.min_points), min_value=2,
                                              key="w_minpts")))
    c1, c2, c3, c4 = st.columns(4)
    sync(b, "temp_step_k", c1.number_input("Temperature step (K), empty = auto", value=b.temp_step_k, min_value=0.0,
                                           key="w_tstep"))
    sync(b, "temp_tol_k", float(c2.number_input("Temperature tolerance (K)", value=float(b.temp_tol_k), min_value=0.0,
                                                step=0.01, key="w_ttol")))
    sync(b, "hold_tol_k", float(c3.number_input("Base-T hold: |T − T_end| < (K)", value=float(b.hold_tol_k),
                                                step=0.01, key="w_holdtol")))
    sync(b, "hold_min_points", int(c4.number_input("Base-T hold: min points", value=int(b.hold_min_points),
                                                   min_value=2, key="w_holdmin")))
    c1, c2, c3, _ = st.columns(4)
    sync(b, "branch_delta_k", float(c1.number_input("R(T): reversal starting a new branch (K)",
                                                    value=float(b.branch_delta_k), step=0.05, key="w_bdk")))
    sync(b, "branch_delta_oe", float(c2.number_input("R(H): reversal starting a new branch (Oe)",
                                                     value=float(b.branch_delta_oe), key="w_bdo")))
    sync(b, "symmetrize", c3.checkbox("R(H): symmetrise [R(+H)+R(−H)]/2", value=b.symmetrize, key="w_sym"))

    res = A.blocks
    st.markdown(f"**Detected:** {'R(T) at fixed fields' if res.kind == 'RT' else 'R(H) at fixed temperatures'}, "
                f"step {res.step * (1e4 if res.kind == 'RT' else 1):g} {'Oe' if res.kind == 'RT' else 'K'}, "
                f"{len(res.blocks)} blocks, {len(res.setpoints)} distinct setpoints, {res.n_transit} transit rows.")
    if res.count_ok:
        st.success("Number of contiguous blocks = number of distinct setpoints.")
    else:
        st.error("Number of blocks differs from the number of distinct setpoints: check step/tolerance.")
    if res.kind_scores:
        st.caption("Type detection: fraction of points in long constant runs — field "
                   f"{res.kind_scores['field_constant_fraction']:.2f}, temperature "
                   f"{res.kind_scores['temperature_constant_fraction']:.2f}")
    st.dataframe(A.block_table, hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        save_widget("Block table (CSV)", lambda: A.block_table.to_csv(index=False), f"{tag}_blocks.csv", "blocks")
    with c2:
        save_widget("Raw data split per setpoint (zip)", lambda: ex.curves_zip_bytes(A),
                    f"{tag}_curves_per_setpoint.zip", "blocks_zip")
    st.subheader("Channels")
    cols = st.columns(max(len(A.data.channels), 1))
    for col, k in zip(cols, A.data.channels):
        nm = col.text_input(f"{k} ({A.data.channels[k].r_col})", names[k], key=f"w_name_{k}")
        if nm != names[k]:
            S.channel_names[k] = nm
            ss.dirty = True

# --------------------------------------------------------------------------------------
# 2 curves
with tabs[1]:
    pl = S.plot
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    ch = c1.selectbox("Channel", list(A.curves), format_func=lambda k: names[k], key="w_curves_ch")
    sync(pl, "logy", c2.checkbox("log R", pl.get("logy", False), key="w_logy"))
    sync(pl, "normalized", c3.checkbox("R/Rn", pl.get("normalized", False), key="w_norm"))
    sync(pl, "hide_hold", c4.checkbox("hide base-T hold", pl.get("hide_hold", True), key="w_hidehold"))
    sync(pl, "show_levels", c5.checkbox("criterion markers", pl.get("show_levels", True), key="w_levels"))
    show_k = c6.checkbox("kinks & artefacts", True, key="w_showk")
    all_br = sorted({c.branch for c in A.curves[ch]})
    br = st.multiselect("Branches", all_br, default=all_br, key=f"w_br_{ch}_{FK}")
    ids = [c.id for c in A.curves[ch]]
    hidden = st.multiselect("Hide curves", ids, default=[i for i in pl.get("hidden_curves", []) if i in ids],
                            key=f"w_hidden_{ch}_{FK}")
    other_hidden = [i for i in pl.get("hidden_curves", []) if i not in ids]
    sync(pl, "hidden_curves", other_hidden + hidden)
    fig = pv.curves_figure(A, ch, pl["normalized"], pl["logy"], pl["hide_hold"], pl["show_levels"], hidden, br,
                           show_k, show_k)
    st.plotly_chart(theme=None, figure_or_data=fig, key="curves_plot")
    st.markdown("**Save extracted curves**")
    c1, c2 = st.columns(2)
    with c1:
        save_widget(f"{names[ch]} curves (CSV)", lambda: ex.curves_table(A, ch).to_csv(index=False),
                    f"{tag}_{ex.safe(names[ch])}_curves.csv", f"curves_csv_{ch}")
    with c2:
        save_widget("All channels, all curves (CSV)", lambda: ex.curves_table(A).to_csv(index=False),
                    f"{tag}_all_curves.csv", "curves_csv_all")
    with st.expander("Publication figure"):
        sync(pl, "size", st.radio("Size", ["single", "full"], index=0 if pl.get("size") == "single" else 1,
                                  format_func=lambda s: "single column (3.5 in)" if s == "single" else "full page (7.2 in)",
                                  horizontal=True, key="w_size"))
        fig_downloads(lambda fs=None: plotting.plot_curves(A, ch, pl["size"], pl["normalized"], pl["logy"],
                                                           pl["hide_hold"], pl["show_levels"], hidden, br, show_k,
                                                           show_k, fig_style=fs),
                      f"{tag}_{ex.safe(names[ch])}_R{'T' if A.kind == 'RT' else 'H'}", f"curves_{ch}")

# --------------------------------------------------------------------------------------
# 3 Rn and criteria
with tabs[2]:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Normal-state resistance Rn")
        rch = st.selectbox("Channel", list(A.curves), format_func=lambda k: names[k], key="w_rn_ch")
        cur = S.rn.get(rch, S.rn_default)
        method = st.selectbox("Method", RN_METHODS, index=RN_METHODS.index(cur.method), key=f"w_rn_m_{rch}",
                              format_func={"first": "R at the first point of each sweep",
                                           "window_mean": "mean R in a window",
                                           "window_linear": "linear fit in a window, extrapolated",
                                           "manual": "value typed in"}.get)
        new = RnSettings.from_dict(cur.to_dict())
        new.method = method
        if method in ("window_mean", "window_linear"):
            w = cur.window or ((6.5, 8.0) if A.kind == "RT" else (7.0, 9.0))
            c1, c2 = st.columns(2)
            lo = c1.number_input(f"window from ({unit_x})", value=float(w[0]), key=f"w_rn_lo_{rch}")
            hi = c2.number_input(f"window to ({unit_x})", value=float(w[1]), key=f"w_rn_hi_{rch}")
            new.window = (float(lo), float(hi))
        if method == "manual":
            v = st.number_input("Rn for the channel (Ω)", value=cur.manual_value, key=f"w_rn_v_{rch}")
            new.manual_value = None if v is None else float(v)
            per = pd.DataFrame({"curve": [c.id for c in A.curves[rch]],
                                "Rn (Ω)": [cur.manual_per_curve.get(c.id, np.nan) for c in A.curves[rch]]})
            ed = st.data_editor(per, hide_index=True, disabled=["curve"], key=f"w_rn_per_{rch}")
            new.manual_per_curve = {r["curve"]: float(r["Rn (Ω)"]) for _, r in ed.iterrows()
                                    if pd.notna(r["Rn (Ω)"])}
        c1, c2 = st.columns(2)
        new.rounding_span = float(c1.number_input(f"rounding check span ({unit_x})", value=float(cur.rounding_span),
                                                  key=f"w_rn_rs_{rch}"))
        new.rounding_frac = float(c2.number_input("max change in span (fraction of Rn)", value=float(cur.rounding_frac),
                                                  step=0.005, format="%.3f", key=f"w_rn_rf_{rch}"))
        if new.to_dict() != cur.to_dict():
            S.rn[rch] = new
            ss.dirty = True
        if st.button("Use these Rn settings for all channels", key="w_rn_all"):
            S.rn_default = RnSettings.from_dict(new.to_dict())
            S.rn = {}
            ss.dirty = True

    with right:
        st.subheader("Criteria")
        cr = S.criteria
        cols = st.columns(len(COMMON_FRACTIONS))
        fr = []
        for col, f in zip(cols, COMMON_FRACTIONS):
            if col.checkbox(frac_label(f), f in cr.fractions, key=f"w_frac_{f}"):
                fr.append(f)
        extra = st.text_input("Other fractions of Rn (comma separated)",
                              ", ".join(f"{f:g}" for f in cr.fractions if f not in COMMON_FRACTIONS), key="w_frac_x")
        fr += [f for f in parse_floats(extra) if 0 < f < 1 and f not in fr]
        sync(cr, "fractions", sorted(fr, reverse=True))
        ab = st.text_input("Absolute resistance levels (Ω, comma separated)", ", ".join(f"{a:g}" for a in cr.absolute),
                           key="w_abs")
        sync(cr, "absolute", parse_floats(ab))
        z = cr.zero
        st.markdown("**Zero resistance**")
        c1, c2, c3 = st.columns(3)
        sync(z, "enabled", c1.checkbox("R = 0 criterion", z.enabled, key="w_z_on"))
        sync(z, "method", c2.selectbox("Noise floor", ["hold", "window", "absolute"],
                                       index=["hold", "window", "absolute"].index(z.method), key="w_z_m",
                                       format_func={"hold": "base-T hold points", "window": "low-end window",
                                                    "absolute": "absolute threshold"}.get))
        sync(z, "k", float(c3.number_input("k (threshold = mean + k·sd)", value=float(z.k), key="w_z_k")))
        if z.method == "window":
            c1, c2 = st.columns(2)
            w = z.window or (0.0, 2.2 if A.kind == "RT" else 0.5)
            lo = c1.number_input(f"window from ({unit_x})", value=float(w[0]), key="w_z_lo")
            hi = c2.number_input(f"window to ({unit_x})", value=float(w[1]), key="w_z_hi")
            sync(z, "window", (float(lo), float(hi)))
        if z.method == "absolute":
            v = st.number_input("threshold (Ω)", value=z.absolute, key="w_z_abs")
            sync(z, "absolute", None if v is None else float(v))
        fl = pd.DataFrame([{"channel": names[k], "threshold (Ω)": f.threshold, "mean (Ω)": f.mean, "sd (Ω)": f.sd,
                            "n": f.n, "source": f.source} for k, f in A.floors.items()])
        st.dataframe(fl, hide_index=True)

    st.subheader("Results")
    t = ex.criteria_table(A)
    only_flag = st.checkbox("only curves with flags", False, key="w_onlyflags")
    if only_flag:
        t = t[t["flags"].astype(str) != ""]
    st.caption(f"Crossings in {unit_x}; resolution = spacing of the two bracketing points. "
               "Fractions: first crossing on cooling (R(T)) / on increasing |H| (R(H)); "
               f"{ZERO_LABEL}: after the last point above the threshold.")
    st.dataframe(t, hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        save_widget("Criteria table (CSV)", lambda: ex.criteria_table(A).to_csv(index=False), f"{tag}_criteria.csv",
                    "criteria")
    with c2:
        save_widget("Noise floors (CSV)", lambda: ex.noise_floor_table(A).to_csv(index=False),
                    f"{tag}_noise_floors.csv", "floors")

# --------------------------------------------------------------------------------------
# 4 H-T
with tabs[3]:
    crit_opts = list(dict.fromkeys(A.points["criterion"].tolist()))
    c1, c2, c3 = st.columns([3, 2, 2])
    crits = c1.multiselect("Criteria", crit_opts, default=crit_opts, key=f"w_ht_crit_{FK}")
    chans = c2.multiselect("Channels", list(A.curves), default=list(A.curves), format_func=lambda k: names[k],
                           key="w_ht_ch")
    show_hp = c3.checkbox("Pauli limit", False, key="w_ht_hp")
    show_eb = error_bar_toggle(c3, "ht")
    tc0 = float(A.points.loc[A.points["criterion"].isin(crits), "T"].max()) if len(A.points) else None
    st.plotly_chart(theme=None, figure_or_data=pv.ht_figure(A.points, crits, chans, names, tc0 if show_hp else None,
                                                            error_bars=show_eb), key="ht_plot")
    with st.expander("Error bars of the H–T points (estimate, tune, recommended values)"):
        error_controls(A.points[A.points["criterion"].isin(crits) & A.points["channel"].isin(chans)], "ht")
    shown = A.points[A.points["criterion"].isin(crits) & A.points["channel"].isin(chans)]
    st.markdown("**Save H–T points**")
    c1, c2 = st.columns(2)
    with c1:
        save_widget("Shown points (CSV)", lambda: shown.to_csv(index=False), f"{tag}_HT_points_selected.csv",
                    "ht_shown")
    with c2:
        save_widget("All points (CSV)", lambda: A.points.to_csv(index=False), f"{tag}_HT_points.csv", "ht_all")
    cols = st.columns(max(len(A.curves), 1))
    for col, c in zip(cols, A.curves):
        with col:
            save_widget(f"{names[c]} Origin CSV", lambda c=c: ex.origin_csv_text(A, c),
                        f"{tag}_{ex.safe(names[c])}_HT_origin.csv", f"ht_origin_{c}")
    with st.expander("Publication figure"):
        fig_downloads(lambda fs=None: plotting.plot_ht(A.points, crits, chans, S.plot.get("size", "single"), names,
                                                       tc0 if show_hp else None, fig_style=fs, error_bars=show_eb),
                      f"{tag}_HT_diagram", "ht")

# --------------------------------------------------------------------------------------
# 5 fits
with tabs[4]:
    if not S.fits and not ss.get("fits_initialised_for") == str(path):
        S.fits = copy.deepcopy(fit_configs(A))
        ss.fits_initialised_for = str(path)
        ss.dirty = True
    fits_panel(A.points, list(A.curves), "T" if A.kind == "RT" else "H",
               lambda cfg: fit_cached(str(path), mtime, base_json(S), cfg_json(cfg),
                                      json.dumps(S.context.to_dict(), sort_keys=True), errors_json()))

# --------------------------------------------------------------------------------------
# 6 kinks and artefacts
with tabs[5]:
    k = S.kinks
    KH = kinks_mod.KINK_PARAM_HELP
    st.markdown("**Detection settings** (hover ? for what each one does)")
    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns(8)
    sync(k, "enabled", c1.checkbox("detect", k.enabled, key="w_k_on", help=KH["enabled"]))
    sync(k, "sg_window", int(c2.number_input("S-G window (points)", value=int(k.sg_window), min_value=5, step=2,
                                             key="w_k_win", help=KH["sg_window"])))
    sync(k, "sg_order", int(c3.number_input("S-G order", value=int(k.sg_order), min_value=1, max_value=5,
                                            key="w_k_ord", help=KH["sg_order"])))
    sync(k, "r_lo_frac", float(c4.number_input("R window from (×Rn)", value=float(k.r_lo_frac), format="%.3f",
                                               key="w_k_lo", help=KH["r_lo_frac"])))
    sync(k, "r_hi_frac", float(c5.number_input("R window to (×Rn)", value=float(k.r_hi_frac), format="%.3f",
                                               key="w_k_hi", help=KH["r_hi_frac"])))
    sync(k, "k", float(c6.number_input("dip depth k (× slope noise)", value=float(k.k), key="w_k_k", help=KH["k"])))
    sync(k, "upturn_level", float(c7.number_input("upturn below (×Rn)", value=float(k.upturn_level), key="w_k_ul",
                                                  help=KH["upturn_level"])))
    sync(k, "upturn_k", float(c8.number_input("upturn rise (× R noise)", value=float(k.upturn_k), key="w_k_uk",
                                              help=KH["upturn_k"])))
    with st.popover("ℹ How kinks and upturns are found"):
        st.markdown(
            "1. Each curve is put on an even grid and smoothed with a Savitzky–Golay filter (**S-G window**, "
            "**S-G order**), which also gives the slope dR/dT (or dR/dH).\n"
            "2. A **kink** is a dip in that slope, i.e. a place where R briefly rises more slowly. It counts if the "
            "dip is deeper than **k × slope noise** and R there lies inside the **R window** (blue band on the "
            "plot). Positive slope at the dip: *shoulder*; negative: *upturn-kink*.\n"
            "3. An **upturn** is a minimum of R followed by a rise on cooling, searched below the **upturn** level "
            "(pink dotted line); the rise must exceed **upturn rise × R noise**.\n\n"
            "Open *dR/dT of one curve* below to see the slope, its noise and why a kink was or was not found.")

    def remove_kinks(ids) -> None:
        ids = set(ids)
        man = {i for i in ids if "|manual|" in i}
        k.added = [a for a in k.added if f"{a['channel']}|{a['curve_id']}|manual|{float(a['x']):.4f}" not in man]
        k.deleted = sorted(set(k.deleted) | (ids - man))
        k.excluded = [e for e in k.excluded if e not in ids]

    def per_curve(points) -> list:
        """One position per curve: the middle of the points selected on it (a box over several
        points of a curve then adds one kink, not one per point)."""
        by = {}
        for cid, x in points:
            by.setdefault(cid, []).append(float(x))
        return [(cid, float(np.median(xs))) for cid, xs in by.items()]

    def add_kinks(points) -> None:
        for cid, x in per_curve(points):
            k.added.append({"channel": kch, "curve_id": cid, "x": float(x)})

    def parse_sel(ev):
        pts = [(p.get("customdata"), p.get("x")) for p in (ev.selection.points if ev and ev.selection else [])
               if p.get("customdata")]
        curve_pts = [(c[1], x) for c, x in pts if isinstance(c, (list, tuple)) and c[0] == "curve"]
        kink_ids = [c[1] for c, _ in pts if isinstance(c, (list, tuple)) and c[0] == "kink"]
        return curve_pts, sorted(set(kink_ids))

    def near_kinks(points) -> list:
        """Kinks within two point spacings of a clicked curve point (on the same curve): a click on
        a kink marker usually lands on the curve point under it."""
        kk = A.kinks[A.kinks["channel"] == kch]
        out = []
        for cid, x in points:
            c = next((c for c in A.curves[kch] if c.id == cid), None)
            if c is None or len(c.x) < 2:
                continue
            steps = np.diff(np.sort(c.x))
            dx = float(np.median(steps[steps > 0])) if (steps > 0).any() else 0.0
            m = kk[(kk["curve_id"] == cid) & ((kk["x"] - float(x)).abs() <= 2 * dx)]
            out += m["kink_id"].tolist()
        return out

    def bump() -> None:
        ss.kgen = ss.get("kgen", 0) + 1
        ss.dirty = True

    c1, c2 = st.columns([1, 3])
    kch = c1.selectbox("Channel", list(A.curves), format_func=lambda c: names[c], key="w_k_ch")
    show_win = c2.checkbox("Show the kink search window and upturn level", True, key="w_k_showwin")
    st.caption("Click a data point on a curve, or a kink marker (× used, grey open × not used), to select it; "
               "shift+click selects more. For an area, pick Box or Lasso select in the plot toolbar. "
               "Double-click the plot to clear the selection.")
    ev = st.plotly_chart(theme=None, figure_or_data=pv.curves_figure(
        A, kch, S.plot["normalized"], S.plot["logy"], True, False, S.plot.get("hidden_curves", []), None, True, True,
        markers=True, kink_window=(k.r_lo_frac, k.r_hi_frac) if show_win else None,
        upturn_level=k.upturn_level if show_win else None),
        key=f"kink_plot_{ss.get('kgen', 0)}", on_select="rerun", selection_mode=("points", "box", "lasso"))
    curve_pts, sel_kinks = parse_sel(ev)
    sel_kinks = sorted(set(sel_kinks) | set(near_kinks(curve_pts)))
    b1, b2, b3, b4 = st.columns(4)
    n_add = len(per_curve(curve_pts))
    if b1.button(f"Add kink ({n_add} curve{'s' if n_add != 1 else ''})", disabled=not curve_pts, key="add_kink",
                 type="primary",
                 help="For a kink the search missed: click the point on the curve where it is (a box adds one "
                      "kink per curve, at the middle of the points selected on it)"):
        add_kinks(curve_pts)
        bump()
    if b2.button(f"Use selected kinks ({len(sel_kinks)})", disabled=not sel_kinks, key="use_k",
                 help="Use as H–T points (criterion 'kink') in the H–T diagram and fits"):
        k.excluded = [e for e in k.excluded if e not in set(sel_kinks)]
        bump()
    if b3.button(f"Don't use selected kinks ({len(sel_kinks)})", disabled=not sel_kinks, key="unuse_k",
                 help="Keep them listed and drawn (grey), but leave them out of the H–T diagram and fits"):
        k.excluded = sorted(set(k.excluded) | set(sel_kinks))
        bump()
    if b4.button(f"Delete selected kinks ({len(sel_kinks)})", disabled=not sel_kinks, key="del_k",
                 help="Remove false detections (and hand-added kinks) completely"):
        remove_kinks(sel_kinks)
        bump()

    with st.expander("dR/dT of one curve: what the search sees, and click to add a kink"):
        cids = [c.id for c in A.curves[kch]]
        dcid = st.selectbox("Curve", cids, key=f"w_k_dcurve_{kch}_{FK}")
        curve = next(c for c in A.curves[kch] if c.id == dcid)
        diag = kinks_mod.diagnostics(curve, A.rn[kch][dcid].value, k)
        if diag is None:
            st.info("Too few points on this curve for the derivative.")
        else:
            kc = A.kinks[(A.kinks["channel"] == kch) & (A.kinks["curve_id"] == dcid) & (A.kinks["type"] != "upturn")]
            ev2 = st.plotly_chart(theme=None, figure_or_data=pv.derivative_figure(diag, kc, A.kind, dcid),
                                  key=f"deriv_plot_{ss.get('kgen', 0)}", on_select="rerun",
                                  selection_mode=("points", "box"))
            st.caption("Kinks are dips of the slope inside the blue band. If a dip is real but not found, lower k, "
                       "change the R window or the S-G window, or click the dip and add it by hand.")
            d_pts, d_kinks = parse_sel(ev2)
            d_kinks = sorted(set(d_kinks) | set(near_kinks(d_pts)))
            c1, c2, c3 = st.columns([1, 1, 1])
            if c1.button("Add kink at the selected point", disabled=not d_pts, key="add_kink_d"):
                add_kinks(d_pts)
                bump()
            unit = "K" if A.kind == "RT" else "T"
            xin = c2.number_input(f"or type the position ({unit})", value=float(diag["x"][int(np.argmax(diag["dR"]))]),
                                  format="%.4f", key=f"w_k_xin_{dcid}")
            if c3.button("Add kink at this position", key="add_kink_x"):
                add_kinks([(dcid, xin)])
                bump()

    kt = A.kinks[A.kinks["channel"] == kch].copy()
    kt.insert(0, "delete", False)
    kt.insert(0, "use", kt.pop("used").astype(bool))
    st.caption("Kinks (shoulder: slope > 0; upturn-kink: slope < 0; manual: added by hand) and upturns "
               "(onset = R minimum, peak = R maximum). **use**: include this kink as an H–T point (criterion "
               "'kink') in the H–T diagram and fits. **delete**: remove a false detection.")
    ed = st.data_editor(kt, hide_index=True, disabled=[c for c in kt.columns if c not in ("use", "delete")],
                        key=f"w_k_tab_{kch}_{FK}_{ss.get('kgen', 0)}")
    changed_use = ed.loc[ed["use"] != kt["use"], ["kink_id", "use"]]
    if len(changed_use):
        off = set(changed_use.loc[~changed_use["use"], "kink_id"])
        on = set(changed_use.loc[changed_use["use"], "kink_id"])
        k.excluded = sorted((set(k.excluded) | off) - on)
        bump()
    to_del = ed.loc[ed["delete"], "kink_id"].tolist()
    if to_del:
        remove_kinks(to_del)
        bump()
    c1, c2 = st.columns(2)
    if k.deleted and c1.button(f"Restore deleted detections ({len(k.deleted)})", key="restore_k"):
        k.deleted = []
        bump()
    if k.excluded and c2.button(f"Use all kinks again ({len(k.excluded)} not used)", key="useall_k"):
        k.excluded = []
        bump()
    save_widget("Kinks and upturns, all channels (CSV)", lambda: A.kinks.to_csv(index=False), f"{tag}_kinks.csv",
                "kinks")
    st.subheader("Artefact flags")
    st.dataframe(A.artefacts[A.artefacts["channel"] == kch], hide_index=True)
    save_widget("Artefact flags, all channels (CSV)", lambda: A.artefacts.to_csv(index=False),
                f"{tag}_artefacts.csv", "artefacts")

# --------------------------------------------------------------------------------------
# 7 export
with tabs[6]:
    fmts = st.multiselect("Figure formats", ["png", "pdf", "svg"], default=S.export.get("formats", ["png", "pdf", "svg"]),
                          key="w_fmts")
    sync(S.export, "formats", fmts)

    def full_analysis() -> Analysis:
        full = copy.copy(A)
        full.settings = S
        full.fits, full.fit_errors = [], []
        for cfg in S.fits:
            if not cfg.enabled:
                continue
            try:
                full.fits.append(fit_cached(str(path), mtime, base_json(S), cfg_json(cfg),
                                            json.dumps(S.context.to_dict(), sort_keys=True), errors_json()))
            except Exception as exc:
                full.fit_errors.append(f"{cfg.key}: {exc}")
        return full

    n_en = sum(c.enabled for c in S.fits)
    st.caption(f"Output folder: `{ss.out_dir}` (change it in the sidebar). The full export fits all "
               f"{n_en} enabled fit(s) of every channel and criterion, not only the ones shown in the Fits tab.")
    if st.button("💾 Write all outputs to the folder", type="primary", key="write_all"):
        with st.spinner("Fitting and writing ..."):
            files = ex.export_all(full_analysis(), ss.out_dir)
        st.success(f"{len(files)} files written to {ss.out_dir}")
    st.divider()
    st.markdown("**Individual files** (built when you press a button)")
    st.markdown("*Extracted data*")
    save_widget("Extracted curves, all channels (CSV)", lambda: ex.curves_table(A).to_csv(index=False),
                f"{tag}_curves.csv", "x_curves")
    save_widget("Curves split per setpoint (zip)", lambda: ex.curves_zip_bytes(A),
                f"{tag}_curves_per_setpoint.zip", "x_zip")
    save_widget("Criteria table (CSV)", lambda: ex.criteria_table(A).to_csv(index=False),
                f"{tag}_criteria.csv", "x_crit")
    save_widget("H–T points (CSV)", lambda: A.points.to_csv(index=False), f"{tag}_HT_points.csv", "x_pts")
    save_widget("Kinks (CSV)", lambda: A.kinks.to_csv(index=False), f"{tag}_kinks.csv", "x_kinks")
    save_widget("Artefacts (CSV)", lambda: A.artefacts.to_csv(index=False), f"{tag}_artefacts.csv", "x_art")
    for c in A.curves:
        save_widget(f"Origin file, {names[c]} (CSV)", lambda c=c: ex.origin_csv_text(full_analysis(), c),
                    f"{tag}_{ex.safe(names[c])}_origin.csv", f"x_origin_{c}")
    st.markdown("*Fits (all enabled fits)*")
    save_widget("Fit parameters (CSV)", lambda: ex.fit_params_table(full_analysis()).to_csv(index=False),
                f"{tag}_fit_parameters.csv", "x_fp")
    save_widget("Fit curves (CSV)", lambda: ex.fit_curves_table(full_analysis()).to_csv(index=False),
                f"{tag}_fit_curves.csv", "x_fc")
    save_widget("Fit residuals (CSV)", lambda: ex.residuals_table(full_analysis()).to_csv(index=False),
                f"{tag}_fit_residuals.csv", "x_fr")
    st.markdown("*Report and session*")
    save_widget("Report (text)", lambda: ex.report_text(full_analysis()), f"{tag}_report.txt", "x_rep")
    save_widget("Session (JSON)", lambda: S.to_json(), f"{tag}_session.json", "x_sess")
    with st.expander("Show report"):
        if st.button("Build report", key="x_rep_show"):
            st.code(ex.report_text(full_analysis()), language=None)

if ss.dirty:
    ss.dirty = False
    st.rerun()

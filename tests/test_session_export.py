import json

import numpy as np
import pandas as pd

from hc2.__main__ import main, unique_tags
from hc2.export import export_all, origin_csv_text
from hc2.fit import FitConfig
from hc2.models import Param
from hc2.pipeline import analyse_file
from hc2.session import Settings


def test_session_roundtrip_reproduces_results(synth_dir, tmp_path):
    s = Settings()
    s.criteria.fractions = [0.8, 0.5, 0.01]
    s.rn_default.method = "window_mean"
    s.rn_default.window = (7.0, 8.0)
    s.context.orientation = "in"
    s.context.d_nm = 20.0
    s.fits = [FitConfig(channel="Ch2", criterion="50%Rn", model="whh_full",
                        params=[Param("Tc", 6.0, 0, 20, unit="K"), Param("S", 1.4, 0, 10, unit="T/K"),
                                Param("alpha", 0.2, 0, 5), Param("lso", 0.0, 0, 50, fixed=True)],
                        excluded=["Ch2|RT|5T|cool|50%Rn"], mode="T", Hmin=0.2)]
    a = analyse_file(synth_dir / "synthetic_RT.csv", s)
    path = s.save(tmp_path / "s.json")
    s2 = Settings.load(path)
    assert s2.to_dict() == s.to_dict()
    b = analyse_file(synth_dir / "synthetic_RT.csv", s2)
    pd.testing.assert_frame_equal(a.criteria, b.criteria)
    assert a.fits[0].pdict == b.fits[0].pdict
    assert a.fits[0].n == b.fits[0].n == 9  # 10 fields >= 0.2 T, minus one excluded


def test_export_all_files(rt, tmp_path):
    files = export_all(rt, tmp_path)
    names = {f.name for f in files}
    tag = rt.tag
    for suffix in ("criteria.csv", "fit_parameters.csv", "fit_curves.csv", "fit_residuals.csv", "kinks.csv",
                   "curves_per_setpoint.zip", "session.json", "report.txt", "HT_diagram.png", "HT_diagram.pdf",
                   "HT_diagram.svg", "Ch2_RT.png", "Ch2_fits.pdf", "Ch2_fits_residuals.svg", "Ch3_origin.csv"):
        assert f"{tag}_{suffix}" in names, suffix
    assert all(n.startswith(tag) for n in names)
    params = pd.read_csv(tmp_path / "Fits" / f"{tag}_fit_parameters.csv")
    assert (tmp_path / "Figures" / f"{tag}_HT_diagram.png").exists()
    assert (tmp_path / "Extracted data" / f"{tag}_criteria.csv").exists()
    assert len(params) == len(rt.fits)
    json.loads((tmp_path / f"{tag}_session.json").read_text())


def test_origin_csv_has_header_rows(rt):
    text = origin_csv_text(rt, "Ch2")
    lines = text.splitlines()
    assert lines[0].startswith("T 90%Rn (RT),H 90%Rn (RT)")
    assert set(lines[1].split(",")) == {"K", "T"}
    first = lines[3].split(",")
    assert np.isfinite(float(first[0]))


def test_unique_tags(tmp_path):
    from pathlib import Path

    tags = unique_tags([Path("a/x.csv"), Path("a/x.dat"), Path("a/y.csv")])
    assert len(set(tags.values())) == 3
    assert tags[Path("a/y.csv")] == "y"


def test_batch_cli(synth_dir, tmp_path):
    sess = tmp_path / "settings.json"
    assert main(["session-template", str(sess)]) == 0
    out = tmp_path / "out"
    assert main(["batch", str(synth_dir), "--session", str(sess), "--out", str(out), "--no-figures"]) == 0
    subdirs = sorted(p.name for p in out.iterdir())
    assert subdirs == ["synthetic_RH", "synthetic_RT_csv", "synthetic_RT_dat"]
    for d in out.iterdir():
        assert (d / f"{d.name}_report.txt").exists()


def test_fit_export_helpers(rt):
    import io
    import zipfile

    from hc2.export import (curves_table, fits_curves_df, fits_curves_origin_text, fits_params_df,
                            fits_result_text, fits_zip_bytes)

    fits = rt.fits[:2]
    ctx = rt.settings.context
    p = fits_params_df(fits, ctx, rt.tag)
    assert len(p) == 2
    c = fits_curves_df(fits, n_points=50)
    assert len(c) == 100 and {"T (K)", "H (T)", "model", "criterion", "channel"} <= set(c.columns)
    lines = fits_curves_origin_text(fits, n_points=50).splitlines()
    assert "T fit" in lines[0] and set(lines[1].split(",")) == {"K", "T"}
    txt = fits_result_text(fits, ctx=ctx)
    assert "reduced chi2" in txt and "Tc" in txt
    z = zipfile.ZipFile(io.BytesIO(fits_zip_bytes(fits, ctx, "s", n_points=50, formats=("png",))))
    assert set(z.namelist()) == {"fit_parameters.csv", "fit_curves.csv", "fit_curves_origin.csv",
                                 "fit_residuals.csv", "fit_results.txt", "fit_figure.png",
                                 "parameter_meanings.csv"}
    ct = curves_table(rt, "Ch2")
    assert len(ct) > 0 and np.allclose(ct["R/Rn"], ct["R (Ohm)"] / ct["Rn (Ohm)"])


def test_parameter_meanings(rt):
    from hc2.export import fits_result_text, parameter_glossary
    from hc2.fit import DERIVED_INFO
    from hc2.models import MODELS

    for m in MODELS.values():
        for n in m.param_names:
            sym, full, meaning = m.describe(n)
            assert full and full != n, (m.key, n)
            if m.available:
                assert meaning, (m.key, n)
    g = parameter_glossary(rt.fits)
    assert (g["meaning"] != "").all()
    for f in rt.fits:
        assert set(f.derived) <= set(DERIVED_INFO)
    assert "Parameter meanings" in fits_result_text(rt.fits)


def test_short_names():
    from hc2.export import short
    assert short("abc") == "abc"
    a, b = short("x" * 80 + "1"), short("x" * 80 + "2")
    assert len(a) == 40 and a != b and short("x" * 80 + "1") == a

import matplotlib.pyplot as plt
import numpy as np
import pytest

from hc2 import plotting
from hc2.export import EXPORT_DIR, default_outdir, export_all, subfolder
from hc2.fit import FitConfig, fit
from hc2.io import parse_text_table, points_from_table
from hc2.models import WHH, Context


def test_subfolders():
    assert subfolder("x_HT_diagram.png") == "Figures"
    assert subfolder("x_Ch2_fits.svg") == "Figures"
    assert subfolder("x_fit_parameters.csv") == "Fits"
    assert subfolder("x_Ch2_50_Rn_fits.zip") == "Fits"
    assert subfolder("x_parameter_meanings.csv") == "Fits"
    assert subfolder("x_criteria.csv") == "Extracted data"
    assert subfolder("x_curves_per_setpoint.zip") == "Extracted data"
    assert subfolder("x_session.json") == ""
    assert subfolder("x_report.txt") == ""
    assert default_outdir("D:/data/film1.csv", "film1").parts[-2:] == (EXPORT_DIR, "film1")


def test_fig_style_title_labels_legend(rt):
    fits = [f for f in rt.fits if f.config.channel == "Ch2"]
    fig = plotting.plot_fits(fits, panel="main")
    texts = plotting.figure_texts(fig)
    plt.close(fig)
    assert texts["legend"] and texts["xlabel"] == "T (K)"
    first, second = texts["legend"][0], texts["legend"][1]
    fs = {"title": "Film A", "title_loc": "left", "xlabel": "Temperature (K)", "ylabel": r"$\mu_0H$ (T)",
          "legend_labels": {first: "WHH fit", second: ""}, "legend_loc": "lower left", "legend_ncol": 2}
    fig = plotting.plot_fits(fits, panel="main", fig_style=fs)
    ax = fig.axes[0]
    assert ax.get_title("left") == "Film A" and ax.get_title() == ""
    assert ax.get_xlabel() == "Temperature (K)"
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[0] == "WHH fit" and second not in labels and len(labels) == len(texts["legend"]) - 1
    fig.canvas.draw()  # mathtext must render
    plt.close(fig)
    fig = plotting.plot_fits(fits, panel="main", fig_style={"legend_loc": "none"})
    assert fig.axes[0].get_legend() is None
    plt.close(fig)
    # colour-bar label of the curves figure
    fig = plotting.plot_curves(rt, "Ch2", fig_style={"cbar_label": r"$\mu_0H$ (T)", "title": ""})
    assert plotting.figure_texts(fig)["cbar_label"] == r"$\mu_0H$ (T)"
    assert plotting.figure_texts(fig)["title"] == ""
    plt.close(fig)


def test_export_all_uses_saved_styles(rt, tmp_path):
    import copy

    a = copy.copy(rt)
    a.settings = rt.settings.__class__.from_dict(rt.settings.to_dict())
    a.settings.plot["fig_styles"] = {"HT_diagram": {"title": "My phase diagram"}}
    files = export_all(a, tmp_path)
    assert any(f.name.endswith("_HT_diagram.svg") for f in files)
    svg = (tmp_path / "Figures" / f"{rt.tag}_HT_diagram.svg").read_text(encoding="utf-8")
    assert "My phase diagram" in svg


def test_paste_parse_and_fit():
    m, ctx, p = WHH(), Context(), {"Tc": 6.0, "S": 1.5}
    T = np.linspace(1.0, 5.9, 10)
    H = m.hc2(T, p, ctx)
    # Excel-style: tab separated, header, field in Oe, one empty row, an extra text column
    lines = ["Temperature (K)\tH (Oe)\tnote"] + [f"{t:.6f}\t{h * 1e4:.4f}\ta" for t, h in zip(T, H)] + ["\t\t"]
    tbl = parse_text_table("\n".join(lines))
    assert list(tbl.columns) == ["Temperature (K)", "H (Oe)", "note"]
    pts = points_from_table(tbl, "Temperature (K)", "H (Oe)", "K", "Oe", None, "film")
    assert len(pts) == 10 and np.allclose(pts["H"], H, rtol=1e-6)
    r = fit(pts, FitConfig(channel="pasted", criterion="film", model="whh", source="both"), ctx)
    assert r.pdict["Tc"] == pytest.approx(6.0, rel=1e-4)
    assert r.pdict["S"] == pytest.approx(1.5, rel=1e-3)
    # comma separated, no header, groups
    g = parse_text_table("5,1,a\n4,2,a\n5.5,0.5,b\n4.5,1.5,b")
    pg = points_from_table(g, "column 1", "column 2", group_col="column 3")
    assert sorted(pg["criterion"].unique()) == ["a", "b"]
    with pytest.raises(ValueError):
        parse_text_table("1\n2\n3")

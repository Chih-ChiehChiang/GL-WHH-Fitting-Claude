"""Error bars of the H-T points: estimate, settings, weighted fits, plots and exports."""
import numpy as np
import pandas as pd
import pytest

from hc2 import errors as E
from hc2.fit import FitConfig, fit
from hc2.session import Settings


def test_robust_noise_white_noise_and_step():
    rng = np.random.default_rng(0)
    r = 100 + rng.normal(0, 0.02, 2000)
    assert E.robust_noise(r) == pytest.approx(0.02, rel=0.1)
    r[1000:] -= 90  # a transition-like step does not inflate it
    assert E.robust_noise(r) == pytest.approx(0.02, rel=0.15)


def test_parts_and_sigma_columns(rt):
    p = rt.points
    for c in list(E.COMP_COLS.values()) + [E.SIG_T, E.SIG_H]:
        assert c in p
    crit = p[p["criterion"] != "kink"]
    assert (crit[E.SIG_T] > 0).all() and (crit[E.SIG_H] >= 0).all()
    med = p.groupby("criterion")["e_noise"].median()
    assert med["R=0"] > 10 * med["50%Rn"]  # the floor is crossed far more slowly
    # interpolation error never exceeds dx/sqrt(12)
    assert (crit["e_interp"] <= crit["resolution"] / np.sqrt(12) + 1e-12).all()


def test_settings_combine():
    p = pd.DataFrame({"source": ["RT", "RH"], "e_interp": [0.003, 0.004], "e_noise": [0.004, 0.003],
                      "e_rn": [0.0, 0.0], "e_fixed": [0.001, 0.002], "e_branch": [0.1, 0.1]})
    a = E.apply(p, E.ErrorSettings())
    assert a[E.SIG_T].tolist() == pytest.approx([0.005, 0.002])  # RT: swept = T; RH: fixed = T
    assert a[E.SIG_H].tolist() == pytest.approx([0.001, 0.005])
    b = E.apply(p, E.ErrorSettings(scale=2.0, sys_T=0.012))
    assert b[E.SIG_T].iloc[0] == pytest.approx(2 * 0.013)
    c = E.apply(p, E.ErrorSettings(min_H=0.004))
    assert c[E.SIG_H].tolist() == pytest.approx([0.004, 0.005])
    d = E.apply(p, E.ErrorSettings(components=["interp", "noise", "rn", "fixed", "branch"]))
    assert d[E.SIG_T].iloc[0] == pytest.approx(np.hypot(0.005, 0.1))
    assert E.apply(p, E.ErrorSettings(mode="fixed", fixed_T=0.03))[E.SIG_T].tolist() == [0.03, 0.03]
    assert E.apply(p, E.ErrorSettings(mode="none"))[E.SIG_T].isna().all()


def test_settings_in_session():
    s = Settings()
    s.errors = E.ErrorSettings(mode="fixed", scale=2.0, components=["noise"], fixed_T=0.05)
    s2 = Settings.from_json(s.to_json())
    assert s2.errors.to_dict() == s.errors.to_dict()
    assert Settings.from_dict({}).errors.is_default()


def test_weighted_fit_chi2_near_one(rt, truth):
    cfg = FitConfig(channel="Ch3", criterion="50%Rn", model="whh", mode="T", weighted=True)
    r = fit(rt.points, cfg, rt.settings.context)
    assert 0.2 < r.chi2_red < 5  # the estimated error bars match the scatter
    assert abs(r.pdict["Tc"] - 5.44) < 0.01
    assert 0.3 < E.scale_hint(r.chi2_red) < 2.3
    r0 = fit(rt.points, FitConfig(channel="Ch3", criterion="50%Rn", model="whh", mode="T"), rt.settings.context)
    assert abs(r.pdict["Tc"] - r0.pdict["Tc"]) < 0.002


def test_weighted_fit_without_errors_warns(rt):
    p = E.apply(rt.points, E.ErrorSettings(mode="none"))
    r = fit(p, FitConfig(channel="Ch3", criterion="50%Rn", model="whh", mode="T", weighted=True), rt.settings.context)
    assert any("no error bars" in w for w in r.warnings) and r.success


def test_recommend_table(rt):
    rec = E.recommend(rt.points, rt.channel_names)
    assert {"σ_T median (mK)", "σ_H median (mT)", "largest part"} <= set(rec.columns)
    assert (rec["σ_T median (mK)"] > 0).all()


def test_pasted_error_columns():
    from hc2.io import parse_text_table, points_from_table
    tbl = parse_text_table("T\tH\tdT\tdH\n6.0\t0\t20\t5\n5.5\t1000\t30\t5\n5.0\t2000\t25\t10\n")
    p = points_from_table(tbl, "T", "H", "K", "mT", t_err_col="dT", h_err_col="dH")
    # (errors in the chosen units: here dT is read as K, dH as mT)
    assert p["sigma_H_in"].tolist() == pytest.approx([0.005, 0.005, 0.01])
    a = E.apply(p, E.ErrorSettings())
    assert a[E.SIG_T].tolist() == pytest.approx([20, 30, 25])
    tbl2 = parse_text_table("T\tH\n6.0\t0\n5.5\t1\n")
    a2 = E.apply(points_from_table(tbl2, "T", "H"), E.ErrorSettings(min_T=0.01))
    assert a2[E.SIG_T].tolist() == pytest.approx([0.01, 0.01])


def test_error_bars_in_figures_and_exports(rt):
    import matplotlib.pyplot as plt
    from hc2 import export as ex
    from hc2 import plotting
    fig = plotting.plot_ht(rt.points, error_bars=True)
    assert any(len(ax.collections) for ax in fig.axes)  # error-bar line collections
    plt.close(fig)
    r = fit(rt.points, FitConfig(channel="Ch3", criterion="50%Rn", model="whh", mode="T"), rt.settings.context)
    plt.close(plotting.plot_fits([r], error_bars=True))
    assert "sigma T" in ex.origin_csv_text(rt, "Ch3").splitlines()[0]
    assert "sigma T" in ex.fits_curves_origin_text([r]).splitlines()[0]
    assert {"sigma_T", "sigma_H"} <= set(ex.fits_residuals_df([r]).columns)

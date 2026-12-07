import numpy as np
import pandas as pd
import pytest

from hc2.fit import FitConfig, fit, starting_values
from hc2.models import Context, GLLinear, Param


def _fit(a, ch, model, crit="50%Rn", **kw):
    for f in a.fits:
        if f.config.channel == ch and f.config.model == model and f.config.criterion == crit:
            return f
    return fit(a.points, FitConfig(channel=ch, criterion=crit, model=model, **kw), a.settings.context)


def test_whh_recovers_truth_from_rt(rt, truth):
    r = _fit(rt, "Ch2", "whh")
    p = r.pdict
    assert r.success
    assert p["Tc"] == pytest.approx(truth.tc_a, abs=0.01)
    assert p["S"] == pytest.approx(truth.s_a, rel=0.01)
    assert r.derived["Hc2(0) (T)"] == pytest.approx(0.693 * truth.tc_a * truth.s_a, rel=0.01)
    assert r.rms_T < 0.005
    assert np.isfinite(r.errors["Tc"]) and np.isfinite(r.derived_err["Hc2(0) (T)"])


def test_whh_recovers_truth_from_rh_fit_on_h(rh, truth):
    r = _fit(rh, "Ch2", "whh")
    assert r.config.mode == "H"
    assert r.pdict["Tc"] == pytest.approx(truth.tc_a, abs=0.02)
    assert r.pdict["S"] == pytest.approx(truth.s_a, rel=0.02)


def test_odr_mode(rt, truth):
    r = fit(rt.points, FitConfig(channel="Ch2", criterion="50%Rn", model="whh", mode="ODR"), Context())
    assert r.pdict["Tc"] == pytest.approx(truth.tc_a, abs=0.01)
    assert r.pdict["S"] == pytest.approx(truth.s_a, rel=0.01)


def test_fixed_parameter_and_exclusion(rt):
    pts = rt.points
    base = FitConfig(channel="Ch2", criterion="50%Rn", model="whh")
    r0 = fit(pts, base, Context())
    params = [Param("Tc", 6.1, 0, 20, fixed=True, unit="K"), Param("S", 1.0, 0, 10, unit="T/K")]
    r1 = fit(pts, FitConfig(channel="Ch2", criterion="50%Rn", model="whh", params=params), Context())
    assert r1.pdict["Tc"] == 6.1 and r1.errors["Tc"] == 0
    excl = r0.points["point_id"].iloc[:3].tolist()
    r2 = fit(pts, FitConfig(channel="Ch2", criterion="50%Rn", model="whh", excluded=excl), Context())
    assert r2.n == r0.n - 3
    assert (~r2.points["used"]).sum() == 3


def test_fit_range(rt):
    r = fit(rt.points, FitConfig(channel="Ch2", criterion="50%Rn", model="gl_lin", Hmax=1.01), Context())
    assert r.n == 3  # 0, 0.5, 1 T


def test_full_whh_pauli_fit():
    """Synthetic WHH data with alpha = 1.5: the full model with alpha free recovers it."""
    from hc2.models import WHHFull

    m, ctx = WHHFull(), Context()
    true = {"Tc": 8.0, "S": 3.0, "alpha": 1.5, "lso": 0.0}
    T = np.linspace(1.0, 7.5, 14)
    H = m.hc2(T, true, ctx)
    pts = pd.DataFrame({"channel": "C", "criterion": "x", "source": "RT", "T": T, "H": H, "branch": "cool",
                        "point_id": [f"p{i}" for i in range(len(T))]})
    params = m.default_params(7.9, 2.8, ctx)
    params[2].value = 1.0
    # Hc2(T) has a maximum at low T for alpha = 1.5: fit on H, and the fit on T is warned about
    r = fit(pts, FitConfig(channel="C", criterion="x", model="whh_full", params=params, mode="H"), ctx)
    assert r.pdict["Tc"] == pytest.approx(8.0, abs=1e-3)
    assert r.pdict["S"] == pytest.approx(3.0, rel=1e-2)
    assert r.pdict["alpha"] == pytest.approx(1.5, rel=2e-2)
    assert any("maximum" in w for w in r.warnings)
    rT = fit(pts, FitConfig(channel="C", criterion="x", model="whh_full", params=params, mode="T"), ctx)
    assert any("use the fit on H" in w for w in rT.warnings)


def test_lso_warning_when_data_stop_high():
    from hc2.models import WHHFull

    m, ctx = WHHFull(), Context()
    true = {"Tc": 8.0, "S": 3.0, "alpha": 1.0, "lso": 2.0}
    T = np.linspace(5.2, 7.8, 8)
    pts = pd.DataFrame({"channel": "C", "criterion": "x", "source": "RT", "T": T, "H": m.hc2(T, true, ctx),
                        "branch": "cool", "point_id": [f"p{i}" for i in range(len(T))]})
    params = m.default_params(8.0, 3.0, ctx)
    params[3].fixed = False
    params[3].value = 1.0
    r = fit(pts, FitConfig(channel="C", criterion="x", model="whh_full", params=params), ctx)
    assert any("lambda_so" in w for w in r.warnings)


def test_gl2d_in_plane_xi_and_warning():
    ctx = Context(orientation="in", d_nm=50.0)
    from hc2.models import GL2D

    true = {"Tc": 5.0, "H0": 20.0}
    T = np.linspace(4.0, 4.95, 8)
    pts = pd.DataFrame({"channel": "C", "criterion": "x", "source": "RT", "T": T,
                        "H": GL2D().hc2(T, true, ctx), "branch": "cool", "point_id": [f"p{i}" for i in range(8)]})
    r = fit(pts, FitConfig(channel="C", criterion="x", model="gl2d"), ctx)
    assert r.pdict["H0"] == pytest.approx(20.0, rel=1e-3)
    assert "xi_GL(0) 2D (nm)" in r.derived
    # out-of-plane: warned
    r2 = fit(pts, FitConfig(channel="C", criterion="x", model="gl2d"), Context(orientation="out"))
    assert any("in-plane" in w for w in r2.warnings)


def test_starting_values():
    T = np.array([6.0, 5.5, 5.0, 4.5, 4.0])
    H = GLLinear().hc2(T, {"Tc": 6.0, "H0": 9.0}, Context())
    Tc, S = starting_values(T, H)
    assert Tc == pytest.approx(6.0)
    assert S == pytest.approx(1.5, rel=1e-6)


def test_anisotropy():
    from hc2.fit import anisotropy

    ctx_in, ctx_out = Context(orientation="in"), Context(orientation="out")
    T = np.linspace(1, 5.5, 8)
    from hc2.models import WHH

    def mk(S, ctx):
        pts = pd.DataFrame({"channel": "C", "criterion": "x", "source": "RT", "T": T,
                            "H": WHH().hc2(T, {"Tc": 6.0, "S": S}, ctx), "branch": "cool",
                            "point_id": [f"p{i}" for i in range(len(T))]})
        return fit(pts, FitConfig(channel="C", criterion="x", model="whh"), ctx)

    a = anisotropy(mk(3.0, ctx_in), mk(1.0, ctx_out), d_nm=50.0)
    assert a["gamma(0)"] == pytest.approx(3.0, rel=1e-3)
    assert a["xi_perp (nm)"] == pytest.approx(a["xi_par (nm)"] / 3.0, rel=1e-3)


def test_gl2d_out_of_plane_xi_and_warning():
    from hc2.models import PHI0, GL2DPerp

    m, ctx = GL2DPerp(), Context(orientation="out", d_nm=10.0)
    true = {"Tc": 5.0, "xi": 8.0}
    # mu0Hc2perp(0) = Phi0 / (2 pi xi^2)
    assert m.hc2_zero(true, ctx) == pytest.approx(PHI0 / (2 * np.pi * (8e-9) ** 2), rel=1e-12)
    T = np.linspace(2.0, 4.9, 10)
    H = m.hc2(T, true, ctx)
    assert np.allclose(m.t_of_h(H, true, ctx), T, atol=1e-9)
    pts = pd.DataFrame({"channel": "C", "criterion": "x", "source": "RT", "T": T, "H": H,
                        "branch": "cool", "point_id": [f"p{i}" for i in range(10)]})
    r = fit(pts, FitConfig(channel="C", criterion="x", model="gl2d_perp"), ctx)
    assert r.pdict["xi"] == pytest.approx(8.0, rel=1e-4)
    assert r.pdict["Tc"] == pytest.approx(5.0, rel=1e-4)
    assert r.derived["xi_GL(0) 2D (nm)"] == pytest.approx(8.0, rel=1e-4)
    assert m.applicability(ctx) == ""
    assert "out-of-plane" in m.applicability(Context(orientation="in"))
    # thick film: the 2D form is flagged
    r2 = fit(pts, FitConfig(channel="C", criterion="x", model="gl2d_perp"), Context(orientation="out", d_nm=100.0))
    assert any("2D" in w for w in r2.warnings)

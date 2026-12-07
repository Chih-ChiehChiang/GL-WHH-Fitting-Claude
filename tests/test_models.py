import numpy as np
import pytest

from hc2.models import (GL2D, GL2DXi, GL3D, PHI0, WHH, Context, GLLinear, WHHFull, whh_f, whh_hb, xi_from_hc2,
                        xi_gl_2d)

CTX = Context()


@pytest.mark.parametrize("Tc,S", [(6.0, 1.5), (2.0, 0.3), (12.0, 4.0)])
def test_whh_orbital_hc2_zero(Tc, S):
    h0 = WHH().hc2_zero({"Tc": Tc, "S": S}, CTX)
    assert h0 == pytest.approx(0.693 * Tc * S, rel=1e-3)


def test_whh_reduced_field_limit():
    assert whh_hb([1e-4])[0] == pytest.approx(0.2807, abs=2e-4)
    # digamma form: the solution satisfies the WHH equation
    t = np.array([0.2, 0.5, 0.9])
    assert np.allclose(whh_f(t, whh_hb(t)), 0, atol=1e-9)


def test_whh_inverse_and_slope():
    m, p = WHH(), {"Tc": 6.0, "S": 1.5}
    T = np.array([0.5, 2.0, 4.0, 5.9])
    assert np.allclose(m.t_of_h(m.hc2(T, p, CTX), p, CTX), T, atol=1e-6)
    # numerical slope at Tc equals S
    dT = 1e-3
    assert m.hc2(np.array([6.0 - dT]), p, CTX)[0] / dT == pytest.approx(1.5, rel=2e-3)


def test_full_whh_reduces_to_orbital():
    T = np.linspace(0.3, 5.9, 8)
    p = {"Tc": 6.0, "S": 1.5}
    a = WHH().hc2(T, p, CTX)
    b = WHHFull().hc2(T, {**p, "alpha": 0.0, "lso": 0.0}, CTX)
    assert np.allclose(a, b, rtol=1e-6)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 5.0])
def test_pauli_reduction(alpha):
    """lambda_so = 0: Hc2(0) = Hc2_orb(0) / sqrt(1 + alpha^2) (WHH / Maki)."""
    p = {"Tc": 6.0, "S": 1.5}
    horb = WHH().hc2_zero(p, CTX)
    h = WHHFull().hc2_zero({**p, "alpha": alpha, "lso": 0.0}, CTX)
    assert h == pytest.approx(horb / np.sqrt(1 + alpha**2), rel=1e-3)


def test_spin_orbit_restores_orbital_limit():
    p = {"Tc": 6.0, "S": 1.5, "alpha": 2.0}
    vals = [WHHFull().hc2_zero({**p, "lso": l}, CTX) for l in (0, 1, 5, 50)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert vals[-1] == pytest.approx(WHH().hc2_zero(p, CTX), rel=0.03)


def test_full_whh_inverse_with_pauli():
    m, p = WHHFull(), {"Tc": 6.0, "S": 1.5, "alpha": 2.0, "lso": 1.0}
    T = np.array([1.0, 3.0, 5.0])
    assert np.allclose(m.t_of_h(m.hc2(T, p, CTX), p, CTX), T, atol=1e-5)


def test_gl_models_inverse():
    T = np.array([0.5, 2.0, 4.0, 5.5])
    for m, p in ((GL3D(), {"Tc": 6.0, "H0": 7.0}), (GLLinear(), {"Tc": 6.0, "H0": 7.0}),
                 (GL2D(), {"Tc": 6.0, "H0": 7.0})):
        ctx = Context(orientation="in")
        assert np.allclose(m.t_of_h(m.hc2(T, p, ctx), p, ctx), T, atol=1e-9), m.key
    assert GL3D().slope_at_tc({"Tc": 6.0, "H0": 7.0}, CTX) == pytest.approx(7.0 / 6.0)


def test_gl2d_xi_parametrisation():
    ctx = Context(orientation="in", d_nm=20.0)
    xi = 8.0
    h0 = xi_gl_2d(1.0, 20.0)  # xi for H0 = 1 T
    m1, m2 = GL2D(), GL2DXi()
    T = np.array([1.0, 4.0])
    H0 = np.sqrt(12) * PHI0 / (2 * np.pi * xi * 1e-9 * 20e-9)
    assert np.allclose(m1.hc2(T, {"Tc": 6, "H0": H0}, ctx), m2.hc2(T, {"Tc": 6, "xi": xi}, ctx))
    assert xi_gl_2d(H0, 20.0) == pytest.approx(xi)
    assert h0 > 0
    assert GL2D().applicability(Context(orientation="out"))


def test_xi_from_hc2():
    # mu0 Hc2 = Phi0 / (2 pi xi^2): 10 nm -> 3.29 T
    assert xi_from_hc2(PHI0 / (2 * np.pi * (10e-9) ** 2)) == pytest.approx(10.0)

"""Hc2(T) models.  Units: T in K, mu0*H in tesla, lengths in nm.

h = H/H0, t = T/Tc, Phi0 = 2.0678e-15 Wb.

gl3d      Hc2 = H0 (1 - t^2)/(1 + t^2)                          (empirical, full range)
gl_lin    Hc2 = H0 (1 - t);  out-of-plane: H0 = Phi0/(2 pi xi_par^2)
gl2d      Hc2,par = H0 (1 - t)^1/2,  H0 = sqrt(12) Phi0/(2 pi xi_GL d)   (in-plane only)
gl2d_xi   same, parametrised by xi_GL(0) with the film thickness d fixed
gl2d_perp Hc2,perp = Phi0/(2 pi xi_GL(0)^2) (1 - t)  (2D film, out-of-plane only; fitted as xi)
angular   Tinkham angular formula (stub, needs angle-dependent data)
whh       WHH orbital limit (alpha = lambda_so = 0):
              ln(1/t) = psi(1/2 + hb/2t) - psi(1/2)
whh_full  WHH with Pauli paramagnetism (Maki alpha) and spin-orbit scattering lambda_so:
              ln(1/t) = (1/2 + i l/4g) psi(1/2 + (hb + l/2 + i g)/2t)
                      + (1/2 - i l/4g) psi(1/2 + (hb + l/2 - i g)/2t) - psi(1/2),
              g = [(alpha hb)^2 - (l/2)^2]^1/2 (complex square root)
          with hb = (4/pi^2) Hc2 / (S Tc),  S = -dHc2/dT at Tc.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import polygamma, psi

PHI0 = 2.067833848e-15  # Wb
HP_PER_K = 1.84  # BCS Pauli (Clogston-Chandrasekhar) limit, T/K
MAKI_PER_S = 0.528  # alpha = 0.528 * S[T/K] (default starting value)
PSI_HALF = float(psi(0.5))
WHH_H0 = 0.2807  # hb(t -> 0) in the orbital limit
WHH_FACTOR = np.pi**2 / 4 * WHH_H0  # = 0.693 ; Hc2(0) = 0.693 Tc S
T_ZERO = 1e-3  # reduced temperature used for "T = 0"


@dataclass
class Param:
    name: str
    value: float
    lo: float = -np.inf
    hi: float = np.inf
    fixed: bool = False
    unit: str = ""
    label: str = ""

    def to_dict(self) -> dict:
        def enc(v):
            return None if not np.isfinite(v) else float(v)

        return {"name": self.name, "value": float(self.value), "lo": enc(self.lo), "hi": enc(self.hi),
                "fixed": bool(self.fixed), "unit": self.unit, "label": self.label}

    @classmethod
    def from_dict(cls, d: dict) -> "Param":
        return cls(name=d["name"], value=float(d["value"]),
                   lo=-np.inf if d.get("lo") is None else float(d["lo"]),
                   hi=np.inf if d.get("hi") is None else float(d["hi"]),
                   fixed=bool(d.get("fixed", False)), unit=d.get("unit", ""), label=d.get("label", ""))


@dataclass
class Context:
    orientation: str = "out"  # "in" (H parallel to film) or "out" (H perpendicular)
    d_nm: float = 50.0
    sample: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Context":
        c = cls()
        for k, v in (d or {}).items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c


TC_INFO = ("Tc", "critical temperature (zero field)",
           "Temperature at which the fitted Hc2(T) reaches zero, for the chosen criterion (e.g. 50 % Rn). "
           "It is a fit value, so it can differ slightly from the measured zero-field transition.")

PARAM_INFO_COMMON: dict[str, tuple[str, str, str]] = {"Tc": TC_INFO}


class Model:
    key = ""
    name = ""
    latex = ""
    orientations = ("in", "out")
    available = True
    param_names: tuple[str, ...] = ()
    # name -> (symbol, full name, physical meaning)
    param_info: dict[str, tuple[str, str, str]] = {}

    def describe(self, name: str) -> tuple[str, str, str]:
        """Symbol, full name and physical meaning of a fit parameter."""
        return self.param_info.get(name) or PARAM_INFO_COMMON.get(name) or (name, name, "")

    def default_params(self, Tc: float, S: float, ctx: Context, Hmax: float | None = None) -> list[Param]:
        raise NotImplementedError

    def hc2(self, T, p: dict, ctx: Context) -> np.ndarray:
        raise NotImplementedError

    def t_of_h(self, H, p: dict, ctx: Context) -> np.ndarray:
        """Temperature at which Hc2(T) = H (upper branch). NaN if H > Hc2(0)."""
        raise NotImplementedError

    def applicability(self, ctx: Context) -> str:
        """Empty string if fine, otherwise a warning."""
        if ctx.orientation not in self.orientations:
            return f"{self.name} applies to {'in-plane' if 'in' in self.orientations else 'out-of-plane'} field only"
        return ""

    def hc2_zero(self, p: dict, ctx: Context) -> float:
        return float(self.hc2(np.array([T_ZERO * p["Tc"]]), p, ctx)[0])

    def slope_at_tc(self, p: dict, ctx: Context) -> float:
        """S = -dHc2/dT at Tc (T/K)."""
        Tc = p["Tc"]
        dT = 1e-4 * Tc
        h = self.hc2(np.array([Tc - dT]), p, ctx)[0]
        return float(h / dT)


def _t(T, Tc):
    return np.asarray(T, float) / Tc


class GL3D(Model):
    key = "gl3d"
    name = "3D GL (empirical)"
    latex = r"H_{c2}(T)=H_0\,\frac{1-t^2}{1+t^2},\quad t=T/T_c"
    param_names = ("Tc", "H0")
    param_info = {"H0": ("μ0Hc2(0)", "upper critical field at T = 0",
                         "Field above which superconductivity is destroyed at zero temperature, from the "
                         "empirical (1 − t²)/(1 + t²) law (a phenomenological fit over the whole T range, "
                         "not derived from a microscopic theory). Its slope at Tc is H0/Tc.")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        return [Param("Tc", Tc, 0.0, 3 * Tc, unit="K", label="T_c"),
                Param("H0", max(S * Tc, 1e-3), 0.0, np.inf, unit="T", label="H_0 = H_{c2}(0)")]

    def hc2(self, T, p, ctx):
        t = _t(T, p["Tc"])
        return np.where(t < 1, p["H0"] * (1 - t**2) / (1 + t**2), 0.0)

    def t_of_h(self, H, p, ctx):
        H = np.asarray(H, float)
        r = (p["H0"] - H) / (p["H0"] + H)
        with np.errstate(invalid="ignore"):
            t = np.sqrt(np.where((H >= 0) & (H <= p["H0"]), r, np.nan))
        return np.where(H <= 0, 1.0, t) * p["Tc"]

    def hc2_zero(self, p, ctx):
        return float(p["H0"])

    def slope_at_tc(self, p, ctx):
        return float(p["H0"] / p["Tc"])


class GLLinear(Model):
    key = "gl_lin"
    name = "GL linear (near Tc)"
    latex = r"H_{c2}(T)=H_0\,(1-t);\ \ \perp:\ \mu_0H_{c2\perp}=\frac{\Phi_0}{2\pi\xi_\parallel^2}(1-t)"
    param_names = ("Tc", "H0")
    param_info = {"H0": ("H0 = S·Tc", "linear extrapolation of Hc2 to T = 0",
                         "GL theory is valid near Tc, where Hc2 is linear in T. H0 is that straight line "
                         "extended to T = 0, so H0/Tc is the slope S = −dHc2/dT at Tc. H0 overestimates the "
                         "real Hc2(0) (the WHH theory gives 0.693·S·Tc). For out-of-plane field "
                         "H0 = Φ0/(2π ξ∥(0)²) gives the in-plane GL coherence length.")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        return [Param("Tc", Tc, 0.0, 3 * Tc, unit="K", label="T_c"),
                Param("H0", max(S * Tc, 1e-3), 0.0, np.inf, unit="T", label="H_0 (linear extrapolation)")]

    def hc2(self, T, p, ctx):
        t = _t(T, p["Tc"])
        return np.where(t < 1, p["H0"] * (1 - t), 0.0)

    def t_of_h(self, H, p, ctx):
        H = np.asarray(H, float)
        t = 1 - H / p["H0"]
        return np.where(H <= 0, 1.0, np.where(t >= 0, t, np.nan)) * p["Tc"]

    def hc2_zero(self, p, ctx):
        return float(p["H0"])

    def slope_at_tc(self, p, ctx):
        return float(p["H0"] / p["Tc"])


class GL2D(Model):
    key = "gl2d"
    name = "2D GL in-plane (Tinkham)"
    latex = (r"\mu_0H_{c2\parallel}(T)=H_0\,(1-t)^{1/2},\quad "
             r"H_0=\frac{\sqrt{12}\,\Phi_0}{2\pi\,\xi_{GL}(0)\,d}")
    orientations = ("in",)
    param_names = ("Tc", "H0")
    param_info = {"H0": ("μ0Hc2∥(0)", "in-plane upper critical field at T = 0",
                         "Prefactor of the square-root law of a film thinner than the coherence length in a "
                         "parallel field (Tinkham). Superconductivity is destroyed when the field's flux "
                         "through the film cross-section d·ξ reaches about one flux quantum: "
                         "H0 = √12 Φ0/(2π ξ_GL(0) d). With d from the sidebar this gives ξ_GL(0).")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        return [Param("Tc", Tc, 0.0, 3 * Tc, unit="K", label="T_c"),
                Param("H0", max(Hmax or S * Tc, 1e-3), 0.0, np.inf, unit="T", label="H_0")]

    def _h0(self, p, ctx):
        return p["H0"]

    def hc2(self, T, p, ctx):
        t = _t(T, p["Tc"])
        return np.where(t < 1, self._h0(p, ctx) * np.sqrt(np.clip(1 - t, 0, None)), 0.0)

    def t_of_h(self, H, p, ctx):
        H = np.asarray(H, float)
        t = 1 - (H / self._h0(p, ctx)) ** 2
        return np.where(H <= 0, 1.0, np.where(t >= 0, t, np.nan)) * p["Tc"]

    def hc2_zero(self, p, ctx):
        return float(self._h0(p, ctx))

    def slope_at_tc(self, p, ctx):
        return float("inf")


class GL2DXi(GL2D):
    key = "gl2d_xi"
    name = "2D GL in-plane (ξ, d)"
    latex = (r"\mu_0H_{c2\parallel}(T)=\frac{\sqrt{12}\,\Phi_0}{2\pi\,\xi_{GL}(0)\,d}\,(1-t)^{1/2},"
             r"\ d\ \mathrm{fixed}")
    param_names = ("Tc", "xi")
    param_info = {"xi": ("ξ_GL(0)", "Ginzburg–Landau coherence length at T = 0",
                         "Roughly the Cooper-pair size: the shortest length over which the superconducting order can change, "
                         "extrapolated to T = 0, here from the in-plane 2D (Tinkham) formula with the film "
                         "thickness d held fixed at the sidebar value. The 2D form needs d ≲ ξ.")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        H0 = max(Hmax or S * Tc, 1e-3)
        xi = np.sqrt(12) * PHI0 / (2 * np.pi * H0 * ctx.d_nm * 1e-9) * 1e9
        return [Param("Tc", Tc, 0.0, 3 * Tc, unit="K", label="T_c"),
                Param("xi", xi, 1e-3, np.inf, unit="nm", label=r"\xi_{GL}(0)")]

    def _h0(self, p, ctx):
        return np.sqrt(12) * PHI0 / (2 * np.pi * p["xi"] * 1e-9 * ctx.d_nm * 1e-9)


class GL2DPerp(GLLinear):
    """2D GL thin film in a perpendicular field, fitted directly in terms of xi_GL(0).

    Same T dependence as the linear GL form; the prefactor is the flux quantum over the
    in-plane coherence area, so xi_GL(0) is a fit parameter with its own uncertainty.
    """

    key = "gl2d_perp"
    name = "2D GL out-of-plane (ξ)"
    latex = r"\mu_0H_{c2\perp}(T)=\frac{\Phi_0}{2\pi\,\xi_{GL}(0)^2}\,(1-t),\quad t=T/T_c"
    orientations = ("out",)
    param_names = ("Tc", "xi")
    param_info = {"xi": ("ξ_GL(0)", "in-plane Ginzburg–Landau coherence length at T = 0",
                         "Size of a vortex core in the film plane, extrapolated to T = 0. In a perpendicular "
                         "field superconductivity is destroyed when the vortex cores overlap, i.e. when one "
                         "flux quantum Φ0 threads an area 2π ξ²: μ0Hc2⊥(0) = Φ0/(2π ξ_GL(0)²). The 2D film "
                         "description assumes d ≲ ξ.")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        H0 = max(S * Tc, 1e-3)
        xi = np.sqrt(PHI0 / (2 * np.pi * H0)) * 1e9
        return [Param("Tc", Tc, 0.0, 3 * Tc, unit="K", label="T_c"),
                Param("xi", xi, 1e-3, np.inf, unit="nm", label=r"\xi_{GL}(0)")]

    def _h0(self, p, ctx):
        return PHI0 / (2 * np.pi * (p["xi"] * 1e-9) ** 2)

    def hc2(self, T, p, ctx):
        return super().hc2(T, {"Tc": p["Tc"], "H0": self._h0(p, ctx)}, ctx)

    def t_of_h(self, H, p, ctx):
        return super().t_of_h(H, {"Tc": p["Tc"], "H0": self._h0(p, ctx)}, ctx)

    def hc2_zero(self, p, ctx):
        return float(self._h0(p, ctx))

    def slope_at_tc(self, p, ctx):
        return float(self._h0(p, ctx) / p["Tc"])


class Angular(Model):
    key = "angular"
    name = "Anisotropic GL / Tinkham angular (stub)"
    latex = (r"\left|\frac{H_{c2}(\theta)\sin\theta}{H_{c2\perp}}\right|+"
             r"\left(\frac{H_{c2}(\theta)\cos\theta}{H_{c2\parallel}}\right)^2=1")
    available = False
    param_names = ("Hperp", "Hpar")
    param_info = {"Hperp": ("μ0Hc2⊥", "upper critical field, field perpendicular to the film", ""),
                  "Hpar": ("μ0Hc2∥", "upper critical field, field parallel to the film", "")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        return [Param("Hperp", 1.0, 0, np.inf, unit="T"), Param("Hpar", 5.0, 0, np.inf, unit="T")]

    def hc2(self, T, p, ctx):  # pragma: no cover - stub
        raise NotImplementedError("Angular-dependent data are not supported yet.")

    def t_of_h(self, H, p, ctx):  # pragma: no cover - stub
        raise NotImplementedError("Angular-dependent data are not supported yet.")

    @staticmethod
    def tinkham_2d(theta_deg, Hperp, Hpar):
        """Hc2(theta) of the 2D Tinkham formula (theta from the film plane)."""
        th = np.radians(np.asarray(theta_deg, float))
        s, c = np.abs(np.sin(th)), np.cos(th)
        # solve (c/Hpar)^2 h^2 + (s/Hperp) h - 1 = 0
        a, b = (c / Hpar) ** 2, s / Hperp
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 1e-15, (-b + np.sqrt(b * b + 4 * a)) / (2 * a), 1 / b)

    @staticmethod
    def anisotropic_3d(theta_deg, Hperp, Hpar):
        """Hc2(theta) of the anisotropic 3D GL formula (theta from the film plane)."""
        th = np.radians(np.asarray(theta_deg, float))
        return 1 / np.sqrt((np.sin(th) / Hperp) ** 2 + (np.cos(th) / Hpar) ** 2)


# --------------------------------------------------------------------------------------
# WHH


def whh_f(t, hb, alpha=0.0, lso=0.0):
    """WHH equation, f = 0 on the Hc2 line; f < 0 inside the superconducting state."""
    t = np.asarray(t, float)
    hb = np.asarray(hb, float)
    t, hb = np.broadcast_arrays(t, hb)
    g = np.sqrt((alpha * hb) ** 2 - (lso / 2) ** 2 + 0j)
    z = 0.5 + (hb + lso / 2) / (2 * t)
    small = np.abs(g) < 1e-7 * (1 + lso)
    gs = np.where(small, 1.0, g)
    general = (0.5 + 1j * lso / (4 * gs)) * psi(z + 1j * gs / (2 * t)) + (0.5 - 1j * lso / (4 * gs)) * psi(
        z - 1j * gs / (2 * t)
    )
    if np.any(small):
        limit = psi(z) - lso / (4 * t) * polygamma(1, z)
        term = np.where(small, limit, general.real)
    else:
        term = general.real
    return term - PSI_HALF + np.log(t)


_HB_GRID = np.concatenate([np.geomspace(1e-7, 1e-2, 40, endpoint=False), np.linspace(1e-2, 0.32, 160)])
_T_GRID = np.concatenate([[1.0], 1 - np.geomspace(1e-9, 1 - 2e-4, 400)])  # descending from 1 to 2e-4


def _bisect(fun, lo, hi, n=60):
    flo = fun(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = fun(mid)
        left = np.sign(fm) == np.sign(flo)
        lo = np.where(left, mid, lo)
        flo = np.where(left, fm, flo)
        hi = np.where(left, hi, mid)
    return 0.5 * (lo + hi)


def whh_hb(t, alpha=0.0, lso=0.0):
    """Reduced field hb(t) on the Hc2 line (outermost solution). t in (0, 1)."""
    t = np.atleast_1d(np.asarray(t, float))
    out = np.zeros_like(t)
    m = (t > 0) & (t < 1)
    if not m.any():
        return out
    tt = np.clip(t[m], 1e-5, None)
    F = whh_f(tt[:, None], _HB_GRID[None, :], alpha, lso)
    F = np.concatenate([(np.log(tt))[:, None], F], axis=1)  # hb = 0 column: f = ln t < 0
    grid = np.concatenate([[0.0], _HB_GRID])
    sc = (F[:, :-1] <= 0) & (F[:, 1:] > 0)
    has = sc.any(axis=1)
    # last neg -> pos sign change = outer boundary of the superconducting region
    k = np.where(has, sc.shape[1] - 1 - np.argmax(sc[:, ::-1], axis=1), 0)
    lo, hi = grid[k], grid[k + 1]
    res = _bisect(lambda h: whh_f(tt, h, alpha, lso), lo, hi)
    res = np.where(has, res, np.nan)
    out[m] = res
    return out


def whh_t(hb, alpha=0.0, lso=0.0):
    """Reduced temperature t(hb) on the Hc2 line: the highest t where f changes sign on cooling."""
    hb = np.atleast_1d(np.asarray(hb, float))
    out = np.full_like(hb, np.nan)
    out[hb <= 0] = 1.0
    m = hb > 0
    if not m.any():
        return out
    h = hb[m]
    F = whh_f(_T_GRID[None, :], h[:, None], alpha, lso)  # columns: descending t
    # f > 0 just below t = 1 (normal); first index where f <= 0 brackets the transition
    neg = F <= 0
    has = neg.any(axis=1)
    k = np.argmax(neg, axis=1)
    k = np.clip(k, 1, None)
    hi, lo = _T_GRID[k - 1], _T_GRID[k]
    res = _bisect(lambda tt: whh_f(tt, h, alpha, lso), lo, hi)
    out[m] = np.where(has, res, np.nan)
    return out


class WHH(Model):
    key = "whh"
    name = "WHH (orbital limit)"
    latex = (r"\ln\frac{1}{t}=\psi\!\left(\tfrac12+\frac{\bar h}{2t}\right)-\psi\!\left(\tfrac12\right),\quad "
             r"\bar h=\frac{4}{\pi^2}\frac{H_{c2}}{S\,T_c},\ S=-\left.\frac{dH_{c2}}{dT}\right|_{T_c}")
    param_names = ("Tc", "S")
    param_info = {"S": ("S", "initial slope −dμ0Hc2/dT at Tc",
                      "Sets the orbital (vortex) limit of the dirty-limit WHH theory: "
                      "μ0Hc2,orb(0) = 0.693·S·Tc. In the dirty limit S is proportional to the "
                      "normal-state resistivity times the electronic specific-heat coefficient, "
                      "so a larger S means a shorter coherence length.")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        return [Param("Tc", Tc, 0.0, 3 * Tc, unit="K", label="T_c"),
                Param("S", max(S, 1e-4), 0.0, np.inf, unit="T/K", label=r"S=-dH_{c2}/dT|_{T_c}")]

    def _ap(self, p):
        return 0.0, 0.0

    def hc2(self, T, p, ctx):
        t = _t(T, p["Tc"])
        a, l = self._ap(p)
        return np.pi**2 / 4 * p["S"] * p["Tc"] * whh_hb(t, a, l)

    def t_of_h(self, H, p, ctx):
        a, l = self._ap(p)
        hb = 4 / np.pi**2 * np.asarray(H, float) / (p["S"] * p["Tc"])
        return whh_t(hb, a, l) * p["Tc"]

    def slope_at_tc(self, p, ctx):
        return float(p["S"])


class WHHFull(WHH):
    key = "whh_full"
    name = "WHH + Pauli + spin-orbit"
    latex = (r"\ln\frac1t=\left(\tfrac12+\tfrac{i\lambda_{so}}{4\gamma}\right)"
             r"\psi\!\left(\tfrac12+\frac{\bar h+\lambda_{so}/2+i\gamma}{2t}\right)"
             r"+\left(\tfrac12-\tfrac{i\lambda_{so}}{4\gamma}\right)"
             r"\psi\!\left(\tfrac12+\frac{\bar h+\lambda_{so}/2-i\gamma}{2t}\right)-\psi\!\left(\tfrac12\right),"
             r"\ \gamma=\sqrt{(\alpha\bar h)^2-(\lambda_{so}/2)^2}")
    param_names = ("Tc", "S", "alpha", "lso")
    param_info = {"S": ("S", "initial slope −dμ0Hc2/dT at Tc",
                      "Sets the orbital (vortex) limit of the dirty-limit WHH theory: "
                      "μ0Hc2,orb(0) = 0.693·S·Tc. In the dirty limit S is proportional to the "
                      "normal-state resistivity times the electronic specific-heat coefficient, "
                      "so a larger S means a shorter coherence length."),
                  "alpha": ("α", "Maki parameter (Pauli / spin pair breaking)",
                            "Strength of spin (Zeeman, Pauli) pair breaking relative to orbital pair breaking: "
                            "α = √2 μ0Hc2,orb(0)/μ0Hp. α = 0 is the orbital limit; for α ≳ 1 the Zeeman "
                            "energy limits Hc2, which then lies below the orbital value and flattens at low T. "
                            "Starting value 0.528·S."),
                  "lso": ("λso", "spin–orbit scattering parameter",
                          "λso = 2ħ/(3π kB Tc τso), with τso the spin–orbit scattering time (heavy atoms, "
                          "surfaces, interfaces). Spin-flip scattering weakens the Pauli limit, so Hc2(0) "
                          "moves back toward the orbital value as λso grows. Fixed at 0 by default; it can "
                          "only be fitted with data well below Tc.")}

    def default_params(self, Tc, S, ctx, Hmax=None):
        S = max(S, 1e-4)
        return [Param("Tc", Tc, 0.0, 3 * Tc, unit="K", label="T_c"),
                Param("S", S, 0.0, np.inf, unit="T/K", label=r"S=-dH_{c2}/dT|_{T_c}"),
                Param("alpha", MAKI_PER_S * S, 0.0, 50.0, unit="", label=r"\alpha\ (\mathrm{Maki})"),
                Param("lso", 0.0, 0.0, 100.0, fixed=True, unit="", label=r"\lambda_{so}")]

    def _ap(self, p):
        return float(p.get("alpha", 0.0)), float(p.get("lso", 0.0))


MODELS: dict[str, Model] = {m.key: m for m in (GL3D(), GLLinear(), GL2DPerp(), GL2D(), GL2DXi(), Angular(), WHH(),
                                                   WHHFull())}


def get_model(key: str) -> Model:
    if key not in MODELS:
        raise KeyError(f"unknown model '{key}'; available: {', '.join(MODELS)}")
    return MODELS[key]


def xi_from_hc2(hc2_tesla: float) -> float:
    """GL coherence length (nm) from mu0*Hc2 = Phi0 / (2 pi xi^2)."""
    if not np.isfinite(hc2_tesla) or hc2_tesla <= 0:
        return np.nan
    return float(np.sqrt(PHI0 / (2 * np.pi * hc2_tesla)) * 1e9)


def xi_gl_2d(h0_tesla: float, d_nm: float) -> float:
    """xi_GL(0) (nm) from the 2D Tinkham prefactor H0 = sqrt(12) Phi0 / (2 pi xi d)."""
    if not np.isfinite(h0_tesla) or h0_tesla <= 0 or d_nm <= 0:
        return np.nan
    return float(np.sqrt(12) * PHI0 / (2 * np.pi * h0_tesla * d_nm * 1e-9) * 1e9)

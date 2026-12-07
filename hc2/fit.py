"""Fitting Hc2(T) models to (T, H) points.

Fit modes
---------
T    least squares on temperature, field taken as exact (default; fixed-field R(T) sweeps)
H    least squares on field, temperature taken as exact (fixed-temperature R(H) sweeps)
ODR  orthogonal distance regression (both errors, scaled by sigma_T and sigma_H)

With ``weighted`` the residuals are divided by each point's own error bar (columns sigma_T,
sigma_H of the points table): T mode by sigma_T, H mode by sigma_H, ODR by both. Then a
reduced chi^2 near 1 means the scatter matches the error bars.

Parameter uncertainties are 1 sigma from the covariance (J^T J)^-1 scaled by the reduced chi^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .models import (HP_PER_K, MAKI_PER_S, PHI0, Context, Param, get_model, xi_from_hc2, xi_gl_2d, T_ZERO)

D_OVER_XI_WARN = 2.0  # warn that the 2D form is doubtful when d/xi exceeds this


@dataclass
class FitConfig:
    channel: str
    criterion: str
    model: str
    source: str = "both"  # "RT", "RH" or "both"
    branches: list[str] | None = None  # None = all branches
    mode: str = "T"  # "T", "H" or "ODR"
    sigma_T: float = 0.02  # K, ODR scale
    sigma_H: float = 0.02  # T, ODR scale
    weighted: bool = False  # divide residuals by each point's error bar
    Hmin: float | None = None
    Hmax: float | None = None
    Tmin: float | None = None
    Tmax: float | None = None
    excluded: list[str] = field(default_factory=list)  # point ids
    params: list[Param] | None = None  # None = automatic starting values
    enabled: bool = True

    @property
    def key(self) -> str:
        return f"{self.channel}|{self.criterion}|{self.model}|{self.source}"

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["params"] = None if self.params is None else [p.to_dict() for p in self.params]
        d["excluded"] = list(self.excluded)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FitConfig":
        d = dict(d)
        params = d.pop("params", None)
        c = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        c.params = None if params is None else [Param.from_dict(p) for p in params]
        c.excluded = list(c.excluded or [])
        return c


@dataclass
class FitResult:
    config: FitConfig
    params: list[Param]  # fitted values (fixed ones unchanged)
    errors: dict[str, float]
    success: bool
    message: str
    n: int
    dof: int
    chi2_red: float
    rms_T: float  # K
    rms_H: float  # T
    derived: dict[str, float]
    derived_err: dict[str, float]
    warnings: list[str]
    points: pd.DataFrame  # used + excluded points with residuals
    curve: pd.DataFrame  # dense model curve, T from ~0 to Tc
    context: Context = field(default_factory=Context)  # orientation and d used in the fit

    @property
    def pdict(self) -> dict[str, float]:
        return {p.name: p.value for p in self.params}

    def row(self, ctx: Context, tag: str = "") -> dict:
        m = get_model(self.config.model)
        r = {"dataset": tag, "sample": ctx.sample, "orientation": ctx.orientation, "d (nm)": ctx.d_nm,
             "channel": self.config.channel, "criterion": self.config.criterion, "source": self.config.source,
             "model": m.key, "model name": m.name, "fit mode": self.config.mode, "success": self.success,
             "n points": self.n, "dof": self.dof, "chi2_red": self.chi2_red, "rms T (K)": self.rms_T,
             "rms H (T)": self.rms_H}
        for p in self.params:
            r[f"{p.name} ({p.unit})" if p.unit else p.name] = p.value
            r[f"{p.name} err"] = self.errors.get(p.name, np.nan)
            r[f"{p.name} fixed"] = p.fixed
        for k, v in self.derived.items():
            r[k] = v
            if k in self.derived_err:
                r[f"{k} err"] = self.derived_err[k]
        r["warnings"] = "; ".join(self.warnings)
        return r


def select_points(points: pd.DataFrame, cfg: FitConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """Points for one fit, and a boolean mask of the ones actually used."""
    p = points[(points["channel"] == cfg.channel) & (points["criterion"] == cfg.criterion)]
    if cfg.source in ("RT", "RH"):
        p = p[p["source"] == cfg.source]
    if cfg.branches:
        p = p[p["branch"].isin(cfg.branches)]
    p = p.reset_index(drop=True)
    use = np.isfinite(p["T"].to_numpy()) & np.isfinite(p["H"].to_numpy())
    if cfg.Hmin is not None:
        use &= p["H"].to_numpy() >= cfg.Hmin
    if cfg.Hmax is not None:
        use &= p["H"].to_numpy() <= cfg.Hmax
    if cfg.Tmin is not None:
        use &= p["T"].to_numpy() >= cfg.Tmin
    if cfg.Tmax is not None:
        use &= p["T"].to_numpy() <= cfg.Tmax
    if cfg.excluded:
        use &= ~p["point_id"].isin(cfg.excluded).to_numpy()
    return p, use


def starting_values(T: np.ndarray, H: np.ndarray) -> tuple[float, float]:
    """Tc from the lowest-field point; S from a straight line above a small field."""
    T, H = np.asarray(T, float), np.asarray(H, float)
    ok = np.isfinite(T) & np.isfinite(H)
    T, H = T[ok], H[ok]
    if len(T) == 0:
        return 5.0, 1.0
    Hmax = float(np.max(H))
    h_small = max(0.05 * Hmax, 0.01)
    i0 = np.argmin(H)
    Tc = float(np.max(T[H == H[i0]]))
    sel = (H > h_small) & (H <= 0.5 * Hmax + 1e-12)
    if sel.sum() < 2:
        sel = H > h_small
    S = np.nan
    if sel.sum() >= 2 and np.ptp(T[sel]) > 0:
        b, a = np.polyfit(T[sel], H[sel], 1)
        S = -b
        if H[i0] > h_small and S > 0:
            Tc = max(Tc, float(-a / b))
    if not np.isfinite(S) or S <= 0:
        dT = Tc - float(np.min(T))
        S = Hmax / dT if dT > 0 else 1.0
    return Tc, float(S)


def auto_params(model_key: str, T, H, ctx: Context) -> list[Param]:
    Tc, S = starting_values(T, H)
    Hmax = float(np.nanmax(H)) if len(H) else None
    m = get_model(model_key)
    if m.key in ("gl2d", "gl2d_xi") and len(T):
        # H = H0 sqrt(1 - t): estimate H0 from the highest-field point
        i = int(np.nanargmax(H))
        t = min(T[i] / Tc, 0.99)
        Hmax = H[i] / np.sqrt(1 - t)
    return m.default_params(Tc, S, ctx, Hmax)


def _jac_cov(res, n_free: int, n_data: int, ssr: float) -> np.ndarray:
    """Covariance of the first ``n_free`` unknowns, scaled by the reduced chi^2.

    For ODR the Jacobian also has one column per point (the fitted true temperatures);
    the full covariance is inverted and the model-parameter block returned.
    """
    J = np.asarray(res.jac)
    try:
        cov = np.linalg.pinv(J.T @ J)[:n_free, :n_free]
    except np.linalg.LinAlgError:
        return np.full((n_free, n_free), np.nan)
    return cov * ssr / max(n_data - n_free, 1)


def fit(points: pd.DataFrame, cfg: FitConfig, ctx: Context) -> FitResult:
    model = get_model(cfg.model)
    pts, use = select_points(points, cfg)
    T = pts["T"].to_numpy(float)
    H = pts["H"].to_numpy(float)
    Tu, Hu = T[use], H[use]
    warnings: list[str] = []
    w = model.applicability(ctx)
    if w:
        warnings.append(w)
    if not model.available:
        raise ValueError(f"{model.name} is not available yet")

    params = [Param(**p.__dict__) for p in (cfg.params or auto_params(cfg.model, Tu, Hu, ctx))]
    names = [p.name for p in params]
    free = [i for i, p in enumerate(params) if not p.fixed]
    x0 = np.array([params[i].value for i in free], float)
    lo = np.array([params[i].lo for i in free], float)
    hi = np.array([params[i].hi for i in free], float)
    with np.errstate(invalid="ignore"):
        x0 = np.clip(x0, np.where(np.isfinite(lo), lo + 1e-9 * (1 + np.abs(lo)), lo),
                     np.where(np.isfinite(hi), hi - 1e-9 * (1 + np.abs(hi)), hi))

    def pd_of(x):
        d = {p.name: p.value for p in params}
        for k, i in enumerate(free):
            d[names[i]] = float(x[k])
        return d

    n = len(Tu)
    wT, wH = _weights(pts, use, cfg) if cfg.weighted else (None, None)
    if cfg.weighted and wT is None:
        warnings.append("weighted fit asked for, but the points have no error bars: fitted unweighted")
    success, message = False, ""
    errors = {nm: np.nan for nm in names}
    chi2 = np.nan
    cov_free = np.full((len(free), len(free)), np.nan)
    if n == 0:
        message = "no points to fit"
        pfit = pd_of(x0)
    elif len(free) == 0 or n < len(free):
        message = "no free parameters" if len(free) == 0 else f"{n} points < {len(free)} free parameters"
        pfit = pd_of(x0)
        success = len(free) == 0
    else:
        if cfg.mode == "H":
            sH = wH if wH is not None else 1.0

            def resid(x):
                return (Hu - model.hc2(Tu, pd_of(x), ctx)) / sH
        elif cfg.mode == "ODR":
            sT, sH = max(cfg.sigma_T, 1e-9), max(cfg.sigma_H, 1e-9)
            if wT is not None:
                sT, sH = wT, wH

            def resid(x):
                p = pd_of(x[: len(free)])
                tau = x[len(free):]
                return np.concatenate([(Tu - tau) / sT, (Hu - model.hc2(tau, p, ctx)) / sH])

            x0 = np.concatenate([x0, Tu])
            lo = np.concatenate([lo, np.zeros(n)])
            hi = np.concatenate([hi, np.full(n, np.inf)])
        else:
            sT = wT if wT is not None else 1.0

            def resid(x):
                tm = model.t_of_h(Hu, pd_of(x), ctx)
                return (Tu - np.where(np.isfinite(tm), tm, 0.0)) / sT

        try:
            res = least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=400 * (len(x0) + 1))
            success, message = bool(res.success), str(res.message)
            ssr = float(np.sum(res.fun**2))
            # (ODR: 2n residuals and n extra unknowns, so the degrees of freedom are n - n_free too)
            chi2 = ssr / max(n - len(free), 1)
            cov_free = _jac_cov(res, len(free), n, ssr)
            for k, i in enumerate(free):
                v = cov_free[k, k]
                errors[names[i]] = float(np.sqrt(v)) if np.isfinite(v) and v >= 0 else np.nan
            pfit = pd_of(res.x[: len(free)])
        except Exception as exc:  # pragma: no cover - reported to the user
            message = f"fit failed: {exc}"
            pfit = pd_of(x0[: len(free)])

    for p in params:
        p.value = float(pfit[p.name])
        if p.fixed:
            errors[p.name] = 0.0

    # residuals for every point (used and excluded)
    tm_all = model.t_of_h(H, pfit, ctx)
    hm_all = model.hc2(T, pfit, ctx)
    pts = pts.copy()
    pts["used"] = use
    pts["T_fit"] = tm_all
    pts["T_resid"] = T - tm_all
    pts["H_fit"] = hm_all
    pts["H_resid"] = H - hm_all
    rms_T = float(np.sqrt(np.nanmean(pts.loc[use, "T_resid"] ** 2))) if use.any() else np.nan
    rms_H = float(np.sqrt(np.nanmean(pts.loc[use, "H_resid"] ** 2))) if use.any() else np.nan

    derived, derr = derived_quantities(model, pfit, ctx, free, names, cov_free)
    warnings += derived.pop("_warnings", [])
    if model.key == "whh_full":
        lso_free = any(params[i].name == "lso" for i in free)
        if lso_free and n and np.nanmin(Tu) / pfit["Tc"] > 0.6:
            warnings.append("lambda_so is poorly constrained: data stop at t > 0.6")
    curve = model_curve(model.key, pfit, ctx)
    hc = curve["H"].to_numpy()
    if len(hc) > 2 and np.any(np.diff(hc) > 1e-6 * np.nanmax(np.abs(hc))):
        tmax = float(curve["T"].iloc[int(np.nanargmax(hc))])
        msg = f"Hc2(T) has a maximum at T = {tmax:.2f} K (Pauli-limited)"
        if cfg.mode == "T":
            msg += "; the fit on T is ill-defined below it, use the fit on H or ODR"
        warnings.append(msg)
    return FitResult(config=cfg, params=params, errors=errors, success=success, message=message, n=n,
                     dof=max(n - len(free), 0), chi2_red=chi2, rms_T=rms_T, rms_H=rms_H, derived=derived,
                     derived_err=derr, warnings=warnings, points=pts, curve=curve,
                     context=Context.from_dict(ctx.to_dict()))


def _weights(pts: pd.DataFrame, use: np.ndarray, cfg: FitConfig):
    """Error bars of the used points (K, T) for a weighted fit, or (None, None). A missing
    or zero error is replaced by the median of the others (or by the ODR scale)."""
    if "sigma_T" not in pts or "sigma_H" not in pts:
        return None, None
    out = []
    for col, fallback in (("sigma_T", cfg.sigma_T), ("sigma_H", cfg.sigma_H)):
        v = pts[col].to_numpy(float)[use]
        ok = np.isfinite(v) & (v > 0)
        if not ok.any() and not (cfg.mode == "ODR"):
            out.append(None)
            continue
        fill = float(np.median(v[ok])) if ok.any() else max(fallback, 1e-9)
        out.append(np.where(ok, v, fill))
    wT, wH = out
    need = {"T": wT is not None, "H": wH is not None, "ODR": wT is not None or wH is not None}[cfg.mode]
    if not need:
        return None, None
    if cfg.mode == "ODR":  # one of the two may be missing: use the ODR scale for it
        wT = wT if wT is not None else np.full(int(use.sum()), max(cfg.sigma_T, 1e-9))
        wH = wH if wH is not None else np.full(int(use.sum()), max(cfg.sigma_H, 1e-9))
    return wT, wH


def model_curve(model_key: str, p: dict, ctx: Context, n: int = 300) -> pd.DataFrame:
    model = get_model(model_key)
    Tc = p["Tc"]
    T = np.linspace(T_ZERO * Tc, Tc, n)
    return pd.DataFrame({"T": T, "H": model.hc2(T, p, ctx)})


# derived quantity -> physical meaning
DERIVED_INFO: dict[str, str] = {
    "Tc (K)": "Critical temperature at zero field (the fit parameter Tc).",
    "Hc2(0) (T)": "Upper critical field μ0Hc2 at T → 0 from the fitted curve (evaluated at T = 0.001 Tc).",
    "S = -dHc2/dT|Tc (T/K)": "Initial slope of Hc2(T) at Tc. Infinite for the 2D in-plane square-root law.",
    "xi(0) (nm)": "GL coherence length from ξ = [Φ0/(2π μ0Hc2(0))]^½. Field out of plane: ξ∥, the coherence "
                  "length in the film plane. Field in plane: √(ξ∥ξ⊥), mixing in-plane and out-of-plane lengths.",
    "xi_GL(0) 2D (nm)": "GL coherence length at T = 0 from the 2D thin-film formula.",
    "d/xi": "Film thickness d (sidebar) over the coherence length. d/ξ ≲ 1: 2D (thin-film) superconductor; "
            "d/ξ ≫ 1: 3D, where the 2D formulas do not apply.",
    "Hp = 1.84 Tc (T)": "BCS Pauli (Clogston–Chandrasekhar) limit μ0Hp = 1.84 T/K × Tc: the field at which the "
                        "spin (Zeeman) energy breaks Cooper pairs, for weak coupling and g = 2.",
    "Hc2(0)/Hp": "Upper critical field over the Pauli limit. ≈ 1 or below: consistent with Pauli limiting; "
                 "> 1: Pauli limit exceeded (e.g. spin–orbit scattering, strong coupling, Ising or unconventional "
                 "pairing).",
    "alpha from 0.528 S": "Maki parameter estimated from the slope, α = 0.528·S [T/K]; compare with a fitted α.",
}


def _derived_values(model, p: dict, ctx: Context) -> dict[str, float]:
    hc0 = model.hc2_zero(p, ctx)
    S = model.slope_at_tc(p, ctx)
    out = {"Tc (K)": p["Tc"], "Hc2(0) (T)": hc0, "S = -dHc2/dT|Tc (T/K)": S}
    if model.key in ("gl2d", "gl2d_xi"):
        h0 = model._h0(p, ctx)
        xi = xi_gl_2d(h0, ctx.d_nm)
        out["xi_GL(0) 2D (nm)"] = xi
        out["d/xi"] = ctx.d_nm / xi if xi else np.nan
    elif model.key == "gl2d_perp":
        xi = float(p["xi"])
        out["xi_GL(0) 2D (nm)"] = xi
        out["d/xi"] = ctx.d_nm / xi if xi else np.nan
    else:
        xi = xi_from_hc2(hc0)
        out["xi(0) (nm)"] = xi
        out["d/xi"] = ctx.d_nm / xi if xi else np.nan
    hp = HP_PER_K * p["Tc"]
    out["Hp = 1.84 Tc (T)"] = hp
    out["Hc2(0)/Hp"] = hc0 / hp if hp else np.nan
    if model.key in ("whh", "whh_full"):
        out["alpha from 0.528 S"] = MAKI_PER_S * S
    return out


def derived_quantities(model, p, ctx, free, names, cov) -> tuple[dict, dict]:
    vals = _derived_values(model, p, ctx)
    errs: dict[str, float] = {}
    if free and np.all(np.isfinite(cov)):
        base = np.array([p[names[i]] for i in free])
        grads = {k: np.zeros(len(free)) for k in vals}
        for k, i in enumerate(free):
            h = 1e-6 * max(abs(base[k]), 1e-3)
            q = dict(p)
            q[names[i]] = base[k] + h
            v2 = _derived_values(model, q, ctx)
            for key in vals:
                grads[key][k] = (v2[key] - vals[key]) / h if np.isfinite(v2[key]) and np.isfinite(vals[key]) else np.nan
        for key, g in grads.items():
            if np.all(np.isfinite(g)):
                errs[key] = float(np.sqrt(max(g @ cov @ g, 0.0)))
    warnings = []
    if model.key in ("gl2d", "gl2d_xi", "gl2d_perp"):
        if np.isfinite(vals.get("d/xi", np.nan)) and vals["d/xi"] > D_OVER_XI_WARN:
            warnings.append(f"d/xi = {vals['d/xi']:.2g}: the 2D (thin-film) form is not applicable when d >> xi")
    vals["_warnings"] = warnings
    return vals, errs


def anisotropy(par: FitResult, perp: FitResult, d_nm: float, n: int = 200) -> dict:
    """gamma = Hc2,par/Hc2,perp, gamma(T), and anisotropic-GL coherence lengths."""
    mpar, mperp = get_model(par.config.model), get_model(perp.config.model)
    ctx_par, ctx_perp = Context(orientation="in", d_nm=d_nm), Context(orientation="out", d_nm=d_nm)
    hpar0 = mpar.hc2_zero(par.pdict, ctx_par)
    hperp0 = mperp.hc2_zero(perp.pdict, ctx_perp)
    tc = min(par.pdict["Tc"], perp.pdict["Tc"])
    T = np.linspace(T_ZERO * tc, tc * 0.999, n)
    hp = mpar.hc2(T, par.pdict, ctx_par)
    hn = mperp.hc2(T, perp.pdict, ctx_perp)
    with np.errstate(divide="ignore", invalid="ignore"):
        gam_T = np.where(hn > 0, hp / hn, np.nan)
    xi_par = np.sqrt(PHI0 / (2 * np.pi * hperp0)) * 1e9 if hperp0 > 0 else np.nan
    xi_perp = PHI0 / (2 * np.pi * xi_par * 1e-9 * hpar0) * 1e9 if hpar0 > 0 and np.isfinite(xi_par) else np.nan
    return {
        "Hc2par(0) (T)": hpar0,
        "Hc2perp(0) (T)": hperp0,
        "gamma(0)": hpar0 / hperp0 if hperp0 > 0 else np.nan,
        "xi_par (nm)": xi_par,
        "xi_perp (nm)": xi_perp,
        "d (nm)": d_nm,
        "xi_perp/d": xi_perp / d_nm if d_nm else np.nan,
        "gamma_T": pd.DataFrame({"T": T, "gamma": gam_T}),
    }

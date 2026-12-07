# Prompt for Claude Code: Hc2 analysis program for superconducting thin films

Paste everything below the line into Claude Code (terminal or the Code tab of Claude Desktop), started in an empty project folder.

---

Build a local, offline Python program that analyses upper-critical-field (Hc2) transport data of superconducting thin films. I am a condensed-matter experimentalist; I will run it on many PPMS data files.

## 0. Ground rules

- **Privacy:** the program must make no network calls of any kind (no telemetry, no update checks, no CDN assets). If you use Streamlit, set `gatherUsageStats = false` in `.streamlit/config.toml`.
- **Do not open, read, print or `head` my real data files yourself.** Develop and test only with synthetic data that you generate (see section 9). I will run the program on my own data.
- Python 3.10+, numpy, scipy, pandas, matplotlib, plus one GUI layer (my preference: Streamlit running on localhost; a PyQt app is also fine — ask me before choosing). Provide `requirements.txt` and a one-line run command. Must run on Windows.
- Keep the physics and I/O in a plain Python package (`hc2/`) with no GUI code in it, so it can also be used from a script or a Jupyter notebook. The GUI only calls that package.

## 1. Input data

PPMS CSV export. Typical columns (names may vary slightly; match case-insensitively by prefix):

`Magnetic Field (Oe), Temperature (K), Bridge 2 Resistance (Ohms), Bridge 3 Resistance (Ohms), Bridge 2 Excitation (uA), Bridge 3 Excitation (uA)`

- Several bridges = several samples/channels. Label `Bridge N` as `ChN`; let me rename channels.
- Two kinds of files, possibly mixed in a folder:
  - **R(T) at fixed fields:** each field is one contiguous block, cooling from ~8 K to base, possibly followed by a long hold at base T.
  - **R(H) at fixed temperatures:** each temperature is one block sweeping the field (may go up and/or down, may include negative fields).
- Auto-detect the file type and the setpoints (field step, e.g. 5000 Oe; temperature setpoints), with a check that the number of contiguous blocks equals the number of distinct setpoints. Show the detected blocks in a table (setpoint, n points, start/end, min/max, max deviation from setpoint) and let me override the step/tolerance.
- Keep every point. Let me drop the base-temperature hold from plots (but keep it for the noise floor, see 3c).
- Handle sweep direction: for R(T) warming vs cooling; for R(H) up vs down sweeps and ±H. Options: analyse each branch separately, or symmetrise R(H) = [R(+H)+R(−H)]/2.
- Units: work internally in K, tesla (1 T = 10 kOe = 10⁴ Oe) and ohm.

## 2. Plots of the raw curves

- **R vs T** for each channel: all fields on one axes, one line per field, colour = field from a viridis colormap cut at 0.88, discrete colorbar (one bin per field) labelled `H (T)`, axis labels `T (K)` and `R (Ω)`. Same style for **R vs H** at fixed T (colour = temperature, colorbar `T (K)`).
- Toggles: linear/log R axis, normalised R/Rn, show/hide individual curves, show the criterion levels as horizontal markers on each curve.
- Publication sizing presets: single column (3.5 in) and full page (7.2 in), smallest font ≥ 7 pt.

## 3. Rn and Tc / Hc2 criteria

### 3a. Rn (normal-state resistance), selectable per channel

1. R at the first point of each sweep (highest T, or highest |H|) — default;
2. mean R over a normal-state window I choose (T range or H range);
3. linear fit of the normal state over a window, extrapolated into the transition (handles magnetoresistance / a sloped normal state);
4. a value I type in (per channel, or per curve).

Show the Rn used on every curve and warn if the data stop so close above the transition that R is still rounding at the chosen point.

### 3b. Resistance criteria

- Any list of fractions of Rn that I choose: e.g. 0.9, 0.8, 0.5, 0.1, 0.01 (checkboxes for common values + free entry).
- An absolute resistance level that I type in (Ω).
- Crossing = first crossing on cooling (or on increasing |H|), linear interpolation between the two bracketing points. Report the point spacing (ΔT or ΔH) as the resolution.

### 3c. Zero-resistance criterion

- Noise floor per channel from the base-temperature hold points (or, if there is no hold, from a low-T window I choose): threshold = mean + k·sd, k = 5 by default, editable. Also allow an absolute threshold.
- Tc(R=0) = crossing after the *last* point above the threshold (R stays at the floor from there on). Flag curves where R rises above the threshold again on cooling (re-entrant tail) and report how many points did.

### 3d. Output

A table per channel: setpoint, Rn, and T (or H) for every criterion, with flags. Checks: criteria ordered (e.g. T90 > T50 > T0), monotonic in H; flag violations rather than hide them.

## 4. H–T phase diagram

- **Hc2 vs T, Hc2 in tesla** (x = T, y = μ0H). Points from R(T) sweeps (fixed H, crossing in T) and from R(H) sweeps (fixed T, crossing in H) on the same axes, with different marker shapes; colour = criterion; one marker style per channel.
- Let me choose which criteria and channels are shown.

## 5. Fits (the core)

Let me declare the field orientation per dataset: **in-plane (H ∥ film)** or **out-of-plane (H ⊥ film)**, plus film thickness d (nm, default 50) and sample name. Then let me pick one or several models below. In the GUI, show each model's formula rendered in LaTeX, its parameters, and for each parameter: value, free/fixed checkbox, lower/upper bounds. Fit button + live preview while I edit parameters by hand.

Models (h = H/H0, t = T/Tc, Φ0 = 2.0678×10⁻¹⁵ Wb):

1. **3D GL (empirical, full T range):** Hc2(T) = H0·(1 − t²)/(1 + t²). Parameters: Tc, H0 (= Hc2(0)).
2. **GL linear (near Tc):** Hc2(T) = H0·(1 − t). For **out-of-plane** this is also the 2D thin-film form: μ0Hc2⊥ = Φ0/(2π ξ∥²)·(1 − t).
3. **2D GL (Tinkham thin film), in-plane only:** μ0Hc2∥(T) = (√12 Φ0 / (2π ξ_GL(0) d))·(1 − t)^½. Parameters: Tc, H0 (or ξ_GL(0) with d fixed). Disable or warn for out-of-plane.
4. **Anisotropic GL / Tinkham angular formula** (only if I provide angle-dependent data later; leave a stub).
5. **WHH (orbital limit, α = λso = 0):** ln(1/t) = ψ(½ + h̄/2t) − ψ(½), with h̄ = (4/π²)·Hc2/(−dHc2/dT|Tc · Tc). Parameters: Tc, S = −dHc2/dT at Tc. Hc2(0) = 0.693·Tc·S.
6. **Full WHH with Pauli paramagnetism and spin–orbit scattering:**
   ln(1/t) = (½ + iλso/4γ)·ψ(½ + (h̄ + λso/2 + iγ)/2t) + (½ − iλso/4γ)·ψ(½ + (h̄ + λso/2 − iγ)/2t) − ψ(½),  γ = [(αh̄)² − (λso/2)²]^½ (take the analytic continuation when it is imaginary).
   Parameters: Tc, S, Maki α (default from α = 0.528·S[T/K]; let me fix or free it), λso. Warn that λso is poorly constrained when the data stop at t ≳ 0.6.

Fit details:
- Default: least squares on temperature with the field taken as exact (the scatter is in T for fixed-field sweeps). Option: least squares on H (better for fixed-T sweeps), or orthogonal distance regression.
- Let me choose which criterion's points to fit, and a fit range (min/max field, min/max T); let me exclude individual points by clicking them.
- Starting values: Tc from the lowest-field point; S from a straight-line fit above a small field; H0 from S·Tc.
- Report: parameters ± 1σ (from the covariance), reduced χ²/RMS residual in K, Hc2(0) in T, slope −dHc2/dT at Tc in T/K, coherence lengths
  - ξ(0) = [Φ0 / (2π μ0Hc2(0))]^½ (3D / out-of-plane: this is ξ∥),
  - 2D in-plane: ξ_GL(0) from the Tinkham prefactor,
  - d/ξ, with a warning that the 2D form is not applicable when d ≫ ξ.
- Pauli limit μ0Hp = 1.84 T/K × Tc drawn as a dotted line; report Hc2(0)/Hp.
- Plot: data + fit curves extrapolated to T = 0, residual panel underneath (T_data − T_fit vs H). Several models overlaid in distinct colours (Okabe–Ito palette), solid/dashed by criterion.

If I load both an in-plane and an out-of-plane dataset of the same sample: anisotropy γ = Hc2∥/Hc2⊥ at T = 0 and γ(T), and anisotropic GL ξ∥ = [Φ0/(2π μ0Hc2⊥(0))]^½, ξ⊥ = Φ0/(2π ξ∥ μ0Hc2∥(0)); compare ξ⊥ with d.

## 6. Kink / shoulder / upturn detection

- **Kink:** on each R(T) curve, compute dR/dT (light Savitzky–Golay smoothing, window editable). A kink = local minimum of dR/dT (i.e. a step in the slope) between two resistance bounds I set (default 0.5 Rn and 0.01 Rn), with prominence > k × the slope noise (k = 5 default, editable); refine its position with a 3-point parabola. Record T*, R(T*), dR/dT, and whether the slope there is positive (shoulder) or negative (upturn).
- **Upturn / re-entrance:** after R drops below a level I set (default 0.5 Rn), find a local R minimum followed by a rise on cooling; record onset (R min) and peak (R max) T and R.
- Same logic for R(H) curves (dR/dH).
- Show detections as markers on the R–T curves and on the H–T diagram; let me delete false detections or add one by clicking.
- Allow fitting the kink locus with the same models as section 5.

## 7. Artefact checks

- If excitation columns exist, flag points where the bridge excitation or range changes, and mark them on the R–T plots (wiggles that sit at the same R in every curve are often range switches, not physics).
- Flag temperature overshoot/non-monotonic T in a sweep.

## 8. Export

- Figures: PNG (400 dpi), PDF, SVG — each figure and each panel.
- CSV: split curves per setpoint (one file per field/temperature, in a zip), criteria table, kink/upturn table, fit parameters (one row per channel × criterion × model), fit curves on a dense grid, residuals.
- An **Origin-ready** CSV per channel: points (H in T, T per criterion, kink T*) and fit curves as (T, H) column pairs with long-name and unit header rows.
- A JSON "session" file storing every setting (Rn method, criteria, thresholds, orientation, d, models, parameter values/bounds/fixed flags, excluded points), so that loading the session plus the data file reproduces everything exactly; also a plain-text report summarising the results.
- Every output file name starts with a dataset tag (from the input file name, editable) so outputs from different files never overwrite each other.

## 9. Testing and structure

- Generate synthetic R(T) and R(H) data from known Tc and Hc2(T) (e.g. WHH with known S, plus a broadened transition, noise, a 2 K hold, a second lower-Tc component that creates a kink, and a fake excitation range switch). Unit tests must recover the known Tc, Hc2(0), S and kink positions within tolerance.
- Test that the WHH implementation gives Hc2(0) = 0.693·Tc·S for α = λso = 0, and the Pauli-limited reduction for large α.
- Batch mode: a CLI `python -m hc2 batch <folder> --session settings.json` that processes every file with the same settings and writes all outputs.
- Short README: install, run GUI, run batch, the formulas used, and how each criterion is defined.

Before writing code, show me a short plan (module layout, GUI layout, library choice) and ask me any questions where my choices would change the design.

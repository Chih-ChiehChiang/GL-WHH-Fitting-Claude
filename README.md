# hc2 — upper-critical-field analysis of superconducting thin films

Offline Python program for PPMS transport data: R(T) at fixed fields and R(H) at fixed
temperatures → Tc / Hc2 criteria → H–T phase diagram → GL and WHH fits, kink and upturn
detection, artefact checks, and publication-ready exports.

* The physics and I/O live in the plain package `hc2/` (no GUI code), usable from scripts and
  Jupyter. The Streamlit GUI in `app/` only calls that package.
* No network calls: the GUI is served on `localhost` only, usage statistics are off
  (`.streamlit/config.toml`), and all JavaScript, fonts and KaTeX come bundled with Streamlit.

## Install (Windows, Anaconda)

```powershell
conda create -y -n hc2 python=3.12
conda activate hc2
pip install -r requirements.txt
```

## Run

GUI (opens http://localhost:8501):

```powershell
python -m hc2 gui
```

or double-click `start_hc2.bat`. The GUI reloads the `hc2` code by itself when its files
change, so updates take effect on the next click without restarting.

Batch: every `.csv`/`.dat` file in a folder, with the same settings:

```powershell
python -m hc2 batch D:\data\film1 --session settings.json
```

Outputs go to `<folder>\Exported results\<dataset tag>\` (see Outputs). Other commands:
`python -m hc2 analyze <file> [--session s.json]`, `python -m hc2 session-template s.json`
(default settings to edit), `python -m hc2 synth <folder>` (synthetic example data). A session
file saved from the GUI (sidebar → *Save session*) can be used directly in batch mode.

From Python:

```python
from hc2 import analyse_file, Settings
a = analyse_file("film1_RT.csv", Settings.load("settings.json"))
a.criteria            # one row per curve: Rn, T (or H) for every criterion, flags
a.points              # H-T points (T in K, mu0H in T)
a.fits[0].derived     # Hc2(0), -dHc2/dT|Tc, xi(0), Hc2(0)/Hp ...
```

Tests (synthetic data only): `python -m pytest`

## Input

PPMS CSV export or native `.dat` (the table after `[Data]`). Columns are matched by prefix,
ignoring case: `Temperature`, `Magnetic Field (Oe)` (or `(T)`, `(kOe)`), `Bridge N Resistance`,
`Bridge N Excitation`. Bridge N becomes channel `ChN` (renamable). Internal units: K, tesla
(1 T = 10⁴ Oe), ohm.

**Pasted H–T points.** To fit points you already have (from another program, a paper or a
colleague), choose *Paste H–T points* as the source in the sidebar and paste two or more
columns copied from Excel, Origin or a text file (tab, comma, semicolon or space separated;
the first row may be a header). Pick the temperature and field columns and their units (K or
mK; T, mT, kOe or Oe; fields are taken as |H|), and optionally a group column (e.g. criterion
or sample): each group is fitted separately. The fitting page, its exports and the
publication figure work as for a data file; orientation and thickness come from the sidebar,
and outputs go to `Documents\Exported results\<tag>\` unless you change the folder.

**File type and blocks.** A file is R(T) if the field stays constant in long runs, otherwise
R(H). Setpoints come from the largest "nice" step (e.g. 5000 Oe, or 0.5 K) that fits all
block medians; the step and tolerance can be overridden. A block is a contiguous run of points
within the tolerance of one setpoint. The program checks that the number of blocks equals the
number of distinct setpoints. Points between blocks are kept and reported as transit points.
**Base-T hold**: the trailing points of an R(T) block that stay within 0.05 K of the final T
(at least 10 points). They're excluded from plots on request and used for the noise floor.

**Branches.** R(T): `cool` / `warm` (a T reversal larger than 0.2 K starts a new branch).
R(H): `up+`, `down+`, `down-`, `up-` (sweep direction and sign of H), each analysed
separately, or symmetrised as R = [R(+H) + R(−H)]/2, pairing branches with the same |H|
direction (`sym-inc`, `sym-dec`).

## Criteria

* **Rn** (per channel): R at the first point of the sweep (highest T or |H|, default); mean
  over a window; linear fit over a window, extrapolated through the transition (handles a
  sloped normal state); or a typed value (per channel or per curve). A warning is shown when R
  still changes by more than 2 % of Rn within 0.3 K (or 0.3 T) of the first point.
* **Fractions of Rn** (e.g. 90, 50, 10, 1 %) and **absolute levels** (Ω): for R(T), the first
  crossing on cooling coming from the normal state. For R(H), the first crossing on increasing
  |H|. Crossings use linear interpolation between the two bracketing points, and their spacing
  is reported as the resolution.
* **R = 0**: threshold = mean + k·sd (k = 5) of the noise floor, taken from the base-T hold
  points (or a low-end window, or an absolute threshold). T(R=0) is the crossing after the
  *last* point above the threshold. Points that rise above the threshold again after R first
  reached it are counted and flagged as a re-entrant tail.
* **Checks** (flagged, never hidden): criteria in the wrong order (T90 > T50 > T0 expected);
  T_c not decreasing with H (or H_c2 not decreasing with T).

## Error bars of the H–T points

Every H–T point gets an uncertainty σ_T (K) and σ_H (T), from independent 1σ parts added in
quadrature (columns `e_interp`, `e_noise`, `e_rn`, `e_fixed`, `e_branch` and the results
`sigma_T`, `sigma_H` in the points table and every export):

| part | estimate |
|---|---|
| interp | the crossing is interpolated linearly between two points Δx apart; error = shift to the crossing of a quadratic through the 4 nearest points (curvature of R), at most Δx/√12. Kinks: Δx/√12 |
| noise | resistance noise σ_R / \|dR/dx\| at the crossing; σ_R is the point-to-point noise of the normal state (median absolute deviation of second differences, so the transition does not inflate it), or the noise-floor sd for R = 0 |
| rn | f·Rn criteria: the noise of Rn moves the level by f·σ_R, so the crossing by f·σ_R / \|dR/dx\| (zero for absolute levels, R = 0, kinks and a typed Rn) |
| fixed | standard deviation of the fixed variable during the sweep (H during R(T), T during R(H)) |
| branch | half the cooling–warming (or up–down) difference at the same setpoint: thermal lag or hysteresis. Off by default |

The swept-variable parts make σ of the swept variable (T for R(T), H for R(H)); *fixed* makes σ
of the other. Under *Error bars of the H–T points* (H–T diagram tab) you choose the parts, add
a systematic error in quadrature (e.g. thermometer calibration), multiply by a coverage
factor (2 = 95 %), set a minimum, or use the same σ for every point. The **recommended**
values (default parts, 1σ) are listed per channel and criterion, with the largest part; *Use
recommended* returns to them. Pasted points can bring their own σ columns.

*Show error bars* draws them on the H–T diagram, the fit plot and residuals, and on the
publication figures; the Origin files get σ columns. *Weight fit by error bars* divides each
residual by its σ (σ_T for fits on T, σ_H on H, both for ODR); the reduced χ² then tests the
error bars: √χ²_red ≈ 1 means they match the scatter, and the GUI offers to scale them by
√χ²_red (the recommended coverage factor from that fit). On the synthetic data the default
estimate gives χ²_red ≈ 0.7–1.6 for criteria where the model fits.

## Models (t = T/Tc, Φ0 = 2.0678×10⁻¹⁵ Wb, μ0H in T)

| key | model |
|---|---|
| `gl3d` | Hc2 = H0 (1 − t²)/(1 + t²) — empirical, full T range |
| `gl_lin` | Hc2 = H0 (1 − t); out-of-plane: μ0Hc2⊥ = Φ0/(2π ξ∥²)(1 − t) |
| `gl2d_perp` | μ0Hc2⊥ = Φ0/(2π ξ_GL(0)²) (1 − t) — 2D GL thin film, out-of-plane only, fitted as Tc and ξ_GL(0) |
| `gl2d` | μ0Hc2∥ = [√12 Φ0/(2π ξ_GL(0) d)] (1 − t)^½ — 2D GL in-plane (Tinkham thin film) |
| `gl2d_xi` | same, fitted as ξ_GL(0) with d fixed |
| `whh` | ln(1/t) = ψ(½ + h̄/2t) − ψ(½), h̄ = (4/π²) Hc2/(S Tc), S = −dHc2/dT\|Tc; Hc2(0) = 0.693 Tc S |
| `whh_full` | WHH with Maki α and spin–orbit λso (complex-digamma form, γ = [(αh̄)² − (λso/2)²]^½) |
| `angular` | Tinkham / anisotropic-GL angular formulas (stub, for future angle-dependent data) |

The WHH equations are solved numerically: h̄(t) is the outermost root at each t, and for fits
on T, t(h̄) is the highest root on cooling. Checks in the tests: Hc2(0) = 0.693 Tc S for
α = λso = 0, and Hc2(0) = Hc2,orb(0)/√(1 + α²) for λso = 0. Default α = 0.528·S[T/K]. Note
that the Maki relation α = √2 Hc2,orb(0)/Hp with Hp = 1.84 Tc gives 0.533·S, while 0.528·S
corresponds to Hp = 1.86 Tc. With a large α, Hc2(T) can have a maximum at low T: a fit on T
is then ill-defined (the program warns), so fit on H or use ODR.

**Fit parameters** (the GUI shows the same text under *ℹ What do the parameters mean?*,
and every fit export includes a `parameter_meanings.csv` and a glossary in the results text):

| parameter | models | name | physical meaning |
|---|---|---|---|
| `Tc` (K) | all | critical temperature | where the fitted Hc2(T) reaches zero, for the chosen criterion (e.g. 50 % Rn) |
| `H0` (T) | `gl3d` | μ0Hc2(0) | Hc2 at T = 0 from the empirical (1 − t²)/(1 + t²) law; slope at Tc is H0/Tc |
| `H0` (T) | `gl_lin` | linear extrapolation | GL is linear near Tc; H0 = S·Tc is that line at T = 0 and overestimates Hc2(0) (WHH: 0.693 S Tc); out-of-plane gives ξ∥ = [Φ0/(2π H0)]^½ |
| `H0` (T) | `gl2d` | μ0Hc2∥(0) | prefactor of the thin-film √(1 − t) law: flux through the cross-section d·ξ reaches ~Φ0, H0 = √12 Φ0/(2π ξ_GL d) |
| `xi` (nm) | `gl2d_xi`, `gl2d_perp` | ξ_GL(0) | GL coherence length at T = 0 (≈ Cooper-pair size). Out-of-plane: vortex cores overlap at μ0Hc2⊥ = Φ0/(2π ξ²). In-plane: from the Tinkham formula with d fixed. Needs d ≲ ξ |
| `S` (T/K) | `whh`, `whh_full` | −dμ0Hc2/dT at Tc | sets the orbital limit μ0Hc2,orb(0) = 0.693 S Tc; in the dirty limit ∝ ρn × electronic specific-heat coefficient (larger S → shorter ξ) |
| `alpha` | `whh_full` | Maki parameter α | spin (Zeeman) vs. orbital pair breaking, α = √2 Hc2,orb(0)/Hp; α ≳ 1 → Pauli-limited Hc2, flattening at low T |
| `lso` | `whh_full` | spin–orbit scattering λso | λso = 2ħ/(3π kB Tc τso); spin-flip scattering weakens the Pauli limit, raising Hc2(0) back toward the orbital value; needs data well below Tc |

Derived quantities: Hc2(0); the slope S; ξ(0) = [Φ0/(2π μ0Hc2(0))]^½ (ξ∥ out-of-plane,
√(ξ∥ξ⊥) in-plane); d/ξ (≲ 1: 2D film, ≫ 1: 3D); the BCS Pauli limit μ0Hp = 1.84 T/K × Tc
and Hc2(0)/Hp (> 1: Pauli limit exceeded, e.g. spin–orbit scattering, strong coupling, Ising or
unconventional pairing); α = 0.528 S estimated from the slope.

**Fits.** Least squares on T (H taken as exact; default for R(T) points), on H (default for
R(H) points), or orthogonal distance regression (σ_T, σ_H), each optionally weighted by the
points' error bars (see above). Every parameter can be fixed or
free and bounded. Starting values: Tc from the lowest-field point, S from a straight line
above a small field, H0 = S·Tc. The report gives parameters ± 1σ (covariance scaled by the
reduced χ²), reduced χ², RMS residuals in K and T, Hc2(0), −dHc2/dT|Tc, ξ(0) = [Φ0/(2π
μ0Hc2(0))]^½ (ξ∥ for out-of-plane), ξ_GL(0) for the 2D forms with d/ξ (warning when d/ξ > 2,
where the thin-film form does not apply; a model used with the wrong field orientation is also flagged),
and μ0Hp = 1.84 T/K × Tc with Hc2(0)/Hp. A warning appears when λso is free but the data stop
at t > 0.6. **Anisotropy**: pin an in-plane and an out-of-plane fit to get γ = Hc2∥/Hc2⊥ at
T = 0 and γ(T), ξ∥ = [Φ0/(2π μ0Hc2⊥(0))]^½ and ξ⊥ = Φ0/(2π ξ∥ μ0Hc2∥(0)), compared with d.

## Kinks, upturns, artefacts

* **Kink**: dR/dT (or dR/dH) from a Savitzky–Golay filter (window 11 points, order 2) on a
  uniform grid. A kink is a local minimum of the slope between 0.01 Rn and 0.5 Rn, with
  prominence > 5 × the slope noise, refined with a 3-point parabola. It is a shoulder if the
  slope there is positive, an upturn-kink if negative. Kink loci appear on the H–T diagram as
  criterion `kink` and can be fitted like any criterion.
* **Upturn / re-entrance**: below 0.5 Rn, a local R minimum (running median, so no
  smoothing ringing) followed by a rise on cooling (on decreasing |H|) larger than 5 × the
  point-to-point noise. Onset = the minimum, peak = the following maximum.
* All of these numbers are settings in the **Kinks** tab; hover the ? next to each one for its
  meaning, and open "How kinks and upturns are found" for the whole procedure:

  | Setting | Meaning |
  |---|---|
  | S-G window, S-G order | points and polynomial order of the Savitzky–Golay derivative (wider = smoother, but a sharp kink is flattened) |
  | R window from / to (×Rn) | a kink is only looked for where R lies in this band |
  | dip depth k (× slope noise) | a slope dip must be deeper than k × slope noise |
  | upturn below (×Rn) | an upturn is only looked for below this R |
  | upturn rise (× R noise) | the rise after the R minimum must exceed this many × R noise |

  Tick "Show the kink search window and upturn level" to shade the R band and draw the upturn
  level on the R(T) plot.
* **Use or not use**: each kink has a `use` box in the table. Unticked kinks stay listed (grey
  open markers on the plot) but are left out of the H–T diagram and the fits. You can also
  select kinks on the plot (click; shift+click to add; Box or Lasso in the toolbar) and press
  "Use selected kinks", "Don't use selected kinks" or "Delete selected kinks". "Use all kinks
  again" and "Restore deleted detections" undo these.
* **Adding a missed kink**: click a point of a curve (or box-select several curves around the
  same feature) and press "Add kink" — one manual kink per curve, at the selected point.
  "dR/dT of one curve" shows the derivative the detector sees, with the slope noise and the
  dip depth a kink needs in the title; click its dip and press "Add kink at the selected
  point", or type a position (the default is the steepest point). Manual kinks are kept in
  the saved session.
* **Artefacts**: changes of bridge excitation (range switches) and non-monotonic T within a
  cooling branch (overshoot) are flagged and marked on the curves.

## Outputs

Every file name starts with the dataset tag (from the file name, editable; files with the same
stem get the extension appended in batch mode): figures as PNG (400 dpi), PDF and SVG, for
each figure and each panel. CSV files: block table, criteria table, H–T points, kinks,
artefacts, fit parameters (one row per channel × criterion × model), dense fit curves, fit
residuals, and a zip with one CSV per setpoint. Also an Origin-ready CSV per channel (long
name, units and comment header rows; points and fit curves as (T, H) column pairs), the
session JSON (reproduces everything with the same data file), and a plain-text report.
Figure sizes are single column (3.5 in) or full page (7.2 in), with the smallest font 7 pt.

**Folder layout.** Everything goes to `<data folder>\Exported results\<dataset tag>\`:

```
Exported results\
  film1\
    film1_report.txt, film1_session.json
    Figures\          PNG, PDF, SVG of every figure
    Extracted data\   blocks, curves, criteria, noise floors, H–T points, kinks, artefacts, Origin files
    Fits\             fit parameters, curves, residuals, results text, parameter meanings, fit zips
```

**Publication figures: title, labels, legend.** After *Render publication figure*, open
*✏ Title, axis labels and legend* to change the title (and its position, or remove it), the
x- and y-axis labels, the colour-bar label, the legend position (inside, outside right, outside
top or none), its columns, font size and frame, and the text of every legend entry (clear an
entry to hide it). Math goes between dollar signs, e.g. `$\mu_0H_{c2}$ (T)`. The settings are
stored in the session under the file name without the tag (e.g. `Ch2_RT`, `HT_diagram`), so
they apply to the downloads, the 💾 buttons, the fit zip and *Write all outputs*.

**Saving from the GUI.** Every table and figure has a **⬇** button (download through the
browser) and a **💾 Save to folder** button, which writes the file to its subfolder of the
output folder set in the sidebar. Extracted data can be saved in each
tab: block table and raw data per setpoint (Blocks), extracted curves with R/Rn (Curves),
criteria and noise floors (Rn & criteria), H–T points and an Origin file (H–T diagram), kinks
and artefacts. In the **Fits** tab, each fitted model has its parameters and derived values,
its fit curve and its residuals; *Export fits* saves all shown models together: a zip
(parameters, curves in long and Origin format, residuals, results text, figure in every
format), the results text, and the CSV files on their own, with a chosen number of curve
points. The zip is named `<tag>_<channel>_<criterion>_fits.zip`; the files inside have short
fixed names (`fit_parameters.csv`, `fit_curves.csv`, `fit_figure.pdf`, ...) and long data-file
names are shortened (with a short hash), so the extracted paths stay within Windows' 260-character
limit. The **Export** tab writes everything at once, for all enabled fits.

## Layout

```
hc2/            package: io, blocks, normal, criteria, errors, models, fit, kinks, artefacts,
                plotting, export, session, pipeline, synth, __main__ (CLI)
app/            Streamlit GUI (hc2_app.py) and its Plotly views
tests/          pytest, synthetic data only
```

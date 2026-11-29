# Reproducibility material for the revised manuscript

Manuscript CHAOS-D-26-10402, *Quenching the radiation of quasi-breathers in a Floquet-dressed graphene superlattice equation*, by F. Martin-Vergara, F. Rus and F. R. Villatoro.

The repository root contains the original numerical workflow. This directory includes the computations and figure scripts supplied with Revision 1 and the additional checks and plotting changes made for Revision 2. Section, equation, figure and table numbers refer to Revision 2. `figures/rendered/` holds the twelve final figure PDFs. The figure scripts in this directory cover the figures added or revised during peer review. See the top-level README for the original figure scripts and results.

Install the revision dependencies with `python -m pip install -r requirements.txt` from this directory. The listed versions were used to verify the Revision 2 scripts and results. The run times are approximate single-core timings.

## code/

| Script | Result | Run time |
|---|---|---|
| `sim.py` | Methods of Section 3 in one module: harmonic-balance initial condition, pseudospectral discretization, splitting method BM6 with absorbing layers, absorbed fraction per period and phase-resolved amplitudes of the outgoing waves. | 40 s per field amplitude |
| `run_dop853.py` | The same computation with the integrator DOP853 (Sections 3.6 and 4.2). `python run_dop853.py 1.25` gives the two values quoted at the end of Section 3.6. | 1 min |
| `run_phase_scan.py` | The 28 field amplitudes of Section 4.2 (`data/raw/phase_scan_dop853.jsonl`). | 30 min |
| `run_phase_scan_large.py` | The eleven equally spaced field amplitudes of Section 4.2 with the larger domain (`data/raw/phase_scan_dop853_large_domain.jsonl`). | 15 min |
| `robustness_dop853.py` | Six computations at $a=1.25377335$ with different numerical parameters (Section 4.2, `data/raw/robustness_dop853.jsonl`). | 7 min |
| `hf_correction.py` | Coefficients $\gamma_m$ of the first correction for a finite frequency of the field, the function $S(a)$ and the first-order displacement of the minimum (Section 7.1, Appendix A). | 5 s |
| `run_hf.py` | Radiation of the quasi-breather of Eq. (78) for a given $R=\omega_{\rm HF}/\omega_{pl}$ (Section 7.1, `data/raw/hf_R*.jsonl`). | 40 s per field amplitude |
| `first_order_theory.py` | Predictions of the first-order theory: columns of Tables 6 and 7 and the errors quoted in Sections 5.4 to 5.7. | 1 s |
| `stokes_rational.py` | Stokes constant in exact rational arithmetic (Table 4) and constants $D^{(m)}$ of Eq. (66). | 5 s for $n_{\max}=161$, 4 min for $n_{\max}=321$ |
| `order_test.py` | Order of the splitting methods on the sine-Gordon breather (first row of Table 3). | 10 s |
| `newton_a1245.py` | Convergence of the Newton iteration of the initial condition near $a=1.245$ (remark of Section 4.1). | 1 min |
| `regimes.py` | Signs of $\mathcal F_{b,a}'(0)$ and $\mathcal F_{b,a}'(\pi)$ and number of minima of the potential on the grid of $60\times451$ values of $(b,a)$ (Section 2.4). | 6 s |
| `run_explicit.py` | Direct integration of Eq. (8), with the time-dependent field (Section 7.2): subtraction of the uniform oscillation of Eq. (82), absorbing layers on $w_t$, DOP853, switch-on of the oscillating force during the first 20 periods (`ramp=20`). With `averaged=1` it integrates Eq. (78) with the same numerics. `python run_explicit.py <R> <a> ramp=20` gives one JSON line. | 45 s ($R=4$) to 7 min ($R=60$) per field amplitude |
| `floquet_uniform.py` | Floquet multipliers of the Hill equation for perturbations of the uniform oscillation: largest growth rate, width of the unstable band, coefficient $m_1$ and effective mass, for $4\le R\le60$ (end of Section 7.2, `data/raw/explicit_field/floquet.txt`). | 5 s |
| `analyze_explicit.py` | Position $a_3$, position $a_P$ and value of the minimum for each $R$, for Eq. (8) and Eq. (78), and the value at $a_P$ of the dressed equation (Section 7.2, Fig. 11). `python analyze_explicit.py ../data/raw/explicit_field ../data/raw` | 2 s |
| `summary_numbers.py` | All the numbers quoted in Section 7.2: validation, comparison of the two equations, minima, reductions with respect to the case without field, fine grids and checks for $R=5$. Same arguments as `analyze_explicit.py`. | 2 s |
| `spectrum_probe.py` | Spectrum of the field recorded at the probes, with the identification of the combination frequencies $\nu-2k\omega$ and the fraction of the energy carried by each wave (Section 7.2, $R=5$ and $R=6$). `python spectrum_probe.py ../data/raw/explicit_field/dump_R5_a1.2206.npz 3e-9` | 1 s |

The coarser grid mentioned in Section 3.5 is `python sim.py 1.25 N=512`, to be compared with `python sim.py 1.25`.

The two values of the radiation without field, that of Table 2 (measured between the periods 60 and 120) and that of Section 4.1 (between the periods 100 and 200), are `python sim.py 0` and `python sim.py 0 periods=200 fit=100`. The output field `om_fit` is the frequency fitted to the oscillation at the centre in each interval.

## Absorbing-layer checks

Run `python validate_absorber.py > ../data/absorber_validation.json` from `code/`. The script repeats the wave-packet and sine-Gordon breather tests with the original settings and with the production settings. It also computes monochromatic reflected and transmitted energy fractions by integrating the even and odd solutions of the complex Helmholtz equation across the damping profile. Taking the half-sum and half-difference of the two outgoing-to-incoming amplitude ratios gives the reflection and transmission amplitudes at the periodic seam. The script records each scattering calculation at two integration tolerances. The output in `data/absorber_validation.json` reproduces the checks in Sections 3.5 and 3.6.

## Accepted-step checks for the applied field

The field period is $T_{\rm HF}=2\pi/\nu$. The script `check_explicit_steps_r2.py` counts actual accepted DOP853 steps for the production settings of `run_explicit.py` with `ramp=20`. Its optional last argument $s$ caps the step at $T_{\rm HF}/s$. The output includes the accepted-step count, the mean and largest accepted step scaled by $\nu$, the radiated fraction and the phase-resolved harmonic amplitudes. All times are dimensionless. Use a single BLAS thread per run to avoid excessive overhead.

Run from `code/` and redirect the JSON output to a fresh file. The supplied `data/raw/explicit_field/out_step_checks_R2.jsonl` has one line per configuration, in the order below.

```sh
export OPENBLAS_NUM_THREADS=1
python check_explicit_steps_r2.py 5 1.2206
python check_explicit_steps_r2.py 5 1.2206 32
python check_explicit_steps_r2.py 5 1.2206 48
python check_explicit_steps_r2.py 20 1.25383961
python check_explicit_steps_r2.py 20 1.25383961 32
python check_explicit_steps_r2.py 60 1.25383961
python check_explicit_steps_r2.py 60 1.25383961 32
```

The field `nsteps` inherited from `run_explicit.py` is a historical estimate from the number of right-hand-side evaluations. For the exact count in these checks, use `num_accepted_steps`. The DOP853 tolerances and all spatial, switch-on and measurement parameters equal those of the production run at the same $(R,a)$. The stored runs used NumPy 2.3.5 and SciPy 1.17.0.

## figures/

| Script | Figure of the manuscript (file) |
|---|---|
| `make_fig0_gsl_geometry.py` | Fig. 1 (`fig0_gsl_geometry.pdf`) |
| `make_fig1_dressed_nonlinearity.py` | Fig. 2 (`fig1_dressed_nonlinearity.pdf`) |
| `make_fig5_second_zero.py` | Fig. 8 (`fig5_second_zero.pdf`), from the files `second_zero_scans_Om0.8.csv` and `ac_second_zero_vs_b_Om0.8.csv` of the repository |
| `export_data.py` | Writes the three CSV files of `data/` from the JSON lines of `data/raw/` |
| `make_revision_figures.py` | Figs. 4, 5 and 9 (`R13_complex_closeup.pdf`, `R13_total_power_minimum.pdf`, `R12_power_at_predicted_setting.pdf`), from the CSV files of `data/`. It also prints $a_3$, $a_P$ and the numbers quoted in Sections 4.2, 5.7 and 7.1, including the values of Eq. (78) shown in Fig. 11. |
| `make_explicit_figures.py` | Figs. 11 (Revision 2 linear horizontal scale) and 12 (`R11_conditional_sensitivity.pdf`, `R14_time_dependent_field.pdf`), from the JSON lines of `data/raw/explicit_field/` and `data/raw/`. It also prints the table of minima of `analyze_explicit.py`. |

Commands, from `figures/`:

```
python make_fig0_gsl_geometry.py <output_dir>
python make_fig1_dressed_nonlinearity.py <output_dir>
python make_fig5_second_zero.py ../../results/second_zero_scans_Om0.8.csv ../../results/ac_second_zero_vs_b_Om0.8.csv <output_dir>
python export_data.py ../data/raw ../data
python make_revision_figures.py ../data <output_dir>
python make_explicit_figures.py ../data/raw/explicit_field ../data/raw <output_dir>
```

## data/

| File | Content |
|---|---|
| `phase_scan_b0.5_Om0.8.csv` | Section 4.2: for each field amplitude, $\mathscr P_{\rm abs}$, real and imaginary parts and modulus of $\mathcal A_3^{\rm out}$, moduli of $\mathcal A_5^{\rm out}$ and $\mathcal A_7^{\rm out}$, fractions $\mathscr P_3$, $\mathscr P_5$, $\mathscr P_7$ and residual of the initial condition. |
| `hf_correction_b0.5_Om0.8.csv` | Section 7.1: the same quantities for the equation with the first finite-frequency correction and $R=20$, $30$, $40$ and $60$. |
| `explicit_field_b0.5_Om0.8.csv` | Section 7.2: for Eq. (8) (`Eq8`) and for the control computations with Eq. (78) (`Eq78`), the ratio $R$, the field amplitude, $\mathscr P_{\rm abs}$ over the last 60 periods and over the last 30, the real and imaginary parts of $\mathcal A_3^{\rm out}$, the modulus of $\mathcal A_5^{\rm out}$, the relative offset of the measured frequency and the residual of the initial condition. |
| `stokes_convergence.txt` | Output of `stokes_rational.py 321 9,15,21,41` (Table 4). |
| `raw/*.jsonl` | Complete output of each computation, one JSON line per run. `dop853_a1.25.jsonl` is the computation of Section 3.6 and `grid_test_a1.25.jsonl` contains the computations with $N=1024$ and $N=512$ of Section 3.5. |
| `raw/explicit_field/` | Section 7.2: `out_exp_R*.jsonl` (Eq. (8)) and `out_ctl_R*.jsonl` (Eq. (78)) for each $R$, the validation runs (`out_val.jsonl`, sudden start; `out_ramp.jsonl`, switch-on with three phases of the field and the control), the fine grids (`out_fine.jsonl`), the checks for $R=5$ (`out_check.jsonl`), the probe signals used for the spectra (`dump_R5_a1.2206.npz`, `dump_R6_a1.2311.npz`, with the runs `out_dump_R5.jsonl` and `out_dump_R6.jsonl`), the output of `floquet_uniform.py` (`floquet.txt`) and the list of all the commands (`explicit_field_jobs.txt`). |

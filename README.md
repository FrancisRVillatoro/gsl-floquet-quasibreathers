# Quenching the radiation of quasi-breathers in a Floquet-dressed graphene superlattice equation

Code, data and figures for the paper by F. Martin-Vergara, F. Rus and F. R. Villatoro.

The graphene superlattice (GSL) equation under a high-frequency field along the superlattice
axis is, after averaging over the fast field, the local Hamiltonian Klein-Gordon equation

    u_tt - u_xx + F(u) = 0,    F(u) = sum_m c_m(b) J_0(m a) sin(m u),

with `b` the miniband ratio and `a` the dimensionless HF amplitude. This repository contains
everything needed to reproduce the study of the radiation of its quasi-breathers and of its
cancellation at the zeros of J_0(2a).

## Revised manuscript (release v1.1.0)

[`revision/`](revision/) contains the code, numerical data and figure scripts added in the two manuscript revisions. The raw files include the phase-resolved radiation scans, finite-frequency controls and direct integrations, probe snapshots, Floquet calculations, absorbing-layer tests and accepted-step DOP853 checks. Rendered figures from the revised manuscript are in [`revision/figures/rendered/`](revision/figures/rendered/). The full workflow and input paths are given in [`revision/README.md`](revision/README.md).

The top-level reproduction workflow covers the original experiments. Use the instructions in `revision/` for the additional calculations and the final Figure 11.

## Layout

    *.py                 library modules and experiment scripts (see below)
    test_*.py            five test-suites, 199 tests, about 45 s in total
    results/*.csv        numerical datasets and convergence audits
    figures/*.pdf,*.png  the six publication figures, built from results/
    run_all.sh           regenerates and audits every published CSV and figure
    verify_results.py     checks completeness and CSV schemas before installation
    results_io.py         deterministic output paths/CSV writer used by experiments
    requirements.txt     pinned library versions

### Library

| file | contents |
|---|---|
| `gsl_floquet.py` | the dressed nonlinearity: Fourier-Bessel coefficients, potential, effective mass, regimes, static kinks, expansion about u = pi |
| `kg_spectral.py` | Fourier pseudospectral integrator with exact linear flow and the sixth-order symmetric RKN splitting of Blanes and Moan; twisted boundary conditions; absorbing layers with exact energy bookkeeping |
| `qb_newton.py` | harmonic-balance Newton-GMRES for stationary quasi-breathers; radiation diagnostics |
| `inner_problem.py` | late-order terms of the inner expansion at the complex singularity, in exact rational arithmetic; Stokes constants |
| `kink_threshold.py` | threshold shooting for the kink internal mode |
| `paper_style.py`, `make_figures.py` | figure style and the six publication figures |

### Experiments

`experiment_H1.py`, `experiment_ac.py`, `experiment_asymptotics.py`, `stokes_constant.py`,
`experiment_ratio.py`, `experiment_second_zero.py`, `experiment_ac_map.py`,
`experiment_kink_modes.py`, `experiment_collisions.py`, plus `example_radiation.py` and
`fig_gsl_floquet.py` as illustrations. Each has a docstring stating what it measures and how
long it takes, and each writes its published numerical outputs to `results/`.

## Reproducing

    pip install -r requirements.txt
    ./run_all.sh

To redraw the figures without re-running the simulations:

    python make_figures.py

## Data

`results/` holds the numerical quantities used by the paper as CSV, one file per quantity, with the parameters
in the file name. `run_all.sh` recomputes them into a temporary staging directory; `verify_results.py`
requires all 20 archived datasets (18 primary datasets plus the two pre-submission convergence datasets) to be present with the expected schemas before the staged directory
can replace `results/`. Thus an interrupted run cannot leave a partially regenerated published dataset. Among them: the radiated power against the HF amplitude and against the
frequency, the harmonic content of the emitted field, the Stokes function K(epsilon), the
cancellation points at both zeros of J_0(2a) and their map in (b, Omega), the continuation at
b = 1, the Stokes constants from the inner problem, the kink spectra and the critical
velocities for capture.

### Provenance of the published CSV files

| dataset | producer |
|---|---|
| `power_vs_a_b0.5_Om0.8.csv` | `experiment_H1.py` |
| `fine_scan_b0.5_Om0.8.csv`, `emitted_harmonics_b0.5_Om0.8.csv` | `experiment_ac.py` |
| `power_vs_Omega_a0.6_b0.5.csv`, `power_vs_b_a0.6_Om0.8.csv`, measured part of `ac_first_zero_vs_b_Om0.8.csv` | `experiment_asymptotics.py` |
| `stokes_K_of_epsilon.csv`, `gsl_prediction_vs_measurement.csv` | `stokes_constant.py` |
| prediction in `ac_first_zero_vs_b_Om0.8.csv`, `stokes_constants_inner.csv` | `experiment_ratio.py` + `inner_problem.py` |
| `second_zero_scans_Om0.8.csv`, `ac_second_zero_vs_b_Om0.8.csv` | `experiment_second_zero.py` |
| `ac_map_b_Omega.csv`, `b1_continuation_Om0.92.csv` | `experiment_ac_map.py` |
| `kink_a_k_vs_b.csv` | `kink_threshold.py` |
| `kink_modes_b0.25.csv`, `kink_modes_b0.5.csv`, `kink_modes_b1.0.csv` | `experiment_kink_modes.py` |
| `collisions_vcr_b1_Om0.8.csv` | `experiment_collisions.py` |

The targeted pre-submission convergence audit additionally writes
`convergence_minimum_a1p25.csv` and `convergence_ac_strict.csv`; these are validation datasets,
not inputs to the six publication figures.

## Numerical conventions

Dimensionless variables of Martin-Vergara, Rus and Villatoro (2021, 2022): t and x scaled by
the plasma frequency of the miniband, u the dimensionless vector potential; `a = e E_0 d /
(hbar omega_HF)`; `b = Delta_1 / Delta`. Quasi-breathers are compared at fixed reduced
frequency `Omega = omega_B / sqrt(kappa)` with `kappa = F'(u_vac)`, which is what makes
different nonlinearities comparable. Radiated power is reported per period, relative to the
total energy.

## Citing

See `CITATION.cff`. Please cite both the archived release and the paper.

## License

BSD 3-Clause, see `LICENSE`.

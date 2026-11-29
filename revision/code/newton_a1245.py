"""Convergence of the Newton iteration for the initial condition near a = 1.245 (remark of Section 4.1).

For b = 0.5, Omega = 0.8, L = 140, N = 1024 and K = 10 the script prints, for five field amplitudes, the final
norm of the harmonic-balance residual, the number of iterations, the largest values of the harmonics
k = 3, ..., 11 for |x| > 35, and the wavenumbers of the radiated harmonics in units of 2 pi / L.
For a = 1.245 the wavenumber of the seventh harmonic is 93.01 times 2 pi / L and the iteration stalls.
The last line repeats the case a = 1.245 with L = 180, N = 1280 and K = 14, for which the iteration converges.

Usage:  python newton_a1245.py
"""
import numpy as np

import sim


def solve(a, L=140.0, N=1024, K=10, b=0.5, Omega=0.8):
    dr = sim.Dressed(a, b)
    kap = dr.kappa
    om = Omega * np.sqrt(kap)
    hb = sim.HB(L, N, dr, K)
    U0 = np.sqrt(kap / dr.kappa3) * sim.sg_harmonics(np.sqrt(kap) * hb.x, Omega, K)
    U, res, its = hb.solve(U0, om)
    tails = [float(np.max(np.abs(U[j, np.abs(hb.x) > 35]))) for j in range(1, 6)]
    q = [np.sqrt((k * om) ** 2 - kap) * L / (2 * np.pi) for k in (3, 5, 7, 9, 11)]
    return res, its, tails, q


if __name__ == "__main__":
    for a in (1.24, 1.2425, 1.245, 1.2475, 1.25):
        res, its, tails, q = solve(a)
        print(f"a = {a}: residual {res:.2e} after {its} iterations; harmonics k = 3..11 for |x| > 35: "
              + " ".join(f"{t:.1e}" for t in tails) + "; q L / 2 pi: " + " ".join(f"{v:.2f}" for v in q))
    res, its, tails, q = solve(1.245, L=180.0, N=1280, K=14)
    print(f"a = 1.245 with L = 180, N = 1280, K = 14: residual {res:.2e} after {its} iterations")

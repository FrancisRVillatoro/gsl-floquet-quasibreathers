"""Radiation of the quasi-breather of the equation with the first finite-frequency correction (Section 7.1).

The nonlinear term is sum_m [c_m J_0(m a) + (b/R)^2 gamma_m(b, a)] sin(m u), with gamma_m from hf_correction.py,
for b = 0.5 and Omega = 0.8.  The methods are those of sim.py (120 periods, measurement over the last 60).

Usage:  python run_hf.py <R> <a values>          one JSON line per field amplitude
Example (scan for R = 30):  python run_hf.py 30 1.2520 1.2524 1.2527 1.2529 1.2531 1.2534 1.2538 1.25383961
"""
import json
import sys

import sim
from hf_correction import gammas

if __name__ == "__main__":
    b = 0.5
    R = float(sys.argv[1])
    for a in [float(x) for x in sys.argv[2:]]:
        base = sim.Dressed(a, b)
        g = gammas(b, a, mmax=len(base.d))
        r = sim.run(a, b=b, dr=sim.Series(base.d + (b / R) ** 2 * g))
        r["R"] = R
        print(json.dumps(r), flush=True)

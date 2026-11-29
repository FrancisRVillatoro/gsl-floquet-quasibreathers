"""Sensitivity of the residual outgoing third harmonic to the numerical parameters (Section 4.2).

The computation at a = 1.25377335 (b = 0.5, Omega = 0.8) is repeated with the DOP853 integration of
run_dop853.py for the reference parameters and for five variations: tighter tolerances and maximum step,
twice the number of nodes, a larger domain, half the damping of the layers and a longer integration.
One JSON line per case is appended to the output file and a summary is printed.

Usage:  python robustness_dop853.py <output.jsonl>
"""
import json
import sys

import run_dop853

A3 = 1.25377335
CASES = [
    ("reference", {}),
    ("tolerances 1e-11, 1e-13, maximum step 0.025", dict(rtol=1e-11, atol=1e-13, max_step=0.025)),
    ("N = 2048", dict(N=2048)),
    ("L = 180, N = 1280, K = 14, x_s = 60, W = 28", dict(L=180.0, N=1280, K=14, xs=60.0, W=28.0)),
    ("sigma_0 = 0.4", dict(s0=0.4)),
    ("180 periods", dict(periods=180)),
]

if __name__ == "__main__":
    out = sys.argv[1]
    for name, kw in CASES:
        r = run_dop853.run(A3, **kw)
        r["case"] = name
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        h3 = r["harm"]["3"]
        print(f"{name:45s} |A3out| = {h3['absAout']:.4e}  A3out = ({h3['Aout_re']:+.3e}, {h3['Aout_im']:+.3e})"
              f"  spread over the probes = {h3['spread']:.1e}  P_abs = {r['P_abs']:.6e}", flush=True)

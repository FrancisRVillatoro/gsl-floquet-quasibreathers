"""Eleven equally spaced field amplitudes 1.2535, ..., 1.2545 with the larger domain of Section 4.2
(L = 180, N = 1280, K = 14, x_s = 60, W = 28), DOP853 integration.

Usage:  python run_phase_scan_large.py <output.jsonl> [part k of n]
"""
import json
import sys
import time

import run_dop853

GRID = [round(1.2535 + 1e-4 * i, 8) for i in range(11)]
LARGE = dict(L=180.0, N=1280, K=14, xs=60.0, W=28.0)

if __name__ == "__main__":
    out = sys.argv[1]
    k, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    for a in GRID[k::n]:
        t0 = time.time()
        r = run_dop853.run(a, **LARGE)
        r["seconds"] = time.time() - t0
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")

"""Phase-resolved scan of Section 4.2 with the DOP853 integration (run_dop853.py).

28 field amplitudes in 1.25 <= a <= 1.26 for b = 0.5 and Omega = 0.8:
  eleven equally spaced amplitudes 1.2535, ..., 1.2545 (cubic fits that give a_3 and a_P),
  seven amplitudes within 1e-6 of a_3 = 1.25377335 (Fig. 4),
  ten further amplitudes, among them a_est = 1.25231082 and a_P = 1.25383961 (Figs. 5 and 9).

Usage:  python run_phase_scan.py <output.jsonl> [part k of n]   e.g.  python run_phase_scan.py out.jsonl 0 2
"""
import json
import sys
import time

import run_dop853

A3 = 1.25377335
GRID = [round(1.2535 + 1e-4 * i, 8) for i in range(11)]
CLOSE = [round(A3 + d * 1e-6, 8) for d in (-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0)]
OTHER = [1.25, 1.251, 1.252, 1.25231082, 1.253, 1.25383961, 1.255, 1.256, 1.2575, 1.26]
AMPLITUDES = sorted(set(GRID + CLOSE + OTHER))

if __name__ == "__main__":
    out = sys.argv[1]
    k, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    for a in AMPLITUDES[k::n]:
        t0 = time.time()
        r = run_dop853.run(a)
        r["seconds"] = time.time() - t0
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")

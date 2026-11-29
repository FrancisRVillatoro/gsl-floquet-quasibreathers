"""Analysis of the direct integrations of Eq. (8) (run_explicit.py) and comparison with the corrected
averaged equation (78) and with the dressed equation.

For each ratio R and each data set the script determines
  a_3    field amplitude at which the modulus of the outgoing third harmonic is smallest
         (cubic fits of its real and imaginary parts),
  a_P    field amplitude at which P_abs is smallest (cubic fit of P_abs),
  P_min  the minimum value of P_abs,
  P(a_P0) the value at the amplitude a_P0 of the minimum of the dressed equation,
and prints them with the relative increases with respect to the minimum of the dressed equation.

Usage:  python analyze_explicit.py <dir with out_exp_R*.jsonl, out_ctl_R*.jsonl> <dir with hf_R*.jsonl and phase_scan_dop853.jsonl>
"""
import json
import os
import sys

import numpy as np
from scipy import optimize

AP0 = 1.25383961


def load(path):
    if not os.path.exists(path):
        return []
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows.sort(key=lambda r: r["a"])
    return rows


def arrays(rows):
    a = np.array([r["a"] for r in rows])
    P = np.array([r["P_abs"] for r in rows])
    A3 = np.array([r["harm"]["3"]["Aout_re"] + 1j * r["harm"]["3"]["Aout_im"] for r in rows])
    A5 = np.array([r["harm"]["5"]["absAout"] for r in rows])
    return a, P, A3, A5


def minima(rows, exclude_aP0=False, window=None):
    a, P, A3, A5 = arrays(rows)
    sel = np.ones(a.size, bool)
    if exclude_aP0:
        sel &= np.abs(a - AP0) > 2e-7
    if window is not None:
        j = int(np.argmin(np.where(sel, P, np.inf)))
        sel &= np.abs(a - a[j]) <= window
    if np.count_nonzero(sel) < 4:
        return None
    x0 = a[sel].mean()
    x = a[sel] - x0
    deg = min(3, np.count_nonzero(sel) - 1)
    cr = np.polyfit(x, A3[sel].real, deg)
    ci = np.polyfit(x, A3[sel].imag, deg)
    cp = np.polyfit(x, P[sel], deg)
    lo, hi = x.min(), x.max()
    o3 = optimize.minimize_scalar(lambda t: np.hypot(np.polyval(cr, t), np.polyval(ci, t)), bounds=(lo, hi),
                                  method="bounded", options=dict(xatol=1e-13))
    oP = optimize.minimize_scalar(lambda t: np.polyval(cp, t), bounds=(lo, hi), method="bounded",
                                  options=dict(xatol=1e-13))
    resid = P[sel] - np.polyval(cp, x)
    return dict(a3=x0 + o3.x, absA3min=o3.fun, aP=x0 + oP.x, Pmin=oP.fun, npts=int(np.count_nonzero(sel)),
                fit_rms=float(np.sqrt(np.mean(resid ** 2)) / oP.fun),
                edge=bool(min(oP.x - lo, hi - oP.x) < 0.05 * (hi - lo)))


def at_aP0(rows):
    for r in rows:
        if abs(r["a"] - AP0) < 2e-7:
            return r
    return None


def dressed_reference(raw):
    rows = load(os.path.join(raw, "phase_scan_dop853.jsonl"))
    a, P, A3, _ = arrays(rows)
    k = np.round((a - 1.2535) / 1e-4, 6)
    grid = (np.abs(k - np.round(k)) < 1e-6) & (a > 1.25349) & (a < 1.25451)
    x = a[grid] - 1.254
    cr = np.polyfit(x, A3[grid].real, 3)
    ci = np.polyfit(x, A3[grid].imag, 3)
    cp = np.polyfit(x, P[grid], 3)
    o3 = optimize.minimize_scalar(lambda t: np.hypot(np.polyval(cr, t), np.polyval(ci, t)), bounds=(-5e-4, 5e-4),
                                  method="bounded", options=dict(xatol=1e-13))
    oP = optimize.minimize_scalar(lambda t: np.polyval(cp, t), bounds=(-5e-4, 5e-4), method="bounded",
                                  options=dict(xatol=1e-13))
    return dict(a3=1.254 + o3.x, aP=1.254 + oP.x, Pmin=oP.fun)


def main(dexp, raw, quiet=False):
    ref = dressed_reference(raw)
    out = dict(ref=ref, R={})
    if not quiet:
        print("dressed equation: a_3 = %.8f  a_P = %.8f  P_min = %.6e" % (ref["a3"], ref["aP"], ref["Pmin"]))
        print("%4s %-9s %3s %11s %11s %9s %9s %10s %10s %9s" % ("R", "data", "n", "a_3", "a_P", "dA3*R^2", "dAP*R^2",
                                                            "Pmin/P0-1", "P(aP0)/P0", "fitrms"))
    for R in (4, 4.4, 5, 6, 7, 8, 10, 15, 20, 30, 40, 60):
        sets = {"explicit": load(os.path.join(dexp, "out_exp_R%g.jsonl" % R)),
                "corrected": load(os.path.join(dexp, "out_ctl_R%g.jsonl" % R))}
        if not sets["corrected"]:
            sets["corrected"] = load(os.path.join(raw, "hf_R%g.jsonl" % R))
        out["R"][R] = {}
        for name, rows in sets.items():
            if not rows:
                continue
            m = minima(rows, window=0.0065 if R <= 8 else None) if R >= 4.4 else None
            p0 = at_aP0(rows)
            rec = dict(rows=rows, fit=m, P_aP0=(p0["P_abs"] if p0 else None))
            out["R"][R][name] = rec
            if quiet:
                continue
            if m is None:
                print("%4g %-9s %3d   (no minimum fitted)" % (R, name, len(rows)))
                continue
            print("%4g %-9s %3d %11.7f %11.7f %+9.4f %+9.4f %+9.3f%% %10s %9.1e%s" % (
                R, name, m["npts"], m["a3"], m["aP"], (m["a3"] - ref["a3"]) * R * R, (m["aP"] - ref["aP"]) * R * R,
                100 * (m["Pmin"] / ref["Pmin"] - 1),
                ("%+.2f%%" % (100 * (p0["P_abs"] / ref["Pmin"] - 1))) if p0 else "-", m["fit_rms"],
                "  (minimum at the edge of the scan)" if m["edge"] else ""))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

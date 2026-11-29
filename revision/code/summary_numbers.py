"""Numbers quoted in the proposed text on the direct integration of Eq. (8).

Usage:  python summary_numbers.py <dir with out_*.jsonl> <dir with hf_R*.jsonl and phase_scan_dop853.jsonl>
"""
import json
import os
import sys

import numpy as np

import analyze_explicit as ae


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def main(d, raw):
    res = ae.main(d, raw, quiet=True)
    P0 = res["ref"]["Pmin"]
    a30 = res["ref"]["a3"]
    print("== validation for R = 20, a = a_P0")
    val = rows(f"{d}/out_val.jsonl") + rows(f"{d}/out_ramp.jsonl")
    ramp = [r for r in val if r.get("ramp", 0) > 0]
    Pr = np.array([r["P_abs"] for r in ramp])
    print("  switch-on, phases %s: P_abs spread %.1e (relative), dOm %s" % ([round(r["phi"], 3) for r in ramp], np.ptp(Pr) / Pr.mean(),
                                                                          ["%.1e" % r["dOm"] for r in ramp]))
    base = [r for r in val if r.get("ramp", 0) == 0 and r.get("averaged", 0) == 0 and r["phi"] == 0 and r["correct"] == 1
            and r["N"] == 512 and r["rtol"] == 1e-10 and r["periods"] == 120][0]
    for r in val:
        if r.get("ramp", 0) == 0 and r.get("averaged", 0) == 0 and r is not base:
            tag = "rtol=%g N=%d phi=%.2f corr=%d periods=%d" % (r["rtol"], r["N"], r["phi"], r["correct"], r["periods"])
            print("  sudden start, %-45s P_abs/base - 1 = %+.2e" % (tag, r["P_abs"] / base["P_abs"] - 1))
    sudden = [r for r in val if r.get("ramp", 0) == 0 and r.get("averaged", 0) == 0]
    print("  sudden starts vs switch-on: max |P/P_ramp - 1| = %.2e" % max(abs(r["P_abs"] / Pr.mean() - 1) for r in sudden))
    print("== Eq. (8) versus Eq. (78) at the same field amplitudes")
    for R in sorted(res["R"]):
        s = res["R"][R]
        if "explicit" not in s or "corrected" not in s:
            continue
        ce = {round(r["a"], 6): r for r in s["explicit"]["rows"]}
        cc = {round(r["a"], 6): r for r in s["corrected"]["rows"]}
        common = sorted(set(ce) & set(cc))
        dP = [ce[a]["P_abs"] / cc[a]["P_abs"] - 1 for a in common]
        fe, fc = s["explicit"]["fit"], s["corrected"]["fit"]
        line = "  R = %4g: %2d common points, P_exp/P_corr - 1 in [%+.2e, %+.2e]" % (R, len(common), min(dP), max(dP))
        if fe and fc:
            line += "; a_3: %.7f vs %.7f (diff %+.1e = %.2f%% of the shift)" % (fe["a3"], fc["a3"], fe["a3"] - fc["a3"],
                                                                              100 * (fe["a3"] - fc["a3"]) / (fc["a3"] - a30))
        print(line)
    print("== minimum of Eq. (8): displacement and value")
    for R in sorted(res["R"]):
        s = res["R"][R]
        if "explicit" in s and s["explicit"]["fit"]:
            f = s["explicit"]["fit"]
            pa = s["explicit"]["P_aP0"]
            print("  R = %4g: a_3 = %.5f, a_P = %.5f, (a_3 - a_3^dressed) R^2 = %+.3f, P_min = %.3e (%+.1f%%, x R^2/100 = %.2f), "
                  "P(a_P0) %s, |A3|min = %.2e" % (
                      R, f["a3"], f["aP"], (f["a3"] - a30) * R * R, f["Pmin"], 100 * (f["Pmin"] / P0 - 1), (f["Pmin"] / P0 - 1) * R * R,
                      ("%+.0f%%" % (100 * (pa / P0 - 1))) if pa else "-", f["absA3min"]))
    print("  reduction with respect to the radiation without field (1.3028e-5):")
    for R in sorted(res["R"]):
        s = res["R"][R]
        if "explicit" in s and s["explicit"]["fit"]:
            print("    R = %4g: factor %.0f" % (R, 1.3028e-5 / s["explicit"]["fit"]["Pmin"]))
    print("== fine grids")
    fine = rows(f"{d}/out_fine.jsonl")
    for r in fine:
        ref = [q for q in rows(f"{d}/out_exp_R{int(r['R'])}.jsonl") if abs(q["a"] - r["a"]) < 1e-9]
        if ref:
            print("  R = %g, N = %d (k_c = %.1f): P_abs/P_abs(N=512) - 1 = %+.2e, largest mode with |k - nu| < 0.2 nu at the end: %.1e, "
                  "elsewhere above k = 6: %.1e" % (r["R"], r["N"], r["kc"], r["P_abs"] / ref[0]["P_abs"] - 1, r["amp_band"] or 0,
                                                    r["amp_rest"] or 0))
    print("== checks for R = 5, a = 1.2206")
    chk = rows(f"{d}/out_check.jsonl")
    ref = [q for q in rows(f"{d}/out_exp_R5.jsonl") if abs(q["a"] - 1.2206) < 1e-9]
    for r in chk:
        tag = "rtol=%g phi=%.2f ramp=%g periods=%d L=%g N=%d" % (r["rtol"], r["phi"], r["ramp"], r["periods"], r["L"], r["N"])
        print("  %-55s P_abs/P_ref - 1 = %+.2e" % (tag, r["P_abs"] / ref[0]["P_abs"] - 1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Collect the JSON lines written by run_phase_scan.py, run_hf.py and run_explicit.py into the CSV files of data/.

Usage:  python export_data.py <dir_with_jsonl> <output_dir>
  <dir_with_jsonl> must contain  phase_scan_dop853.jsonl,  hf_R20.jsonl, hf_R30.jsonl, hf_R40.jsonl, hf_R60.jsonl
  and the folder explicit_field/ with the files out_exp_R*.jsonl (Eq. (8)) and out_ctl_R*.jsonl (Eq. (78)).
"""
import json
import sys
from pathlib import Path


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)

    # dressed equation, b = 0.5, Omega = 0.8, DOP853, 120 periods (measurement over the last 60)
    rows = []
    for r in load(src / "phase_scan_dop853.jsonl"):
        h = r["harm"]
        rows.append((r["a"], r["P_abs"], h["3"]["Aout_re"], h["3"]["Aout_im"], h["3"]["absAout"],
                     h["5"]["absAout"], h["7"]["absAout"], h["3"]["P_net"], h["5"]["P_net"], h["7"]["P_net"],
                     r["hb_res"]))
    rows.sort()
    with open(out / "phase_scan_b0.5_Om0.8.csv", "w") as f:
        f.write("a,P_abs,A3out_re,A3out_im,A3out_abs,A5out_abs,A7out_abs,P3_net,P5_net,P7_net,hb_residual\n")
        for r in rows:
            f.write(",".join(f"{v:.10e}" if i else f"{v:.8f}" for i, v in enumerate(r)) + "\n")
    print("phase scan:", len(rows), "rows")

    # equation with the first finite-frequency correction, b = 0.5, Omega = 0.8
    rows = []
    for name in sorted(src.glob("hf_R*.jsonl")):
        for r in load(name):
            h = r["harm"]
            rows.append((r["R"], r["a"], r["P_abs"], h["3"]["Aout_re"], h["3"]["Aout_im"], h["5"]["absAout"],
                         r["hb_res"]))
    rows.sort()
    with open(out / "hf_correction_b0.5_Om0.8.csv", "w") as f:
        f.write("R,a,P_abs,A3out_re,A3out_im,A5out_abs,hb_residual\n")
        for r in rows:
            f.write(f"{r[0]:.1f},{r[1]:.8f}," + ",".join(f"{v:.10e}" for v in r[2:]) + "\n")
    print("finite-frequency runs:", len(rows), "rows")

    # direct integration of Eq. (8) and control computations with Eq. (78), b = 0.5, Omega = 0.8 (Section 7.2)
    rows = []
    for tag, pattern in (("Eq8", "out_exp_R*.jsonl"), ("Eq78", "out_ctl_R*.jsonl")):
        for name in sorted((src / "explicit_field").glob(pattern)):
            for r in load(name):
                h = r["harm"]
                rows.append((tag, r["R"], r["a"], r["P_abs"], r["P_abs_late"], h["3"]["Aout_re"], h["3"]["Aout_im"],
                             h["5"]["absAout"], r["dOm"], r["hb_res"]))
    rows.sort(key=lambda r: (r[0] != "Eq8", r[1], r[2]))
    with open(out / "explicit_field_b0.5_Om0.8.csv", "w") as f:
        f.write("equation,R,a,P_abs,P_abs_second_half,A3out_re,A3out_im,A5out_abs,frequency_offset,hb_residual\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:g},{r[2]:.8f}," + ",".join(f"{v:.10e}" for v in r[3:]) + "\n")
    print("direct integrations and controls:", len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

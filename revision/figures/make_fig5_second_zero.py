"""Figure fig5_second_zero.pdf: amplitude of the radiated third harmonic near the second zero of J0(2a).

Same content as the archived figure of the repository, redrawn so that the panel letters do not overlap
the tick labels and the vertical scales carry an explicit power of ten.

Input (repository files, read as data only):
  second_zero_scans_Om0.8.csv      columns b, a, A3
  ac_second_zero_vs_b_Om0.8.csv    columns b, a_c_measured, a_c_predicted_V3_V4
Usage:  python make_fig5_second_zero.py <second_zero_scans.csv> <ac_second_zero.csv> <output_dir>
"""
import csv
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.special import jn_zeros

PALETTE = ["#1f4e79", "#c0392b", "#1e8449", "#b7791f", "#6c3483", "#117a8b"]
mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "serif", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9, "axes.linewidth": 0.7,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "text.usetex": False, "mathtext.fontset": "cm",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def read(path):
    with open(path, newline="") as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def main(scans_csv, ac_csv, out_dir):
    scans, ac = read(scans_csv), read(ac_csv)
    a_zero = jn_zeros(0, 2)[1] / 2
    panels = [(0.5, 4, "(a)"), (0.25, 5, "(b)"), (0.125, 6, "(c)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), constrained_layout=True)
    for ax, (b, power, letter) in zip(axes, panels):
        rows = sorted((r for r in scans if abs(r["b"] - b) < 1e-9), key=lambda r: r["a"])
        a = [r["a"] for r in rows]
        y = [r["A3"] * 10**power for r in rows]
        a_c = next(r["a_c_measured"] for r in ac if abs(r["b"] - b) < 1e-9)
        ax.plot(a, y, "o-", color=PALETTE[0])
        ax.axvline(a_c, color=PALETTE[1], lw=0.9)
        ax.axvline(a_zero, color="0.35", lw=0.8, ls="--")
        lo, hi = min(a + [a_zero]), max(a + [a_zero])
        pad = 0.06 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(0, 1.08 * max(y))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(r"$a$")
        ax.set_ylabel(rf"$10^{{{power}}}\,|A_3|$")
        ax.set_title(rf"$b={b:g}$")
        ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")
    fig.savefig(f"{out_dir}/fig5_second_zero.pdf")
    fig.savefig(f"{out_dir}/fig5_second_zero.png", dpi=200)


if __name__ == "__main__":
    main(*sys.argv[1:4])

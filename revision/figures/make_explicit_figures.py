"""Figures of the direct integration of Eq. (8) (Section 7.2), with the file names inserted by main.tex.

  R11_conditional_sensitivity.pdf   Fig. 11  relative increase of P_abs with respect to the minimum of the dressed
                                             equation, as a function of R, for Eq. (8) and for Eq. (78)
  R14_time_dependent_field.pdf      Fig. 12  P_abs of Eq. (8) near its minimum as a function of a for several R

The script also prints the table of minima of analyze_explicit.py.

Usage (from figures/):  python make_explicit_figures.py ../data/raw/explicit_field ../data/raw <output_dir>
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import analyze_explicit as ae  # noqa: E402

PALETTE = ["#1f4e79", "#c0392b", "#1e8449", "#b7791f", "#6c3483", "#117a8b"]
mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "serif", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9, "axes.linewidth": 0.7,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "legend.fontsize": 8, "legend.frameon": False,
    "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "text.usetex": False, "mathtext.fontset": "cm",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
FIGSIZE = (4.4, 3.2)


def collect(res):
    P0 = res["ref"]["Pmin"]
    tab = {}
    for R, sets in res["R"].items():
        for name, rec in sets.items():
            m = rec["fit"]
            tab.setdefault(name, []).append((R, (rec["P_aP0"] / P0 - 1) if rec["P_aP0"] else np.nan,
                                             (m["Pmin"] / P0 - 1) if m else np.nan,
                                             m["aP"] if m else np.nan, m["a3"] if m else np.nan))
    return {k: np.array(sorted(v)) for k, v in tab.items()}


def fig_sensitivity(res, out):
    tab = collect(res)
    fig, (overview, limit) = plt.subplots(1, 2, figsize=(7.3, 3.3))
    series = ((1, "o", PALETTE[0], "-"), (2, "s", PALETTE[1], "--"))
    for ax, max_x, max_y in ((overview, 54, 2e4), (limit, 2.65, 47)):
        x = np.linspace(0, min(max_x, 1e3 / 7**2), 450)
        rinv2 = x / 1e3
        for column, marker, color, linestyle in series:
            theory = 100 * 11.5 * rinv2
            if column == 1:
                theory = theory + 100 * 6.5e4 * rinv2**2
            ax.plot(x, theory, linestyle, color=color, lw=1.05)
            for name, size, facecolor in (("corrected", 6.2, "none"), ("explicit", 3.2, color)):
                values = tab.get(name)
                if values is None:
                    continue
                xs = 1e3 * values[:, 0]**-2
                keep = (values[:, 0] >= 4.4) & (xs <= max_x) & np.isfinite(values[:, column])
                ax.plot(xs[keep], 100 * values[keep, column], linestyle="none",
                        marker=marker, ms=size, mfc=facecolor, mec=color, mew=0.85)
        ax.set_xlim(0, max_x)
        ax.set_ylim(0.25 if ax is overview else -1.6, max_y)
        ax.set_xlabel(r"$10^3 R^{-2}$")
    overview.set_yscale("log")
    overview.set_title("(a) Frequency range", loc="left")
    overview.set_ylabel(r"relative excess radiation (%)")
    overview.axvspan(0, 2.65, color="0.95", zorder=0)
    limit.set_title("(b) High-frequency limit", loc="left")
    limit.plot(0, 0, "D", color="0.18", ms=4, zorder=5, clip_on=False)
    limit.annotate(r"$R=\infty$", xy=(0, 0), xytext=(7, 17), textcoords="offset points",
                   fontsize=8)
    legend = [
        Line2D([], [], color=PALETTE[0], marker="o", label=r"Fixed $a_P$"),
        Line2D([], [], color=PALETTE[1], linestyle="--", marker="s", label=r"Adjusted $a$"),
        Line2D([], [], color="0.2", linestyle="none", marker="o", label="Time-dependent"),
        Line2D([], [], color="0.2", linestyle="none", marker="o", mfc="none", label="Effective"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f"{out}/R11_conditional_sensitivity.pdf"); fig.savefig(f"{out}/R11_conditional_sensitivity.png")
    plt.close(fig)


def fig_power(res, raw, out, Rs=(4.4, 5, 6, 8, 10, 20)):
    """P_abs of Eq. (8) near its minimum for several R (markers and cubic fits), and the dressed equation (dashed)."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ref = ae.load(f"{raw}/phase_scan_dop853.jsonl")
    a, P, _, _ = ae.arrays(ref)
    k = (a > 1.2499) & (a < 1.2579)
    ax.semilogy(a[k], 1e9 * P[k], "--", lw=0.9, color="k", zorder=1)
    ax.text(1.2556, 0.93, r"$\infty$", ha="left", va="top", fontsize=9, color="k")
    cols = [PALETTE[i % len(PALETTE)] for i in range(len(Rs))]
    for R, col in zip(Rs, cols):
        sets = res["R"].get(R, {})
        if "explicit" not in sets:
            continue
        ae_, Pe, _, _ = ae.arrays(sets["explicit"]["rows"])
        sel = np.abs(ae_ - ae.AP0) > 2e-7
        ae_, Pe = ae_[sel], Pe[sel]
        x0 = ae_.mean()
        c = np.polyfit(ae_ - x0, Pe, 3)
        t = np.linspace(ae_.min(), ae_.max(), 300)
        ax.semilogy(t, 1e9 * np.polyval(c, t - x0), "-", lw=0.8, color=col, zorder=2)
        ax.semilogy(ae_, 1e9 * Pe, "o", ms=2.8, color=col, zorder=3)
        f = sets["explicit"]["fit"]
        dx, fy = {20: (-0.0021, 0.97)}.get(R, (0.0, 0.86))
        ax.text(f["aP"] + dx, 1e9 * f["Pmin"] * fy, "%g" % R, ha="center", va="top", fontsize=8, color=col)
    ax.set_xlabel("$a$")
    ax.set_ylabel(r"$10^{9}\,\mathscr{P}_{\rm abs}$")
    ax.set_ylim(0.7, 120)
    ax.set_yticks([1, 3, 10, 30, 100]); ax.set_yticklabels(["1", "3", "10", "30", "100"])
    ax.set_xlim(1.198, 1.259)
    fig.tight_layout()
    fig.savefig(f"{out}/R14_time_dependent_field.pdf"); fig.savefig(f"{out}/R14_time_dependent_field.png")
    plt.close(fig)


if __name__ == "__main__":
    d, raw, out = sys.argv[1], sys.argv[2], sys.argv[3]
    res = ae.main(d, raw)
    fig_sensitivity(res, out)
    fig_power(res, raw, out)

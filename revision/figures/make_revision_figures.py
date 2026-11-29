"""Figures added in the revision (file names as inserted by main.tex):

  R13_complex_closeup.pdf             Fig. 4   complex amplitude of the outgoing third harmonic near a_3
  R13_total_power_minimum.pdf         Fig. 5   fraction of the energy radiated per period near its minimum
  R12_power_at_predicted_setting.pdf  Fig. 9   the same quantity at the predicted field amplitude a_est

Fig. 11 (R11_conditional_sensitivity.pdf), which also contains the results of Eq. (8), is drawn by
make_explicit_figures.py.  This script prints the values of Eq. (78) shown in it.

Input: phase_scan_b0.5_Om0.8.csv and hf_correction_b0.5_Om0.8.csv (written by export_data.py).
The script also prints a_3, a_P and the numbers quoted in Sections 4.2, 5.7 and 7.1.

Usage:  python make_revision_figures.py <data_dir> <output_dir>
"""
import sys
import numpy as np
from scipy import optimize
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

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
A_EST = 1.25231082          # linearized first-order estimate, Eq. (shift)
FIGSIZE = (4.4, 3.2)


def cubic_minima(d):
    """Cubic least-squares fits on the 11 equally spaced amplitudes 1.2535, ..., 1.2545."""
    k = np.round((d["a"] - 1.2535) / 1e-4, 6)
    grid = (np.abs(k - np.round(k)) < 1e-6) & (d["a"] > 1.25349) & (d["a"] < 1.25451)
    x = d["a"][grid] - 1.254
    cr = np.polyfit(x, d["A3out_re"][grid], 3); ci = np.polyfit(x, d["A3out_im"][grid], 3)
    cp = np.polyfit(x, d["P_abs"][grid], 3)
    o3 = optimize.minimize_scalar(lambda t: np.hypot(np.polyval(cr, t), np.polyval(ci, t)),
                                  bounds=(-5e-4, 5e-4), method="bounded", options=dict(xatol=1e-13))
    oP = optimize.minimize_scalar(lambda t: np.polyval(cp, t), bounds=(-5e-4, 5e-4), method="bounded",
                                  options=dict(xatol=1e-13))
    return dict(a3=1.254 + o3.x, aP=1.254 + oP.x, Pmin=oP.fun, cr=cr, ci=ci, cp=cp, grid=grid)


def fig_complex(d, fit, out):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    near = np.abs(d["a"] - fit["a3"]) < 1.2e-6
    t = np.linspace(-1.25e-6, 1.25e-6, 200) + fit["a3"] - 1.254
    ax.plot(1e9 * np.polyval(fit["cr"], t), 1e9 * np.polyval(fit["ci"], t), "-", lw=0.8, color=PALETTE[1], zorder=1)
    ax.plot(1e9 * d["A3out_re"][near], 1e9 * d["A3out_im"][near], "o", color=PALETTE[0], zorder=3)
    j = int(np.argmin(np.abs(d["a"] - fit["a3"])))
    ax.plot([1e9 * d["A3out_re"][j]], [1e9 * d["A3out_im"][j]], "s", ms=5, mfc="none", mec=PALETTE[2], mew=1.2, zorder=4)
    ax.plot([0], [0], "x", color="k", ms=6, mew=1.0, zorder=5)
    for i in np.nonzero(near)[0]:
        if i == j:
            continue
        da = (d["a"][i] - fit["a3"]) * 1e6
        ax.annotate(f"${da:+.1f}$", (1e9 * d["A3out_re"][i], 1e9 * d["A3out_im"][i]),
                    textcoords="offset points", xytext=(7, -3), fontsize=7)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"$10^{9}\,{\rm Re}\,\mathcal{A}_3^{\rm out}$")
    ax.set_ylabel(r"$10^{9}\,{\rm Im}\,\mathcal{A}_3^{\rm out}$")
    ax.text(0.04, 0.95, r"labels: $10^{6}(a-a_3)$", transform=ax.transAxes, fontsize=7, va="top")
    fig.tight_layout(); fig.savefig(f"{out}/R13_complex_closeup.pdf"); fig.savefig(f"{out}/R13_complex_closeup.png")
    plt.close(fig)


def fig_power_min(d, fit, out):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sel = (d["a"] > 1.25349) & (d["a"] < 1.25451)
    t = np.linspace(1.2535, 1.2545, 300)
    ax.plot(t, 1e10 * np.polyval(fit["cp"], t - 1.254), "-", lw=0.8, color=PALETTE[1])
    ax.plot(d["a"][sel], 1e10 * d["P_abs"][sel], "o", color=PALETTE[0])
    ax.axvline(fit["a3"], color=PALETTE[2], ls="--", lw=0.8); ax.axvline(fit["aP"], color=PALETTE[3], ls="-.", lw=0.8)
    y1 = ax.get_ylim()[1]
    ax.text(fit["a3"] - 1.2e-5, y1, "$a_3$", ha="right", va="top", fontsize=8, color=PALETTE[2])
    ax.text(fit["aP"] + 1.2e-5, y1, "$a_P$", ha="left", va="top", fontsize=8, color=PALETTE[3])
    ax.set_xlabel("$a$"); ax.set_ylabel(r"$10^{10}\,\mathscr{P}_{\rm abs}$")
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.set_xticks([1.2535, 1.2540, 1.2545])
    fig.tight_layout(); fig.savefig(f"{out}/R13_total_power_minimum.pdf"); fig.savefig(f"{out}/R13_total_power_minimum.png")
    plt.close(fig)


def fig_setting(d, fit, out):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sel = (d["a"] > 1.2514) & (d["a"] < 1.2561) & (np.abs(d["a"] - fit["a3"]) > 2e-6)
    a, P = d["a"][sel], d["P_abs"][sel]
    c = np.polyfit(a - 1.2538, P, 6)
    t = np.linspace(a.min(), a.max(), 400)
    ax.plot(t, 1e9 * np.polyval(c, t - 1.2538), "-", lw=0.8, color=PALETTE[1])
    ax.plot(a, 1e9 * P, "o", color=PALETTE[0])
    j = int(np.argmin(np.abs(d["a"] - A_EST)))
    Pest = d["P_abs"][j]
    ax.axvline(A_EST, color=PALETTE[2], ls="--", lw=0.8); ax.axvline(fit["aP"], color=PALETTE[3], ls="-.", lw=0.8)
    ax.axhline(1e9 * fit["Pmin"], color="gray", ls=":", lw=0.7); ax.axhline(1e9 * Pest, color="gray", ls=":", lw=0.7)
    y1 = ax.get_ylim()[1]
    ax.text(A_EST + 4e-5, y1, r"$a_{\rm est}$", ha="left", va="top", fontsize=8, color=PALETTE[2])
    ax.text(fit["aP"] + 4e-5, y1, "$a_P$", ha="left", va="top", fontsize=8, color=PALETTE[3])
    ax.annotate("", xy=(1.2555, 1e9 * Pest), xytext=(1.2555, 1e9 * fit["Pmin"]),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="k"))
    ax.text(1.25553, 1e9 * 0.5 * (Pest + fit["Pmin"]), f"{100*(Pest/fit['Pmin']-1):.0f}%", fontsize=8, va="center", ha="left")
    ax.set_xlabel("$a$"); ax.set_ylabel(r"$10^{9}\,\mathscr{P}_{\rm abs}$")
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.set_xticks([1.252, 1.253, 1.254, 1.255, 1.256])
    fig.tight_layout(); fig.savefig(f"{out}/R12_power_at_predicted_setting.pdf"); fig.savefig(f"{out}/R12_power_at_predicted_setting.png")
    plt.close(fig)
    return Pest


def sensitivity_numbers(h, fit):
    """Relative increases of P_abs for Eq. (78), at a = a_P and at the displaced minimum (Section 7.1, Fig. 11)."""
    Pmin0, aP0 = fit["Pmin"], fit["aP"]
    fixed, adjusted = [], []
    for R in np.unique(h["R"]):
        s = h["R"] == R
        a, P = h["a"][s], h["P_abs"][s]
        j = np.nonzero(np.abs(a - aP0) < 2e-7)[0]
        if j.size:
            fixed.append((R, P[j[0]] / Pmin0 - 1))
        scan = np.abs(a - aP0) > 2e-7
        if np.count_nonzero(scan) >= 5:
            c = np.polyfit(a[scan] - a[scan].mean(), P[scan], 3)
            o = optimize.minimize_scalar(lambda t: np.polyval(c, t), bounds=(a[scan].min() - a[scan].mean(), a[scan].max() - a[scan].mean()),
                                         method="bounded", options=dict(xatol=1e-13))
            adjusted.append((R, o.fun / Pmin0 - 1, a[scan].mean() + o.x))
    return np.array(fixed), np.array(adjusted)


def main(data, out):
    d = np.genfromtxt(f"{data}/phase_scan_b0.5_Om0.8.csv", delimiter=",", names=True)
    h = np.genfromtxt(f"{data}/hf_correction_b0.5_Om0.8.csv", delimiter=",", names=True)
    fit = cubic_minima(d)
    print("a3 = %.8f  aP = %.8f  Pmin = %.6e" % (fit["a3"], fit["aP"], fit["Pmin"]))
    fig_complex(d, fit, out)
    fig_power_min(d, fit, out)
    Pest = fig_setting(d, fit, out)
    print("P_abs(a_est) = %.5e, %.1f%% above the minimum" % (Pest, 100 * (Pest / fit["Pmin"] - 1)))
    fixed, adjusted = sensitivity_numbers(h, fit)
    for R, v in fixed:
        print("  fixed a_P:  R = %2.0f  increase %.2f%%   formula %.2f%%" % (R, 100 * v, 100 * (6.5e4 / R ** 4 + 11.5 / R ** 2)))
    for R, v, am in adjusted:
        print("  adjusted:   R = %2.0f  increase %.2f%%  (11.5/R^2 = %.2f%%)  a_P(R) = %.6f  shift*R^2 = %+.4f" % (R, 100 * v, 1150 / R ** 2, am, (am - fit["aP"]) * R * R))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Fig. 1 (revised): the nonlinear term of the dressed GSL equation.

Same content and style as the original figure of the repository, except panel (c), which now
shows one period of the potential with the horizontal axis in units of pi (comment 14 of Reviewer 3).
Self-contained: only NumPy, SciPy and Matplotlib are needed.

Usage:  python make_fig1_dressed_nonlinearity.py [output_dir]
"""
import sys
import numpy as np
from scipy import optimize, special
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


def panel(ax, label, x=-0.16, y=1.05):
    ax.text(x, y, f"({label})", transform=ax.transAxes, fontweight="bold", fontsize=9)


def fourier_coefficients(b, n=4096, tol=1e-15):
    """Sine coefficients c_m(b) of F_b(u) = sin u / sqrt(1 + b^2 (1 - cos u)), truncated at tol."""
    u = 2 * np.pi * np.arange(n) / n
    f = np.sin(u) / np.sqrt(1 + b * b * (1 - np.cos(u)))
    c = (-2 * np.fft.rfft(f).imag / n)[1:]
    keep = np.nonzero(np.abs(c) > tol * np.max(np.abs(c)))[0]
    return c[: keep[-1] + 1]


def mass2(a, b, at=0.0):
    c = fourier_coefficients(b); m = np.arange(1, c.size + 1)
    return float(np.sum(m * c * special.j0(m * a) * np.cos(m * at)))


def first_zero_mass2(b, at=0.0):
    """First zero in a of F'_{b,a}(at): a_*(b) for at = 0, a_**(b) for at = pi."""
    aa = np.linspace(0.5, 4.0, 701)
    v = np.array([mass2(x, b, at) for x in aa])
    i = np.nonzero(v[:-1] * v[1:] < 0)[0][0]
    return optimize.brentq(lambda x: mass2(x, b, at), aa[i], aa[i + 1], xtol=1e-12)


def potential(u, a, b):
    """G_{b,a}(u) - G_{b,a}(0) = sum_m (c_m J_0(m a) / m) (1 - cos m u)."""
    c = fourier_coefficients(b); m = np.arange(1, c.size + 1)
    d = c * special.j0(m * a) / m
    return (1 - np.cos(np.outer(u, m))) @ d


def main(out="."):
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))

    # (a) squared mass
    a = np.linspace(0, 10, 801)
    for b in [0.5, 1.0, 2.5]:
        c = fourier_coefficients(b); m = np.arange(1, c.size + 1)
        ax[0, 0].plot(a, [np.sum(m * c * special.j0(m * x)) for x in a], label=f"$b$ = {b}")
    ax[0, 0].plot(a, special.j0(a), "k--", lw=0.7, label="$b\\to0$: $J_0(a)$")
    ax[0, 0].axhline(0, color="gray", lw=0.5)
    ax[0, 0].set_xlabel("$a$"); ax[0, 0].set_ylabel("$m_{\\rm eff}^2$"); ax[0, 0].legend()
    panel(ax[0, 0], "a")

    # (b) regimes of the homogeneous equilibria
    bb = np.linspace(0.05, 3.0, 296); aa = np.linspace(0, 9, 1801)
    reg = np.zeros((bb.size, aa.size))
    both_positive = 0
    for i, b in enumerate(bb):
        c = fourier_coefficients(b); m = np.arange(1, c.size + 1)
        bessel = special.j0(np.outer(aa, m))
        k0 = bessel @ (m * c)                      # F'_{b,a}(0)
        kp = bessel @ (m * c * (-1.0) ** m)        # F'_{b,a}(pi)
        reg[i] = np.where((k0 > 0) & (kp < 0), 0, np.where((k0 < 0) & (kp < 0), 1, 2))
        both_positive += int(np.count_nonzero((k0 > 0) & (kp > 0)))
    print("grid points with both derivatives positive:", both_positive)
    ax[0, 1].pcolormesh(aa, bb, reg, cmap=mpl.colors.ListedColormap(["#dbe6f2", "#f5dcdc", "#dcf0dc"]),
                        vmin=-0.5, vmax=2.5, shading="nearest", rasterized=True)
    for z in special.jn_zeros(0, 3):
        ax[0, 1].axvline(z, color="k", ls=":", lw=0.6)
    ax[0, 1].set_xlabel("$a$"); ax[0, 1].set_ylabel("$b$")
    ax[0, 1].text(1.0, 2.6, "I", fontsize=9); ax[0, 1].text(3.6, 2.6, "III", fontsize=9)
    ax[0, 1].text(2.59, 2.6, "II", fontsize=8, ha="center")
    panel(ax[0, 1], "b")

    # (c) potential over one period, horizontal axis in units of pi
    b = 1.0
    a1 = first_zero_mass2(b); a2 = first_zero_mass2(b, at=np.pi)
    u = np.linspace(0, 2 * np.pi, 601)
    for x, lab in [(0.0, "$a$ = 0"), (1.5, "$a$ = 1.5 (I)"),
                   (0.5 * (a1 + a2), f"$a$ = {0.5*(a1+a2):.2f} (II)"), (3.2, "$a$ = 3.2 (III)")]:
        ax[1, 0].plot(u, potential(u, x, b), label=lab)
    ax[1, 0].set_xlim(0, 2 * np.pi)
    ax[1, 0].set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax[1, 0].set_xticklabels(["$0$", "$\\pi/2$", "$\\pi$", "$3\\pi/2$", "$2\\pi$"])
    ax[1, 0].set_xlabel("$u$"); ax[1, 0].set_ylabel("$G_{b,a}(u)-G_{b,a}(0)$")
    ax[1, 0].set_ylim(-0.6, 2.45)
    ax[1, 0].legend(loc="upper center", ncol=2, columnspacing=1.2, handlelength=1.6)
    panel(ax[1, 0], "c")

    # (d) Fourier coefficients
    m = np.arange(1, 7)
    for b in [0.25, 0.5, 1.0]:
        c = fourier_coefficients(b)
        ax[1, 1].semilogy(m, np.abs(c[:6]), "o-", label=f"$b$ = {b}")
    ax[1, 1].set_xlabel("$m$"); ax[1, 1].set_ylabel("$|c_m(b)|$"); ax[1, 1].legend()
    panel(ax[1, 1], "d")

    fig.tight_layout()
    fig.savefig(f"{out}/fig1_dressed_nonlinearity.pdf")
    fig.savefig(f"{out}/fig1_dressed_nonlinearity.png")
    print("a_* = %.6f, a_** = %.6f, regime II midpoint %.4f" % (a1, a2, 0.5 * (a1 + a2)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")

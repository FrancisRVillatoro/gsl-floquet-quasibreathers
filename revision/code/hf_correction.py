"""First correction for a finite frequency of the field (Section 7.1 and Appendix A).

The correction of the nonlinear term is nu^(-2) Q_{b,a}(u), with Q_{b,a}(u) = (1/2) d/du <H^2>_theta, where H is
the zero-mean primitive in theta of F_b(u + a sin theta) - F_{b,a}(u).  The function gammas(b, a) returns its
sine coefficients gamma_m, so that the coefficients of the nonlinear term become d_m + (b/R)^2 gamma_m with
R = omega_HF / omega_pl.

Run as a script, it prints
  * S(a_0), the narrow-miniband coefficient -S(a_0)/J_1(2 a_0) and the check gamma_2 -> -S(a)/2 for b -> 0,
  * gamma_1..gamma_4 for b = 0.5 and a = 1.25 with two resolutions,
  * the first-order displacement of the minimum, delta a = coefficient / R^2, for b = 0.125, 0.25 and 0.5.

Usage:  python hf_correction.py
"""
import numpy as np
from scipy import optimize, special

R3, R4 = -1.372250710228625, -7.289360629559436      # measured response ratios K_3/K_2 and K_4/K_2 at Omega = 0.8


def Fb(v, b):
    return np.sin(v) / np.sqrt(1 + b * b * (1 - np.cos(v))) if b > 0 else np.sin(v)


def gammas(b, a, nu=256, nth=256, mmax=12):
    """Sine coefficients gamma_1..gamma_mmax of Q_{b,a}(u), on a grid of nu values of u and nth of theta."""
    u = 2 * np.pi * np.arange(nu) / nu
    th = 2 * np.pi * np.arange(nth) / nth
    f = Fb(u[:, None] + a * np.sin(th)[None, :], b)
    ft = f - f.mean(axis=1, keepdims=True)
    k = np.fft.fftfreq(nth, d=1.0 / nth)                  # integer harmonics in theta
    fh = np.fft.fft(ft, axis=1)
    Hh = np.zeros_like(fh)
    nz = k != 0
    Hh[:, nz] = fh[:, nz] / (1j * k[nz])                   # zero-mean primitive in theta
    H = np.real(np.fft.ifft(Hh, axis=1))
    H2 = np.mean(H * H, axis=1)                            # <H^2>(u)
    ku = np.fft.fftfreq(nu, d=1.0 / nu)
    Q = np.real(np.fft.ifft(1j * ku * np.fft.fft(H2))) / 2.0
    return (-2 * np.fft.rfft(Q).imag / nu)[1:mmax + 1]


def cm(b, n=4096):
    u = 2 * np.pi * np.arange(n) / n
    return (-2 * np.fft.rfft(Fb(u, b)).imag / n)[1:60]


def S(a, terms=60):
    j = np.arange(terms)
    return (2 * np.sum(special.jv(2 * j + 1, a) ** 2 / (2 * j + 1) ** 2)
            - 2 * np.sum(special.jv(2 * j[1:], a) ** 2 / (2 * j[1:]) ** 2))


def main():
    a0 = special.jn_zeros(0, 1)[0] / 2
    print("S(a0) = %.10f   J1(2 a0) = %.6f   -S/J1 = %.5f" % (S(a0), special.j1(2 * a0), -S(a0) / special.j1(2 * a0)))
    print("b = 1e-3: gamma_2 = %.8f   -S(a0)/2 = %.8f" % (gammas(1e-3, a0)[1], -S(a0) / 2))
    print("b = 0.5, a = 1.25: gamma_1..4 =", np.round(gammas(0.5, 1.25)[:4], 8), "(256 x 256 grid)")
    print("                                ", np.round(gammas(0.5, 1.25, 512, 512)[:4], 8), "(512 x 512 grid)")
    for b in (0.125, 0.25, 0.5):
        c = cm(b)

        def f0(a):  # first-order condition for the dressed equation, terms m = 2, 3, 4
            return c[1] * special.j0(2 * a) + c[2] * special.j0(3 * a) * R3 + c[3] * special.j0(4 * a) * R4

        root = optimize.brentq(f0, a0 - 0.08, a0 + 0.08)
        h = 1e-5
        slope = (f0(root + h) - f0(root - h)) / (2 * h)
        g = gammas(b, root)
        coefficient = -b * b * (g[1] + g[2] * R3 + g[3] * R4) / slope
        print(f"b = {b}: root a = {root:.6f}; displacement of the minimum = {coefficient:+.4f} / R^2")


if __name__ == "__main__":
    main()

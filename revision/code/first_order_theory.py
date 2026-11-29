"""Predictions of the first-order theory (Sections 5.4 to 5.6, Tables 6 and 7).

Amplitude of the third harmonic: leading term |rho| K_2 and complete first-order expression
|r_2 K_2 + r_3 K_3 + r_4 K_4| with the exact coefficients r_m of the dressed equation.
Position of the minimum near the first two zeros of J_0(2a): linearized estimate a_est and root a_root of the
first-order condition with the terms m = 2, 3, 4.

Inputs taken from the paper: the response K_2(0.6) = 0.05492 of Eq. (68), the measured ratios K_3/K_2 and
K_4/K_2 of Eq. (69), the measured amplitudes of Table 6 and the measured positions of Table 7.

Usage:  python first_order_theory.py
"""
import numpy as np
from scipy import optimize, special

K2 = 0.05492
R3, R4 = -1.372250710228625, -7.289360629559436
MEASURED_AMPLITUDE = [(0.125, 0.6, 1.51799686796741e-4), (0.25, 0.6, 5.393109395388162e-4),
                      (0.125, 1.0, 6.201518775655932e-5), (0.5, 0.6, 1.456034755624951e-3)]
MEASURED_POSITION = {1: {0.125: 1.205441294257478, 0.25: 1.214784815242842, 0.5: 1.253463280442309},
                     2: {0.125: 2.758793528966953, 0.25: 2.754405709095542, 0.5: 2.728471310177899}}
A3_PHASE_RESOLVED = 1.25377335


def cm(b, n=4096):
    u = 2 * np.pi * np.arange(n) / n
    f = np.sin(u) / np.sqrt(1 + b * b * (1 - np.cos(u)))
    return (-2 * np.fft.rfft(f).imag / n)[1:60]


def amplitudes():
    print("Amplitude of the third harmonic (Table 6)")
    print("   b     a     rho       r_2      leading     first order  measured    errors (%)")
    for b, a, measured in MEASURED_AMPLITUDE:
        c = cm(b)
        m = np.arange(1, len(c) + 1)
        d = c * special.j0(m * a)
        kappa = np.sum(m * d)
        rho, r = d[1] / d[0], d / kappa
        leading = abs(rho) * K2
        first = abs(r[1] + r[2] * R3 + r[3] * R4) * K2
        print(f" {b:5.3f}  {a:3.1f}  {rho:.5f}  {r[1]:.5f}  {leading:.3e}  {first:.3e}  {measured:.3e}"
              f"  {100 * (leading / measured - 1):+5.1f} {100 * (first / measured - 1):+5.1f}"
              f"   error/r_2 = {(first / measured - 1) / r[1]:.1f}")


def positions():
    zeros = special.jn_zeros(0, 2) / 2
    for zero in (1, 2):
        a0 = zeros[zero - 1]
        sign3 = 1.0 if zero == 1 else -1.0          # about the vacuum pi the terms with odd m change sign
        lead = sign3 * (3 / 16) * special.j0(3 * a0) / special.j1(2 * a0) * R3
        print(f"\nPosition of the minimum near a_0 = {a0:.7f} (Table 7); leading displacement {lead:+.4f} b^2")
        print("   b      measured   a_est      a_root     errors in % of the measured displacement")
        for b in (0.125, 0.25, 0.5):
            c = cm(b)
            a_est = a0 + (sign3 * c[2] * special.j0(3 * a0) * R3 + c[3] * special.j0(4 * a0) * R4) / (
                2 * c[1] * special.j1(2 * a0))

            def condition(a):
                return c[1] * special.j0(2 * a) + sign3 * c[2] * special.j0(3 * a) * R3 + c[3] * special.j0(4 * a) * R4

            a_root = optimize.brentq(condition, a0 - 0.08, a0 + 0.08)
            measured = MEASURED_POSITION[zero][b]
            shift = measured - a0
            line = (f" {b:5.3f}   {measured:.5f}   {a_est:.5f}   {a_root:.5f}   "
                    f"{100 * abs(a_est - measured) / abs(shift):5.2f}  {100 * abs(a_root - measured) / abs(shift):5.2f}")
            if zero == 1 and b == 0.5:
                s3 = A3_PHASE_RESOLVED - a0
                line += (f"   (with respect to a_3: {100 * abs(a_est - A3_PHASE_RESOLVED) / s3:.2f}"
                         f"  {100 * abs(a_root - A3_PHASE_RESOLVED) / s3:.2f})")
            print(line)


if __name__ == "__main__":
    amplitudes()
    positions()

"""Homogeneous equilibria of the dressed equation on a grid of the plane (b, a) (Section 2.4).

On a grid of 60 x 451 values with 0.05 <= b <= 3 and 0 <= a <= 9 the script computes the signs of
F'_{b,a}(0) and F'_{b,a}(pi), counts the minima of the potential in one period and checks that
  * the case in which both derivatives are positive does not occur,
  * the potential has one minimum per period when the two signs are different (regimes I and III) and two when
    both derivatives are negative (regime II).
It also prints a_*(b), a_**(b) and the width of the first interval of regime II for b = 0.5 and b = 1.

Usage:  python regimes.py
"""
import numpy as np
from scipy import optimize, special


def coefficients(b, n=4096, tol=1e-15):
    u = 2 * np.pi * np.arange(n) / n
    f = np.sin(u) / np.sqrt(1 + b * b * (1 - np.cos(u)))
    c = (-2 * np.fft.rfft(f).imag / n)[1:]
    keep = np.nonzero(np.abs(c) > tol * np.max(np.abs(c)))[0]
    return c[: keep[-1] + 1]


def derivative(a, b, at):
    c = coefficients(b)
    m = np.arange(1, len(c) + 1)
    return float(np.sum(m * c * special.j0(m * a) * np.cos(m * at)))


def first_zero(b, at, start=0.5):
    grid = np.linspace(start, start + 3.5, 701)
    v = np.array([derivative(x, b, at) for x in grid])
    i = np.nonzero(v[:-1] * v[1:] < 0)[0][0]
    return optimize.brentq(lambda x: derivative(x, b, at), grid[i], grid[i + 1], xtol=1e-13)


def main():
    u = np.linspace(0, 2 * np.pi, 4001)[:-1]
    count = {"I": 0, "II": 0, "III": 0, "both positive": 0}
    anomalies = 0
    for b in np.linspace(0.05, 3.0, 60):
        c = coefficients(b)
        m = np.arange(1, len(c) + 1)
        sines, cosines = np.sin(np.outer(u, m)), np.cos(np.outer(u, m))
        for a in np.linspace(0, 9, 451):
            d = c * special.j0(m * a)
            f, fp = sines @ d, cosines @ (m * d)
            k0, kpi = fp[0], float(np.cos(m * np.pi) @ (m * d))
            sign = np.sign(f)
            crossings = np.nonzero(sign[:-1] * sign[1:] < 0)[0]
            minima = int(np.sum(fp[crossings] > 0)) + (1 if k0 > 0 else 0)       # u = 0 is always an equilibrium
            if abs(f[2000]) < 1e-12 and kpi > 0 and not np.any(np.abs(crossings - 2000) <= 1):
                minima += 1                                                      # u = pi is a grid point
            if k0 > 0 and kpi > 0:
                count["both positive"] += 1
                continue
            regime = "I" if k0 > 0 else ("III" if kpi > 0 else "II")
            count[regime] += 1
            if minima != (2 if regime == "II" else 1):
                anomalies += 1
    print("grid points in each case:", count)
    print("grid points whose number of minima differs from the expected one:", anomalies)
    for b in (0.5, 1.0):
        a1 = first_zero(b, 0.0)
        a2 = first_zero(b, np.pi, start=a1)
        print(f"b = {b}: a_* = {a1:.4f}, a_** = {a2:.4f}, width = {a2 - a1:.3f}")


if __name__ == "__main__":
    main()

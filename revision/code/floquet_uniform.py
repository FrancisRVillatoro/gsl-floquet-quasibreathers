"""Linear stability of the uniform oscillation driven by the field in Eq. (8).

Small perturbations exp(i q x) y(t) of the uniform state u_0(t) obey the Hill equation
    y'' + [q^2 + F_b'(A(t))] y = 0,     A(t) = a sin(nu t) + u_0(t),
whose coefficient has period pi/nu.  For each q the monodromy matrix over one period is computed with the
classical fourth-order Runge-Kutta method (vectorized over q), and the Floquet exponent is
lambda(q) = ln max|mu| / (pi/nu).  The parametric resonances lie near the wavenumbers at which the frequency
of the linear waves, (q^2 + kappa)^(1/2), is a multiple of nu.

The script also gives the effective mass of the linear waves, kappa_eff = (arg mu / (pi/nu))^2 at q = 0,
to be compared with the coefficient kappa of the corrected averaged equation (78), and the coefficient m_1
of cos(2 theta) in F_b'(a sin theta), for which the Mathieu equation gives the growth rate m_1/(4 nu).
These are the numbers quoted at the end of Section 7.2, for b = 0.5 and a = a_P.

Usage:  python floquet_uniform.py          (about 30 s)
"""
import numpy as np

import run_explicit as rx
import sim
from hf_correction import gammas


def monodromy(q, a, b, nu, nsteps=4000):
    s, *_ = rx.uniform_drive(a, b, nu)
    kk = np.arange(1, len(s) + 1)
    nz = np.nonzero(s)[0]
    Tp = np.pi / nu
    h = Tp / nsteps

    def coef(t):
        A = np.dot(s[nz], np.sin(kk[nz] * nu * t))
        return rx.dFb(A, b)

    q2 = q ** 2
    # columns: solutions with (y, y') = (1, 0) and (0, 1)
    Y = np.zeros((2, 2, q.size))
    Y[0, 0] = 1.0
    Y[1, 1] = 1.0
    t = 0.0

    def f(t, Y, c):
        return np.array([Y[1], -(q2 + c) * Y[0]])

    for n in range(nsteps):
        c1 = coef(t)
        c2 = coef(t + 0.5 * h)
        c4 = coef(t + h)
        k1 = f(t, Y, c1)
        k2 = f(t, Y + 0.5 * h * k1, c2)
        k3 = f(t, Y + 0.5 * h * k2, c2)
        k4 = f(t, Y + h * k3, c4)
        Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return Y, Tp


def growth(q, a, b, nu, nsteps=4000):
    Y, Tp = monodromy(q, a, b, nu, nsteps)
    tr = Y[0, 0] + Y[1, 1]
    det = Y[0, 0] * Y[1, 1] - Y[0, 1] * Y[1, 0]          # = 1 (Liouville)
    disc = tr ** 2 / 4 - det
    mu = np.abs(tr / 2) + np.sqrt(np.maximum(disc, 0.0))
    return np.log(np.maximum(mu, 1.0)) / Tp, tr, det


def main():
    """Numbers quoted in Section 7.2 for b = 0.5 and a = a_P: effective mass and first parametric resonance."""
    b, a = 0.5, 1.25383961
    base = sim.Dressed(a, b)
    th = 2 * np.pi * np.arange(4096) / 4096
    g = rx.dFb(a * np.sin(th), b)
    m1 = 2 * np.mean(g * np.cos(2 * th))
    print("dressed kappa = %.8f   m_1 (coefficient of cos 2theta in F_b'(a sin theta)) = %.6f   m_1/4 = %.6f" % (base.kappa, m1, m1 / 4))
    print("%5s %5s %14s %10s %12s %10s %10s" % ("R", "nu", "kappa_eff-kap", "q*", "lambda_max", "lambda*nu", "width*nu"))
    for R in (4, 5, 6, 7, 8, 10, 15, 20, 30, 40, 60):
        nu = R / b
        dr = sim.Series(base.d + (b / R) ** 2 * gammas(b, a, mmax=len(base.d)))
        # effective mass from q = 0 (stable, |tr| < 2): exp(+-i w0 Tp) with cos(w0 Tp) = tr/2
        Y, Tp = monodromy(np.array([0.0]), a, b, nu, 8000)
        w0 = np.arccos(float(Y[0, 0, 0] + Y[1, 1, 0]) / 2) / Tp
        # first resonance, (q^2 + kappa)^(1/2) = nu
        qc = np.sqrt(nu ** 2 - base.kappa)
        q = qc + np.linspace(-1.0, 1.0, 2001) / nu          # the band has a width of about 0.2/nu
        lam, *_ = growth(q, a, b, nu, nsteps=int(600 * max(1, nu / 20)))
        i = int(np.argmax(lam))
        unstable = q[lam > 1e-9]
        width = unstable.max() - unstable.min() if unstable.size else 0.0
        print("%5g %5g %+14.1e %10.4f %12.4e %10.4f %10.3f" % (R, nu, w0 ** 2 - dr.kappa, q[i], lam[i], lam[i] * nu, width * nu))


if __name__ == "__main__":
    main()

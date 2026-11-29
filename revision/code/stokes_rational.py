"""Stokes constant of the inner problem in exact rational arithmetic (Section 5.2, Table 4).

The recurrence (61) is solved with Python fractions for the orders n <= n_max and the harmonics k <= k_max.
The quotient D_n of Eq. (64) is extrapolated to 1/n = 0 with the polynomial of degree `deg` in 1/n that
interpolates it at the last deg + 1 odd orders, also in rational arithmetic, and Lambda_0 = pi |D| is printed.
The sources of a general perturbation V_m are those of Appendix B, Eq. (B.2).

Usage:  python stokes_rational.py [n_max] [k_max list] [m]
        python stokes_rational.py 161 9,15,21        (a few seconds)
        python stokes_rational.py 321 9,15,21,41     (a few minutes; rows of Table 4 and other degrees)
        python stokes_rational.py 161 21 3           (constant D^(3); also m = 4, 5)
"""
from fractions import Fraction as Fr
from math import comb, factorial
import sys, time
import mpmath as mp

mp.mp.dps = 60


def C(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def T(p, k, l):
    j1, j2 = abs(k - l) // 2, (k + l) // 2
    return Fr((-1) ** j1 * C(2 * p, p - j1) - (-1) ** j2 * C(2 * p, p - j2), 4 ** p)


def Sig(r, k):
    j = (2 * r + 3 - k)
    if j < 0 or j % 2:
        return Fr(0)
    return Fr((-1) ** ((k - 1) // 2) * C(2 * r + 3, j // 2), 4 ** (r + 1))


def source_series(m, rmax):
    """sigma_j with -V_m(U) = i * sum_j sigma_j zeta^(2j+3)."""
    # polynomial N_m/i in zeta (integer coefficients), from Eq. (Nm) with the last term 4 m zeta (1+zeta^2)(1-zeta^2)^(2m-2)
    def pmul(a, b):
        out = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    out[i + j] += x * y
        return out

    def ppow(a, n):
        out = [1]
        for _ in range(n):
            out = pmul(out, a)
        return out

    A = [1, 0, 6, 0, 1]
    B = [1, 0, 1]
    Dm = [1, 0, -1]
    tot = [0] * (4 * m + 4)
    for j in range(1, m + 1, 2):
        term = pmul(ppow(B, j), ppow(A, m - j))
        for i, cf in enumerate(term):
            tot[i + j] += (-4) ** j * C(m, j) * cf
    last = pmul(B, ppow(Dm, 2 * m - 2))
    for i, cf in enumerate(last):
        tot[i + 1] += 4 * m * cf
    assert all(tot[i] == 0 for i in range(0, len(tot), 2)) and tot[1] == 0, tot[:6]
    p = [tot[3 + 2 * i] for i in range((len(tot) - 3 + 1) // 2)]  # N_m/(i zeta^3) as polynomial in z = zeta^2
    sig = []
    for n in range(rmax + 1):
        val = 0
        for i, cf in enumerate(p):
            q = n - i
            if q >= 0 and cf:
                val += cf * C(q + 2 * m - 1, 2 * m - 1)
        sig.append(-val)  # minus sign: forcing is -V_m
    return sig, tot


def late_terms(nmax, kmax, m=2):
    ks = list(range(1, kmax + 1, 2))
    r = {k: {} for k in ks}
    sig, _ = source_series(m, (nmax + 2 - 3) // 2 + 1)
    Tc = {}

    def Tq(p, k, l):
        key = (p, k, l)
        if key not in Tc:
            Tc[key] = T(p, k, l)
        return Tc[key]

    def get(k, n):
        return r[k].get(n, Fr(0)) if n >= 1 else Fr(0)

    def src(k, n):
        if n < 3:
            return Fr(0)
        j = (n - 3) // 2
        return sig[j] * Sig(j, k)

    for n in range(1, nmax + 1, 2):
        for k in ks:
            if k == 1:
                continue
            s = -(n - 1) * (n - 2) * get(k, n - 2)
            for p in range(1, (n - 1) // 2 + 1):
                for l in ks:
                    if l > n - 2 * p:   # a_{l,n'} = 0 for l > n'
                        break
                    t = Tq(p, k, l)
                    if t:
                        s += 8 * p * t * get(l, n - 2 * p)
            # -(k^2-1) r_{k,n} + s = src  ->  r = (s - src)/(k^2-1)
            r[k][n] = (s - src(k, n)) / (k * k - 1)
        # k = 1 from the equation of order n+2
        M = n + 2
        s = Fr(0)
        for p in range(1, (M - 1) // 2 + 1):
            for l in ks:
                if l > M - 2 * p:
                    break
                if p == 1 and l == 1:
                    continue
                t = Tq(p, 1, l)
                if t:
                    s += 8 * p * t * get(l, M - 2 * p)
        # [-(M-1)(M-2) + 8 T^(1)_11] r_{1,n} + s = src(1,M)
        den = -(M - 1) * (M - 2) + 8 * Tq(1, 1, 1)
        r[1][n] = (src(1, M) - s) / den
    return r


def Qn(r, n):
    return Fr((-1) ** ((n + 1) // 2) * 8 ** ((n - 1) // 2)) * r[3][n] / factorial(n - 1)


def extrap(r, nmax, deg=5, step=2):
    ns = [nmax - step * i for i in range(deg + 1)][::-1]
    xs = [Fr(1, n) for n in ns]
    ys = [Qn(r, n) for n in ns]
    # Lagrange interpolation evaluated at x = 0 (exact rational)
    tot = Fr(0)
    for i in range(len(xs)):
        w = Fr(1)
        for j in range(len(xs)):
            if j != i:
                w *= (0 - xs[j]) / (xs[i] - xs[j])
        tot += w * ys[i]
    return tot


if __name__ == "__main__":
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 161
    kmaxs = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [9, 15, 21]
    m = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    sq8 = mp.sqrt(8)
    for kmax in kmaxs:
        t0 = time.time()
        r = late_terms(nmax, kmax, m)
        print(f"m={m} kmax={kmax} nmax={nmax}: r11={r[1][1]} r33={r[3][3]}  ({time.time()-t0:.1f}s)", flush=True)
        for nm in [81, 121, 161, 201, 241, 281, 321]:
            if nm <= nmax:
                Q = extrap(r, nm, 5, 2)
                D = sq8 * (mp.mpf(Q.numerator) / mp.mpf(Q.denominator))
                print(f"   n_max={nm:4d}: D={mp.nstr(D, 14)}  Lambda0={mp.nstr(mp.pi*abs(D), 14)}")
        if nmax >= 321:
            for deg in (3, 5, 6, 7, 8):
                Q = extrap(r, nmax, deg, 2)
                D = sq8 * (mp.mpf(Q.numerator) / mp.mpf(Q.denominator))
                print(f"   deg={deg} at n_max={nmax}: Lambda0={mp.nstr(mp.pi*abs(D), 14)} D={mp.nstr(D, 14)}")

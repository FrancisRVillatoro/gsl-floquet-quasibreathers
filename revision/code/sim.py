"""Numerical methods of Section 3 of the paper, in a single self-contained module.

Harmonic-balance initial condition (Newton-GMRES), Fourier pseudospectral discretization with the 2/3 filter,
sixth-order Blanes-Moan splitting (SRKN^b_11) with absorbing layers, fraction of the energy absorbed per
period, and phase-resolved decomposition of the field recorded at twelve probes (Section 4.2).

The module was written for the computations added in the revised version of the paper. It does not
import the code of the repository of the first version, and it reproduces its results.

Command line:  python sim.py <a values> [key=value ...]     keys: b Omega L xs W s0 (float), N K periods fit (int)
               one JSON line is printed for each field amplitude a.
"""
import json
import sys
import time

import numpy as np
from scipy import optimize, special
from scipy.sparse.linalg import LinearOperator, gmres


# ----------------------------------------------------------------------------- model
def gsl_coeffs(b, n=4096, tol=1e-15):
    u = 2 * np.pi * np.arange(n) / n
    f = np.sin(u) / np.sqrt(1 + b * b * (1 - np.cos(u)))
    c = (-2 * np.fft.rfft(f).imag / n)[1:]
    keep = np.nonzero(np.abs(c) > tol * np.max(np.abs(c)))[0]
    return c[: keep[-1] + 1]


class Dressed:
    def __init__(self, a, b):
        c = gsl_coeffs(b)
        self.m = np.arange(1, len(c) + 1)
        self.d = c * special.j0(self.m * a)
        self.kappa = float(np.sum(self.m * self.d))
        self.kappa3 = float(np.sum(self.m ** 3 * self.d))

    def _clenshaw(self, coef, u):
        """returns (b1, b2) of the Clenshaw recurrence for sum_{m>=1} coef_m T-type series."""
        cu2 = 2 * np.cos(u)
        b1 = np.zeros_like(u)
        b2 = np.zeros_like(u)
        for ck in coef[::-1]:
            b1, b2 = ck + cu2 * b1 - b2, b1
        return b1, b2

    def F(self, u):                      # sum d_m sin(m u)
        b1, _ = self._clenshaw(self.d, u)
        return b1 * np.sin(u)

    def dF(self, u):                     # sum m d_m cos(m u)
        b1, b2 = self._clenshaw(self.m * self.d, u)
        return b1 * np.cos(u) - b2

    def G(self, u):                      # sum (d_m/m) (1 - cos(m u))
        e = self.d / self.m
        b1, b2 = self._clenshaw(e, u)
        return np.sum(e) - (b1 * np.cos(u) - b2)


class Series(Dressed):
    """Nonlinearity given directly by its sine coefficients d_1, d_2, ..."""
    def __init__(self, d):
        self.d = np.array(d, float)
        self.m = np.arange(1, len(self.d) + 1)
        self.kappa = float(np.sum(self.m * self.d))
        self.kappa3 = float(np.sum(self.m ** 3 * self.d))


def canonical(r2=0.0, rm=0.0, m=3):
    """sin u + r2 V_2(u) + rm V_m(u), V_m = sin(m u) - m sin u (unit mass)."""
    d = np.zeros(max(m, 2))
    d[0] = 1.0 - 2.0 * r2 - m * rm
    d[1] += r2
    d[m - 1] += rm
    return Series(d)


# ----------------------------------------------------------------------------- SG harmonics
def sg_harmonics(x, Omega, K, M=None):
    M = M or max(256, 32 * K)
    eps = np.sqrt(1 - Omega ** 2)
    ph = 2 * np.pi * np.arange(M) / M
    u = 4 * np.arctan(eps / Omega * np.sin(ph)[:, None] / np.cosh(eps * x)[None, :])
    ks = 2 * np.arange(K) + 1
    S = np.sin(np.outer(ph, ks))
    return (2.0 / M) * (S.T @ u)


# ----------------------------------------------------------------------------- harmonic balance
class HB:
    def __init__(self, L, N, dr, K, floor=0.25):
        self.L, self.N, self.K, self.dr = L, N, K, dr
        self.dx = L / N
        self.x = -L / 2 + self.dx * np.arange(N)
        self.kx = 2 * np.pi * np.fft.rfftfreq(N, d=self.dx)
        self.ks = 2 * np.arange(K) + 1
        self.M = 16 * K
        self.S = np.sin(2 * np.pi * np.outer(np.arange(self.M), self.ks) / self.M)
        self.floor = floor
        self.refl = (N - np.arange(N)) % N

    def even(self, U):
        return 0.5 * (U + U[:, self.refl])

    def d2(self, U):
        return np.fft.irfft(-(self.kx ** 2)[None, :] * np.fft.rfft(U, axis=1), self.N, axis=1)

    def residual(self, U, om):
        u = self.S @ U
        return -(self.ks[:, None] * om) ** 2 * U - self.d2(U) + (2.0 / self.M) * (self.S.T @ self.dr.F(u))

    def jvp(self, Fp, om, dU):
        du = self.S @ dU
        return -(self.ks[:, None] * om) ** 2 * dU - self.d2(dU) + (2.0 / self.M) * (self.S.T @ (Fp * du))

    def precond(self, R, om):
        den = (self.kx ** 2)[None, :] - (self.ks[:, None] * om) ** 2 + self.dr.kappa
        small = np.abs(den) < self.floor
        den = np.where(small, np.where(den < 0, -self.floor, self.floor), den)
        return np.fft.irfft(np.fft.rfft(R, axis=1) / den, self.N, axis=1)

    def norm(self, R):
        return np.sqrt(self.dx * np.sum(R ** 2))

    def solve(self, U, om, tol=1e-11, maxit=40):
        U = self.even(np.array(U, float))
        shape, n = U.shape, U.size
        for it in range(maxit):
            R = self.even(self.residual(U, om))
            rn = self.norm(R)
            if rn < tol:
                return U, rn, it
            Fp = self.dr.dF(self.S @ U)
            A = LinearOperator((n, n), matvec=lambda v: self.even(self.jvp(Fp, om, v.reshape(shape))).ravel(), dtype=float)
            P = LinearOperator((n, n), matvec=lambda v: self.even(self.precond(v.reshape(shape), om)).ravel(), dtype=float)
            dU, _ = gmres(A, -R.ravel(), M=P, rtol=1e-4, restart=60, maxiter=600)
            dU = self.even(dU.reshape(shape))
            lam = 1.0
            for _ in range(8):
                if self.norm(self.even(self.residual(U + lam * dU, om))) < rn:
                    break
                lam *= 0.5
            U = U + lam * dU
        return U, self.norm(self.even(self.residual(U, om))), maxit

    def initial(self, U, om):
        return np.zeros(self.N), (self.ks * om) @ U


# ----------------------------------------------------------------------------- time integration
BM6_B = [0.0414649985182624, 0.198128671918067, -0.0400061921041533,
         0.0752539843015807, -0.0115113874206879, 0.2366699247869311]
BM6_A = [0.123229775946271, 0.290553797799558, -0.127049212625417,
         -0.246331761062075, 0.357208872795928]
A_FULL = np.array(BM6_A + [0.20477705429147] + BM6_A[::-1])
B_FULL = np.array(BM6_B + BM6_B[::-1])


class KG:
    def __init__(self, L, N, dr, xs, W, s0):
        self.L, self.N, self.dr = L, N, dr
        self.dx = L / N
        self.x = -L / 2 + self.dx * np.arange(N)
        self.k = 2 * np.pi * np.fft.rfftfreq(N, d=self.dx)
        self.om = np.sqrt(dr.kappa + self.k ** 2)
        self.mask = np.abs(self.k) <= (2.0 / 3.0) * np.max(np.abs(self.k))
        self.h_max = np.pi / np.max(self.om[self.mask])
        xi = np.clip((np.abs(self.x) - xs) / W, 0.0, 1.0)
        self.sigma = s0 * np.sin(0.5 * np.pi * xi) ** 2
        self.absorbed = 0.0
        self.t = 0.0

    def set_initial(self, u0, v0):
        self.uh = np.fft.rfft(u0) * self.mask
        self.vh = np.fft.rfft(v0) * self.mask

    def energy(self):
        u = np.fft.irfft(self.uh, self.N)
        v = np.fft.irfft(self.vh, self.N)
        ux = np.fft.irfft(1j * self.k * self.uh, self.N)
        return float(np.sum(0.5 * v * v + 0.5 * ux * ux + self.dr.G(u)) * self.dx)

    def _kick(self, w):
        u = np.fft.irfft(self.uh, self.N)
        self.vh = self.vh - w * np.fft.rfft(self.dr.F(u) - self.dr.kappa * u) * self.mask

    def _damp(self, fac):
        v = np.fft.irfft(self.vh, self.N)
        vd = v * fac
        self.absorbed += 0.5 * float(np.sum(v * v - vd * vd)) * self.dx
        self.vh = np.fft.rfft(vd) * self.mask

    def step(self, h):
        """One full step: half damping, conservative BM6 step, half damping."""
        if self._h != h:
            self._rot = [(np.cos(a * h * self.om), np.sin(a * h * self.om) / self.om,
                          -self.om * np.sin(a * h * self.om)) for a in A_FULL]
            self._dh = np.exp(-0.5 * self.sigma * h)
            self._h = h
        self._damp(self._dh)
        self._kick(B_FULL[0] * h)
        for i in range(len(A_FULL)):
            c, s_w, mws = self._rot[i]
            self.uh, self.vh = c * self.uh + s_w * self.vh, mws * self.uh + c * self.vh
            self._kick(B_FULL[i + 1] * h)
        self._damp(self._dh)
        self.t += h

    _h = None


# ----------------------------------------------------------------------------- experiment
def run(a, b=0.5, Omega=0.8, L=140.0, N=1024, K=10, xs=45.0, W=22.0, s0=0.8,
        periods=120, fit=60, spp=64, sub=2, probes=(26, 28, 30, 32, 34, 36), verbose=False,
        dr=None, x_fft=30.0, shift=0.0):
    if dr is None:
        dr = Dressed(a, b)
        if shift:                      # expansion about the vacuum u = pi
            dr = Series(dr.d * np.cos(dr.m * shift))
    kap = dr.kappa
    om = Omega * np.sqrt(kap)
    T = 2 * np.pi / om
    hb = HB(L, N, dr, K)
    U0 = np.sqrt(kap / dr.kappa3) * sg_harmonics(np.sqrt(kap) * hb.x, Omega, K)
    U, res, its = hb.solve(U0, om)
    kg = KG(L, N, dr, xs, W, s0)
    u0, v0 = hb.initial(U, om)
    kg.set_initial(u0, v0)
    E0 = kg.energy()
    h = T / (spp * sub)
    assert h < kg.h_max
    # probes: grid nodes nearest +-xp, plus the core
    ip = [int(np.argmin(np.abs(kg.x - s * xp))) for xp in probes for s in (+1, -1)]
    i0 = N // 2
    nsteps = periods * spp * sub
    first = (periods - fit) * spp * sub
    ts, core, pu, pdx, tabs, eabs = [], [], [], [], [], []
    for n in range(1, nsteps + 1):
        kg.step(h)
        if n % 16 == 0:
            tabs.append(kg.t); eabs.append(kg.absorbed)
        if n > first and n % sub == 0:
            u = np.fft.irfft(kg.uh, N)
            ux = np.fft.irfft(1j * kg.k * kg.uh, N)
            ts.append(kg.t); core.append(u[i0]); pu.append(u[ip]); pdx.append(ux[ip])
    ts = np.array(ts); core = np.array(core); pu = np.array(pu); pdx = np.array(pdx)
    tabs = np.array(tabs); eabs = np.array(eabs)
    sel = tabs > (periods - fit) * T
    P_abs = np.polyfit(tabs[sel] / T, eabs[sel] / E0, 1)[0]
    bal = (kg.energy() + kg.absorbed - E0) / E0

    # ---- Hann-weighted regression ------------------------------------------------
    w = np.hanning(ts.size)
    tc = 0.5 * (ts[0] + ts[-1])
    kh = np.arange(1, 20, 2)

    def design(omg):
        tt = ts - tc
        cols = [np.ones_like(tt), tt / (ts[-1] - ts[0])]
        for k in kh:
            cols += [np.cos(k * omg * tt), np.sin(k * omg * tt)]
        return np.array(cols).T

    sw = np.sqrt(w)

    def fitc(y, omg):
        A = design(omg) * sw[:, None]
        coef, *_ = np.linalg.lstsq(A, y * sw if y.ndim == 1 else y * sw[:, None], rcond=None)
        r = (y * sw if y.ndim == 1 else y * sw[:, None]) - A @ coef
        return coef, float(np.sum(r ** 2))

    f = lambda omg: fitc(core, omg)[1]
    opt = optimize.minimize_scalar(f, bounds=(om * (1 - 3e-3), om * (1 + 3e-3)), method="bounded",
                                   options=dict(xatol=1e-14))
    om_fit = opt.x
    c0, _ = fitc(core, om_fit)
    Z10 = c0[2] - 1j * c0[3]
    phi1 = np.angle(Z10)
    cu, _ = fitc(pu, om_fit)
    cd, _ = fitc(pdx, om_fit)
    xp = kg.x[ip]
    out = {}
    for j, k in enumerate(kh):
        Z = cu[2 + 2 * j] - 1j * cu[3 + 2 * j]
        D = cd[2 + 2 * j] - 1j * cd[3 + 2 * j]
        q2 = (k * om_fit) ** 2 - kap
        if q2 <= 0:
            out[int(k)] = dict(absZ=float(np.mean(np.abs(Z))))
            continue
        q = np.sqrt(q2)
        s = np.sign(xp)
        Aout = 0.5 * (Z + 1j * s * D / q) * np.exp(1j * q * np.abs(xp) - 1j * k * phi1)
        Ain = 0.5 * (Z - 1j * s * D / q) * np.exp(-1j * q * np.abs(xp) - 1j * k * phi1)
        fac = T / E0 * (k * om_fit) * q
        out[int(k)] = dict(Aout_re=float(np.mean(Aout).real), Aout_im=float(np.mean(Aout).imag),
                           absAout=float(abs(np.mean(Aout))), spread=float(np.max(np.abs(Aout - np.mean(Aout)))),
                           absAin=float(abs(np.mean(Ain))),
                           P_out=float(fac * np.mean(np.abs(Aout) ** 2)),
                           P_net=float(fac * np.mean(np.abs(Aout) ** 2 - np.abs(Ain) ** 2)),
                           absZ=float(np.mean(np.abs(Z))))
    # Hann-windowed FFT amplitude at the probe nearest x=30 (as in the original diagnostic)
    j30 = int(np.argmin(np.abs(xp - x_fft)))
    sig = pu[:, j30]
    Sp = np.fft.rfft(sig * np.hanning(sig.size)) * 2.0 / np.sum(np.hanning(sig.size))
    fftamp = {int(k): float(abs(Sp[int(round(k * fit))])) for k in (1, 3, 5, 7)}
    return dict(a=a, b=b, Omega=Omega, kappa=kap, omega=om, T=T, E0=E0, hb_res=res, hb_its=its, h=h,
                P_abs=float(P_abs), balance=float(bal), om_fit=float(om_fit), dOm=float(om_fit / om - 1),
                harm=out, fft30=fftamp)


if __name__ == "__main__":
    kw = {}
    avals = []
    for arg in sys.argv[1:]:
        if "=" in arg:
            k, v = arg.split("=")
            kw[k] = float(v) if k in ("b", "Omega", "L", "xs", "W", "s0") else int(v)
        else:
            avals.append(float(arg))
    for a in avals:
        t0 = time.time()
        r = run(a, **kw)
        r["seconds"] = time.time() - t0
        print(json.dumps(r), flush=True)

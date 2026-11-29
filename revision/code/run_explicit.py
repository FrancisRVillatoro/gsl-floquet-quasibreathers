"""Direct integration of Eq. (8) of the paper, u_tt - u_xx + F_b(u + a sin(nu t)) = 0, with nu = R/b (Section 7.2).

The field drives a spatially uniform oscillation u_0(t), the periodic solution of
    u_0'' + F_b(u_0 + a sin(nu t)) = 0
with the symmetries of the field.  Writing u = u_0(t) + w, the deviation w obeys exactly
    w_tt - w_xx + F_b(w + A(t)) - F_b(A(t)) = 0,      A(t) = a sin(nu t) + u_0(t),
and vanishes far from the quasi-breather.  The absorbing layers act on w_t, so that they remove the
radiated waves but not the uniform oscillation.  The difference F_b(w + A) - F_b(A) is evaluated with
trigonometric identities that avoid the cancellation of O(1) terms when w is small.

Initial condition: the harmonic-balance quasi-breather of the equation with the first finite-frequency
correction, Eq. (78) (Section 7.1, run_hf.py), at the instant at which it vanishes, with the phase phi of the field
(theta = nu t + phi).  By the Kapitza expansion to second order, u = u_bar + nu^-2 zeta + nu^-3 eta with
eta_theta = -2 zeta_u u_bar_t, so that for u_bar = 0
    w(0) = -2 nu^-3 [d_theta^-1 zeta_u](0, phi) V(x),     w_t(0) = [1 - nu^-2 zeta_u(0, phi)] V(x),
where V = u_bar_t(x, 0) and zeta_u(0, theta) = -d_theta^-2 [F_b'(a sin theta) - <F_b'(a sin theta)>].
With correct=0 the initial condition is w = 0, w_t = V.

Time integration: DOP853 (scipy.integrate.solve_ivp), with the spatial discretization, 2/3 filter,
absorbing layers, probes and phase-resolved analysis of run_dop853.py.  E_0 and T are those of the
quasi-breather of the corrected equation, as in run_hf.py, so that the results can be compared directly.

Usage:  python run_explicit.py <R> <a> [key=value ...]
        keys: b Omega L N K xs W s0 periods fit rtol atol max_step spp phi correct averaged ramp dump
Prints one JSON line.  The computations of Section 7.2 use ramp=20 (Eq. (8)) and averaged=1 (Eq. (78), control
with the same numerics); data/raw/explicit_field/explicit_field_jobs.txt lists all the commands.
"""
import json
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

import sim
from hf_correction import gammas
from run_dop853 import analyse


def Fb(v, b):
    return np.sin(v) / np.sqrt(1 + b * b * (1 - np.cos(v)))


def dFb(v, b):
    D = 1 + b * b * (1 - np.cos(v))
    return np.cos(v) / np.sqrt(D) - 0.5 * b * b * np.sin(v) ** 2 / D ** 1.5


def uniform_drive(a, b, nu, M=256, tol=1e-16, maxit=500):
    """Sine coefficients s_k of A(theta) = a sin(theta) + u_0(theta), where nu^2 u_0'' + F_b(A) = 0."""
    th = 2 * np.pi * np.arange(M) / M
    k = np.arange(M // 2 + 1)
    u0 = np.zeros(M)
    for it in range(maxit):
        fh = np.fft.rfft(Fb(u0 + a * np.sin(th), b))
        new = np.zeros_like(fh)
        new[1:] = fh[1:] / (nu ** 2 * k[1:] ** 2)
        u1 = np.fft.irfft(new, M)
        if np.max(np.abs(u1 - u0)) < tol:
            u0 = u1
            break
        u0 = u1
    A = a * np.sin(th) + u0
    # residual of the periodic ODE, evaluated spectrally, and the mean of F_b(A) (zero by symmetry)
    res = np.max(np.abs(np.fft.irfft(-(nu * k) ** 2 * np.fft.rfft(u0), M) + Fb(A, b)))
    s = -2 * np.fft.rfft(A).imag / M
    s[0::2] = 0.0                                  # only odd harmonics, by the symmetry A(theta + pi) = -A(theta)
    s[np.abs(s) < 1e-18] = 0.0
    return s[1:], float(res), it, float(np.max(np.abs(u0)))


def zeta_u0(a, b, phi, M=256):
    """zeta_u(0, phi) and [d_theta^-1 zeta_u](0, phi) for the initial condition."""
    th = 2 * np.pi * np.arange(M) / M
    g = dFb(a * np.sin(th), b)
    gh = np.fft.fft(g - g.mean())
    k = np.fft.fftfreq(M, d=1.0 / M)
    z = np.zeros_like(gh)
    zi = np.zeros_like(gh)
    nz = k != 0
    z[nz] = gh[nz] / k[nz] ** 2                 # zeta_u = -d^-2 (g - <g>)
    zi[nz] = z[nz] / (1j * k[nz])               # zero-mean primitive of zeta_u
    ph = np.exp(1j * k * phi)
    return float(np.real(np.sum(z * ph)) / M), float(np.real(np.sum(zi * ph)) / M)


def run(R, a, b=0.5, Omega=0.8, L=140.0, N=512, K=10, xs=45.0, W=22.0, s0=0.8, periods=120, fit=60,
        rtol=1e-10, atol=1e-12, max_step=0.05, spp=128, phi=0.0, correct=1, averaged=0, ramp=0.0,
        probes=(26, 28, 30, 32, 34, 36), keep_abs=False, dump=None):
    """averaged=1 integrates instead the corrected averaged equation (control with identical numerics).

    ramp > 0: the oscillating part of the force is switched on during the first `ramp` periods,
        nl = Fc(w) + lam(t) [F_b(w + A) - F_b(A) - Fc(w)],   lam = sin^2(pi t / (2 t_r)) for t < t_r = ramp T,
    where Fc is the nonlinear term of the corrected averaged equation.  The computation starts from the
    quasi-breather of the corrected equation (w = 0, w_t = V), and the fast response builds up adiabatically,
    so that no correction of the initial condition is needed.
    """
    nu = R / b
    base = sim.Dressed(a, b)
    dr = sim.Series(base.d + (b / R) ** 2 * gammas(b, a, mmax=len(base.d)))
    kap = dr.kappa
    om = Omega * np.sqrt(kap)
    T = 2 * np.pi / om
    hb = sim.HB(L, N, dr, K)
    U0 = np.sqrt(kap / dr.kappa3) * sim.sg_harmonics(np.sqrt(kap) * hb.x, Omega, K)
    U, res, its = hb.solve(U0, om)
    kg = sim.KG(L, N, dr, xs, W, s0)
    _, V = hb.initial(U, om)
    kg.set_initial(np.zeros(N), V)
    E0 = kg.energy()
    V = np.fft.irfft(kg.vh, N)                     # filtered
    zu, zui = zeta_u0(a, b, phi)
    if averaged or ramp > 0:
        w0, v0 = np.zeros(N), V.copy()
    elif correct:
        w0 = -2.0 * nu ** -3 * zui * V
        v0 = (1.0 - nu ** -2 * zu) * V
    else:
        w0, v0 = np.zeros(N), V.copy()
    s, ures, uits, u0max = uniform_drive(a, b, nu)
    ks = np.arange(1, len(s) + 1)
    nzs = np.nonzero(s)[0]
    s_nz, k_nz = s[nzs], ks[nzs]
    k, mask, sigma, dx = kg.k, kg.mask, kg.sigma, kg.dx
    bb = b * b
    nfev = [0]

    t_r = ramp * T

    def rhs_averaged(t, y):
        nfev[0] += 1
        w, v = y[:N], y[N:2 * N]
        acc = np.fft.irfft((-(k ** 2) * np.fft.rfft(w) - np.fft.rfft(dr.F(w) + sigma * v)) * mask, N)
        return np.concatenate([v, acc, [dx * np.sum(sigma * v * v)]])

    def rhs(t, y):
        nfev[0] += 1
        w, v = y[:N], y[N:2 * N]
        A = float(np.dot(s_nz, np.sin(k_nz * (nu * t + phi))))
        sA = np.sin(A)
        D0 = 1 + bb * (1 - np.cos(A))
        r0 = np.sqrt(D0)
        h = 0.5 * w
        sh = np.sin(h)
        Am = A + h
        dsin = 2 * np.cos(Am) * sh                 # sin(A + w) - sin(A)
        dD = 2 * bb * np.sin(Am) * sh              # D(A + w) - D(A)
        r1 = np.sqrt(D0 + dD)
        nl = dsin / r1 - sA * dD / (r0 * r1 * (r0 + r1))   # F_b(A + w) - F_b(A)
        if t < t_r:
            lam = np.sin(0.5 * np.pi * t / t_r) ** 2
            fc = dr.F(w)
            nl = fc + lam * (nl - fc)
        acc = np.fft.irfft((-(k ** 2) * np.fft.rfft(w) - np.fft.rfft(nl + sigma * v)) * mask, N)
        return np.concatenate([v, acc, [dx * np.sum(sigma * v * v)]])

    t_end = periods * T
    t_rec = (periods - fit) * T + T / spp * np.arange(1, fit * spp + 1)
    t_abs = T / 8 * np.arange(1, 8 * periods + 1)
    t_eval = np.unique(np.concatenate([t_rec, t_abs]))
    t0 = time.time()
    sol = solve_ivp(rhs_averaged if averaged else rhs, (0.0, t_end), np.concatenate([w0, v0, [0.0]]), method="DOP853",
                    rtol=rtol, atol=atol, max_step=max_step, t_eval=t_eval)
    assert sol.success, sol.message
    tt, Y = sol.t, sol.y
    i_abs = np.searchsorted(tt, t_abs)
    i_rec = np.searchsorted(tt, t_rec)
    eabs = Y[2 * N, i_abs]
    sel = t_abs > (periods - fit) * T * (1 + 1e-12)
    P_abs = np.polyfit(t_abs[sel] / T, eabs[sel] / E0, 1)[0]
    # the same slope over the second half of the measurement window (test of the transient)
    sel2 = t_abs > (periods - fit / 2) * T * (1 + 1e-12)
    P_abs_late = np.polyfit(t_abs[sel2] / T, eabs[sel2] / E0, 1)[0]
    ip = [int(np.argmin(np.abs(kg.x - sg * xp))) for xp in probes for sg in (+1, -1)]
    i0 = N // 2
    W_rec = Y[:N, i_rec]
    wx_rec = np.fft.irfft(1j * k[:, None] * np.fft.rfft(W_rec, axis=0), N, axis=0)
    an = analyse(t_rec, W_rec[i0], W_rec[ip].T, wx_rec[ip].T, kg.x[ip], om, kap, T, E0, fit)
    if dump:
        np.savez_compressed(dump, t=t_rec, xp=kg.x[ip], w=W_rec[ip].T, wx=wx_rec[ip].T, core=W_rec[i0],
                            T=T, om=om, kap=kap, E0=E0, nu=nu)
    # slow energy of w at the final time with the corrected potential (diagnostic only)
    kg.uh, kg.vh = np.fft.rfft(Y[:N, -1]) * mask, np.fft.rfft(Y[N:2 * N, -1]) * mask
    Ef = kg.energy()
    # amplitude of the modes near the parametric resonance q ~ nu (if the grid contains them) and elsewhere
    wh_end = np.abs(kg.uh) * 2.0 / N
    band = mask & (np.abs(k - nu) < 0.2 * nu)
    rest = mask & (k > 6.0) & ~band
    amp_band = float(wh_end[band].max()) if np.any(band) else None
    amp_rest = float(wh_end[rest].max()) if np.any(rest) else None
    out = dict(R=R, nu=nu, a=a, b=b, Omega=Omega, L=L, N=N, K=K, xs=xs, W=W, s0=s0, periods=periods, fit=fit,
               rtol=rtol, atol=atol, max_step=max_step, spp=spp, phi=phi, correct=correct, averaged=averaged, ramp=ramp,
               kappa=kap, omega=om, T=T, E0=E0, hb_res=res, hb_its=its, uniform_res=ures, uniform_max=u0max,
               zeta_u=zu, nfev=nfev[0], nsteps=int(round(nfev[0] / 12)), seconds_ivp=time.time() - t0,
               P_abs=float(P_abs), P_abs_late=float(P_abs_late), E_final_rel=float(Ef / E0 - 1),
               E_abs_final=float(eabs[-1] / E0), kc=float(k[mask].max()), amp_band=amp_band, amp_rest=amp_rest, **an)
    if keep_abs:
        out["t_abs"] = (t_abs / T).tolist()
        out["eabs"] = (eabs / E0).tolist()
    return out


if __name__ == "__main__":
    R = float(sys.argv[1])
    a = float(sys.argv[2])
    kw = {}
    for arg in sys.argv[3:]:
        key, val = arg.split("=")
        kw[key] = val if key == "dump" else (int(val) if key in ("N", "K", "periods", "fit", "spp", "correct", "averaged") else float(val))
    t0 = time.time()
    r = run(R, a, **kw)
    r["seconds"] = time.time() - t0
    print(json.dumps(r), flush=True)

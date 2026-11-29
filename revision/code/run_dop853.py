"""Integration with the explicit Runge-Kutta method DOP853 (cross-check of Sections 3.6 and 4.2).

Same initial condition (harmonic balance), spatial discretization and 2/3 filter as in sim.py, but the
damped equation is integrated without splitting,

    u_t = v,   v_t = u_xx - F(u) - sigma(x) v,   dE_abs/dt = dx * sum_j sigma(x_j) v_j^2,

with scipy.integrate.solve_ivp(method="DOP853").  The absorbed fraction per period, the Hann-window
amplitudes at the probe and the phase-resolved outgoing amplitudes are computed as in sim.run.

Usage:  python run_dop853.py <a> [key=value ...]
        keys: b Omega L N K xs W s0 periods fit rtol atol max_step
Prints one JSON line.
"""
import json
import sys
import time

import numpy as np
from scipy import optimize
from scipy.integrate import solve_ivp

import sim


def analyse(ts, core, pu, pdx, xp, om, kap, T, E0, fit, x_fft=30.0):
    """Hann-weighted regression of the recorded signals (same algorithm as sim.run)."""
    w = np.hanning(ts.size)
    tc = 0.5 * (ts[0] + ts[-1])
    kh = np.arange(1, 20, 2)
    sw = np.sqrt(w)

    def design(omg):
        tt = ts - tc
        cols = [np.ones_like(tt), tt / (ts[-1] - ts[0])]
        for k in kh:
            cols += [np.cos(k * omg * tt), np.sin(k * omg * tt)]
        return np.array(cols).T

    def fitc(y, omg):
        A = design(omg) * sw[:, None]
        rhs = y * sw if y.ndim == 1 else y * sw[:, None]
        coef, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        return coef, float(np.sum((rhs - A @ coef) ** 2))

    opt = optimize.minimize_scalar(lambda omg: fitc(core, omg)[1], bounds=(om * (1 - 3e-3), om * (1 + 3e-3)),
                                   method="bounded", options=dict(xatol=1e-14))
    om_fit = opt.x
    c0, _ = fitc(core, om_fit)
    phi1 = np.angle(c0[2] - 1j * c0[3])
    cu, _ = fitc(pu, om_fit)
    cd, _ = fitc(pdx, om_fit)
    out = {}
    for j, k in enumerate(kh):
        Z = cu[2 + 2 * j] - 1j * cu[3 + 2 * j]
        D = cd[2 + 2 * j] - 1j * cd[3 + 2 * j]
        q2 = (k * om_fit) ** 2 - kap
        if q2 <= 0:
            continue
        q = np.sqrt(q2)
        s = np.sign(xp)
        Aout = 0.5 * (Z + 1j * s * D / q) * np.exp(1j * q * np.abs(xp) - 1j * k * phi1)
        Ain = 0.5 * (Z - 1j * s * D / q) * np.exp(-1j * q * np.abs(xp) - 1j * k * phi1)
        fac = T / E0 * (k * om_fit) * q
        out[int(k)] = dict(Aout_re=float(np.mean(Aout).real), Aout_im=float(np.mean(Aout).imag),
                           absAout=float(abs(np.mean(Aout))),
                           spread=float(np.max(np.abs(Aout - np.mean(Aout)))),
                           P_net=float(fac * np.mean(np.abs(Aout) ** 2 - np.abs(Ain) ** 2)))
    # Hann-window amplitudes at the nominal frequencies, probe nearest x_fft (estimate P_probe of the paper)
    j30 = int(np.argmin(np.abs(xp - x_fft)))
    sig = pu[:, j30]
    hw = np.hanning(sig.size)
    Sp = np.fft.rfft(sig * hw) * 2.0 / np.sum(hw)
    Omega = om / np.sqrt(kap)
    amp = {int(k): float(abs(Sp[int(round(k * fit))])) for k in (1, 3, 5, 7)}
    P_probe = T / E0 * sum(amp[k] ** 2 * k * om * np.sqrt(kap) * np.sqrt(k * k * Omega ** 2 - 1) for k in (3, 5, 7))
    return dict(om_fit=float(om_fit), dOm=float(om_fit / om - 1), harm=out, fft30=amp, P_probe=float(P_probe))


def run(a, b=0.5, Omega=0.8, L=140.0, N=1024, K=10, xs=45.0, W=22.0, s0=0.8, periods=120, fit=60,
        rtol=1e-10, atol=1e-12, max_step=0.05, spp=64, probes=(26, 28, 30, 32, 34, 36)):
    dr = sim.Dressed(a, b)
    kap = dr.kappa
    om = Omega * np.sqrt(kap)
    T = 2 * np.pi / om
    hb = sim.HB(L, N, dr, K)
    U0 = np.sqrt(kap / dr.kappa3) * sim.sg_harmonics(np.sqrt(kap) * hb.x, Omega, K)
    U, res, its = hb.solve(U0, om)
    kg = sim.KG(L, N, dr, xs, W, s0)          # used only for the grid, the filter, sigma and the energy
    u0, v0 = hb.initial(U, om)
    kg.set_initial(u0, v0)
    E0 = kg.energy()
    k, mask, sigma, dx = kg.k, kg.mask, kg.sigma, kg.dx
    u0 = np.fft.irfft(kg.uh, N)
    v0 = np.fft.irfft(kg.vh, N)
    nfev = [0]

    def rhs(t, y):
        nfev[0] += 1
        u, v = y[:N], y[N:2 * N]
        uh = np.fft.rfft(u)
        acc = np.fft.irfft((-(k ** 2) * uh - np.fft.rfft(dr.F(u) + sigma * v)) * mask, N)
        return np.concatenate([v, acc, [dx * np.sum(sigma * v * v)]])

    t_end = periods * T
    t_rec = (periods - fit) * T + T / spp * np.arange(1, fit * spp + 1)      # probe samples, last `fit` periods
    t_abs = T / 8 * np.arange(1, 8 * periods + 1)                             # absorbed energy samples
    t_eval = np.unique(np.concatenate([t_rec, t_abs]))
    sol = solve_ivp(rhs, (0.0, t_end), np.concatenate([u0, v0, [0.0]]), method="DOP853",
                    rtol=rtol, atol=atol, max_step=max_step, t_eval=t_eval)
    assert sol.success, sol.message
    tt = sol.t
    Y = sol.y
    i_abs = np.searchsorted(tt, t_abs)
    i_rec = np.searchsorted(tt, t_rec)
    eabs = Y[2 * N, i_abs]
    sel = t_abs > (periods - fit) * T * (1 + 1e-12)
    P_abs = np.polyfit(t_abs[sel] / T, eabs[sel] / E0, 1)[0]
    # energy balance at the final time
    uf, vf = Y[:N, -1], Y[N:2 * N, -1]
    kg.uh, kg.vh = np.fft.rfft(uf), np.fft.rfft(vf)
    bal = (kg.energy() + Y[2 * N, -1] - E0) / E0
    ip = [int(np.argmin(np.abs(kg.x - s * xp))) for xp in probes for s in (+1, -1)]
    i0 = N // 2
    U_rec = Y[:N, i_rec]
    ux_rec = np.fft.irfft(1j * k[:, None] * np.fft.rfft(U_rec, axis=0), N, axis=0)
    res_an = analyse(t_rec, U_rec[i0], U_rec[ip].T, ux_rec[ip].T, kg.x[ip], om, kap, T, E0, fit)
    return dict(a=a, b=b, Omega=Omega, L=L, N=N, K=K, xs=xs, W=W, s0=s0, periods=periods, fit=fit,
                rtol=rtol, atol=atol, max_step=max_step, kappa=kap, T=T, E0=E0, hb_res=res, hb_its=its,
                nfev=nfev[0], P_abs=float(P_abs), balance=float(bal), **res_an)


if __name__ == "__main__":
    kw = {}
    a = float(sys.argv[1])
    for arg in sys.argv[2:]:
        key, val = arg.split("=")
        kw[key] = int(val) if key in ("N", "K", "periods", "fit") else float(val)
    t0 = time.time()
    r = run(a, **kw)
    r["seconds"] = time.time() - t0
    print(json.dumps(r), flush=True)

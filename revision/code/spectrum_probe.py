"""Spectrum of the field recorded at the probes of a computation of run_explicit.py (option dump=...).

Lists the peaks of the Hann-windowed spectrum at x = +-30, identifies each frequency as k*omega or
j*nu + k*omega, and estimates the fraction of the energy radiated per period that each peak carries,
T/E0 * |A|^2 * Omega_c * q_c with q_c = (Omega_c^2 - kappa)^(1/2) (both sides of the quasi-breather).

Usage:  python spectrum_probe.py <dump.npz> [threshold]
"""
import sys

import numpy as np


def main(path, thr=1e-9):
    d = np.load(path)
    t, w, xp = d["t"], d["w"], d["xp"]
    T, om, kap, E0, nu = float(d["T"]), float(d["om"]), float(d["kap"]), float(d["E0"]), float(d["nu"])
    dt = t[1] - t[0]
    hw = np.hanning(t.size)
    freqs = 2 * np.pi * np.fft.rfftfreq(t.size, d=dt)
    total = 0.0
    rows = {}
    for j in (int(np.argmin(np.abs(xp - 30))), int(np.argmin(np.abs(xp + 30)))):
        S = np.abs(np.fft.rfft(w[:, j] * hw)) * 2.0 / np.sum(hw)
        pk = [i for i in range(2, S.size - 2) if S[i] > thr and S[i] >= S[i - 1] and S[i] >= S[i + 1]
              and S[i] >= S[i - 2] and S[i] >= S[i + 2]]
        for i in pk:
            # quadratic interpolation of the peak frequency
            y0, y1, y2 = np.log(S[i - 1]), np.log(S[i]), np.log(S[i + 1])
            dlt = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            f = freqs[i] + dlt * (freqs[1] - freqs[0])
            rows.setdefault(round(f / om, 2), []).append((f, S[i]))
    print("omega = %.6f  nu = %.3f  nu/omega = %.4f  sqrt(kappa) = %.4f" % (om, nu, nu / om, np.sqrt(kap)))
    print("%10s %10s %24s %12s %12s" % ("Omega/omega", "Omega", "identification", "amplitude", "P fraction"))
    for key in sorted(rows):
        f = np.mean([r[0] for r in rows[key]])
        A = np.mean([r[1] for r in rows[key]])
        k = f / om
        lab = ""
        if abs(k - round(k)) < 0.02:
            lab = "%d omega" % round(k)
        else:
            for jn in (1, 2, 3):
                kk = (f - jn * nu) / om
                if abs(kk - round(kk)) < 0.02:
                    lab = "%d nu %+d omega" % (jn, round(kk))
                    break
        Pf = np.nan
        if f > np.sqrt(kap):
            qc = np.sqrt(f * f - kap)
            Pf = T / E0 * A * A * f * qc
            if lab and "nu" in lab or (lab and round(k) >= 3):
                total += Pf
        print("%10.3f %10.4f %24s %12.3e %12.3e" % (k, f, lab, A, Pf))
    print("sum of the fractions of the travelling peaks: %.3e" % total)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1e-9)

"""Order of the splitting methods on the exact sine-Gordon breather (Section 3.6, first row of Table 3).

The breather of frequency 0.6 is integrated during four periods with L = 60 and N = 768, without absorbing
layers, with the methods of Strang (order 2), SRKN^b_6 (BM4, order 4) and SRKN^b_11 (BM6, order 6) of Blanes and
Moan. The maximum error at the final time is printed for the steps 0.2, 0.1 and 0.05, with the ratios between
consecutive errors.

Usage:  python order_test.py
"""
import numpy as np

def coeffs(method):
    if method == "strang":
        return np.array([1.0]), np.array([0.5, 0.5])
    if method == "BM4":
        b1, b2, b3 = 0.0829844064174052, 0.396309801498368, -0.0390563049223486
        a1, a2 = 0.245298957184271, 0.604872665711080
        a3 = 0.5 - (a1 + a2); b4 = 1.0 - 2.0 * (b1 + b2 + b3)
        return np.array([a1, a2, a3, a3, a2, a1]), np.array([b1, b2, b3, b4, b3, b2, b1])
    b = [0.0414649985182624, 0.198128671918067, -0.0400061921041533,
         0.0752539843015807, -0.0115113874206879, 0.2366699247869311]
    a = [0.123229775946271, 0.290553797799558, -0.127049212625417, -0.246331761062075, 0.357208872795928]
    return np.array(a + [0.20477705429147] + a[::-1]), np.array(b + b[::-1])

def sg(x, t, om):
    e = np.sqrt(1 - om * om)
    return 4 * np.arctan(e / om * np.sin(om * t) / np.cosh(e * x))

def sgt(x, t, om):
    e = np.sqrt(1 - om * om)
    A = e / om * np.sin(om * t) / np.cosh(e * x); At = e * np.cos(om * t) / np.cosh(e * x)
    return 4 * At / (1 + A * A)

def err(method, h, om=0.6, L=60.0, N=768, periods=4):
    a, b = coeffs(method)
    dx = L / N; x = -L / 2 + dx * np.arange(N)
    k = 2 * np.pi * np.fft.rfftfreq(N, d=dx); w = np.sqrt(1 + k * k)
    mask = np.abs(k) <= (2 / 3) * np.max(k)
    uh = np.fft.rfft(sg(x, 0, om)) * mask; vh = np.fft.rfft(sgt(x, 0, om)) * mask
    tend = periods * 2 * np.pi / om; n = int(round(tend / h)); h = tend / n
    def kick(wt):
        nonlocal vh
        u = np.fft.irfft(uh, N)
        vh = vh - wt * np.fft.rfft(np.sin(u) - u) * mask
    for _ in range(n):
        kick(b[0] * h)
        for i in range(len(a)):
            c, s = np.cos(a[i] * h * w), np.sin(a[i] * h * w)
            uh, vh = c * uh + s / w * vh, -w * s * uh + c * vh
            kick(b[i + 1] * h)
    return np.max(np.abs(np.fft.irfft(uh, N) - sg(x, tend, om)))

if __name__ == "__main__":
    for m in ("strang", "BM4", "BM6"):
        e = [err(m, h) for h in (0.2, 0.1, 0.05)]
        print(m, ["%.3e" % v for v in e], "ratios %.2f %.2f" % (e[0] / e[1], e[1] / e[2]))

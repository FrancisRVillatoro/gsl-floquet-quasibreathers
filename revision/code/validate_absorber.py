"""Validate the damping layers with finite packets, an exact breather and linear scattering.

Run from the supplementary code directory: python validate_absorber.py > ../data/absorber_validation.json
The time-dependent tests use the Fourier grid, filter, and damping splitting of sim.py.
"""
import json

import numpy as np
from scipy.integrate import solve_ivp

from order_test import sg, sgt
from sim import Dressed, KG, Series


class LinearPDE:
    """Klein--Gordon equation with a quadratic potential."""

    def __init__(self, kappa):
        self.kappa = kappa

    def F(self, u):
        return self.kappa * u

    def G(self, u):
        return 0.5 * self.kappa * u**2


class LinearKG(KG):
    def _kick(self, _):
        pass


def gaussian_packet(kg, center, carrier, width=8.0):
    shift = kg.x - center
    envelope = 1e-3 * np.exp(-0.5 * (shift / width) ** 2)
    phasor = envelope * np.exp(1j * carrier * shift)
    k_full = 2 * np.pi * np.fft.fftfreq(kg.N, d=kg.dx)
    omega = np.sqrt(kg.dr.kappa + k_full**2)
    return phasor.real, np.fft.ifft(-1j * omega * np.fft.fft(phasor)).real


def interior_energy(kg, x_s):
    interior = np.abs(kg.x) <= x_s
    u = np.fft.irfft(kg.uh, kg.N)[interior]
    v = np.fft.irfft(kg.vh, kg.N)[interior]
    ux = np.fft.irfft(1j * kg.k * kg.uh, kg.N)[interior]
    return kg.dx * np.sum(0.5 * (v**2 + ux**2) + kg.dr.G(u))


def packet(case, dr, L, N, x_s, W, sigma_0, center, carrier):
    solver = LinearKG if isinstance(dr, LinearPDE) else KG
    kg = solver(L, N, dr, x_s, W, sigma_0)
    kg.set_initial(*gaussian_packet(kg, center, carrier))
    energy = kg.energy()
    h, t_end = 0.1, 300.0
    group_velocity = carrier / np.hypot(carrier, np.sqrt(dr.kappa))
    postpassage = (x_s - center + 6 * 8.0) / group_velocity
    returned = []
    for i in range(1, round(t_end / h) + 1):
        kg.step(h)
        if i % 10 == 0 and i * h >= postpassage:
            returned.append(interior_energy(kg, x_s) / energy)
    return dict(case=case, L=L, N=N, x_s=x_s, W=W, sigma_0=sigma_0, center=center,
                carrier=carrier, kappa=dr.kappa, group_velocity=group_velocity,
                width_in_time=8.0 / group_velocity, t_end=t_end, h=h,
                postpassage_start=postpassage, residual_final=returned[-1],
                peak_postpassage_energy=max(returned), absorbed=kg.absorbed / energy,
                energy_defect=(kg.energy() + kg.absorbed) / energy - 1)


def breather(case, L, N, x_s, W, sigma_0):
    kg = KG(L, N, Series([1.0]), x_s, W, sigma_0)
    omega = 0.6
    kg.set_initial(sg(kg.x, 0, omega), sgt(kg.x, 0, omega))
    energy = kg.energy()
    t_end = 20 * 2 * np.pi / omega
    steps = int(np.ceil(t_end / 0.1))
    for _ in range(steps):
        kg.step(t_end / steps)
    return dict(case=case, L=L, N=N, x_s=x_s, W=W, sigma_0=sigma_0,
                absorbed=kg.absorbed / energy, energy_defect=(kg.energy() + kg.absorbed) / energy - 1)


def scatter(omega, kappa, W, sigma_0, plateau, tolerance):
    """Reflectance and transmission through the periodic seam as a symmetric slab.

    The seam joins two tapers with a common plateau of total length 2*plateau.
    Integrate even and odd harmonic solutions from the seam centre to the left
    edge. Their outgoing/incoming amplitude ratios are scattering eigenvalues.
    """
    k = np.sqrt(omega**2 - kappa)

    def rhs(x, state):
        xi = np.clip((W + plateau - abs(x)) / W, 0.0, 1.0)
        sigma = sigma_0 * np.sin(0.5 * np.pi * xi) ** 2
        return np.array([state[1], -(k**2 + 1j * omega * sigma) * state[0]])

    eigenvalues = []
    for initial in ([1 + 0j, 0j], [0j, 1 + 0j]):
        sol = solve_ivp(rhs, (0.0, -W - plateau), initial, method='DOP853',
                        atol=tolerance / 10, rtol=tolerance, max_step=min(0.05, 0.2 / k))
        if not sol.success:
            raise RuntimeError(sol.message)
        u, ux = sol.y[:, -1]
        eigenvalues.append((u - ux / (1j * k)) / (u + ux / (1j * k)))
    even, odd = eigenvalues
    return abs(0.5 * (even + odd)) ** 2, abs(0.5 * (even - odd)) ** 2


def main():
    kappa = Dressed(1.25, 0.5).kappa
    omega = 0.8 * np.sqrt(kappa)
    k3 = np.sqrt((3 * omega)**2 - kappa)
    packets = [packet('R1 near-linear SG', Series([1.0]), 240.0, 2048, 60.0, 40.0, 1.0, -40.0, 2.0),
               packet('Production linearized GSL', LinearPDE(kappa), 140.0, 1024, 45.0, 22.0, 0.8, 0.0, k3)]
    breathers = [breather('R1 SG', 160.0, 2048, 40.0, 30.0, 1.0),
                 breather('Production absorber, SG', 140.0, 1024, 45.0, 22.0, 0.8)]
    scattering = []
    settings = [(22.0, 0.4, 3.0), (16.0, 0.8, 3.0), (22.0, 0.8, 3.0),
                (22.0, 1.2, 3.0), (28.0, 0.8, 3.0), (28.0, 0.8, 2.0)]
    for W, sigma_0, plateau in settings:
        for harmonic in (3, 5, 7):
            arguments = harmonic * omega, kappa, W, sigma_0, plateau
            reflection, transmission = scatter(*arguments, 1e-10)
            r_tight, t_tight = scatter(*arguments, 1e-12)
            scattering.append(dict(W=W, sigma_0=sigma_0, plateau=plateau, harmonic=harmonic,
                                   reflected=reflection, transmitted=transmission,
                                   refined_reflection=r_tight, refined_transmission=t_tight))
    print(json.dumps(dict(packets=packets, breathers=breathers, scattering=scattering), indent=2))


if __name__ == '__main__':
    main()

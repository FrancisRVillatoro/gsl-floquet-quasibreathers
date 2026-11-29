"""Accepted-step diagnostics for the R2 version of Section 7.2.

From this directory run
    OPENBLAS_NUM_THREADS=1 python check_explicit_steps_r2.py R a [steps_per_drive_period]
Omit the last argument for the production run. Each run writes a JSON line.
"""

import argparse
import json

import numpy as np
from scipy.integrate import DOP853

import run_explicit


def check_steps(R, a, target_steps=None):
    b = 0.5
    nu = R / b
    drive_period = 2 * np.pi / nu
    solve_ivp = run_explicit.solve_ivp
    accepted = []

    class TrackedDOP853(DOP853):
        def _step_impl(self):
            start = self.t
            success, message = super()._step_impl()
            if success:
                accepted.append(self.t - start)
            return success, message

    def tracked_solve(*args, **kwargs):
        kwargs['method'] = TrackedDOP853
        return solve_ivp(*args, **kwargs)

    run_explicit.solve_ivp = tracked_solve
    parameters = {} if target_steps is None else {'max_step': drive_period / target_steps}
    try:
        row = run_explicit.run(R, a, b=b, ramp=20, **parameters)
    finally:
        run_explicit.solve_ivp = solve_ivp
    mean_dt = np.mean(accepted)
    row.update(
        num_accepted_steps=len(accepted),
        nu_dt_mean=nu * mean_dt,
        nu_dt_max=nu * max(accepted),
        steps_per_drive_period_mean=drive_period / mean_dt,
        steps_per_drive_period_min=drive_period / max(accepted),
        target_steps_per_drive_period=target_steps,
    )
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('R', type=float)
    parser.add_argument('a', type=float)
    parser.add_argument('target_steps', type=int, nargs='?')
    args = parser.parse_args()
    print(json.dumps(check_steps(args.R, args.a, args.target_steps)), flush=True)

"""Leapfrog half-step velocities appear first order unless compared at t + h / 2 or synced."""

import math

import numpy as np

from physverify import check_order


def leapfrog_harmonic(n_steps: int, h: float) -> tuple[float, float, float]:
    """Advance x'' = -x with leapfrog and return (t_end, x(t_end), v(t_end - h/2))."""
    x = 1.0
    # Initialise v at -h/2 from Taylor expansion of x'(t) = -sin(t) at t = 0.
    v_half = 0.5 * h
    for _ in range(n_steps):
        v_half -= h * x
        x += h * v_half
    return n_steps * h, x, v_half


t_end = 1.0
hs = [t_end / n for n in (20, 40, 80, 160)]
wrong_time_errors = []
synced_errors = []

for h in hs:
    t, x, v_half = leapfrog_harmonic(round(t_end / h), h)
    # Comparing v(t - h/2) against -sin(t) mixes times separated by h/2 -> O(h).
    wrong_time_errors.append(abs(v_half - (-math.sin(t))))
    # Synchronising with a half-kick v(t) = v(t - h/2) - (h/2) * x(t) recovers O(h^2).
    v_sync = v_half - 0.5 * h * x
    synced_errors.append(abs(v_sync - (-math.sin(t))))

print("unsynced velocity:", check_order(np.array(hs), np.array(wrong_time_errors), expected=2).message)
print("synced velocity:", check_order(np.array(hs), np.array(synced_errors), expected=2).message)

# Informational Causal Cone Verification (vOmega Law 40)
# ASCII-safe simulation: verifies finite-speed informational propagation.

import numpy as np

# Domain
N = 400
L = 1.0
x = np.linspace(0, L, N, endpoint=False)
dx = x[1] - x[0]

# Finite propagation speed
c = 0.5

# CFL-stable timestep
dt = 0.5 * dx / c
steps = 300

# Initial localized signal
psi_now = np.zeros(N)
psi_now[N//2] = 1.0  # spike at center
psi_prev = psi_now.copy()

def lap(f):
    return (np.roll(f, -1) - 2*f + np.roll(f, 1)) / dx**2

# Track propagation radius
positions = []

for step in range(steps):
    # wave update
    lap_now = lap(psi_now)
    psi_next = 2*psi_now - psi_prev + (c*dt)**2 * lap_now

    psi_prev, psi_now = psi_now, psi_next

    # measure where signal is non-zero beyond threshold
    idx = np.where(np.abs(psi_now) > 1e-6)[0]
    if len(idx) > 0:
        left = x[idx[0]]
        right = x[idx[-1]]
        positions.append((left, right))

# theoretical causal cone boundary = ± c * t
t = steps * dt
cone_radius = c * t

print("Final measured support:", positions[-1])
print("Theoretical causal cone radius:", cone_radius)

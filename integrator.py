# integrator.py — Velocity-Verlet integration

import numpy as np
from config import DT, MASS, BOX_SIZE
from particles import ParticleState


class VelocityVerletIntegrator:
    """
    Velocity-Verlet integrator (time-reversible, symplectic).

    One timestep requires TWO calls to half_step_velocity(), with
    force recomputation happening between them in simulation.py:

        1. half_step_velocity()   — v(t) → v(t + dt/2)
        2. update_positions()     — x(t) → x(t + dt), wrap PBC
        3. [caller recomputes forces at x(t+dt)]
        4. half_step_velocity()   — v(t+dt/2) → v(t+dt)
        5. update_kinetic_energy()
    """

    def __init__(self):
        self.dt_half: float = DT / 2.0
        self.inv_mass: float = 1.0 / MASS

    def half_step_velocity(self, state: ParticleState) -> None:
        """v += 0.5 * (F/m) * dt"""
        state.vel += self.dt_half * self.inv_mass * state.force

    def update_positions(self, state: ParticleState) -> None:
        """x += v * dt, then wrap into [0, BOX_SIZE) with PBC."""
        state.pos += DT * state.vel
        state.pos %= BOX_SIZE

    def update_kinetic_energy(self, state: ParticleState) -> None:
        """ke[i] = 0.5 * m * |v[i]|²"""
        state.ke = 0.5 * MASS * np.sum(state.vel ** 2, axis=1)

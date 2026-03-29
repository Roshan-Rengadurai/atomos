# particles.py — Central particle state storage using numpy arrays

import numpy as np
from config import BOX_SIZE, MASS, T_INITIAL, N_INITIAL


class ParticleState:
    """
    All particle data stored as contiguous numpy arrays.
    No per-particle Python objects — this is the key to performance.

    Arrays:
        pos   (N, 2)  float64  — positions in LJ units
        vel   (N, 2)  float64  — velocities
        force (N, 2)  float64  — forces at current step
        ke    (N,)    float64  — per-particle kinetic energy
    """

    def __init__(self, n: int):
        self.n: int = n
        self._allocate(n)

    def _allocate(self, n: int) -> None:
        self.pos = np.zeros((n, 2), dtype=np.float64)
        self.vel = np.zeros((n, 2), dtype=np.float64)
        self.force = np.zeros((n, 2), dtype=np.float64)
        self.ke = np.zeros(n, dtype=np.float64)

    def init_lattice(self, temperature: float = T_INITIAL) -> None:
        """
        Place N particles on a square lattice with random Maxwell-Boltzmann
        velocities. Center-of-mass drift is removed by subtracting mean vel.
        """
        n = self.n
        k = int(round(n ** 0.5))
        # Adjust if k^2 != n (handle non-perfect squares gracefully)
        spacing = BOX_SIZE / k

        idx = 0
        for row in range(k):
            for col in range(k):
                if idx >= n:
                    break
                self.pos[idx, 0] = spacing * (col + 0.5)
                self.pos[idx, 1] = spacing * (row + 0.5)
                idx += 1

        # Maxwell-Boltzmann velocities: std = sqrt(k_B * T / m) = sqrt(T) in reduced units
        self.vel = np.random.normal(0.0, np.sqrt(temperature), (n, 2))

        # Remove center-of-mass drift
        self.vel -= self.vel.mean(axis=0)

        self.force[:] = 0.0
        self.ke[:] = 0.5 * MASS * np.sum(self.vel ** 2, axis=1)

    def add_particle(self, pos: np.ndarray, vel: np.ndarray) -> None:
        """Append one particle. pos and vel are shape (2,) arrays."""
        self.pos = np.vstack([self.pos, pos[np.newaxis, :]])
        self.vel = np.vstack([self.vel, vel[np.newaxis, :]])
        self.force = np.vstack([self.force, np.zeros((1, 2))])
        ke_new = 0.5 * MASS * float(np.dot(vel, vel))
        self.ke = np.append(self.ke, ke_new)
        self.n += 1

    def remove_particle(self, idx: int) -> None:
        """Delete particle at index idx."""
        self.pos = np.delete(self.pos, idx, axis=0)
        self.vel = np.delete(self.vel, idx, axis=0)
        self.force = np.delete(self.force, idx, axis=0)
        self.ke = np.delete(self.ke, idx)
        self.n -= 1

    @property
    def total_ke(self) -> float:
        return float(np.sum(self.ke))

    @property
    def temperature(self) -> float:
        """Instantaneous temperature: sum(v²) / (2N) in reduced units."""
        if self.n == 0:
            return 0.0
        return float(np.sum(self.vel ** 2)) / (2.0 * self.n)

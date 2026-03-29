# simulation.py — Orchestrates one complete MD timestep

import numpy as np
from config import N_INITIAL, T_INITIAL, BOX_SIZE, REBUILD_CHECK_INTERVAL
from particles import ParticleState
from forces import NeighborList, compute_forces
from integrator import VelocityVerletIntegrator
from thermostat import VelocityRescalingThermostat


class MDSimulation:
    """
    Coordinates the full velocity-Verlet MD cycle each step.

    Ensemble modes
    --------------
    NVT (default): Velocity-rescaling thermostat keeps temperature near
                   target.  Good for observing phase transitions.
    NVE:           Thermostat disabled.  Total energy E = KE + PE is
                   conserved (up to integrator precision).  Use this to
                   verify energy conservation or study natural dynamics.

    Step sequence
    -------------
    1. half_step_velocity   v(t) → v(t + dt/2)
    2. update_positions     x(t) → x(t + dt), PBC wrap
    3. neighbor list check  rebuild if any particle moved > skin/2
    4. compute_forces       F at new positions
    5. half_step_velocity   v(t+dt/2) → v(t+dt)
    6. update_kinetic_energy
    7. thermostat.step      (NVT only)
    """

    def __init__(self):
        self.state              = ParticleState(N_INITIAL)
        self.nl                 = NeighborList()
        self.integrator         = VelocityVerletIntegrator()
        self.thermostat         = VelocityRescalingThermostat(T_INITIAL)
        self.thermostat_enabled = True   # False → NVE ensemble
        self.step_count         = 0
        self.potential_energy   = 0.0
        self._initialize()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _initialize(self) -> None:
        self.state.init_lattice(self.thermostat.target_temperature)
        self.nl.build(self.state.pos)
        self.potential_energy = compute_forces(self.state, self.nl)

    # ------------------------------------------------------------------
    # Core step
    # ------------------------------------------------------------------

    def step(self) -> None:
        s, integ = self.state, self.integrator

        integ.half_step_velocity(s)
        integ.update_positions(s)

        if self.step_count % REBUILD_CHECK_INTERVAL == 0:
            if self.nl.needs_rebuild(s.pos):
                self.nl.build(s.pos)

        self.potential_energy = compute_forces(s, self.nl)
        integ.half_step_velocity(s)
        integ.update_kinetic_energy(s)

        if self.thermostat_enabled:
            self.thermostat.step(s)

        self.step_count += 1

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def set_target_temperature(self, t: float) -> None:
        self.thermostat.set_target(t)

    def toggle_thermostat(self) -> bool:
        """Toggle NVE ↔ NVT.  Returns True if thermostat is now ON."""
        self.thermostat_enabled = not self.thermostat_enabled
        return self.thermostat_enabled

    def flash_freeze(self) -> None:
        """
        Instantly rescale all velocities to a near-zero temperature (T=0.05).
        Also updates the thermostat target so it stays cold afterward.
        Equivalent to quenching — useful to observe a frozen/glassy state.
        """
        self.thermostat.set_target(0.05)
        self.thermostat._rescale(self.state)
        self.integrator.update_kinetic_energy(self.state)

    def add_particle(self) -> None:
        """Add a particle at a random low-density position."""
        self._place_particle(None)

    def add_particle_at(self, pos: np.ndarray) -> bool:
        """
        Add a particle at a specific LJ-unit position (from mouse click).
        Returns False if the spot is too crowded (< 0.85σ to any neighbour).
        """
        return self._place_particle(pos)

    def _place_particle(self, pos) -> bool:
        rng = np.random.default_rng()
        t   = max(self.thermostat.target_temperature, 0.1)

        for _ in range(60):
            p = rng.uniform(0.0, BOX_SIZE, size=2) if pos is None else np.asarray(pos, dtype=float)
            if self.state.n > 0:
                dr = self.state.pos - p[np.newaxis, :]
                dr -= BOX_SIZE * np.round(dr / BOX_SIZE)
                if float(np.min(np.sum(dr ** 2, axis=1))) < 0.85 ** 2:
                    if pos is not None:
                        return False   # exact position requested — don't retry
                    continue
            vel = rng.normal(0.0, np.sqrt(t), size=2)
            self.state.add_particle(p, vel)
            self.nl.build(self.state.pos)
            self.potential_energy = compute_forces(self.state, self.nl)
            return True
        return False

    def remove_random_particle(self) -> None:
        """Remove one particle chosen at random."""
        if self.state.n <= 1:
            return
        idx = np.random.randint(0, self.state.n)
        self.state.remove_particle(idx)
        self.nl.build(self.state.pos)
        self.potential_energy = compute_forces(self.state, self.nl)

    def set_particle_count(self, target: int) -> None:
        """
        Add or remove particles until the count reaches `target`.
        Rebuilds the neighbour list only once at the end, so this is
        efficient even for large changes.

        Clamped to [1, 800] to keep the simulation performant.
        """
        target = max(1, min(target, 800))
        rng    = np.random.default_rng()
        t      = max(self.thermostat.target_temperature, 0.1)

        while self.state.n < target:
            for _ in range(60):
                pos = rng.uniform(0.0, BOX_SIZE, size=2)
                if self.state.n > 0:
                    dr = self.state.pos - pos[np.newaxis, :]
                    dr -= BOX_SIZE * np.round(dr / BOX_SIZE)
                    if float(np.min(np.sum(dr ** 2, axis=1))) < 0.85 ** 2:
                        continue
                vel = rng.normal(0.0, np.sqrt(t), size=2)
                self.state.add_particle(pos, vel)
                break

        while self.state.n > target:
            idx = np.random.randint(0, self.state.n)
            self.state.remove_particle(idx)

        # Single rebuild after all changes
        self.nl.build(self.state.pos)
        self.potential_energy = compute_forces(self.state, self.nl)

    def reset(self) -> None:
        """Rebuild a fresh square lattice at the initial temperature."""
        self.state = ParticleState(N_INITIAL)
        self.thermostat.set_target(T_INITIAL)
        self.thermostat_enabled = True
        self._initialize()
        self.step_count = 0

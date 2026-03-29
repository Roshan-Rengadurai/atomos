# thermostat.py — Velocity rescaling thermostat

import numpy as np
from config import THERMOSTAT_INTERVAL, T_INITIAL
from particles import ParticleState


class VelocityRescalingThermostat:
    """
    Instantaneous velocity rescaling thermostat.

    Every THERMOSTAT_INTERVAL steps, all velocities are scaled so that
    the instantaneous temperature matches the target. This keeps the
    simulation visually stable and allows clear phase transitions.

    Note: This is not a rigorous NVT ensemble (it doesn't reproduce
    the canonical velocity distribution), but it's standard for
    demonstrations and produces correct qualitative behavior.
    """

    def __init__(self, target_temperature: float = T_INITIAL):
        self.target_temperature: float = max(target_temperature, 0.01)
        self._counter: int = 0

    def step(self, state: ParticleState) -> None:
        self._counter += 1
        if self._counter % THERMOSTAT_INTERVAL == 0:
            self._rescale(state)

    def _rescale(self, state: ParticleState) -> None:
        t_current = state.temperature
        if t_current < 1e-10:
            return
        scale = np.sqrt(self.target_temperature / t_current)
        state.vel *= scale

    def set_target(self, temperature: float) -> None:
        self.target_temperature = max(temperature, 0.01)

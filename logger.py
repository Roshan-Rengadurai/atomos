# logger.py — Record and export simulation data to CSV

import csv
import datetime
from particles import ParticleState

LOG_INTERVAL = 10   # record one row every N simulation steps


class SimLogger:
    """
    Records thermodynamic observables while the simulation runs and
    exports them as a CSV file.

    Usage
    -----
    Press L in the sim to start/stop recording.  When stopped, the
    buffer is automatically written to a timestamped CSV file in the
    current working directory.

    Recorded columns
    ----------------
    step        — simulation step number
    T_measured  — instantaneous temperature (from particle velocities)
    T_target    — thermostat target temperature
    KE          — total kinetic energy
    PE          — total potential energy
    E_total     — KE + PE  (should be flat in NVE mode)
    particles   — number of particles
    phase       — "SOLID" / "LIQUID" / "GAS"  (based on T_target)
    """

    FIELDS = ["step", "T_measured", "T_target", "KE", "PE", "E_total",
              "particles", "phase"]

    def __init__(self):
        self._records:   list[dict] = []
        self._recording: bool       = False

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def toggle(self) -> bool:
        """Start or stop recording.  Returns True if now recording."""
        if self._recording:
            self._recording = False
        else:
            self._records   = []     # fresh buffer on each start
            self._recording = True
        return self._recording

    # ------------------------------------------------------------------
    # Per-step capture
    # ------------------------------------------------------------------

    def record(self, step: int, state: ParticleState,
               pe: float, t_target: float) -> None:
        """Call once per simulation step.  Captures every LOG_INTERVAL steps."""
        if not self._recording or step % LOG_INTERVAL != 0:
            return

        ke = state.total_ke
        if t_target < 0.65:
            phase = "SOLID"
        elif t_target < 1.8:
            phase = "LIQUID"
        else:
            phase = "GAS"

        self._records.append({
            "step":       step,
            "T_measured": round(state.temperature, 6),
            "T_target":   round(t_target, 6),
            "KE":         round(ke, 4),
            "PE":         round(pe, 4),
            "E_total":    round(ke + pe, 4),
            "particles":  state.n,
            "phase":      phase,
        })

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def default_filename(self) -> str:
        """Suggested filename based on the current timestamp."""
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"md_log_{ts}.csv"

    def export(self, filepath: str | None = None) -> str:
        """
        Write the current buffer to a CSV file.

        Parameters
        ----------
        filepath : str or None
            Full path to write.  If None, the file is saved in the
            current working directory with a timestamped name.

        Returns
        -------
        str
            The path that was written, or '' if there was nothing to export.
        """
        if not self._records:
            return ""
        if not filepath:
            filepath = self.default_filename()
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writeheader()
            writer.writerows(self._records)
        return filepath

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def record_count(self) -> int:
        return len(self._records)

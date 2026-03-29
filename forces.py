# forces.py — Lennard-Jones force kernel and Verlet neighbor list

import numpy as np
from config import (
    BOX_SIZE, R_CUT_SQ, R_LIST_SQ, EPSILON, V_SHIFT
)
from particles import ParticleState


class NeighborList:
    """
    Verlet neighbor list. Stores all pairs (i, j) with i < j where
    r_ij < r_list = r_cut + skin at the time of last build.

    The list is rebuilt only when any particle has moved > skin/2
    since the last build, keeping force computation fast.
    """

    def __init__(self):
        self.pairs: np.ndarray = np.empty((0, 2), dtype=np.int32)
        self._pos_at_build: np.ndarray | None = None
        # (skin/2)^2 — trigger rebuild if any particle exceeds this displacement
        from config import SKIN
        self._trigger_sq: float = (SKIN / 2.0) ** 2

    def needs_rebuild(self, pos: np.ndarray) -> bool:
        if self._pos_at_build is None:
            return True
        disp = pos - self._pos_at_build
        # Minimum image for displacement check
        disp -= BOX_SIZE * np.round(disp / BOX_SIZE)
        max_disp_sq = float(np.max(np.sum(disp ** 2, axis=1)))
        return max_disp_sq > self._trigger_sq

    def build(self, pos: np.ndarray) -> None:
        """
        Vectorized O(N²) pair scan. For N≤1000 this is fast in numpy.
        Uses broadcasting to compute all pairwise distances at once.
        """
        n = len(pos)
        if n < 2:
            self.pairs = np.empty((0, 2), dtype=np.int32)
            self._pos_at_build = pos.copy()
            return

        # All pairs (i, j) with i < j
        i_idx, j_idx = np.triu_indices(n, k=1)

        dr = pos[i_idx] - pos[j_idx]                    # (P, 2)
        dr -= BOX_SIZE * np.round(dr / BOX_SIZE)        # minimum image
        r2 = np.sum(dr ** 2, axis=1)                    # (P,)

        mask = r2 < R_LIST_SQ
        self.pairs = np.stack([i_idx[mask], j_idx[mask]], axis=1).astype(np.int32)
        self._pos_at_build = pos.copy()


def compute_forces(state: ParticleState, nl: NeighborList) -> float:
    """
    Compute LJ forces for all pairs in the neighbor list.
    Updates state.force in-place. Returns total potential energy.

    Uses r² exclusively — no sqrt calls in the hot path.

    IMPORTANT: np.add.at is required for force accumulation.
    Regular += with repeated indices silently gives wrong results.
    """
    state.force[:] = 0.0
    pe = 0.0

    if len(nl.pairs) == 0:
        return pe

    i_idx = nl.pairs[:, 0]
    j_idx = nl.pairs[:, 1]

    # Displacement with periodic boundary conditions (minimum image)
    dr = state.pos[i_idx] - state.pos[j_idx]            # (P, 2)
    dr -= BOX_SIZE * np.round(dr / BOX_SIZE)

    r2 = np.sum(dr ** 2, axis=1)                        # (P,)

    # Filter to true cutoff (neighbor list has extra skin)
    mask = r2 < R_CUT_SQ
    if not np.any(mask):
        return pe

    dr = dr[mask]
    r2 = r2[mask]
    i_m = i_idx[mask]
    j_m = j_idx[mask]

    # LJ in terms of r² only
    r2_inv = 1.0 / r2
    r6_inv = r2_inv ** 3
    r12_inv = r6_inv ** 2

    # Shifted potential energy
    pe_pairs = 4.0 * EPSILON * (r12_inv - r6_inv) - V_SHIFT
    pe = float(np.sum(pe_pairs))

    # Force scalar: dV/dr * 1/r = 24ε/r² * (2/r¹² - 1/r⁶)
    f_scalar = 24.0 * EPSILON * (2.0 * r12_inv - r6_inv) * r2_inv  # (P,)

    # Force vectors
    f_vec = f_scalar[:, np.newaxis] * dr                # (P, 2)

    # Accumulate — np.add.at handles repeated indices correctly
    np.add.at(state.force, i_m, f_vec)
    np.add.at(state.force, j_m, -f_vec)

    return pe

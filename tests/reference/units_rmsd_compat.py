"""Minimal, dependency-light compatibility implementation of UniTS ``calc_rmsd``.

This is the matching portion of ``units.eval`` used by the UniTS evaluation
workflow: same-element matching, the 0.5 A genetic threshold, Hungarian
fallback, and optional mirror reflection. It intentionally excludes model and
chemistry utilities from that module so metric post-processing needs only NumPy,
packaging, and pymatgen.
"""

from __future__ import annotations

import math
import time
from typing import Any, cast

import numpy as np
from pymatgen.analysis.molecule_matcher import BruteForceOrderMatcher, HungarianOrderMatcher, KabschMatcher
from pymatgen.core import Molecule

from .units_rmsd_metric import normalize_pymatgen_rmsd, pymatgen_matcher_rmsd


class GeneticOrderMatcher(KabschMatcher):
    """UniTS's thresholded same-element permutation matcher."""

    def __init__(self, target: Molecule, threshold: float, timeout: float | None = None):
        super().__init__(target)
        self.threshold = threshold
        self.timeout = timeout
        self.N = len(target)

    def fit(self, p: Molecule) -> list[tuple[Molecule, float]]:
        out: list[tuple[Molecule, float]] = []
        start_time = time.time()
        for inds in self.permutations(p):
            p_prime = p.copy()
            p_prime._sites = [p_prime[idx] for idx in inds]
            u, v, rmsd = super().match(p_prime)
            for site in p_prime:
                site.coords = np.dot(site.coords, u) + v
            out.append((p_prime, rmsd))
            if self.timeout is not None and time.time() - start_time > self.timeout:
                return []
        return out

    def permutations(self, p: Molecule) -> list[list[int]]:
        p_atoms, q_atoms = p.atomic_numbers, self.target.atomic_numbers
        p_coords, q_coords = p.cart_coords, self.target.cart_coords
        if sorted(p_atoms) != sorted(q_atoms):
            raise ValueError("The number of the same species aren't matching!")

        partial_matches = [[index] for index in range(self.N) if p_atoms[index] == q_atoms[0]]
        start_time = time.time()
        for index in range(1, self.N):
            if self.timeout and time.time() - start_time > self.timeout:
                return []
            target_coords = q_coords[: index + 1]
            target_atom = q_atoms[index]
            target_centroid = target_coords - target_coords.mean(axis=0)
            matches: list[list[int]] = []
            for indices in partial_matches:
                for candidate in range(self.N):
                    if candidate in indices or p_atoms[candidate] != target_atom:
                        continue
                    permutation = [*indices, candidate]
                    pred_coords = p_coords[permutation]
                    pred_centroid = pred_coords - pred_coords.mean(axis=0)
                    rotation = self.kabsch(pred_centroid, target_centroid)
                    rmsd = pymatgen_matcher_rmsd(np.dot(pred_centroid, rotation) - target_centroid)
                    if rmsd <= self.threshold:
                        matches.append(permutation)
            partial_matches = matches
        return partial_matches


def calc_rmsd(
    species: list[int] | np.ndarray,
    truth: np.ndarray,
    pred: np.ndarray,
    threshold: float = 0.5,
    same_order: bool = False,
    ignore_chirality: bool = True,
    timeout: float | None = None,
) -> float:
    """Return the UniTS-compatible molecular RMSD in Angstrom."""
    target = Molecule(species=cast(Any, species), coords=truth)
    candidate = Molecule(species=cast(Any, species), coords=pred)
    rmsd = _rmsd_core(target, candidate, threshold=threshold, same_order=same_order, timeout=timeout)
    if ignore_chirality:
        reflected = Molecule(species=candidate.species, coords=candidate.cart_coords * [1.0, 1.0, -1.0])
        rmsd = min(
            rmsd,
            _rmsd_core(target, reflected, threshold=threshold, same_order=same_order, timeout=timeout),
        )
    return normalize_pymatgen_rmsd(rmsd)


def _rmsd_core(
    target: Molecule,
    candidate: Molecule,
    *,
    threshold: float,
    same_order: bool,
    timeout: float | None,
) -> float:
    _, counts = np.unique(target.atomic_numbers, return_counts=True)
    if same_order:
        _, rmsd = KabschMatcher(target).fit(candidate)
        return float(rmsd)
    permutations = math.prod(math.factorial(int(count)) for count in counts)
    if permutations < 1e4:
        _, rmsd = BruteForceOrderMatcher(target).fit(candidate)
        return float(rmsd)
    pairs = GeneticOrderMatcher(target, threshold=threshold, timeout=timeout).fit(candidate)
    if pairs:
        return float(min(pair[-1] for pair in pairs))
    _, rmsd = HungarianOrderMatcher(target).fit(candidate)
    return float(rmsd)

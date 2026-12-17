"""Replay the real UniTS timeout fixtures against their archived reference scores."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pymatgen.core import Molecule

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd_many, prefix_backend
from tests.reference.units_rmsd_compat import calc_rmsd
from tests.reference.units_rmsd_metric import uses_legacy_pymatgen_rmsd


def report_cases(group):
    """Select the historical cohort of eight timeout-sensitive candidates and two controls."""
    controls = {(831, 0), (2106, 0)}
    return [
        case
        for case in group["candidates"]
        if case["kind"] == "timeout-sensitive" or (group["comparison_index"], case["repeat"]) in controls
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-timeout", action="store_true", help="remove the search time limit for both scorers")
    parser.add_argument("--report-cases", action="store_true", help="use the original ten-candidate subset")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "units_k10"
    groups = json.loads((folder / "cases.json").read_text())
    if uses_legacy_pymatgen_rmsd():
        raise ValueError("The archived scores require the molecular prefix threshold (pymatgen-core >= 2026.5.18)")

    policy = RMSDPolicy(
        allow_reflection=True,
        same_element_permutation=True,
        legacy_orientation=True,
        timeout=None if args.no_timeout else 10,
    )
    # Warm both paths on a small pair, outside the timed replay.
    pair = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    molecular_rmsd_many(pair, pair[None], [1, 1], policy)
    calc_rmsd([1, 1], pair, pair, timeout=policy.timeout)

    library_seconds = upstream_seconds = 0.0
    library_errors, upstream_errors, direct_differences = [], [], []
    for group in groups:
        cases = report_cases(group) if args.report_cases else group["candidates"]
        if not cases:
            continue
        directory = folder / str(group["comparison_index"])
        reference = Molecule.from_file(directory / "reference.xyz")
        atoms = np.array(reference.atomic_numbers)
        coords = reference.cart_coords
        candidates = []
        for case in cases:
            candidate = Molecule.from_file(directory / f"repeat-{case['repeat']}.xyz")
            np.testing.assert_array_equal(candidate.atomic_numbers, atoms)
            candidates.append(candidate.cart_coords)
        candidates = np.stack(candidates)

        start = perf_counter()
        scores = molecular_rmsd_many(coords, candidates, atoms, policy)
        library_seconds += perf_counter() - start
        start = perf_counter()
        upstream = [calc_rmsd(atoms, coords, p, timeout=policy.timeout) for p in candidates]
        upstream_seconds += perf_counter() - start

        for case, score, baseline in zip(cases, scores, upstream, strict=True):
            expected = case.get("oracle_120s_A", case["oracle_10s_A"])
            library_errors.append(abs(score - expected))
            upstream_errors.append(abs(baseline - expected))
            direct_differences.append(abs(score - baseline))
            print(
                f"{directory.name} repeat {case['repeat']}: library={score:.12f}, "
                f"UniTS/pymatgen={baseline:.12f}, archived={expected:.12f} Å",
                flush=True,
            )

    for name, elapsed, errors in (
        (prefix_backend(), library_seconds, library_errors),
        ("UniTS/pymatgen", upstream_seconds, upstream_errors),
    ):
        matches = np.count_nonzero(np.asarray(errors) <= 1e-8)
        print(f"{name}: {elapsed:.3f} s, {matches}/{len(errors)} within 1e-8 Å, max error={max(errors):.4g} Å")
    matches = np.count_nonzero(np.asarray(direct_differences) <= 1e-8)
    print(
        f"Direct comparison: {matches}/{len(direct_differences)} within 1e-8 Å, max Δ={max(direct_differences):.4g} Å"
    )


if __name__ == "__main__":
    main()

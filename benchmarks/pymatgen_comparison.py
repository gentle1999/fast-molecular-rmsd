"""Compare individual matchers on the stored UniTS reference and candidate coordinates."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from timeit import repeat

import numpy as np
from pymatgen.analysis.molecule_matcher import (
    BruteForceOrderMatcher,
    GeneticOrderMatcher,
    HungarianOrderMatcher,
    KabschMatcher,
)
from pymatgen.core import Molecule

from benchmarks.units_k10 import report_cases
from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd_many
from fast_molecular_rmsd.rmsd import _prepare_genetic, prefix_backend
from tests.reference.units_rmsd_metric import normalize_pymatgen_rmsd


def benchmark(matcher_class, policy, groups):
    library_calls = []
    pymatgen_calls = []
    for target, molecules in groups:
        atoms = np.array(target.atomic_numbers)
        coords = np.stack([mol.cart_coords for mol in molecules])
        library_calls.append(partial(molecular_rmsd_many, target.cart_coords, coords, atoms, policy))
        matcher = matcher_class(target)
        pymatgen_calls.extend(partial(matcher.match, mol) for mol in molecules)

    def score_library():
        return [call() for call in library_calls]

    def score_pymatgen():
        return [call()[-1] for call in pymatgen_calls]

    scores = np.concatenate(score_library())
    expected = [normalize_pymatgen_rmsd(score) for score in score_pymatgen()]
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-10)
    max_error = np.max(np.abs(scores - expected))
    library_ms = 1000 * median(repeat(score_library, number=1, repeat=7))
    pymatgen_ms = 1000 * median(repeat(score_pymatgen, number=1, repeat=7))
    print(
        f"{matcher_class.__name__}: candidates={len(scores)}, library={library_ms:.3f} ms, "
        f"pymatgen={pymatgen_ms:.3f} ms, speedup={pymatgen_ms / library_ms:.2f}x, max_abs_error={max_error:.2e} Å"
    )


def benchmark_genetic(groups):
    def library_batch(reference, coords, atoms):
        by_element = {z: np.flatnonzero(atoms == z) for z in np.unique(atoms)}
        search = _prepare_genetic(reference, coords, atoms, by_element)
        return [search(i, pose, timeout=None)[0] for i, pose in enumerate(coords)]

    def reference_score(matcher, molecule):
        return min((score for _, score in matcher.fit(molecule)), default=None)

    # Exercise both paths on a small molecule before the single timed pass.
    pair = Molecule([1, 1], [[0, 0, 0], [1, 0, 0]])
    library_batch(pair.cart_coords, pair.cart_coords[None], np.array(pair.atomic_numbers))
    reference_score(GeneticOrderMatcher(pair, threshold=0.5), pair)

    library_seconds = reference_seconds = 0.0
    comparisons = []
    for target, molecules in groups:
        atoms = np.array(target.atomic_numbers)
        reference = target.cart_coords
        coords = np.stack([mol.cart_coords for mol in molecules])
        matcher = GeneticOrderMatcher(target, threshold=0.5)
        start = perf_counter()
        scores = library_batch(reference, coords, atoms)
        library_seconds += perf_counter() - start
        start = perf_counter()
        expected = [reference_score(matcher, mol) for mol in molecules]
        reference_seconds += perf_counter() - start
        comparisons.extend(zip(scores, expected, strict=True))

    errors = []
    for score, baseline in comparisons:
        assert (score is None) == (baseline is None), "Genetic searches disagree on match presence"
        if baseline is not None:
            normalized = normalize_pymatgen_rmsd(baseline)
            np.testing.assert_allclose(score, normalized, rtol=0, atol=1e-10)
            errors.append(abs(score - normalized))
    print(
        f"GeneticOrderMatcher ({prefix_backend()}): candidates={len(comparisons)}, matched={len(errors)}, "
        f"library={1000 * library_seconds:.3f} ms, pymatgen={1000 * reference_seconds:.3f} ms, "
        f"speedup={reference_seconds / library_seconds:.2f}x, max_abs_error={max(errors, default=np.nan):.2e} Å"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genetic", action="store_true", help="time the standalone genetic search only")
    parser.add_argument("--report-cases", action="store_true", help="use the original ten-candidate subset")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "units_k10"
    groups = []
    brute_groups = []
    for group in json.loads((folder / "cases.json").read_text()):
        cases = report_cases(group) if args.report_cases else group["candidates"]
        if not cases:
            continue
        directory = folder / str(group["comparison_index"])
        target = Molecule.from_file(directory / "reference.xyz")
        molecules = []
        brute_molecules = []
        for case in cases:
            mol = Molecule.from_file(directory / f"repeat-{case['repeat']}.xyz")
            np.testing.assert_array_equal(mol.atomic_numbers, target.atomic_numbers)
            molecules.append(mol)
            if case["kind"] == "brute":
                brute_molecules.append(mol)
        groups.append((target, molecules))
        if brute_molecules:
            brute_groups.append((target, brute_molecules))

    if args.genetic:
        benchmark_genetic(groups)
        return
    benchmark(KabschMatcher, RMSDPolicy(timeout=None), groups)
    benchmark(BruteForceOrderMatcher, RMSDPolicy(same_element_permutation=True, timeout=None), brute_groups)
    benchmark(
        HungarianOrderMatcher,
        RMSDPolicy(same_element_permutation=True, matcher="hungarian", timeout=None, legacy_orientation=True),
        groups,
    )


if __name__ == "__main__":
    main()

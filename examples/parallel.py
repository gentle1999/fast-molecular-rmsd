"""Compare serial scoring with process and thread pools shared across all references."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from pymatgen.core import Molecule

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many


def load_groups():
    root = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "units_k10"
    groups = []
    for entry in json.loads((root / "cases.json").read_text()):
        folder = root / str(entry["comparison_index"])
        reference = Molecule.from_file(folder / "reference.xyz")
        candidates = []
        for case in entry["candidates"]:
            mol = Molecule.from_file(folder / f"repeat-{case['repeat']}.xyz")
            np.testing.assert_array_equal(mol.atomic_numbers, reference.atomic_numbers)
            candidates.append(mol.cart_coords)
        groups.append(
            (entry["comparison_index"], reference.cart_coords, np.stack(candidates), np.array(reference.atomic_numbers))
        )
    return groups


def score_candidate(task):
    pose, reference, atoms, policy = task
    return molecular_rmsd(pose, reference, atoms, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs="+", type=int, default=[4])
    parser.add_argument("--repeats", type=int, default=1, help="full runs per configuration")
    args = parser.parse_args()
    if min(args.workers) < 1 or args.repeats < 1:
        parser.error("--workers and --repeats must be positive")

    groups = load_groups()
    policy = RMSDPolicy(allow_reflection=True, same_element_permutation=True, legacy_orientation=True, timeout=None)
    tasks = [(pose, ref, atoms, policy) for _, ref, poses, atoms in groups for pose in poses]
    expected = None
    modes = {"serial": nullcontext}
    for n in args.workers:
        modes[f"{n} processes"] = partial(ProcessPoolExecutor, max_workers=n, mp_context=get_context("spawn"))
        modes[f"{n} threads"] = partial(ThreadPoolExecutor, max_workers=n)
    timings = {mode: [] for mode in modes}
    errors = dict.fromkeys(modes, 0.0)
    for _ in range(args.repeats):
        for mode, make_pool in modes.items():
            start = perf_counter()
            with make_pool() as pool:
                if pool is None:
                    scores = np.concatenate(
                        [molecular_rmsd_many(ref, poses, atoms, policy) for _, ref, poses, atoms in groups]
                    )
                else:
                    # One ordered map lets workers start the next group while an earlier candidate is still running.
                    scores = np.fromiter(pool.map(score_candidate, tasks), dtype=float, count=len(tasks))
            timings[mode].append(perf_counter() - start)
            if expected is None:
                expected = scores
            np.testing.assert_allclose(scores, expected, atol=1e-10, rtol=0)
            errors[mode] = max(errors[mode], np.max(np.abs(scores - expected)))
            print(f"{mode}: {timings[mode][-1]:.3f} s", flush=True)
    baseline = median(timings["serial"])
    for mode, runs in timings.items():
        elapsed = median(runs)
        print(f"{mode}: median={elapsed:.3f} s, speedup={baseline / elapsed:.2f}x, max |Δ|={errors[mode]:.2e} Å")


if __name__ == "__main__":
    main()

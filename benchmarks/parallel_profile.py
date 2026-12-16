"""Measure candidate imbalance and the cost of waiting after each reference group."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from time import perf_counter, thread_time

import numpy as np

from examples.parallel import load_groups
from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd_many


def timed_candidate(task):
    reference, pose, atoms, policy = task
    start = perf_counter()
    cpu_start = thread_time()
    score = molecular_rmsd_many(reference, pose[None], atoms, policy)[0]
    return score, start, perf_counter(), thread_time() - cpu_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    policy = RMSDPolicy(allow_reflection=True, same_element_permutation=True, legacy_orientation=True, timeout=None)
    groups = load_groups()
    batches = [[(ref, pose, atoms, policy) for pose in poses] for _, ref, poses, atoms in groups]
    flat = [task for batch in batches for task in batch]

    # Warm the scoring imports before measuring the isolated costs of individual candidates.
    timed_candidate(flat[0])
    expected = []
    longest_sum = 0.0
    for (ref_id, _, _, _), batch in zip(groups, batches, strict=True):
        results = [timed_candidate(task) for task in batch]
        times = np.array([end - start for _, start, end, _ in results])
        longest_sum += times.max()
        expected.extend(score for score, *_ in results)
        print(f"{ref_id}: total={times.sum():.3f}s, longest={times.max():.3f}s, median={np.median(times):.3f}s")
    print(f"Sum of longest isolated candidate times per reference: {longest_sum:.3f}s")

    for mode, make_pool in [
        ("process", partial(ProcessPoolExecutor, mp_context=get_context("spawn"))),
        ("thread", ThreadPoolExecutor),
    ]:
        for schedule, submissions in [("grouped", batches), ("flat", [flat])]:
            results = []
            start = perf_counter()
            with make_pool(max_workers=args.workers) as pool:
                for batch in submissions:
                    results.extend(pool.map(timed_candidate, batch))
            end = perf_counter()
            scores, starts, ends, cpu = np.array(results).T
            np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-10)
            print(
                f"{mode}/{schedule}: total={end - start:.3f}s, time to first task={starts.min() - start:.3f}s, "
                f"time after last task={end - ends.max():.3f}s, "
                f"mean scoring CPU cores={cpu.sum() / (end - start):.2f}"
            )


if __name__ == "__main__":
    main()

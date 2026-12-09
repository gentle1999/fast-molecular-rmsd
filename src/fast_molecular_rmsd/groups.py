"""Offline scoring of multiple independent references and their candidate arrays."""

from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial

import numpy as np

from .rmsd import RMSDPolicy, molecular_rmsd_many


def _score_candidates(task, *, policy):
    reference, candidates, atoms = task
    return molecular_rmsd_many(reference, candidates, atoms, policy)


def iter_rmsd_chunks(
    groups: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    policy: RMSDPolicy,
    *,
    jobs: int = 1,
) -> Iterator[tuple[int, slice, np.ndarray]]:
    """Yield (group index, candidate slice, scores) for (reference, candidates, atoms) groups in order."""
    if jobs < 1:
        raise ValueError(f"jobs must be positive, got {jobs}")
    split = jobs > 1 and policy.same_element_permutation and policy.matcher == "units-upstream"
    parts: list[tuple[int, slice]] = []
    for i, (_, candidates, _) in enumerate(groups):
        if split and len(candidates) > 2:
            parts.extend((i, slice(j, j + 2)) for j in range(0, len(candidates), 2))
        else:
            parts.append((i, slice(None)))
    inputs = ((groups[i][0], groups[i][1][part], groups[i][2]) for i, part in parts)
    worker = partial(_score_candidates, policy=policy)
    pool_context = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 and parts else nullcontext()
    with pool_context as pool:
        chunksize = 1 if split else max(1, min(32, len(parts) // (jobs * 4)))
        values = map(worker, inputs) if pool is None else pool.map(worker, inputs, chunksize=chunksize)
        for (i, part), scores in zip(parts, values, strict=True):
            yield i, part, scores

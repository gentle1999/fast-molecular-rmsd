"""Time shared-reference scoring on reproducible synthetic candidate coordinates."""

import argparse
from time import perf_counter

import numpy as np

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many, prefix_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    rng = np.random.default_rng(17)
    atoms = np.array([6] * 8 + [1, 1, 7, 8])
    q = rng.normal(size=(len(atoms), 3))
    ps = q + rng.normal(scale=0.3, size=(args.repeats, *q.shape))
    policy = RMSDPolicy(True, True, timeout=None)
    molecular_rmsd_many(q, ps[:1], atoms, policy)
    start = perf_counter()
    scores = molecular_rmsd_many(q, ps, atoms, policy)
    batched = perf_counter() - start
    start = perf_counter()
    individual = [molecular_rmsd(p, q, atoms, policy) for p in ps]
    scalar = perf_counter() - start
    print(
        f"{prefix_backend()}  K={len(ps)}  batched={batched:.4f}s  scalar={scalar:.4f}s  "
        f"max_abs_delta={np.max(np.abs(scores - individual)):.3g} Å"
    )


if __name__ == "__main__":
    main()

# Scoring molecular geometries

The two switches independently control whole-molecule reflection and permutations of atoms of the same element.
The default uses a proper Kabsch rotation with fixed atom correspondence.

## Shared-reference scoring

```python
import numpy as np
from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many

reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
atoms = np.array([6, 1, 1, 8])  # atomic numbers in input row order
candidates = np.stack([reference + 2, reference[[0, 2, 1, 3]]])
policy = RMSDPolicy(allow_reflection=True, same_element_permutation=True, timeout=None)
scores = molecular_rmsd_many(reference, candidates, atoms, policy)
assert scores.shape == (2,) and max(scores) < 1e-10
```

Inputs have shapes `[N, 3]`, `[K, N, 3]`, and `[N]`. Every candidate uses the reference element row sequence.
Scores follow candidate input order. Each score is the square root of the mean **squared Euclidean distance per atom**.
NumPy scores are FP64. Tensor results follow the candidates' device and dtype.
For one pair use `molecular_rmsd(candidate, reference, atoms, policy)`.

## Choosing a matcher

| Calculation | How to call it |
| --- | --- |
| Full UniTS workflow | Use the policy in the example above. It allows reflection, matches atoms within each element and runs the prefix search without a time limit. |
| Kabsch | Call `molecular_rmsd_many(reference, candidates)` with the defaults for fixed atom correspondence. |
| Hungarian | Pass `atoms` and `RMSDPolicy(same_element_permutation=True, matcher="hungarian")` to select Hungarian directly. |
| Brute-force | The UniTS policy selects exhaustive search when the product of the factorials of the element counts is below 10,000. |
| GeneticOrderMatcher | For larger permutation spaces the UniTS policy uses thresholded prefix search with Hungarian fallback. The standalone genetic benchmark isolates this stage internally. |

For a single NumPy candidate, pass an empty list as `branches` to record the selected path.
This example has two interchangeable hydrogens, giving two possible assignments:

```python
branches = []
score = molecular_rmsd(candidates[1], reference, atoms, policy, branches=branches)
assert score < 1e-10
assert branches == ["brute", "brute"]  # original and reflected candidate, respectively
```

With reordering enabled, the default `matcher="units-upstream"` follows the UniTS evaluation strategy.
It enumerates small permutation spaces and otherwise searches prefixes with a 0.5 Å threshold, falling back to
principal-axis alignment and element-wise Hungarian assignment. The prefix cutoff and wall-clock timeout can
affect the selected assignment. This policy does not promise a global minimum over all permutations.
By default each candidate and parity has a 10-second search budget. Use `timeout=None` to disable the time limit.
The installed pymatgen version, if present, selects the historical coordinate-wise prefix threshold for releases
before 2026.5.18. Without pymatgen the molecular threshold applies. Element assignments use geometry and species,
so they may exchange atoms with different bonding environments.

### Orientation and reproducibility

Both `matcher="hungarian"` and the UniTS Hungarian fallback try the four proper sign choices
of a right-handed molecular frame. Small distortions can rotate the principal axes when two
moments are close. If the gap in either structure is at most 1% of its largest moment, the
matcher also compares both structures in frames defined by the farthest site and the
site farthest from its axis. For repeated moments this frame replaces the ambiguous principal
frame. If only one pair of moments is close across both inputs, a further trial preserves
the isolated principal axis and projects the sites onto the plane perpendicular to it.
This covers both oblate and prolate symmetric tops. Ties favor the higher atomic number,
then the sorted distances to sites of each element.
Sites with identical keys still follow input order. Linear molecules need only one axis.

The matcher tries up to three frame pairs. Each pair gives four assignments, or eight
with `allow_reflection=True`. The matcher
keeps the smallest Kabsch RMSD. FP64 assignment costs are rounded to 11 decimal places to
stabilize symmetry ties. The final fit uses unrounded coordinates.

Tensor candidates can run ordered fits and explicit Hungarian matching on an accelerator.
Ambiguous frames are resolved on CPU in FP64. UniTS prefix scoring also uses CPU FP64.
Use `timeout=None` to keep elapsed time from changing the search path across runs.

To replay version 0.1.0 or the archived pymatgen comparisons, add `legacy_orientation=True` to
the policy and use the original coordinate orientations. This selects the CPU single-axis
algorithm, which leaves a free rotation about the aligned axis and can change the assignment
when an input rotates. `policy.metadata()` records this option. Fixed-order fits, exhaustive
search and successful prefix matches are unchanged.

## Multiple references and repeated calls

For a shared reference, pass a standard Python executor to `molecular_rmsd_many`.
The CPU UniTS policy distributes candidates across workers when the batch contains at least two.
For multiple references, the [parallel scoring example](../examples/parallel.py) puts one task per
candidate from all groups into a single `pool.map` call. Each task carries its own reference and
atomic numbers. Workers can start the next group as soon as they are free, and results follow the
original group and candidate order. From a checkout with the development dependencies installed,
run the example on the 200 real candidates:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python examples/parallel.py --workers 4
```

For offline NumPy data, pass a sequence of `(reference, candidates, atomic_numbers)` tuples to
`iter_rmsd_chunks(groups, policy, jobs=4)`. It yields `(group_index, candidate_slice, scores)` in input order.
With multiple workers, compatible matching splits a group's candidates into pairs.
For latency-sensitive calls use `with rmsd_worker_pool(policy, repeats=10) as pool:` and pass
`executor=pool` to successive calls to `molecular_rmsd_many`. The first submission starts the workers.
In a standalone Python script, put multiprocessing calls inside the `if __name__ == "__main__":` entry point.

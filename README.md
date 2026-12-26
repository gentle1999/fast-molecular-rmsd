# fast-molecular-rmsd

**English** · [简体中文](README.zh-CN.md)

[![CI on main](https://github.com/gentle1999/fast-molecular-rmsd/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/gentle1999/fast-molecular-rmsd/actions/workflows/test.yml?query=branch%3Amain)
[![Type checker: ty](https://img.shields.io/badge/type%20checker-ty-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/.github/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/fast-molecular-rmsd)](https://pypi.org/project/fast-molecular-rmsd/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/pyproject.toml)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/LICENSE)

`fast-molecular-rmsd` computes the root-mean-square deviation (RMSD) of many candidate molecular
geometries against one reference. You can keep atom correspondence fixed or let the library
match atoms of the same element.

The project began as a standalone, accelerated reimplementation of [pymatgen][ong]'s molecular RMSD
strategies. It also corrects a **rotation-dependent error** in the original
`HungarianOrderMatcher` strategy. In both NumPy and PyTorch, the Hungarian matcher uses a
full molecular frame so that rotating either input preserves the RMSD.

The library supports fixed-order [Kabsch fits][kabsch], exhaustive search over same-element permutations,
the prefix search used by `GeneticOrderMatcher` and [Hungarian matching][kuhn]. You can run all four
without installing pymatgen.

## Quick start

Requires Python 3.10 or later. The release workflow builds native wheels for Linux (x86-64
and ARM64), macOS (Intel and Apple silicon) and Windows (x64).

```sh
pip install fast-molecular-rmsd
```

By default, the library keeps atoms in input order and fits each candidate by translation and
rotation. With coordinates in ångströms (Å), translating this two-atom molecule gives 0 Å RMSD
and doubling its bond length gives 0.5 Å.

```python
import numpy as np
from fast_molecular_rmsd import molecular_rmsd_many

reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
candidates = np.stack([reference + 3, reference * 2])
scores = molecular_rmsd_many(reference, candidates)
np.testing.assert_allclose(scores, [0.0, 0.5], atol=1e-12)
```

## Rotation-invariant Hungarian matching

The [original pymatgen matcher][matcher] aligned one principal axis before assigning atoms of the same element.
That left the molecule free to turn about the aligned axis. Depending on the input orientation,
the Hungarian algorithm could then pair different atoms. The final Kabsch fit could rotate the
molecule, but it could no longer change those pairs.

In this four-atom example, the second candidate is the reference rotated 180° about the z-axis.
The Hungarian matcher returns zero for both candidates to within floating-point precision.

```python
import numpy as np
from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd_many

atoms = np.array([6, 1, 1, 8])  # C, H, H, O
reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float)
candidates = np.stack([reference, reference * [-1, -1, 1]])
policy = RMSDPolicy(same_element_permutation=True, matcher="hungarian")
scores = molecular_rmsd_many(reference, candidates, atoms, policy)
np.testing.assert_allclose(scores, [0.0, 0.0], atol=1e-12)
```

| Hungarian matcher | Original (Å) | Rotated (Å) |
| --- | ---: | ---: |
| pymatgen-core 2026.12.3 | 0.000000 | 1.007185 |
| fast-molecular-rmsd 0.1.0 (single axis) | 0.000000 | 1.007185 |
| fast-molecular-rmsd (full molecular frame) | 0.000000 | 0.000000 |

The original matcher swapped the two hydrogens after rotation. The corrected matcher expresses
each geometry in a right-handed molecular frame, tries all four axis sign combinations that
preserve handedness and keeps the lowest Kabsch RMSD. For nearly symmetric molecules, it also
tries frames defined by atom positions. When two principal moments coincide, an additional
trial keeps the unique axis and uses projected atom positions to orient the other two axes. Set
`allow_reflection=True` to include mirror images as well.

Same-element matching uses atomic numbers and coordinates. It can pair atoms with different
bonding environments. For a comparison with methods that preserve molecular connectivity,
see [Meli and Biggin (2020)][spyrmsd].

### Compatibility with version 0.1.0

The correction applies to `matcher="hungarian"` and to the UniTS fallback when prefix search
prunes all matches or times out. Fixed-order fits, exhaustive searches and successful prefix
matches are unchanged. Hungarian matching remains a heuristic and can miss the global minimum
over all same-element permutations.

To reproduce scores from version 0.1.0, add `legacy_orientation=True` to your matching policy
and use the original coordinate orientations. See [matcher selection and search limits](docs/usage.md#choosing-a-matcher).

The [rotation regression tests](tests/test_rotation_invariance.py) check that independently
rotating the candidate and reference preserves the score, even when the RMSD is nonzero.
The [UniTS tests](tests/test_units_k10_fixtures.py) check the same property on 30 real candidates
with an absolute tolerance of 1e-9 Å.

## CPU performance and agreement with pymatgen

With the **original single-axis matcher** (`legacy_orientation=True`), the full UniTS
workflow ran **60.12× faster on the Intel Core i7-14700K** and **123.39× faster on the Kunpeng 920**
than the UniTS/pymatgen reference on each CPU. All comparisons use the original algorithm
for both direct Hungarian matching and the UniTS fallback.

Both platforms used the same 20 reference structures from [UniTS-Lib](https://doi.org/10.6084/m9.figshare.31338676)
(10–231 atoms) and 200 candidate structures. Each serial calculation used the stored coordinates,
one BLAS thread and no search time limit. Timings exclude XYZ file loading.

### Intel Core i7-14700K · WSL2 (x86-64)

These measurements used NumPy 2.5.5 and pymatgen-core 2026.12.3.

| Calculation | Candidates | This library (total ms) | pymatgen reference (total ms) | Speedup | Max absolute RMSD difference (Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full UniTS workflow | 200 | 5,158 | 310,080 | **60.12×** | 1.78e-15 |
| Kabsch (fixed order) | 200 | 1.274 | 15.744 | 12.36× | 2.66e-15 |
| Brute-force | 20/200 | 64.583 | 457.642 | 7.09× | 4.44e-16 |
| GeneticOrderMatcher | 200 (33 matched) | 2,985.282 | 165,912.789 | **55.58×** | 6.66e-16 |
| Hungarian | 200 | 72.747 | 142.084 | 1.95× | 1.78e-15 |

### Kunpeng 920 · Linux (aarch64)

These measurements used NumPy 2.4.6 and pymatgen-core 2026.10.31.

| Calculation | Candidates | This library (total ms) | pymatgen reference (total ms) | Speedup | Max absolute RMSD difference (Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full UniTS workflow | 200 | 17,185 | 2,120,443 | **123.39×** | 1.33e-15 |
| Kabsch (fixed order) | 200 | 5.677 | 78.374 | 13.81× | 6.22e-15 |
| Brute-force | 20/200 | 202.822 | 2,968.496 | 14.64× | 8.88e-16 |
| GeneticOrderMatcher | 200 (33 matched) | 9,920.748 | 1,083,642.999 | **109.23×** | 3.33e-16 |
| Hungarian | 200 | 285.167 | 581.764 | 2.04× | 1.78e-15 |

### Timing and numerical checks on both CPUs

The full workflow compares the native backend with the UniTS-style pymatgen reference in one warmed,
serial run with reflection and same-element matching enabled. Both reproduced all 200 archived scores
within 1e-8 Å. [Run the full workflow](docs/development.md#real-units-timeout-cases)

All individual matchers ran with reflection disabled. The genetic row compares the library's prefix search
with pymatgen's `GeneticOrderMatcher.fit()` in one warmed pass with Hungarian fallback disabled. Both found
matches for the same 33 candidates at the 0.5 Å threshold. Total time covers all 200 searches, and the
reported error compares the lowest RMSD for each of the 33 matches.

Kabsch, brute-force and Hungarian times are medians of seven warmed runs. Each run uses one
library batch call per reference or one pymatgen `match()` call per candidate with prebuilt molecules
and matchers. Brute-force covers ten candidates each from references 2106 and 1716 (72 and 2,880
permutations per candidate, respectively). Each of the other 180 candidates has at least 4,877,107,200
same-element permutations, making exhaustive enumeration impractical.
[Run the matcher comparison](docs/development.md#pymatgen-benchmark)

### Parallel scoring on 200 candidates

Speedups here are relative to **this library's serial run on the same CPU**. Each time is the
median of three full UniTS runs with `legacy_orientation=True`, no search time limit and one
BLAS thread per worker. The serial run batches ten candidates per reference. Each parallel run
submits all 200 candidates to one queue and includes pool startup and shutdown. On both CPUs,
every parallel configuration reproduced all 200 serial RMSDs exactly.

#### Intel Core i7-14700K

| Workers | Process pool (s) | Speedup vs. serial | Thread pool (s) | Speedup vs. serial |
| ---: | ---: | ---: | ---: | ---: |
| 1 (serial, no pool) | 5.582 | 1.00× | 5.582 | 1.00× |
| 2 | 3.149 | 1.77× | 3.838 | 1.45× |
| 4 | 1.791 | 3.12× | 6.694 | 0.83× |
| 8 | 1.553 | 3.59× | 8.842 | 0.63× |

Eight processes gave the shortest time at **1.553 s (3.59×)**. Two threads beat the serial
baseline, while four and eight threads took longer than serial execution.

#### Kunpeng 920

| Workers | Process pool (s) | Speedup vs. serial | Thread pool (s) | Speedup vs. serial |
| ---: | ---: | ---: | ---: | ---: |
| 1 (serial, no pool) | 17.023 | 1.00× | 17.023 | 1.00× |
| 2 | 9.552 | 1.78× | 9.791 | 1.74× |
| 4 | 5.256 | 3.24× | 6.437 | 2.64× |
| 8 | 4.023 | 4.23× | 7.112 | 2.39× |

The original seven groups accounted for 85% of the time spent scoring all 200 candidates individually.
For reference 1855, one candidate took 2.364 s out of the group's 2.517 s. In a separate eight-worker
run, submitting all 200 candidates together reduced process-pool time from 6.814 to 4.041 s
and thread-pool time from 8.064 to 6.574 s.

#### Reproduce the parallel benchmarks

Run the example from the repository root. The [scheduling comparison](docs/development.md#parallel-scheduling)
also measures the cost of waiting for each reference group to finish on both CPUs.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python examples/parallel.py --workers 2 4 8 --repeats 3
```

### Ascend 910B3 numerical regression

All 33 Ascend tests passed on a 910B3 using the aarch64 wheel with CANN 9.0.0, Python 3.11.15,
PyTorch 2.9.0+cpu, torch-npu 2.9.0.post6 and pymatgen-core 2026.8.30. The full suite passed
105 tests and skipped seven CUDA tests because CUDA was unavailable.

All 200 real candidates across 20 references met the **2e-5 Å absolute RMSD tolerance** (`rtol=0`)
in both checks. Fixed-order Kabsch ran on the NPU in FP32 and matched version-normalized pymatgen
scores. The full UniTS workflow copied the NPU coordinates to the CPU for FP64 same-element matching
and RMSD scoring, including both mirror orientations. It returned FP32 scores on the NPU and matched
the archived UniTS values. [Reproduce the Ascend tests](docs/development.md#ascend-hardware-regression)

## Documentation

- [Building the native extension on macOS and Windows](docs/installation.md#native-builds-on-macos-and-windows)
- [NVIDIA CUDA installation](docs/installation.md#nvidia-cuda) and [Ascend NPU installation](docs/installation.md#ascend-npu)
- [Scoring, atom matching and parallel processing](docs/usage.md)
- [Testing, builds, versioning and licensing](docs/development.md)

## References

1. S. P. Ong et al. (2013). [Python Materials Genomics (pymatgen): A robust, open-source Python library for materials analysis][ong]. *Computational Materials Science* 68, 314–319.
2. W. Kabsch (1976). [A solution for the best rotation to relate two sets of vectors][kabsch]. *Acta Crystallographica Section A* 32, 922–923.
3. H. W. Kuhn (1955). [The Hungarian method for the assignment problem][kuhn]. *Naval Research Logistics Quarterly* 2, 83–97.
4. R. Meli and P. C. Biggin (2020). [spyrmsd: symmetry-corrected RMSD calculations in Python][spyrmsd]. *Journal of Cheminformatics* 12, 49.

[ong]: https://doi.org/10.1016/j.commatsci.2012.10.028
[kabsch]: https://doi.org/10.1107/S0567739476001873
[kuhn]: https://doi.org/10.1002/nav.3800020109
[spyrmsd]: https://doi.org/10.1186/s13321-020-00455-2
[matcher]: https://github.com/materialsproject/pymatgen-core/blob/v2026.12.3/src/pymatgen/core/molecule_matcher.py#L964-L1090

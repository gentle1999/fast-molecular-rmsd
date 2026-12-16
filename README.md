# fast-molecular-rmsd

[![CI on main](https://github.com/gentle1999/fast-molecular-rmsd/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/gentle1999/fast-molecular-rmsd/actions/workflows/test.yml?query=branch%3Amain)
[![Type checker: ty](https://img.shields.io/badge/type%20checker-ty-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/.github/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/fast-molecular-rmsd)](https://pypi.org/project/fast-molecular-rmsd/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/pyproject.toml)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/LICENSE)

A fast batch calculator for molecular RMSD (Å). Score many candidate geometries against one
reference using fixed atom correspondence or same-element matching.

## Install

```sh
pip install fast-molecular-rmsd
```

## Minimal example

```python
import numpy as np
from fast_molecular_rmsd import molecular_rmsd_many

reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
candidates = np.stack([reference + 3, reference * 2])
scores = molecular_rmsd_many(reference, candidates)
np.testing.assert_allclose(scores, [0.0, 0.5], atol=1e-12)
```

## Same-element matching

With `RMSDPolicy(same_element_permutation=True)`, Hungarian assignment now uses a full molecular
frame so independent rotations of the input geometries preserve the fit. Reflection stays disabled
unless requested. Scores can change relative to version 0.1.0, including when prefix search falls
back to Hungarian assignment. [Choosing a matcher](docs/usage.md#choosing-a-matcher) explains the
search limits and how to replay older scores.

## Performance and numerical agreement

These historical measurements use the single-axis pymatgen convention. The comparison scripts
select `legacy_orientation=True` to reproduce them. The timings below apply to that convention.

The serial pymatgen comparison and the parallel benchmark use the same 200 candidates from 20
references (10–231 atoms), selected from a 4,400-candidate UniTS run.
All timing runs used the stored coordinates with **no search time limit** on a Kunpeng 920 CPU with one BLAS
thread (NumPy 2.4.6, pymatgen-core 2026.10.31). Totals exclude XYZ file loading.

| Calculation | Candidates | This library (total ms) | pymatgen reference (total ms) | Speedup | Max absolute RMSD difference (Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full UniTS workflow | 200 | 17,185 | 2,120,443 | **123.39×** | 1.33e-15 |
| Kabsch (fixed order) | 200 | 5.677 | 78.374 | 13.81× | 6.22e-15 |
| Brute-force | 20/200 | 202.822 | 2,968.496 | 14.64× | 8.88e-16 |
| GeneticOrderMatcher | 200 (33 matched) | 9,920.748 | 1,083,642.999 | **109.23×** | 3.33e-16 |
| Hungarian | 200 | 285.167 | 581.764 | 2.04× | 1.78e-15 |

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

Times are medians of three unlimited runs of this library's full UniTS workflow. Each parallel run
submits candidates from all 20 references in a single queue and includes pool startup and shutdown. All worker configurations
reproduced the 200 serial RMSDs exactly.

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
[Run the scheduling comparison](docs/development.md#parallel-scheduling)

Run the example from the repository root:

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

- [NVIDIA CUDA installation](docs/installation.md#nvidia-cuda) and [Ascend NPU installation](docs/installation.md#ascend-npu)
- [Scoring, atom matching and parallel processing](docs/usage.md)
- [Testing, builds, versioning and licensing](docs/development.md)

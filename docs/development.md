# Development

## Verification

From a checkout, use the locked development environment.

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -q
uv run python benchmarks/score.py --repeats 10
uv build
```

Builds derive the package version from Git. A clean commit tagged `v1.2.3` builds version `1.2.3`.
Commits after a release tag get a development version. Source distributions preserve the version for wheel builds.

The development dependencies include pymatgen and PyTorch. The pymatgen regressions run on NumPy and
PyTorch CPU by default. They also run on CUDA or Ascend when the installed PyTorch backend reports an
available device. From an activated accelerator environment, run `python -m pytest tests/test_pymatgen_rmsd.py`.
The tensor checks cover shared-reference scoring and flat molecular batches. CPU and CUDA use FP64
with an absolute tolerance of 1e-10 Å. Ascend uses FP32 with an absolute tolerance of 2e-5 Å.

The comparison uses the installed `pymatgen-core` version, falling back to `pymatgen` for older, monolithic
installations. Before 2026.5.18 the matchers averaged over the three coordinates per atom, so the tests
multiply their raw RMSD by √3. From 2026.5.18 onward the matcher already returns per-atom RMSD.
A bond stretched from 2 Å to 4 Å gives an independent check of 1 Å under both conventions after conversion.
[Upstream release notes](https://github.com/materialsproject/pymatgen-core/releases/tag/v2026.5.18)

In an activated hardware-specific environment, use `python` to run your code with its installed wheels.
The `benchmarks/score.py` script compares this library's batched and scalar-loop timings.

### Ascend hardware regression

From the checkout with the [Ascend environment](installation.md#ascend-npu) activated, install the test
dependencies and run the NPU cases. Set `ASCEND_RT_VISIBLE_DEVICES` to the physical device you intend to use.

```sh
uv pip install '.[test]'
export ASCEND_RT_VISIBLE_DEVICES=0 RMSD_TEST_NPU=1
python -c "import torch, torch_npu; print(torch.npu.get_device_name(0), torch.ones(1, device='npu').item())"
python -m pytest -q -rs -k 'npu or ascend'
```

The real-coordinate tests score all 200 candidates in FP32 and check the result device and dtype.
They compare on-device Kabsch with version-normalized pymatgen RMSD, and the full UniTS tensor
path (CPU FP64 search, scores returned on the NPU) with the archived values. Both comparisons
use an absolute tolerance of 2e-5 Å. The other NPU tests cover Hungarian assignment, degenerate
principal axes, and flat versus shared-reference batches.

On an Ascend 910B3 with CANN 9.0.0, Python 3.11.15, PyTorch 2.9.0+cpu, torch-npu 2.9.0.post6
and pymatgen-core 2026.8.30, all 33 Ascend cases passed against the installed aarch64 wheel.
The full suite on this host passed 105 tests and skipped the seven CUDA cases.

## pymatgen benchmark

The benchmark scripts and the parallel example select `legacy_orientation=True` for historical
pymatgen agreement. The default orientation is tested separately in
[`test_rotation_invariance.py`](../tests/test_rotation_invariance.py) and on real UniTS candidates.

From the checkout with the development environment activated, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.pymatgen_comparison
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.pymatgen_comparison --genetic
```

The README measurements used Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, pymatgen 2026.10.24 and
pymatgen-core 2026.10.31 on Linux aarch64. The script reads the original XYZ coordinates listed in the
[UniTS fixture manifest](../tests/fixtures/units_k10/cases.json). Kabsch and Hungarian score every candidate.
Brute-force uses the 20 cases marked `brute` (references 1716 and 2106, repeats 0–9).
The Kabsch, brute-force and Hungarian timings are medians of
seven full passes after checking every score against version-normalized pymatgen RMSD to within 1e-10 Å.
File loading, molecule and matcher construction, and numerical checks are outside the timed region.

The `--genetic` run compares the library's prefix search with pymatgen's `GeneticOrderMatcher.fit()`
in one warmed serial pass at the UniTS threshold of 0.5 Å with reflection disabled and no time limit
or Hungarian fallback. Each attempted search counts toward elapsed time. The benchmark checks match
presence for every candidate. For each successful search, it compares the library score with the
smallest version-normalized RMSD returned by pymatgen.
For the 200-candidate serial comparison, the full workflow, genetic search and remaining matcher
benchmarks ran on Linux CPUs 19, 115 and 65 respectively, on three different sockets. Each benchmark
scored the library and reference implementations serially on its assigned CPU with one BLAS thread.
[Benchmark source](../benchmarks/pymatgen_comparison.py)

### Real UniTS timeout cases

Run the replay from the same environment with the native prefix filter enabled.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.units_k10 --no-timeout
python -m pytest -q tests/test_units_k10_fixtures.py
```

The command above scores all 200 candidates, ten per reference, with no time limit. Both implementations
allow whole-molecule reflection and same-element permutations. Omit `--no-timeout` to use a 10-second
prefix-search budget per candidate and parity. Both benchmark scripts also accept `--report-cases` to
select the original eight timeout-sensitive candidates and two controls.
The full workflow times one serial pass over preloaded coordinates, using one library batch call per reference and one
UniTS-style `calc_rmsd` call per candidate. The latter includes constructing pymatgen molecules from the arrays.

Each score is compared to the archived 120-second result for the eight timeout-sensitive candidates and
to the original 10-second result for the other 192 candidates. Wall-clock timeouts can change the selected assignment.
The fixture tests separately check unlimited search and force a zero budget to verify both Hungarian fallback
branches against independent pymatgen scores. [Fixture provenance and reference values](../tests/fixtures/units_k10/README.md)

### Parallel scheduling

Run the worker sweep and the scheduling comparison separately with the same BLAS settings:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python examples/parallel.py --workers 2 4 8 --repeats 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m benchmarks.parallel_profile --workers 8
```

The sweep times a serial batch of ten candidates per reference as its baseline. Each pool run submits
all 200 candidates in a single ordered map, with each candidate paired with its own reference.
The diagnostic first scores candidates individually to measure the spread
within each group. For the 200 candidates, the 20 longest times (one per group) summed to 5.467 s. This estimates the
minimum grouped runtime if candidate costs stay fixed and enough workers are available.

The diagnostic then submitted the same 200 single-candidate tasks either in 20 groups or in one
queue. Both schedules use a fresh pool and preserve candidate order. With eight processes, the
grouped run spent 0.244 s before the first scored task and 0.236 s after the last. Submitting all
tasks together saved 2.773 s overall and increased the mean CPU cores used for scoring from 3.05 to 5.14.
With eight threads the corresponding saving was 1.490 s and mean scoring cores rose from 2.57 to 3.33.
These diagnostic times are from one run per schedule. All four runs matched the serial scores
within 1e-10 Å.

## Origin and licensing

Extracted from [UniTS-StereoFlow](https://github.com/gentle1999/UniTS-StereoFlow).
The package is distributed under [GPL-3.0-only](../LICENSE). Element data and matching compatibility work
retain the [pymatgen notice](../licenses/LICENSE-pymatgen). The test reference follows UniTS and retains
its [MIT notice](../licenses/LICENSE-UniTS).

# fast-molecular-rmsd

Score K candidate molecular geometries against one reference in ångströms.
The two switches independently control whole-molecule reflection and permutations of atoms of the same element.
The default uses a proper Kabsch rotation with fixed atom correspondence.

## Install

Python 3.10 or later:

```sh
python -m pip install "git+https://github.com/gentle1999/fast-molecular-rmsd.git"
```

NumPy and SciPy provide the CPU implementation. A C++14 compiler enables the optional FP64 prefix filter.
Without a compiler the same search uses NumPy SVD. Call `prefix_backend()` to see which filter is active.
Install the `torch` extra for tensor inputs, or use an existing PyTorch installation matched to your device.
Ascend additionally requires a compatible torch-npu and CANN runtime.

## Shared-reference scoring

```python
import numpy as np
from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd_many

reference = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
atoms = np.array([6, 1, 1, 8])  # atomic numbers in input row order
candidates = np.stack([reference + 2, reference[[0, 2, 1, 3]]])
policy = RMSDPolicy(allow_reflection=False, same_element_permutation=True)
scores = molecular_rmsd_many(reference, candidates, atoms, policy)
assert scores.shape == (2,) and max(scores) < 1e-10
```

Inputs have shapes `[N, 3]`, `[K, N, 3]`, and `[N]`. Every candidate uses the reference element row sequence.
Scores follow candidate input order. Each score is the square root of the mean **squared Euclidean distance per atom**.
NumPy scores are FP64. Tensor results follow the candidates' device and dtype.
For one pair use `molecular_rmsd(candidate, reference, atoms, policy)`.

| Option | Disabled | Enabled |
| --- | --- | --- |
| `allow_reflection` | Proper rotation only | Score both parities |
| `same_element_permutation` | Preserve row identity | Search assignments within each element |

With reordering enabled, the default `matcher="units-upstream"` follows the UniTS evaluation strategy.
It enumerates small permutation spaces and otherwise searches prefixes with a 0.5 Å threshold, falling back to
principal-axis alignment and element-wise Hungarian assignment. The prefix cutoff and wall-clock timeout can
affect the selected assignment. This policy does not promise a global minimum over all permutations.
By default each candidate and parity has a 10-second search budget. Use `timeout=None` to disable the time limit.
The installed pymatgen version, if present, selects the historical coordinate-wise prefix threshold for releases
before 2026.5.18. Without pymatgen the molecular threshold applies. Element assignments use geometry and species,
so they may exchange atoms with different bonding environments.

Set `matcher="hungarian"` to use the principal-axis assignment strategy directly.
Tensor candidates can run the ordered fit or explicit Hungarian path on an accelerator.
UniTS-compatible prefix scoring uses CPU FP64.

## Multiple references and repeated calls

For offline NumPy data, pass a sequence of `(reference, candidates, atomic_numbers)` tuples to
`iter_rmsd_chunks(groups, policy, jobs=4)`. It yields `(group_index, candidate_slice, scores)` in input order.
With multiple workers, compatible matching splits a group's candidates into pairs.
For latency-sensitive calls use `with rmsd_worker_pool(policy, repeats=10) as pool:` and pass
`executor=pool` to successive calls to `molecular_rmsd_many`. The first submission starts the workers.
In a standalone Python script, put multiprocessing calls inside the `if __name__ == "__main__":` entry point.

## Verification

```sh
python -m pip install -e ".[test,oracle]"
python -m pytest -q
python benchmarks/score.py --repeats 10
```

Optional oracle tests compare individual scores with the upstream-style pymatgen matchers.
The benchmark prints both native batched and scalar-loop timings and their largest per-candidate difference.
To exercise Ascend tests set `RMSD_TEST_NPU=1` in an accelerator-enabled environment.

## Origin and licensing

Extracted from [UniTS-StereoFlow](https://github.com/gentle1999/UniTS-StereoFlow).
The package is distributed under [GPL-3.0-only](LICENSE). Element data and matching compatibility work
retain the [pymatgen notice](licenses/LICENSE-pymatgen). The test reference follows UniTS and retains
its [MIT notice](licenses/LICENSE-UniTS).

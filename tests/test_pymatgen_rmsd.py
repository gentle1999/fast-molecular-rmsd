from types import SimpleNamespace

import numpy as np
import pytest
from pymatgen.analysis.molecule_matcher import BruteForceOrderMatcher, HungarianOrderMatcher, KabschMatcher
from pymatgen.core import Molecule

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many

from .reference.units_rmsd_metric import normalize_pymatgen_rmsd, pymatgen_matcher_rmsd


@pytest.fixture(scope="module", params=["numpy", "cpu", "cuda", "npu"])
def backend(request):
    device = request.param
    if device == "numpy":
        return device
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "npu":
        if not hasattr(torch, "npu"):
            pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU unavailable")
    return device


def assert_rmsd_scores(backend, reference, candidates, atoms, policy, expected):
    if backend == "numpy":
        scalar = [molecular_rmsd(coords, reference, atoms, policy) for coords in candidates]
        batched = molecular_rmsd_many(reference, candidates, atoms, policy)
        np.testing.assert_allclose(scalar, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(batched, expected, rtol=0, atol=1e-10)
        return

    import torch

    dtype = torch.float32 if backend == "npu" else torch.float64
    atol = 2e-5 if dtype == torch.float32 else 1e-10
    ref = torch.tensor(reference, device=backend, dtype=dtype)
    poses = torch.tensor(candidates, device=backend, dtype=dtype)
    species = torch.tensor(atoms, device=backend)
    count, sites, _ = poses.shape
    batch = SimpleNamespace(
        num_graphs=count,
        batch_index=torch.arange(count, device=backend).repeat_interleave(sites),
        atom_numbers=species.repeat(count),
    )
    grouped = molecular_rmsd(poses.flatten(0, 1), ref.repeat(count, 1), batch=batch, policy=policy)
    batched = molecular_rmsd_many(ref, poses, species, policy)
    for scores in (grouped, batched):
        assert scores.device == poses.device
        assert scores.dtype == dtype
        assert scores.shape == (count,)
        np.testing.assert_allclose(scores.cpu().numpy(), expected, rtol=0, atol=atol)


@pytest.mark.parametrize(("core_version", "raw_rmsd"), [("2026.5.17", 1 / np.sqrt(3)), ("2026.5.18", 1.0)])
def test_pymatgen_prefix_rmsd_formula_boundary(core_version, raw_rmsd):
    # Two atoms each displaced by 1 Å along x after centering.
    residual = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert pymatgen_matcher_rmsd(residual, version=core_version) == pytest.approx(raw_rmsd, abs=1e-12, rel=0)


def test_installed_pymatgen_bond_stretch(backend):
    # Stretch a centered bond from 2 Å to 4 Å. The molecular RMSD is exactly 1 Å.
    atoms = [1, 1]
    reference = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    stretched = reference * 2
    _, raw_rmsd = KabschMatcher(Molecule(atoms, reference)).fit(Molecule(atoms, stretched))
    assert pymatgen_matcher_rmsd(stretched - reference) == pytest.approx(raw_rmsd, abs=1e-12, rel=0)
    expected = normalize_pymatgen_rmsd(raw_rmsd)
    assert expected == pytest.approx(1.0, abs=1e-12, rel=0)
    assert_rmsd_scores(backend, reference, stretched[None], atoms, RMSDPolicy(), [expected])


@pytest.mark.parametrize("allow_reflection", [False, True], ids=["proper", "allow-mirror"])
@pytest.mark.parametrize(
    ("matcher_class", "permute", "matcher"),
    [
        pytest.param(KabschMatcher, False, "units-upstream", id="ordered"),
        pytest.param(BruteForceOrderMatcher, True, "units-upstream", id="brute-force"),
        pytest.param(HungarianOrderMatcher, True, "hungarian", id="hungarian"),
    ],
)
def test_scalar_and_batched_rmsd_against_pymatgen(backend, matcher_class, permute, matcher, allow_reflection):
    rng = np.random.default_rng(37)
    atoms = [6, 1, 8, 1, 7]
    reference = rng.normal(size=(len(atoms), 3))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rigid = reference @ rotation + [2, -3, 1]
    distorted = rigid + rng.normal(scale=0.12, size=rigid.shape)
    swapped = distorted[[0, 3, 2, 1, 4]]
    mirror = np.array([1, 1, -1])
    candidates = np.stack([rigid, distorted, swapped, swapped * mirror])

    upstream = matcher_class(Molecule(atoms, reference))
    expected = []
    for coords in candidates:
        _, score = upstream.fit(Molecule(atoms, coords))
        if allow_reflection:
            _, reflected_score = upstream.fit(Molecule(atoms, coords * mirror))
            score = min(score, reflected_score)
        expected.append(normalize_pymatgen_rmsd(score))

    policy = RMSDPolicy(
        allow_reflection=allow_reflection,
        same_element_permutation=permute,
        matcher=matcher,
        legacy_orientation=matcher == "hungarian",
    )
    assert_rmsd_scores(backend, reference, candidates, atoms, policy, expected)

import os
from types import SimpleNamespace

import numpy as np
import pytest

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many
from fast_molecular_rmsd import rmsd as metrics

torch = pytest.importorskip("torch")


@pytest.mark.skipif(os.getenv("RMSD_TEST_NPU") != "1", reason="requires an explicitly selected NPU")
def test_many_on_ascend():
    import torch_npu  # noqa: F401

    rng = np.random.default_rng(4)
    ref = rng.normal(size=(10, 3)).astype("float32")
    poses = np.stack([ref + 3, ref[::-1], rng.normal(size=ref.shape)]).astype("float32")
    atoms = np.full(len(ref), 6)
    for policy in (RMSDPolicy(), RMSDPolicy(True, True), RMSDPolicy(True, True, "hungarian")):
        expected = molecular_rmsd_many(ref, poses, atoms, policy)
        actual = molecular_rmsd_many(torch.tensor(ref, device="npu"), torch.tensor(poses, device="npu"), atoms, policy)
        assert actual.device.type == "npu"
        np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=2e-5)


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("permute", [False, True])
def test_many_preserves_order_and_independent_options(reflect, permute):
    reference = np.random.default_rng(17).normal(size=(7, 3))
    atoms = np.array([1, 1, 6, 6, 7, 8, 9])
    swapped = reference[[1, 0, 2, 3, 4, 5, 6]]
    mirror = np.array([1, 1, -1])
    candidates = np.stack([swapped * mirror, reference + 5, swapped, reference * mirror])
    policy = RMSDPolicy(reflect, permute)
    scores = molecular_rmsd_many(reference, candidates, atoms, policy)
    np.testing.assert_array_equal(scores < 1e-8, [reflect and permute, True, permute, reflect])
    tensor = molecular_rmsd_many(torch.tensor(reference), torch.tensor(candidates), torch.tensor(atoms), policy)
    np.testing.assert_allclose(tensor.numpy(), scores, atol=1e-12)
    assert molecular_rmsd_many(reference, candidates[:0], atoms, policy).shape == (0,)
    with pytest.raises(ValueError, match="candidates"):
        molecular_rmsd_many(reference, candidates[0], atoms, policy)


def test_flat_batch_groups_only_identical_references_and_restores_graph_order(monkeypatch):
    rng = np.random.default_rng(12)
    q, other, p = rng.normal(size=(3, 6, 3))
    refs = np.stack([q, other, q, q])
    candidates = np.stack([q, p, p, p])
    atoms = np.tile([1, 6, 6, 8, 7, 1], (4, 1))
    atoms[-1, -1] = 9
    policy = RMSDPolicy(True, True)
    expected = [molecular_rmsd(x, y, z, policy) for x, y, z in zip(candidates, refs, atoms, strict=True)]
    sizes = []

    def record(reference, candidates, atoms, policy, **kwargs):
        sizes.append(len(candidates))
        return molecular_rmsd_many(reference, candidates, atoms, policy, **kwargs)

    monkeypatch.setattr(metrics, "molecular_rmsd_many", record)
    batch = SimpleNamespace(
        num_graphs=4, batch_index=torch.arange(4).repeat(6), atom_numbers=torch.tensor(atoms.T.ravel())
    )
    scores = molecular_rmsd(
        torch.tensor(candidates.transpose(1, 0, 2).reshape(-1, 3)),
        torch.tensor(refs.transpose(1, 0, 2).reshape(-1, 3)),
        batch=batch,
        policy=policy,
    )
    assert sizes == [2, 1, 1]
    np.testing.assert_allclose(scores, expected, atol=1e-12)


def test_cpu_executor_splits_only_units_candidates_preserving_order():
    from concurrent.futures import ThreadPoolExecutor

    class RecordingPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            sizes.append(len(args[1]))
            return super().submit(fn, *args, **kwargs)

    sizes = []
    q = np.random.default_rng(32).normal(size=(7, 3))
    ps = np.stack([q, q * 2, q[::-1], q / 2, q + 4])
    atoms = np.full(len(q), 6)
    policy = RMSDPolicy(True, True, timeout=None)
    with RecordingPool(max_workers=2) as pool:
        expected = molecular_rmsd_many(q, ps, atoms, policy)
        for candidates in (ps, torch.tensor(ps)):
            scores = molecular_rmsd_many(q, candidates, atoms, policy, executor=pool)
            np.testing.assert_allclose(scores, expected, atol=1e-12)
        assert sizes == [1] * (2 * len(ps))
        sizes.clear()
        for other in (RMSDPolicy(True, False), RMSDPolicy(True, True, "hungarian")):
            molecular_rmsd_many(q, ps, atoms, other, executor=pool)
        assert molecular_rmsd_many(q, ps[:0], atoms, policy, executor=pool).shape == (0,)
        assert not sizes

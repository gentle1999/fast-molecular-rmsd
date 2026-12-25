import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from fast_molecular_rmsd.rmsd import RMSDPolicy, molecular_rmsd

torch = pytest.importorskip("torch")
assignment = pytest.importorskip("fast_molecular_rmsd.torch_assignment")
hungarian_batch = assignment.hungarian_batch
linear_assignment = assignment.linear_assignment


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("permute", [False, True])
def test_independent_options_in_flat_batch_and_single_arrays(reflect, permute):
    truth = np.random.default_rng(7).normal(size=(8, 3))
    atoms = np.array([6, 6, 7, 8, 9, 16, 1, 1])
    swapped = truth[[1, 0, 2, 3, 4, 5, 6, 7]]
    flip = np.array([-1, 1, 1])
    candidates = (truth, truth * flip, swapped, swapped * flip)
    options = RMSDPolicy(reflect, permute)
    scores = np.array([molecular_rmsd(p, truth, atoms, options) for p in candidates])
    np.testing.assert_array_equal(scores < 1e-8, [True, reflect, permute, reflect and permute])
    batch = SimpleNamespace(
        batch_index=torch.arange(4).repeat_interleave(8), num_graphs=4, atom_numbers=torch.tensor(np.tile(atoms, 4))
    )
    tensors = molecular_rmsd(
        torch.from_numpy(np.concatenate(candidates)),
        torch.from_numpy(np.tile(truth, (4, 1))),
        policy=options,
        batch=batch,
    )
    np.testing.assert_allclose(tensors.numpy(), scores, atol=1e-10)


@pytest.mark.parametrize("size", [1, 2, 5, 13])
def test_torch_assignment_against_scipy_with_ties(size):
    costs = np.random.default_rng(23).integers(0, 7, size=(12, size, size)).astype(float)
    assigned = linear_assignment(torch.from_numpy(costs)).numpy()
    for cost, columns in zip(costs, assigned, strict=True):
        rows = np.arange(size)
        assert sorted(columns) == rows.tolist()
        assert cost[rows, columns].sum() == cost[linear_sum_assignment(cost)].sum()


@pytest.mark.parametrize("reflect", [True, False])
def test_batched_torch_hungarian_matches_array(reflect):
    rng = np.random.default_rng(107)
    p, q = rng.normal(size=(2, 18, 3))
    ids = np.arange(18) % 3
    atoms = np.tile([6, 1, 8, 1, 6, 16], 3)
    options = RMSDPolicy(reflect, True, "hungarian")
    values = hungarian_batch(torch.tensor(p), torch.tensor(q), torch.tensor(ids), atoms, 3, reflect)
    expected = [molecular_rmsd(p[ids == i], q[ids == i], atoms[ids == i], options) for i in range(3)]
    np.testing.assert_allclose(values, expected, atol=1e-10)


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("npu", marks=pytest.mark.skipif(os.getenv("RMSD_TEST_NPU") != "1", reason="requires NPU"))],
)
def test_assignments_share_size_buckets_across_molecules(monkeypatch, device, reflect):
    from fast_molecular_rmsd import torch_assignment

    if device == "npu":
        import torch_npu  # noqa: F401

    layouts = [(6, 1, 6, 1, 8), (7, 7, 7, 6, 6, 9), (16, 8, 1), (6, 1, 6, 1, 8)]
    # Interleave graph IDs and keep the molecule with only singletons between two other molecules.
    rows = [(i, z[j]) for j in range(6) for i, z in enumerate(layouts) if j < len(z)]
    graphs, atoms = np.array(rows).T
    rng = np.random.default_rng(314)
    p, q = rng.normal(size=(2, len(atoms), 3)).astype(np.float32)
    calls = []

    def record_assignment(cost):
        calls.append(tuple(cost.shape))
        return linear_assignment(cost)

    monkeypatch.setattr(torch_assignment, "linear_assignment", record_assignment)
    actual = hungarian_batch(
        torch.tensor(p, device=device),
        torch.tensor(q, device=device),
        torch.tensor(graphs, device=device),
        atoms,
        len(layouts),
        reflect,
    )
    trials = 8 if reflect else 4
    assert sorted(calls) == sorted([(5 * trials, 2, 2), (trials, 3, 3)])
    policy = RMSDPolicy(reflect, True, "hungarian")
    expected = [molecular_rmsd(p[graphs == i], q[graphs == i], atoms[graphs == i], policy) for i in range(len(layouts))]
    np.testing.assert_allclose(actual.cpu(), expected, atol=2e-6, rtol=1e-5)


@pytest.mark.skipif(os.environ.get("RMSD_TEST_NPU") != "1", reason="requires an explicitly selected NPU")
@pytest.mark.parametrize("reflect", [False, True])
def test_npu_hungarian_with_resolved_and_degenerate_axes(reflect):
    import torch_npu  # noqa: F401
    from scipy.spatial.transform import Rotation

    from fast_molecular_rmsd.torch_assignment import _principal

    rng = np.random.default_rng(2026)
    sites = rng.normal(size=(9, 3))
    u, _, vh = np.linalg.svd(sites - sites.mean(0), full_matrices=False)
    # Asymmetric sites with equal principal moments can give different assignments for different bases.
    sites = 3 * (u @ vh)
    atoms = np.full(len(sites), 6)
    rotation = Rotation.from_rotvec([0.8, 1.3, -0.5]).as_matrix()
    order = rng.permutation(len(sites))
    gaps = np.array([0.2, 0.0, 1e-7, 0.005, 0.02])
    q = (sites * np.stack([1 + gaps, np.ones_like(gaps), 1 - gaps], axis=-1)[:, None]).astype("f")
    # Only the moving structure is degenerate in one graph and only the target in another.
    p = (q[[2, 4, 0, 3, 4]][:, order] @ rotation).astype("f")
    q_npu = torch.from_numpy(q).to("npu")
    axes, unresolved = _principal(q_npu - q_npu.mean(1, keepdim=True), q_npu.new_ones(1, len(atoms)))
    np.testing.assert_array_equal(unresolved.cpu(), [False, True, True, True, False])
    centered = q.astype(float) - q.astype(float).mean(axis=1, keepdims=True)
    cov = centered.transpose(0, 2, 1) @ centered
    inertia = np.trace(cov, axis1=1, axis2=2)[:, None, None] * np.eye(3) - cov
    moments = np.linalg.eigvalsh(inertia)
    frames = axes.cpu().double().numpy()
    np.testing.assert_allclose(np.linalg.det(frames), 1, atol=2e-6)
    axis = frames[..., 0]
    residual = (inertia @ axis[..., None]).squeeze(-1) - moments[:, :1] * axis
    np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 1, atol=1e-6)
    assert np.all(np.linalg.norm(residual, axis=1) < 2e-6 * moments[:, -1])

    batch = SimpleNamespace(
        batch_index=torch.arange(len(p), device="npu").repeat_interleave(len(atoms)),
        num_graphs=len(p),
        atom_numbers=torch.tensor(np.tile(atoms, len(p)), device="npu"),
    )
    options = RMSDPolicy(reflect, True, "hungarian")
    scores = molecular_rmsd(
        torch.from_numpy(p).to("npu").flatten(0, 1), q_npu.flatten(0, 1), batch=batch, policy=options
    )
    expected = [molecular_rmsd(x, y, atoms, options) for x, y in zip(p, q, strict=True)]
    np.testing.assert_allclose(scores.cpu(), expected, rtol=1e-5, atol=2e-6)


@pytest.mark.skipif(os.environ.get("RMSD_TEST_NPU") != "1", reason="requires an explicitly selected NPU")
def test_npu_hungarian_symmetric_molecules():
    import torch_npu  # noqa: F401
    from scipy.spatial.transform import Rotation

    angle = np.arange(6) * np.pi / 3
    hexagon = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(6)))
    tetrahedron = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) / np.sqrt(3)
    rotation = Rotation.from_rotvec([0.8, 1.3, -0.5]).as_matrix()
    rng = np.random.default_rng(42)
    policy = RMSDPolicy(True, True, "hungarian")
    for coords, atoms in (
        (np.zeros((1, 3)), np.array([2])),
        (np.vstack(([0, 0, 0], 1.09 * tetrahedron)), np.array([6, 1, 1, 1, 1])),
        (np.vstack((1.4 * hexagon, 2.48 * hexagon)), np.repeat([6, 1], 6)),
    ):
        order = np.arange(len(atoms))
        for element in np.unique(atoms):
            group = np.flatnonzero(atoms == element)
            order[group] = rng.permutation(group)
        for distortion in (0.0, 1e-5):
            truth = (coords * [1 + distortion, 1, 1 - distortion]).astype("f")
            pred = (truth[order] @ rotation).astype("f")
            value = hungarian_batch(
                torch.from_numpy(pred).to("npu"),
                torch.from_numpy(truth).to("npu"),
                torch.zeros(len(atoms), dtype=torch.long, device="npu"),
                atoms,
                1,
                True,
            ).item()
            assert value == pytest.approx(molecular_rmsd(pred, truth, atoms, policy), abs=2e-6)

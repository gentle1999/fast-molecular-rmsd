"""Independent rigid motions must preserve same-element RMSD, even after pruning."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many


def trials():
    rng = np.random.default_rng(431)
    atoms = np.array([6] * 8 + [8, 7, 1, 1, 1, 1])
    target, moving = rng.normal(size=(2, len(atoms), 3))
    poses = moving @ Rotation.random(8, random_state=rng).as_matrix() + rng.normal(size=(8, 1, 3))
    return atoms, target, moving, poses


@pytest.mark.parametrize("matcher", ["units-upstream", "hungarian"])
@pytest.mark.parametrize("reflect", [False, True])
def test_independent_rotations(matcher, reflect):
    atoms, target, moving, poses = trials()
    policy = RMSDPolicy(reflect, True, matcher, timeout=None)
    branches = []
    expected = molecular_rmsd(moving, target, atoms, policy, branches=branches)
    assert branches == (["hungarian-pruned"] if matcher == "units-upstream" else ["hungarian"]) * (1 + reflect)
    reference = target @ Rotation.from_rotvec([0.1, 1.4, -2.1]).as_matrix() + [2, 3, 4]
    np.testing.assert_allclose(molecular_rmsd_many(reference, poses, atoms, policy), expected, atol=1e-11, rtol=0)


def test_expired_search_matches_permuted_rigid_copy_without_reflecting():
    atoms, target, _, _ = trials()
    order = [3, 4, 1, 6, 2, 7, 0, 5, 8, 9, 13, 10, 12, 11]
    pose = target[order] @ Rotation.from_rotvec([0.4, 1.2, -0.7]).as_matrix() + 9
    policy = RMSDPolicy(False, True, timeout=0)
    branches = []
    assert molecular_rmsd(pose, target, atoms, policy, branches=branches) < 1e-10
    assert branches == ["hungarian-timeout"]
    mirror = pose * [1, -1, 1]
    assert molecular_rmsd(mirror, target, atoms, policy) > 0.1
    assert molecular_rmsd(mirror, target, atoms, RMSDPolicy(True, True, timeout=0)) < 1e-10


@pytest.mark.parametrize("shape", ["line", "coincident", "symmetric", "spherical"])
def test_degenerate_principal_frames(shape):
    rng = np.random.default_rng(100)
    atoms = np.full(12, 6)
    theta = np.arange(12) * np.pi / 6
    xyz = rng.normal(size=(12, 3))
    if shape == "line":
        xyz[:, 1:] = 0
    elif shape == "coincident":
        xyz[:] = 0
    elif shape == "symmetric":
        xyz = np.column_stack([np.sin(theta), np.cos(theta), np.zeros_like(theta)])
    else:
        xyz, _ = np.linalg.qr(xyz - xyz.mean(0))
    rotations = Rotation.random(6, random_state=rng).as_matrix()
    policy = RMSDPolicy(False, True, "hungarian")
    poses = xyz @ rotations + [3, -4, 2]
    np.testing.assert_allclose(molecular_rmsd_many(xyz, poses, atoms, policy), 0, atol=1e-10)
    # A nonzero RMSD also exercises ties in the assignment cost.
    scores = molecular_rmsd_many(rng.normal(size=xyz.shape), poses, atoms, policy)
    np.testing.assert_allclose(scores, scores[0], atol=1e-10, rtol=0)


def test_historical_policy_is_explicit_and_identifiable():
    atoms, target, _, poses = trials()
    current = RMSDPolicy(False, True, "hungarian")
    historical = RMSDPolicy(False, True, "hungarian", legacy_orientation=True)
    assert not current.metadata()["legacy_orientation"]
    assert historical.metadata()["legacy_orientation"]
    assert np.ptp(molecular_rmsd_many(target, poses, atoms, historical)) > 0.1
    assert np.ptp(molecular_rmsd_many(target, poses, atoms, current)) < 1e-11


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_assignment_invariant_with_mixed_frames(device, reflect):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from fast_molecular_rmsd.torch_assignment import hungarian_batch

    atoms, target, moving, poses = trials()
    policy = RMSDPolicy(reflect, True, "hungarian")
    expected = molecular_rmsd(moving, target, atoms, policy)
    # Include a linear molecule in the same layout. Dispatch only that sample to the anchor fallback.
    poses[-1, :, 1:] = 0
    linear = molecular_rmsd(poses[-1], target, atoms, policy)
    ids = torch.arange(len(poses), device=device).repeat_interleave(len(target))
    for dtype in (torch.float32, torch.float64):
        p = torch.as_tensor(poses, device=device, dtype=dtype)
        q = torch.as_tensor(target, device=device, dtype=dtype)
        values = hungarian_batch(
            p.flatten(0, 1), q.repeat(len(poses), 1), ids, np.tile(atoms, len(poses)), len(poses), reflect
        )
        public = molecular_rmsd_many(q, p, torch.as_tensor(atoms, device=device), policy)
        for result in (values, public):
            assert result.device == p.device and result.dtype == dtype
            np.testing.assert_allclose(
                result.cpu(),
                [expected] * (len(poses) - 1) + [linear],
                atol=1e-5 if dtype == torch.float32 else 1e-10,
                rtol=0,
            )

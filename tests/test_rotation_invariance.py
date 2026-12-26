"""Independent rigid motions must preserve same-element RMSD, even after pruning."""

from itertools import permutations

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


def _ring(n, angle=0):
    theta = np.arange(n) * 2 * np.pi / n + np.deg2rad(angle)
    return np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))


def _benzene_pair(stretch):
    ring = _ring(6)
    ideal = np.vstack((1.4 * ring, 2.48 * ring))
    moving = ideal + np.random.default_rng(123).normal(scale=0.005, size=ideal.shape)
    return np.repeat([6, 1], 6), ideal * [1 + stretch, 1, 1], moving


def _symmetric_top(name):
    ring = _ring(3)
    if name == "ammonia":
        return np.array([7, 1, 1, 1]), np.vstack(([0, 0, 0.38], 0.94 * ring))
    if name == "ethane":
        end = [0, 0, 0.77]
        return np.repeat([6, 1], [2, 6]), np.vstack(
            (end, np.negative(end), 1.026 * ring + [0, 0, 1.134], 1.026 * _ring(3, 60) - [0, 0, 1.134])
        )
    return np.repeat([6, 1], [3, 6]), np.vstack((0.873 * ring, 1.45 * ring + [0, 0, 0.91], 1.45 * ring - [0, 0, 0.91]))


@pytest.mark.parametrize("name", ["cyclopropane", "ammonia", "ethane"])
def test_symmetric_top_against_perturbed_copy(name):
    from fast_molecular_rmsd.rmsd import _scores
    from fast_molecular_rmsd.rmsd_elements import MASSES

    atoms, ref = _symmetric_top(name)
    moving = ref + np.random.default_rng(7).normal(scale=0.005, size=ref.shape)
    p, q = (x - np.average(x, axis=0, weights=MASSES[atoms]) for x in (moving, ref))
    # Exhaustive oracle with the same mass centering as the Hungarian matcher.
    orders = np.array(
        [a + b for a in permutations(np.flatnonzero(atoms != 1)) for b in permutations(np.flatnonzero(atoms == 1))]
    )
    expected = _scores(p[orders], q).min()
    rotations = Rotation.random(8, random_state=71).as_matrix()
    policy = RMSDPolicy(False, True, "hungarian")
    for target, other in ((ref, moving), (moving, ref)):
        poses = other[orders[np.linspace(0, len(orders) - 1, len(rotations), dtype=int)]]
        scores = molecular_rmsd_many(target @ rotations[-1], poses @ rotations, atoms, policy)
        np.testing.assert_allclose(scores, expected, atol=1e-10, rtol=0)


def test_tensor_symmetric_top():
    torch = pytest.importorskip("torch")
    from fast_molecular_rmsd.torch_assignment import hungarian_batch

    atoms, ref = _symmetric_top("cyclopropane")
    moving = ref + np.random.default_rng(7).normal(scale=0.005, size=ref.shape)
    for dtype in (torch.float32, torch.float64):
        p, q = (torch.tensor(x, dtype=dtype) for x in (moving, ref))
        score = hungarian_batch(p, q, torch.zeros(len(p), dtype=torch.long), atoms, 1, False)
        assert score.item() == pytest.approx(0.007600538823, abs=1e-6)


@pytest.mark.parametrize("stretch", [0, 0.002])
def test_near_symmetric_benzene(stretch):
    from fast_molecular_rmsd.rmsd import _scores
    from fast_molecular_rmsd.rmsd_elements import MASSES

    atoms, ref, moving = _benzene_pair(stretch)
    # Use the same mass centering as the Hungarian fit for a known feasible assignment.
    p, q = (x - np.average(x, axis=0, weights=MASSES[atoms]) for x in (moving, ref))
    bound = _scores(p, q)
    rotations = Rotation.random(8, random_state=7).as_matrix()
    poses = moving[[2, 4, 5, 1, 0, 3, 7, 10, 8, 11, 6, 9]] @ rotations
    for policy in (RMSDPolicy(False, True, "hungarian"), RMSDPolicy(False, True, timeout=0)):
        scores = molecular_rmsd_many(ref @ rotations[0], poses, atoms, policy)
        assert 0 < scores.max() <= bound + 1e-10
        np.testing.assert_allclose(scores, scores[0], atol=1e-10, rtol=0)


def test_equal_radius_anchors_ignore_site_order():
    # A triangle and a square share an axis but have no common nontrivial rotational symmetry.
    ref = np.vstack((_ring(3), _ring(4, 50)))
    atoms = np.array([6, 6, 6, 1, 1, 1, 1])
    poses = ref[[1, 2, 0, 3, 4, 5, 6]] @ Rotation.random(8, random_state=15).as_matrix()
    scores = molecular_rmsd_many(ref, poses, atoms, RMSDPolicy(False, True, "hungarian"))
    np.testing.assert_allclose(scores, 0, atol=1e-10)


def test_perturbed_methane():
    ref = np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * 1.09 / np.sqrt(3)
    moving = ref + np.random.default_rng(13).normal(scale=0.002, size=ref.shape)
    poses = moving[[0, 2, 1, 3, 4]] @ Rotation.random(8, random_state=41).as_matrix()
    scores = molecular_rmsd_many(ref, poses, [6, 1, 1, 1, 1], RMSDPolicy(False, True, "hungarian"))
    assert 0 < scores.max() < 0.01
    np.testing.assert_allclose(scores, scores[0], atol=1e-10, rtol=0)


def test_tensor_near_symmetric_benzene():
    torch = pytest.importorskip("torch")
    from fast_molecular_rmsd.torch_assignment import hungarian_batch

    atoms, ref, moving = _benzene_pair(0.002)
    for dtype in (torch.float32, torch.float64):
        p, q = (torch.tensor(x, dtype=dtype) for x in (moving, ref))
        score = hungarian_batch(p, q, torch.zeros(len(p), dtype=torch.long), atoms, 1, False)
        assert 0 < score.item() < 0.02


def test_tensor_tied_anchor_rotations():
    torch = pytest.importorskip("torch")
    from fast_molecular_rmsd.torch_assignment import hungarian_batch

    ref = np.vstack((_ring(3), _ring(4, 50)))
    p, q = Rotation.random(32, random_state=123).as_matrix().reshape(2, 16, 3, 3)
    atoms = np.tile([6, 6, 6, 1, 1, 1, 1], 16)
    pred = torch.tensor(ref[[1, 2, 0, 3, 4, 5, 6]] @ p, dtype=torch.float32)
    target = torch.tensor(ref @ q, dtype=torch.float32)
    ids = torch.arange(16).repeat_interleave(7)
    scores = hungarian_batch(pred.flatten(0, 1), target.flatten(0, 1), ids, atoms, 16, False)
    assert scores.max() < 1e-6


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

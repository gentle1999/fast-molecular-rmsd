import numpy as np
import pytest

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many
from fast_molecular_rmsd import rmsd as metrics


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
    assert molecular_rmsd_many(reference, candidates[:0], atoms, policy).shape == (0,)
    with pytest.raises(ValueError, match="candidates"):
        molecular_rmsd_many(reference, candidates[0], atoms, policy)


def test_prefix_filter_agrees_with_svd_and_preserves_threshold_ties():
    if metrics._prefix_mask is None:
        pytest.skip("optional native extension not built")
    rng = np.random.default_rng(9)
    p = rng.normal(size=(21, 3))
    for length in (2, 3, 9, 20):
        q = rng.normal(size=(length, 3))
        q -= q.mean(0)
        paths = np.stack([rng.choice(len(p), length, replace=False) for _ in range(32)])
        scores = metrics._scores(p[paths] - p[paths].mean(axis=1, keepdims=True), q)
        decisions = metrics._prefix_mask(p, q, paths, np.sum(q * q), scores[0])
        assert decisions[0] == 2
        assert np.all(scores[decisions == 1] <= scores[0])
        assert np.all(scores[decisions == 0] > scores[0])
    with pytest.raises(IndexError):
        metrics._prefix_mask(p, q, paths + 21, np.sum(q * q), 0.5)


def test_many_compatible_with_oracle_and_numpy_fallback(monkeypatch):
    pytest.importorskip("pymatgen.core.molecule_matcher")
    from .reference.units_rmsd_compat import calc_rmsd

    reference = np.random.default_rng(19).normal(size=(10, 3))
    atoms = np.array([6] * 8 + [1, 8], dtype=np.uint8)
    swapped = reference[[2, 1, 0, 3, 4, 5, 6, 7, 8, 9]]
    candidates = np.stack([swapped * [1, 1, -1], swapped * 8, reference])
    policy = RMSDPolicy(True, True, timeout=None)
    expected = [calc_rmsd(atoms, reference, p, timeout=None) for p in candidates]
    np.testing.assert_allclose(molecular_rmsd_many(reference, candidates, atoms, policy), expected, atol=1e-10)
    monkeypatch.setattr(metrics, "_prefix_mask", None)
    np.testing.assert_allclose(molecular_rmsd_many(reference, candidates, atoms, policy), expected, atol=1e-10)


def test_worker_resource_error_retries_group_and_reuses_threads(monkeypatch):
    import errno
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from fast_molecular_rmsd import rmsd_workers

    starts = []
    def exhausted(*args, **kwargs):
        starts.append(1)
        raise OSError(errno.EMFILE, "worker file limit")
    monkeypatch.setattr(rmsd_workers, "ProcessPoolExecutor", exhausted)
    with ExitStack() as stack:
        workers = rmsd_workers.OnlineRMSDWorkers(2, stack)
        with pytest.warns(RuntimeWarning, match="using CPU threads"):
            assert workers.run(lambda pool: pool.submit(int, "42").result()) == 42
        assert isinstance(workers.pool, ThreadPoolExecutor)
        with pytest.raises(ValueError, match="invalid literal"):
            workers.run(lambda pool: pool.submit(int, "invalid").result())
        assert starts == [1]


def test_threshold_search_and_fallback_against_pymatgen():
    pytest.importorskip("pymatgen.core.molecule_matcher")
    from .reference.units_rmsd_compat import calc_rmsd

    rng = np.random.default_rng(31)
    atoms = np.array([6] * 8 + [1, 8])
    truth = rng.normal(size=(10, 3))
    for pred, expected_branch in [(truth.copy(), "genetic"), (truth * 9, "hungarian-pruned")]:
        pred[[0, 1]] = pred[[1, 0]]
        branches = []
        actual = molecular_rmsd(pred, truth, atoms, RMSDPolicy(True, True), branches=branches)
        assert expected_branch in branches
        assert actual == pytest.approx(calc_rmsd(atoms, truth, pred, timeout=10), abs=1e-10)

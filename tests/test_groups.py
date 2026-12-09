import numpy as np


def test_parallel_chunks_restore_sample_and_repeat_order():
    from fast_molecular_rmsd import RMSDPolicy, iter_rmsd_chunks, molecular_rmsd_many

    rng = np.random.default_rng(13)
    groups = [(rng.normal(size=(4, 3)), rng.normal(size=(k, 4, 3)), np.array([6, 6, 7, 8])) for k in (5, 3)]
    policy = RMSDPolicy(True, True)
    expected = [molecular_rmsd_many(q, p, z, policy) for q, p, z in groups]
    for jobs, sizes in [(2, [2, 2, 1, 2, 1]), (1, [5, 3])]:
        actual = [np.full_like(v, np.nan) for v in expected]
        seen = []
        for i, part, values in iter_rmsd_chunks(groups, policy, jobs=jobs):
            seen.append(len(values))
            actual[i][part] = values
        assert seen == sizes
        for scores, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(scores, reference, atol=1e-12)

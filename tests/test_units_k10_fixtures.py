"""Fixed molecular RMSDs from the UniTS 440-reference, ten-candidate replay."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd, molecular_rmsd_many
from fast_molecular_rmsd import rmsd as metrics
from fast_molecular_rmsd.rmsd_elements import SYMBOLS

FIXTURES = Path(__file__).parent / "fixtures" / "units_k10"
GROUPS = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
TIMEOUT_CASES = [
    pytest.param(group["comparison_index"], case, id=f"{group['comparison_index']}-repeat-{case['repeat']}")
    for group in GROUPS
    for case in group["candidates"]
    if case["kind"] == "timeout-sensitive"
]


def read_xyz(path):
    count, _, *rows = path.read_text(encoding="utf-8").splitlines()
    assert len(rows) == int(count)
    atoms, xyz = [], []
    for row in rows:
        element, x, y, z = row.split()
        atoms.append(SYMBOLS.index(element) + 1)
        xyz.append((float(x), float(y), float(z)))
    return np.array(atoms), np.array(xyz)


@pytest.fixture(autouse=True)
def molecular_prefix_threshold(monkeypatch):
    # The reference run used pymatgen-core 2026.8.30 (0.5 Å per atom).
    monkeypatch.setattr(metrics, "_legacy_threshold", lambda: False)


def test_fixture_reference_ids():
    original = {831, 1693, 1855, 2106, 2242, 3516, 3735}
    by_atom_count = {1716, 4313, 1608, 2137, 1576, 4340, 2662, 477, 1329, 1804, 2633, 1448, 3284}
    assert sorted(group["comparison_index"] for group in GROUPS) == sorted(original | by_atom_count)


def load_group(group):
    assert [case["repeat"] for case in group["candidates"]] == list(range(10))
    folder = FIXTURES / str(group["comparison_index"])
    atoms, reference = read_xyz(folder / "reference.xyz")
    candidates = []
    for case in group["candidates"]:
        species, xyz = read_xyz(folder / f"repeat-{case['repeat']}.xyz")
        np.testing.assert_array_equal(species, atoms)
        candidates.append(xyz)
    return atoms, reference, np.stack(candidates)


@pytest.mark.parametrize("group", GROUPS, ids=[str(g["comparison_index"]) for g in GROUPS])
def test_completed_search(group):
    atoms, reference, candidates = load_group(group)
    policy = RMSDPolicy(allow_reflection=True, same_element_permutation=True, legacy_orientation=True, timeout=None)
    scores = molecular_rmsd_many(reference, candidates, atoms, policy)
    for score, case in zip(scores, group["candidates"], strict=True):
        expected = case.get("oracle_120s_A", case["oracle_10s_A"])
        assert score == pytest.approx(expected, rel=0, abs=1e-8), f"repeat {case['repeat']}"


@pytest.mark.skipif(os.getenv("RMSD_TEST_NPU") != "1", reason="requires an explicitly selected NPU")
@pytest.mark.parametrize("group", GROUPS, ids=[str(g["comparison_index"]) for g in GROUPS])
def test_ascend_real_candidates(group):
    import torch
    import torch_npu  # noqa: F401
    from pymatgen.analysis.molecule_matcher import KabschMatcher
    from pymatgen.core import Molecule

    from tests.reference.units_rmsd_metric import normalize_pymatgen_rmsd

    atoms, reference, candidates = load_group(group)
    target = torch.tensor(reference, device="npu", dtype=torch.float32)
    poses = torch.tensor(candidates, device=target.device, dtype=target.dtype)
    kabsch = KabschMatcher(Molecule(atoms, reference))
    ordered = [normalize_pymatgen_rmsd(kabsch.match(Molecule(atoms, xyz))[-1]) for xyz in candidates]
    archived = [case.get("oracle_120s_A", case["oracle_10s_A"]) for case in group["candidates"]]
    units = RMSDPolicy(allow_reflection=True, same_element_permutation=True, legacy_orientation=True, timeout=None)
    for policy, expected in [(RMSDPolicy(), ordered), (units, archived)]:
        scores = molecular_rmsd_many(target, poses, atoms, policy)
        assert scores.device == poses.device and scores.dtype == torch.float32
        np.testing.assert_allclose(scores.cpu().numpy(), expected, atol=2e-5, rtol=0)


@pytest.mark.parametrize(("comparison_index", "case"), TIMEOUT_CASES)
def test_expired_search_uses_hungarian(comparison_index, case):
    folder = FIXTURES / str(comparison_index)
    atoms, reference = read_xyz(folder / "reference.xyz")
    species, candidate = read_xyz(folder / f"repeat-{case['repeat']}.xyz")
    np.testing.assert_array_equal(species, atoms)
    branches = []
    policy = RMSDPolicy(allow_reflection=True, same_element_permutation=True, legacy_orientation=True, timeout=0)
    score = molecular_rmsd(candidate, reference, atoms, policy, branches=branches)
    assert branches == ["hungarian-timeout", "hungarian-timeout"]
    assert score == pytest.approx(case["forced_timeout_A"], rel=0, abs=1e-8)


@pytest.mark.parametrize("index", [831, 1693, 1855])
def test_hungarian_rigid_motions_on_real_candidates(index):
    from scipy.spatial.transform import Rotation

    atoms, reference, candidates = load_group(next(g for g in GROUPS if g["comparison_index"] == index))
    rng = np.random.default_rng(index)
    rotated = candidates @ Rotation.random(len(candidates), random_state=rng).as_matrix()
    rotated += rng.normal(size=(len(candidates), 1, 3))
    target = reference @ Rotation.random(random_state=rng).as_matrix() + [7, -1, 3]
    policy = RMSDPolicy(same_element_permutation=True, matcher="hungarian")
    expected = molecular_rmsd_many(reference, candidates, atoms, policy)
    actual = molecular_rmsd_many(target, rotated, atoms, policy)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)

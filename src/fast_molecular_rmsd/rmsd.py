"""Molecular RMSD in Å, with independent reflection and element assignment policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from importlib.metadata import PackageNotFoundError, version
from itertools import islice, permutations, product, repeat
from math import factorial, prod
from time import monotonic

import numpy as np

from .rmsd_workers import OnlineRMSDWorkers

_prefix_mask: Callable[..., np.ndarray] | None
try:
    from ._rmsd_prefix import prefix_mask

    _prefix_mask = prefix_mask
except ImportError:  # Source checkouts and installations without a C++ compiler.
    _prefix_mask = None


@dataclass(frozen=True)
class RMSDPolicy:
    """Use legacy_orientation only to replay the orientation-sensitive single-axis matcher."""

    allow_reflection: bool = False
    same_element_permutation: bool = False
    matcher: str = "units-upstream"
    timeout: float | None = 10.0
    legacy_orientation: bool = False

    def __post_init__(self):
        if self.matcher not in {"units-upstream", "hungarian"}:
            raise ValueError(f"Unknown RMSD matcher: {self.matcher}")
        if self.timeout is not None and (not np.isfinite(self.timeout) or self.timeout < 0):
            raise ValueError("RMSD timeout must be nonnegative and finite")

    def metadata(self):
        return dict(
            allow_reflection=self.allow_reflection,
            same_element_permutation=self.same_element_permutation,
            legacy_orientation=self.legacy_orientation,
            matching_policy=self.matcher if self.same_element_permutation else "ordered",
            timeout_seconds=self.timeout
            if self.same_element_permutation and self.matcher == "units-upstream"
            else None,
            legacy_partial_threshold=bool(
                self.same_element_permutation and self.matcher == "units-upstream" and _legacy_threshold()
            ),
            normalization="molecular_rmsd",
            units="angstrom",
        )


ORDERED_RMSD = RMSDPolicy()


def prefix_backend():
    """Backend identifier for caches whose timeout decisions depend on prefix search speed."""
    return "native" if _prefix_mask is not None else "numpy"


@lru_cache(maxsize=1)
def _legacy_threshold():
    """Old pymatgen compares coordinate-wise RMSE to 0.5 Å during prefix pruning."""
    from packaging.version import Version

    for package in ("pymatgen-core", "pymatgen"):
        try:
            return Version(version(package)) < Version("2026.5.18")
        except PackageNotFoundError:
            pass
    return False


def _scores(moving, target):
    """Proper rotations of centered (possibly batched) coordinates."""
    u, _, vh = np.linalg.svd(moving.swapaxes(-1, -2) @ target)
    u[..., :, -1] *= np.where(np.linalg.det(u @ vh) < 0, -1, 1)[..., None]
    delta = moving @ (u @ vh) - target
    return np.sqrt(np.mean(np.sum(delta * delta, axis=-1), axis=-1))


def _genetic(pred, choices_by_site, reference_prefix, limit, timeout):
    deadline = None if timeout is None else monotonic() + timeout
    partial = choices_by_site[0][:, None]
    for i, choices in enumerate(choices_by_site[1:], 1):
        reference, energy = reference_prefix(i + 1)
        final = i + 1 == len(choices_by_site)
        best = np.inf
        kept = []
        step = max(1, 1024 // len(choices))
        for offset in range(0, len(partial), step):
            if deadline is not None and monotonic() >= deadline:
                return None, "timeout"
            parents = partial[offset : offset + step]
            rows, cols = np.where(~(parents[:, :, None] == choices).any(axis=1))
            indices = np.column_stack((parents[rows], choices[cols]))
            if not len(indices):
                continue
            decisions = (
                _prefix_mask(pred, reference, indices, energy, limit)
                if _prefix_mask is not None
                else np.full(len(indices), 2, dtype=np.int8)
            )
            # Evaluate borderline decisions and all surviving full permutations with the reference SVD.
            exact = decisions != 0 if final else decisions == 2
            if exact.any():
                moving = pred[indices[exact]]
                scores = _scores(moving - moving.mean(axis=1, keepdims=True), reference)
                decisions[exact] = scores <= limit
                if final:
                    best = min(best, scores.min())
            if not final and decisions.any():
                kept.append(indices[decisions.astype(bool)])
        if final:
            return (float(best), "genetic") if best <= limit else (None, "pruned")
        if not kept:
            return None, "pruned"
        partial = np.concatenate(kept)
    raise ValueError("Genetic matching requires at least two atoms")


def _axis(coords, weights):
    # Six independent entries, accumulated in site order as in pymatgen.
    x, y, z = coords.T
    xx, yy, zz, xy, xz, yz = np.cumsum(
        weights * np.array([y * y + z * z, x * x + z * z, x * x + y * y, -x * y, -x * z, -y * z]), axis=1
    )[:, -1]
    return np.linalg.eigh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])[1][:, 0]


def _axis_rotation(a, b):
    if np.allclose(a, b):
        return np.eye(3)
    if np.allclose(a, -b):
        return np.diag([-1.0, 1.0, -1.0])
    x, y, z = np.cross(a, b)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + skew + skew @ skew * ((1 - a @ b) / (x * x + y * y + z * z))


def _legacy_hungarian(pred, centered_reference, reference_axis, weights, groups):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    p = pred - np.average(pred, axis=0, weights=weights)
    p_axis = _axis(p, weights)
    scores = []
    for axis in (p_axis, -p_axis):
        oriented = p @ _axis_rotation(reference_axis, axis)
        order = np.empty(len(p), dtype=int)
        for group in groups:
            _, columns = linear_sum_assignment(cdist(centered_reference[group], oriented[group]))
            order[group] = group[columns]
        scores.append(_scores(p[order], centered_reference))
    return float(min(scores))


# A right-handed frame has four possible choices of principal-axis signs.
# Reflection, if requested, is a separate trial in the caller.
_PROPER_SIGNS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
# A small gap triggers extra assignments. It never discards a resolved principal frame.
_NEAR_MOMENT_GAP = 0.01


def _anchor_frame(xyz, atoms, axis=None):
    """Anchor a frame on a supplied principal axis or the farthest site."""

    radius = np.linalg.norm(xyz, axis=1).max()
    if not radius:
        return np.zeros_like(xyz)

    def environment(i):
        # Quantize only the tie key so rotations of FP32 inputs keep the same anchors.
        distances = np.linalg.norm(xyz - xyz[i], axis=1) / radius
        return tuple(distances[np.lexsort((distances, atoms))].round(5))

    def longest(rows):
        lengths = np.linalg.norm(rows, axis=1)
        length = lengths.max()
        if length == 0:
            return rows[0], length
        tied = np.flatnonzero(lengths >= length * (1 - 1e-6))
        tied = tied[atoms[tied] == atoms[tied].max()]
        i = tied[0] if len(tied) == 1 else min(tied, key=environment)
        return rows[i], lengths[i]

    if axis is None:
        first, scale = longest(xyz)
        x = first / scale
    else:
        x = axis
    along = xyz @ x
    second, length = longest(xyz - along[:, None] * x)
    if length <= radius * 1e-12:
        return np.column_stack((along, np.zeros((len(xyz), 2))))
    z = np.cross(x, second)
    z /= np.linalg.norm(z)
    return xyz @ np.column_stack((x, np.cross(z, x), z))


class _MolecularFrame:
    """Reuse the reference axes and its alternative frames across the batch."""

    def __init__(self, xyz, weights, atoms):
        self.xyz = xyz
        self.atoms = atoms
        self._projected = {}
        values, basis = np.linalg.eigh((xyz.T * weights) @ xyz)
        # Put axes and gaps in order of increasing inertia.
        self.axes = basis[:, ::-1]
        gaps = np.diff(values)[::-1]
        # Covariance and inertia have the same absolute gaps. The largest moment
        # of inertia is the sum of the two largest covariance eigenvalues.
        self.close = gaps <= _NEAR_MOMENT_GAP * (values[1] + values[2])
        self.degenerate = gaps.min() <= np.sqrt(np.finfo(float).eps) * values[2]
        if self.degenerate:
            self.primary = self.anchored
        else:
            x, y = self.axes[:, :2].T
            self.primary = xyz @ np.column_stack((x, y, np.cross(x, y)))

    @cached_property
    def anchored(self):
        return _anchor_frame(self.xyz, self.atoms)

    def with_axis(self, index):
        if index not in self._projected:
            self._projected[index] = _anchor_frame(self.xyz, self.atoms, self.axes[:, index])
        return self._projected[index]


def _hungarian(pred, reference, target_frame, weights, groups):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    centered = pred - np.average(pred, axis=0, weights=weights)
    moving = _MolecularFrame(centered, weights, target_frame.atoms)
    pairs = [(moving.primary, target_frame.primary)]
    xy, yz = moving.close | target_frame.close
    if (xy or yz) and not (moving.degenerate and target_frame.degenerate):
        # A small perturbation can rotate the eigenvectors of only one input.
        # Use the same alternative construction on both sides of the comparison.
        pairs.append((moving.anchored, target_frame.anchored))
    if xy != yz:
        # One close pair leaves a common isolated axis. Resolve only its transverse
        # plane from projected sites, even if just one molecule is symmetric.
        axis = 2 if xy else 0
        pairs.append((moving.with_axis(axis), target_frame.with_axis(axis)))
    orders = np.tile(np.arange(len(pred)), (len(pairs), len(_PROPER_SIGNS), 1))
    for (local, target), block in zip(pairs, orders, strict=True):
        trials = local[None] * np.asarray(_PROPER_SIGNS)[:, None]
        for group in groups:
            if len(group) < 2:
                continue
            for order, pose in zip(block, trials, strict=True):
                cost = cdist(target[group], pose[group])
                # Keep exact symmetry ties stable. Only assignment costs are rounded.
                order[group] = group[linear_sum_assignment(cost.round(11))[1]]
    return float(_scores(centered[orders], reference).min())


def _geometry_rejections(reference, candidates, atoms, groups, limit):
    """Lower bounds on the optimum RMSD, invariant under both permutations and reflection."""
    from scipy.spatial.distance import pdist

    n = len(atoms)
    left, right = np.triu_indices(n, 1)
    labels = np.minimum(atoms[left], atoms[right]) * 128 + np.maximum(atoms[left], atoms[right])
    pair_groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]

    def sorted_groups(values, partitions):
        return np.concatenate([np.sort(values[group]) for group in partitions])

    def radii(xyz):
        return sorted_groups(np.linalg.norm(xyz - xyz.mean(axis=0), axis=1), groups)

    target_radii = radii(reference)
    target_pairs = sorted_groups(pdist(reference), pair_groups)
    rejected = np.zeros(len(candidates), dtype=bool)
    for i, xyz in enumerate(candidates):
        # Sorting relaxes the assignment. For centered residuals, the sum over
        # pairs of squared residual differences is n times the sum of squared residuals.
        margin = 128 * np.finfo(float).eps * n * max(1.0, np.abs(reference).max(), np.abs(xyz).max())
        cutoff = limit + margin
        rejected[i] = (
            np.linalg.norm(radii(xyz) - target_radii) > cutoff * np.sqrt(n)
            or np.linalg.norm(sorted_groups(pdist(xyz), pair_groups) - target_pairs) > cutoff * n
        )
    return rejected


def _atomic_numbers(atoms, n):
    atoms = np.asarray(atoms)
    if atoms.shape != (n,) or atoms.dtype.kind not in "iu" or (atoms < 1).any() or (atoms > 118).any():
        raise ValueError("Same-element RMSD requires one atomic number per row")
    return atoms.astype(np.intp, copy=False)


def _prepare_genetic(reference, candidates, atoms, by_element):
    """Prepare the thresholded prefix search shared by candidates with one reference."""
    limit = 0.5 * (np.sqrt(3.0) if _legacy_threshold() else 1.0)
    choices = [by_element[z] for z in atoms]

    @lru_cache(maxsize=128)
    def reference_prefix(length):
        prefix = reference[:length] - reference[:length].mean(axis=0)
        return prefix, float(np.sum(prefix * prefix))

    # Avoid quadratic screening storage for large structures.
    rejected = np.zeros(len(candidates), dtype=bool)
    if 1 < len(reference) <= 1024:
        rejected = _geometry_rejections(reference, candidates, atoms, list(by_element.values()), limit)

    def search(index, pose, timeout):
        if rejected[index]:
            return None, "pruned"
        return _genetic(pose, choices, reference_prefix, limit, timeout)

    return search


def _many_array(reference, candidates, atoms, policy, branches=None):
    """Shared-reference CPU implementation. Optional branch log is candidate-major."""
    from .rmsd_elements import MASSES

    q, ps = np.asarray(reference, dtype=float), np.asarray(candidates, dtype=float)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q) or ps.ndim != 3 or ps.shape[1:] != q.shape:
        raise ValueError("RMSD requires a nonempty [N,3] reference and [K,N,3] candidates")
    if not np.isfinite(q).all() or not np.isfinite(ps).all():
        raise ValueError("RMSD requires finite coordinates")
    mirror = np.array([1.0, 1.0, -1.0])
    centered_q = q - q.mean(axis=0)
    if not policy.same_element_permutation:
        centered = ps - ps.mean(axis=1, keepdims=True)
        scores = _scores(centered, centered_q)
        if policy.allow_reflection:
            scores = np.minimum(scores, _scores(centered * mirror, centered_q))
        if branches is not None:
            branches.extend(["ordered"] * (len(ps) * (1 + int(policy.allow_reflection))))
        return scores
    atoms = _atomic_numbers(atoms, len(q))
    by_element = {z: np.flatnonzero(atoms == z) for z in np.unique(atoms)}
    groups = list(by_element.values())
    brute = policy.matcher == "units-upstream" and prod(factorial(min(len(g), 8)) for g in groups) < 10000
    result = np.full(len(ps), np.inf)
    if brute:
        target = centered_q[np.concatenate(groups)]
        centered = ps - ps.mean(axis=1, keepdims=True)
        iterator = product(*(permutations(g) for g in groups))
        while chunk := list(islice(iterator, 256)):
            indices = np.array([sum(parts, ()) for parts in chunk])
            for i, xyz in enumerate(centered):
                moving = xyz[indices]
                result[i] = min(result[i], _scores(moving, target).min())
                if policy.allow_reflection:
                    result[i] = min(result[i], _scores(moving * mirror, target).min())
        if branches is not None:
            branches.extend(["brute"] * (len(ps) * (1 + int(policy.allow_reflection))))
        return result

    weights = MASSES[atoms]
    mass_centered = q - np.average(q, axis=0, weights=weights)
    if policy.legacy_orientation:
        frame = _axis(mass_centered, weights)
        assign = _legacy_hungarian
    else:
        frame = _MolecularFrame(mass_centered, weights, atoms)
        assign = _hungarian
    genetic_search = _prepare_genetic(q, ps, atoms, by_element) if policy.matcher == "units-upstream" else None
    for i, xyz in enumerate(ps):
        for pose in (xyz, xyz * mirror) if policy.allow_reflection else (xyz,):
            value, branch = None, "hungarian"
            if genetic_search is not None:
                value, branch = genetic_search(i, pose, policy.timeout)
                if value is None:
                    branch = f"hungarian-{branch}"
            if value is None:
                value = assign(pose, mass_centered, frame, weights, groups)
            result[i] = min(result[i], value)
            if branches is not None:
                branches.append(branch)
    return result


def _cpu_many(reference, candidates, atoms, policy, executor):
    if (
        executor is None
        or not policy.same_element_permutation
        or policy.matcher != "units-upstream"
        or np.ndim(candidates) != 3
        or len(candidates) < 2
    ):
        return _many_array(reference, candidates, atoms, policy)

    def dispatch(pool):
        singles = (candidates[i : i + 1] for i in range(len(candidates)))
        scores = pool.map(_many_array, repeat(reference), singles, repeat(atoms), repeat(policy))
        return np.concatenate(list(scores))

    if isinstance(executor, OnlineRMSDWorkers):
        return executor.run(dispatch)
    return dispatch(executor)


def molecular_rmsd_many(reference, candidates, atoms=None, policy=ORDERED_RMSD, *, executor=None):
    """Score K candidate geometries in Å against one reference with corresponding element rows.

    Shapes are [N,3], [K,N,3] and optionally [N]. The result is [K] in input order.
    NumPy inputs return FP64 scores; tensor candidates return scores on their device.
    An optional shared executor distributes CPU UniTS matching across candidates.
    """
    if not hasattr(candidates, "detach"):
        return _cpu_many(reference, candidates, atoms, policy, executor)

    import torch

    if not candidates.is_floating_point():
        raise ValueError("Tensor coordinates must have floating-point dtype")
    q = torch.as_tensor(reference, device=candidates.device)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q) or candidates.ndim != 3 or candidates.shape[1:] != q.shape:
        raise ValueError("RMSD requires a nonempty [N,3] reference and [K,N,3] candidates")
    z = atoms.detach().cpu().numpy() if hasattr(atoms, "detach") else atoms
    if not policy.same_element_permutation or (
        policy.matcher == "hungarian" and not policy.legacy_orientation and q.device.type != "cpu"
    ):
        if not bool(torch.isfinite(q).all() & torch.isfinite(candidates).all()):
            raise ValueError("RMSD requires finite coordinates")
        k, n, _ = candidates.shape
        atomic_numbers = _atomic_numbers(z, n) if policy.same_element_permutation else None
        if not k:
            return candidates.new_empty(0)
        ids = torch.arange(k, device=q.device).repeat_interleave(n)
        dtype = torch.promote_types(torch.float32, torch.promote_types(candidates.dtype, q.dtype))
        pred = candidates.to(dtype).reshape(-1, 3)
        target = q.to(dtype).repeat(k, 1)
        if atomic_numbers is not None:
            from .torch_assignment import hungarian_batch

            result = hungarian_batch(pred, target, ids, np.tile(atomic_numbers, k), k, policy.allow_reflection)
        else:
            result = _ordered_batch(pred, target, ids, k, policy, None)
        return result.to(candidates.dtype)
    values = _cpu_many(
        q.detach().to(device="cpu", dtype=torch.float64).numpy(),
        candidates.detach().to(device="cpu", dtype=torch.float64).numpy(),
        z,
        policy,
        executor,
    )
    return candidates.new_tensor(values)


def _batch_rmsd(pred, truth, batch, policy, *, ordered_aligned=None, executor=None):
    """Per-graph molecular RMSD. Inputs are in Å; graph IDs preserve the original rows."""
    import torch

    graph, count = batch.batch_index, int(batch.num_graphs)
    if policy.same_element_permutation:
        if batch.atom_numbers is None:
            raise ValueError("Same-element matching needs atomic numbers")
        atoms = batch.atom_numbers.detach().cpu().numpy()
        if policy.matcher == "hungarian" and not policy.legacy_orientation and pred.device.type != "cpu":
            from .torch_assignment import hungarian_batch

            return hungarian_batch(pred, truth, graph, atoms, count, policy.allow_reflection)
        p = pred.detach().to(device="cpu", dtype=torch.float64).numpy()
        q = truth.detach().to(device="cpu", dtype=torch.float64).numpy()
        ids = graph.detach().cpu().numpy()
        shared = {}
        for i in range(count):
            rows = np.flatnonzero(ids == i)
            # Equal species alone do not establish that two candidates share a reference.
            key = (atoms[rows].tobytes(), q[rows].tobytes())
            shared.setdefault(key, []).append((i, rows))
        scores = np.empty(count)
        for entries in shared.values():
            indices, rows = zip(*entries, strict=True)
            scores[list(indices)] = molecular_rmsd_many(
                q[rows[0]], p[np.stack(rows)], atoms[rows[0]], policy, executor=executor
            )
        return pred.new_tensor(scores)

    return _ordered_batch(pred, truth, graph, count, policy, ordered_aligned)


def _ordered_batch(pred, truth, graph, count, policy, ordered_aligned):
    import torch

    from ._torch_alignment import flat_batched_kabsch_rmsd

    rmsd = flat_batched_kabsch_rmsd(pred, truth, graph, num_graphs=count, aligned=ordered_aligned)
    if policy.allow_reflection:
        mirror = pred * pred.new_tensor([1, 1, -1])
        rmsd = torch.minimum(rmsd, flat_batched_kabsch_rmsd(mirror, truth, graph, num_graphs=count))
    return rmsd


def molecular_rmsd(
    pred,
    truth,
    atoms=None,
    policy=ORDERED_RMSD,
    *,
    batch=None,
    ordered_aligned=None,
    branches=None,
    executor=None,
):
    """Score one array pair (float) or a flat tensor batch (one device scalar per graph).

    Rows must have corresponding element identities. Inputs are Å. The optional pre-aligned
    tensor lets validation reuse its ordered fit for the reaction-center metric.
    """
    if batch is None:
        return float(_many_array(truth, np.asarray(pred)[None], atoms, policy, branches)[0])
    return _batch_rmsd(pred, truth, batch, policy, ordered_aligned=ordered_aligned, executor=executor)

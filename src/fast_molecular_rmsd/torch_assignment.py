"""Batched element assignment on the coordinate device for the Hungarian RMSD strategy."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .rmsd_elements import MASSES


def linear_assignment(cost: torch.Tensor) -> torch.Tensor:
    """Solve equal-sized square linear assignments in parallel, returning columns by row."""
    if cost.ndim != 3 or cost.size(1) != cost.size(2):
        raise ValueError("Expected a batch of square cost matrices")
    if not torch.isfinite(cost).all():
        raise ValueError("Assignment costs must be finite")
    batch, n, _ = cost.shape
    ix = torch.arange(batch, device=cost.device)
    cols = torch.arange(n + 1, device=cost.device).expand(batch, -1)
    # Column zero is the root of the alternating tree. owner maps each column to its row.
    owner = torch.zeros_like(cols)
    u = cost.new_zeros(batch, n + 1)
    v = torch.zeros_like(u)
    for row in range(1, n + 1):
        owner[:, 0] = row
        j = torch.zeros_like(ix)
        used = torch.zeros_like(owner, dtype=torch.bool)
        slack = cost.new_full((batch, n), float("inf"))
        parent = torch.zeros_like(owner)
        active = torch.ones_like(ix, dtype=torch.bool)
        while active.any():
            used[ix, j] |= active
            i = owner[ix, j]
            reduced = cost[ix, (i - 1).clamp_min(0)] - u[ix, i, None] - v[:, 1:]
            improve = active[:, None] & ~used[:, 1:] & (reduced < slack)
            parent[:, 1:] = torch.where(improve, j[:, None], parent[:, 1:])
            slack = torch.where(improve, reduced, slack)
            delta, next_j = slack.masked_fill(used[:, 1:], float("inf")).min(1)
            delta = torch.where(active, delta, 0.0)
            adjustment = used * delta[:, None]
            u.scatter_add_(1, owner, adjustment)
            v -= adjustment
            slack -= delta[:, None]
            j = torch.where(active, next_j + 1, j)
            active = owner[ix, j] != 0
        # Flip edges along each discovered augmenting path.
        while j.any():
            prev = parent[ix, j]
            owner[ix, j] = torch.where(j != 0, owner[ix, prev], owner[ix, j])
            j = prev
    return torch.empty_like(owner[:, 1:]).scatter_(1, owner[:, 1:] - 1, cols[:, 1:] - 1)


def _principal(coords, weights):
    inertia = torch.diag_embed((coords.square().sum(-1) * weights).sum(-1, keepdim=True).expand(-1, 3))
    inertia = inertia - coords.transpose(-2, -1) @ (coords * weights[..., None])
    if coords.device.type == "npu":
        # Inertia is positive semidefinite, so the last right singular vector is a minimum-moment axis.
        _, moments, vh = torch.linalg.svd(inertia, full_matrices=False)
        # Roundoff in the axis is amplified by the inverse relative spectral gap.
        unresolved = moments[:, 1] - moments[:, 2] <= torch.finfo(coords.dtype).eps ** 0.5 * moments[:, 0]
        return vh[:, -1, :], unresolved
    return torch.linalg.eigh(inertia).eigenvectors[..., 0], None


def _rotate_axis(a, b):
    cross = torch.cross(a, b, dim=-1)
    x, y, z = cross.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    opposite = torch.isclose(a, -b).all(-1)
    parallel = torch.isclose(a, b).all(-1)
    norm2 = cross.square().sum(-1).masked_fill(opposite | parallel, 1.0)
    rotation = eye + skew + (skew @ skew) * ((1 - (a * b).sum(-1)) / norm2)[:, None, None]
    return torch.where(
        opposite[:, None, None], eye * a.new_tensor([-1, 1, -1]), torch.where(parallel[:, None, None], eye, rotation)
    )


@dataclass
class _OrientationTrials:
    graphs: torch.Tensor
    species: np.ndarray
    moving: torch.Tensor
    target: torch.Tensor
    oriented: torch.Tensor


def _prepare_trials(pred, truth, species, graphs, reflect, scores):
    batch = len(pred)
    weights = pred.new_tensor(MASSES[species])[None, :]
    p = pred - (pred * weights[..., None]).sum(1, keepdim=True) / weights.sum()
    q = truth - (truth * weights[..., None]).sum(1, keepdim=True) / weights.sum()
    if reflect:
        p = torch.cat((p, p * p.new_tensor([1, 1, -1])))
        q = q.repeat(2, 1, 1)
    a, q_unresolved = _principal(q, weights)
    b, p_unresolved = _principal(p, weights)
    if p_unresolved is not None:
        unresolved = (p_unresolved | q_unresolved).reshape(-1, batch).any(0).cpu().numpy()
        if unresolved.any():
            # Match ambiguous candidates from their original coordinates, including both mirror trials.
            from .rmsd import RMSDPolicy, molecular_rmsd

            policy = RMSDPolicy(reflect, True, "hungarian")
            indices = torch.as_tensor(np.flatnonzero(unresolved), device=pred.device)
            p_cpu = pred[indices].detach().cpu().numpy()
            q_cpu = truth[indices].detach().cpu().numpy()
            scores[graphs[indices]] = scores.new_tensor(
                [molecular_rmsd(x, y, species, policy) for x, y in zip(p_cpu, q_cpu, strict=True)]
            )
            stable = np.flatnonzero(~unresolved)
            if not len(stable):
                return None
            graphs = graphs[torch.as_tensor(stable, device=pred.device)]
            trials = np.concatenate((stable, stable + batch)) if reflect else stable
            take = torch.as_tensor(trials, device=pred.device)
            p, q, a, b = p[take], q[take], a[take], b[take]

    q, p = q.repeat(2, 1, 1), p.repeat(2, 1, 1)
    oriented = p @ _rotate_axis(a.repeat(2, 1), torch.cat((b, -b)))
    return _OrientationTrials(graphs, species, p, q, oriented)


def _assign_by_size(layouts):
    """Pool equal-sized square problems. Each index row is one element of one orientation trial."""
    buckets = defaultdict(list)
    offset = 0
    lengths = []
    for layout in layouts:
        trials, atoms, _ = layout.moving.shape
        starts = offset + np.arange(trials)[:, None] * atoms
        for element in np.unique(layout.species):
            group = np.flatnonzero(layout.species == element)
            if len(group) > 1:
                buckets[len(group)].append(starts + group)
        lengths.append(trials * atoms)
        offset += trials * atoms

    target = torch.cat([layout.target.reshape(-1, 3) for layout in layouts])
    oriented = torch.cat([layout.oriented.reshape(-1, 3) for layout in layouts])
    order = torch.arange(offset, device=target.device)  # Singletons keep their original correspondence.
    for size, blocks in buckets.items():
        rows = torch.as_tensor(np.concatenate(blocks), device=target.device)
        # Limit each temporary cost tensor to 4M entries, or one matrix if it alone is larger.
        for indices in rows.split(max(1, 2**22 // (size * size))):
            distances = torch.cdist(target[indices], oriented[indices], compute_mode="donot_use_mm_for_euclid_dist")
            columns = linear_assignment(distances)
            order[indices.flatten()] = indices.gather(1, columns).flatten()

    moving = torch.cat([layout.moving.reshape(-1, 3) for layout in layouts])
    return moving[order].split(lengths)


def _fit_trials(ordered, q, batch):
    from ._torch_alignment import _det3_batched

    u, _, vh = torch.linalg.svd(ordered.transpose(1, 2) @ q)
    sign = torch.where(_det3_batched(u @ vh) < 0, -1.0, 1.0)
    u = torch.cat((u[..., :2], u[..., 2:] * sign[:, None, None]), dim=-1)
    scores = ((ordered @ (u @ vh) - q).square().sum(-1).mean(-1)).sqrt()
    return scores.reshape(-1, batch).amin(0)


def hungarian_batch(pred, truth, graph, atoms, count, reflect):
    """Orient by molecular layout, solve element assignments by size, then fit each candidate."""
    ids = graph.detach().cpu().numpy()
    layouts = defaultdict(list)
    for i in range(count):
        rows = np.flatnonzero(ids == i)
        species = atoms[rows]
        if not len(rows) or np.any((species < 1) | (species > 118)):
            raise ValueError("Expected nonempty molecular graphs with valid atomic numbers")
        layouts[tuple(species)].append((i, rows))
    scores = pred.new_empty(count)
    dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    prepared = []
    for species, entries in layouts.items():
        indices, rows = zip(*entries, strict=True)
        selection = torch.as_tensor(np.stack(rows), device=pred.device)
        graphs = torch.as_tensor(indices, device=pred.device)
        trials = _prepare_trials(
            pred[selection].to(dtype), truth[selection].to(dtype), np.array(species), graphs, reflect, scores
        )
        if trials is not None:
            prepared.append(trials)
    if prepared:
        for layout, matched in zip(prepared, _assign_by_size(prepared), strict=True):
            values = _fit_trials(matched.reshape_as(layout.moving), layout.target, len(layout.graphs))
            scores[layout.graphs] = values.to(scores.dtype)
    return scores

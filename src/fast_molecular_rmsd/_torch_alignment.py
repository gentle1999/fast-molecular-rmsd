"""Batched Kabsch fits using only native PyTorch operations."""

import torch


def group_sum(values: torch.Tensor, index: torch.Tensor, groups: int) -> torch.Tensor:
    return values.new_zeros((groups, *values.shape[1:])).index_add_(0, index.long(), values)


def flat_batched_kabsch_align(
    moving: torch.Tensor,
    target: torch.Tensor,
    batch: torch.Tensor,
    *,
    num_graphs: int | None = None,
) -> torch.Tensor:
    """Align flat `[N,3]` coordinates per graph using `batch` graph ids."""

    if moving.shape != target.shape:
        raise ValueError(
            f"moving and target must have the same shape, got {tuple(moving.shape)} and {tuple(target.shape)}"
        )
    if moving.ndim != 2 or moving.shape[-1] != 3:
        raise ValueError(f"Kabsch alignment expects flat [N,3] tensors, got {tuple(moving.shape)}")
    if batch.ndim != 1 or int(batch.shape[0]) != int(moving.shape[0]):
        raise ValueError(f"batch must have shape [N] matching coordinates, got {tuple(batch.shape)}")
    if moving.numel() == 0:
        return torch.zeros_like(moving)

    graph_count = int(batch.max().item()) + 1 if num_graphs is None else int(num_graphs)
    counts = group_sum(moving.new_ones(len(batch)), batch, graph_count).clamp_min(1.0)
    moving_sum = group_sum(moving, batch, graph_count)
    target_sum = group_sum(target, batch, graph_count)
    moving_mean = moving_sum / counts.unsqueeze(-1)
    target_mean = target_sum / counts.unsqueeze(-1)

    moving_centered = moving - moving_mean[batch]
    target_centered = target - target_mean[batch]
    outer = moving_centered.unsqueeze(-1) * target_centered.unsqueeze(-2)
    covariance = group_sum(outer, batch, graph_count)

    u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    rotation = u @ vh
    needs_flip = _det3_batched(rotation) < 0
    if bool(needs_flip.any().item()):
        vh = vh.clone()
        vh[needs_flip, -1, :] *= -1
        rotation = u @ vh

    return torch.bmm(moving_centered.unsqueeze(1), rotation[batch]).squeeze(1) + target_mean[batch]


def flat_batched_kabsch_rmsd(
    pred: torch.Tensor,
    target: torch.Tensor,
    batch_index: torch.Tensor,
    *,
    num_graphs: int | None = None,
    eps: float = 0.0,
    aligned: torch.Tensor | None = None,
) -> torch.Tensor:
    graph_count = int(batch_index.max().item()) + 1 if num_graphs is None else int(num_graphs)
    if aligned is None:
        aligned = flat_batched_kabsch_align(pred, target, batch_index, num_graphs=graph_count)
    squared = (aligned - target).square().sum(dim=-1)
    counts = group_sum(torch.ones_like(squared), batch_index, graph_count).clamp_min(1)
    mean_squared = group_sum(squared, batch_index, graph_count) / counts
    if not eps:
        return mean_squared.sqrt()
    return torch.sqrt(mean_squared + eps) - pred.new_tensor(eps).sqrt()


def _det3_batched(matrix: torch.Tensor) -> torch.Tensor:
    return (
        matrix[:, 0, 0] * (matrix[:, 1, 1] * matrix[:, 2, 2] - matrix[:, 1, 2] * matrix[:, 2, 1])
        - matrix[:, 0, 1] * (matrix[:, 1, 0] * matrix[:, 2, 2] - matrix[:, 1, 2] * matrix[:, 2, 0])
        + matrix[:, 0, 2] * (matrix[:, 1, 0] * matrix[:, 2, 1] - matrix[:, 1, 1] * matrix[:, 2, 0])
    )

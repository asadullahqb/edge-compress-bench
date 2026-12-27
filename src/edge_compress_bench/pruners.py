"""Unstructured L1 masking and physical structured channel pruning (L1 & Taylor)."""

from __future__ import annotations

import copy
from typing import List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .models import CompactVGGNet


def apply_unstructured_l1_pruning(model: CompactVGGNet, sparsity: float = 0.50) -> CompactVGGNet:
    """Zero out the smallest-magnitude weights (same tensor shapes => no CPU speedup)."""
    pruned = copy.deepcopy(model)
    with torch.no_grad():
        for conv in pruned.convs:
            w = conv.weight
            thresh = torch.quantile(w.abs().reshape(-1), sparsity)
            w.mul_((w.abs() >= thresh).to(w.dtype))
    return pruned


def compute_channel_importance(
    model: CompactVGGNet,
    criterion: str = "l1",
    loader: DataLoader | None = None,
    device: torch.device | None = None,
    max_batches: int = 8,
) -> List[torch.Tensor]:
    """Score output channels of each Conv2d layer via L1 norm or first-order Taylor |w*g|."""
    if criterion == "l1":
        return [conv.weight.detach().abs().mean(dim=(1, 2, 3)).cpu() for conv in model.convs]
    if criterion != "taylor":
        raise ValueError(f"Unsupported importance criterion: {criterion!r}")
    if loader is None:
        raise ValueError("Taylor importance requires a calibration DataLoader.")

    dev = device or torch.device("cpu")
    model = model.to(dev).eval()
    scores = [torch.zeros(conv.out_channels, device=dev) for conv in model.convs]
    model.zero_grad(set_to_none=True)

    n_seen = 0
    for b_idx, (x, y) in enumerate(loader):
        if b_idx >= max_batches:
            break
        x, y = x.to(dev), y.to(dev)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        for i, conv in enumerate(model.convs):
            if conv.weight.grad is not None:
                scores[i] += (conv.weight.detach() * conv.weight.grad.detach()).abs().sum(
                    dim=(1, 2, 3)
                )
        model.zero_grad(set_to_none=True)
        n_seen += 1

    if n_seen > 0:
        scores = [s / float(n_seen) for s in scores]
    return [s.cpu() for s in scores]


def build_pruned_model(
    model: CompactVGGNet,
    importance_scores: List[torch.Tensor],
    prune_ratio: float,
    min_channels: int = 8,
) -> CompactVGGNet:
    """Physically remove lowest-importance channels and rebuild a smaller CompactVGGNet."""
    keep_indices: List[torch.Tensor] = []
    new_widths: List[int] = []
    for scores in importance_scores:
        c_out = int(scores.numel())
        keep_n = max(min_channels, int(round(c_out * (1.0 - prune_ratio))))
        keep_n = min(keep_n, c_out)
        top_idx = torch.topk(scores, k=keep_n, largest=True).indices.sort().values
        keep_indices.append(top_idx)
        new_widths.append(keep_n)

    pruned = CompactVGGNet(
        widths=new_widths,
        pool_after=model.pool_after,
        num_classes=model.num_classes,
    )

    with torch.no_grad():
        prev_idx = torch.arange(3, dtype=torch.long)
        for i, idx_out in enumerate(keep_indices):
            old_conv = model.convs[i]
            old_bn = model.bns[i]
            w_sub = old_conv.weight.detach().cpu()[idx_out][:, prev_idx]
            pruned.convs[i].weight.copy_(w_sub)

            pruned.bns[i].weight.copy_(old_bn.weight.detach().cpu()[idx_out])
            pruned.bns[i].bias.copy_(old_bn.bias.detach().cpu()[idx_out])
            pruned.bns[i].running_mean.copy_(old_bn.running_mean.detach().cpu()[idx_out])
            pruned.bns[i].running_var.copy_(old_bn.running_var.detach().cpu()[idx_out])
            prev_idx = idx_out

        pruned.fc.weight.copy_(model.fc.weight.detach().cpu()[:, prev_idx])
        pruned.fc.bias.copy_(model.fc.bias.detach().cpu())
    return pruned

"""Pruning benchmark runner, exact MACs/latency profiling, and release gates."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .datasets import VisionDataBundle
from .models import CompactVGGNet, count_params, estimate_convnet_macs
from .pruners import (
    apply_unstructured_l1_pruning,
    build_pruned_model,
    compute_channel_importance,
)


def train_model(
    model: CompactVGGNet,
    train_loader: DataLoader,
    epochs: int,
    lr: float = 1.5e-3,
    device: torch.device | None = None,
) -> CompactVGGNet:
    """Train or fine-tune CompactVGGNet with AdamW + cosine LR schedule."""
    dev = device or torch.device("cpu")
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def evaluate_accuracy(
    model: CompactVGGNet,
    val_loader: DataLoader,
    class_names: list[str],
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Compute overall Top-1 accuracy and per-class accuracy."""
    dev = device or torch.device("cpu")
    model = model.to(dev).eval()
    n_cls = len(class_names)
    correct = np.zeros(n_cls, dtype=np.int64)
    total = np.zeros(n_cls, dtype=np.int64)

    for x, y in val_loader:
        x = x.to(dev)
        preds = model(x).argmax(dim=-1).cpu().numpy()
        labels = y.numpy()
        for c in range(n_cls):
            mask = labels == c
            if np.any(mask):
                total[c] += int(mask.sum())
                correct[c] += int((preds[mask] == c).sum())

    per_class = {
        class_names[c]: round(float(correct[c] / max(total[c], 1)), 4)
        for c in range(n_cls)
    }
    overall = float(correct.sum() / max(total.sum(), 1))
    return {
        "top1_accuracy": round(overall, 4),
        "worst_class_accuracy": round(min(per_class.values()), 4),
        "per_class_accuracy": per_class,
    }


@torch.no_grad()
def measure_cpu_latency(
    model: CompactVGGNet,
    n_warmup: int = 15,
    n_runs: int = 80,
) -> tuple[float, float]:
    """Measure real batch=1 CPU inference latency percentiles (P50, P95 ms)."""
    m = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 3, 32, 32)
    for _ in range(n_warmup):
        m(dummy)
    times: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        m(dummy)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.percentile(times, 50)), 3), round(float(np.percentile(times, 95)), 3)


def check_compression_gates(
    metrics: Dict[str, Any],
    dense: Dict[str, Any],
    max_top1_drop: float = 0.03,
    min_macs_reduction: float = 0.35,
    min_speedup: float = 1.15,
) -> Dict[str, Any]:
    drop = dense["top1_accuracy"] - metrics["top1_accuracy"]
    macs_red = 1.0 - (metrics["macs"] / max(dense["macs"], 1))
    speedup = dense["latency_p50_ms"] / max(metrics["latency_p50_ms"], 1e-6)
    gates = {
        "top1_drop": {
            "value": round(drop, 4),
            "limit": f"<= {max_top1_drop:.3f}",
            "pass": drop <= max_top1_drop,
        },
        "macs_reduction": {
            "value": round(macs_red, 4),
            "limit": f">= {min_macs_reduction:.2f}",
            "pass": macs_red >= min_macs_reduction,
        },
        "cpu_speedup": {
            "value": round(speedup, 2),
            "limit": f">= {min_speedup:.2f}x",
            "pass": speedup >= min_speedup,
        },
    }
    return {"gates": gates, "all_pass": all(g["pass"] for g in gates.values())}


def _summarize(
    model: CompactVGGNet,
    bundle: VisionDataBundle,
    device: torch.device,
    effective_sparsity: float = 0.0,
) -> Dict[str, Any]:
    acc = evaluate_accuracy(model, bundle.val_loader, bundle.class_names, device=device)
    p50, p95 = measure_cpu_latency(model)
    params = count_params(model)
    macs = estimate_convnet_macs(model)
    return {
        **acc,
        "widths": list(model.widths),
        "params": params,
        "size_mb": round(params * 4.0 / (1024.0 * 1024.0), 3),
        "macs": macs,
        "macs_m": round(macs / 1e6, 2),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "unstructured_sparsity": round(effective_sparsity, 3),
    }


def run_pruning_benchmark(
    bundle: VisionDataBundle,
    base_epochs: int = 8,
    finetune_epochs: int = 4,
    seed: int = 42,
    use_mps: bool = True,
    out_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Train dense baseline and compare unstructured, one-shot L1, and iterative Taylor pruning."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("mps" if use_mps and torch.backends.mps.is_available() else "cpu")

    dense = train_model(
        CompactVGGNet(), bundle.train_loader, epochs=base_epochs, lr=2e-3, device=dev
    )
    methods: Dict[str, Dict[str, Any]] = {}
    methods["dense_baseline"] = _summarize(dense, bundle, dev)

    # 1. Unstructured L1 magnitude masking (50% zeros, identical tensor shapes => no speedup).
    unstruct = apply_unstructured_l1_pruning(dense, sparsity=0.50)
    methods["unstructured_l1_50"] = _summarize(unstruct, bundle, dev, effective_sparsity=0.50)

    # 2. Structured L1 channel pruning (35% physical removal, one-shot no fine-tune).
    l1_scores = compute_channel_importance(dense, criterion="l1")
    l1_oneshot = build_pruned_model(dense, l1_scores, prune_ratio=0.35)
    methods["structured_l1_35_oneshot"] = _summarize(l1_oneshot, bundle, dev)

    # 3. Structured L1 channel pruning + recovery fine-tuning.
    l1_ft = train_model(
        copy.deepcopy(l1_oneshot), bundle.train_loader, epochs=finetune_epochs, lr=8e-4, device=dev
    )
    methods["structured_l1_35_finetuned"] = _summarize(l1_ft, bundle, dev)

    # 4. 2-stage iterative first-order Taylor importance pruning (~40% cumulative removal).
    stage1_scores = compute_channel_importance(
        copy.deepcopy(dense), criterion="taylor", loader=bundle.train_loader, device=dev
    )
    stage1 = build_pruned_model(dense, stage1_scores, prune_ratio=0.225)
    stage1_ft = train_model(
        stage1, bundle.train_loader, epochs=max(2, finetune_epochs // 2), lr=8e-4, device=dev
    )
    stage2_scores = compute_channel_importance(
        copy.deepcopy(stage1_ft), criterion="taylor", loader=bundle.train_loader, device=dev
    )
    stage2 = build_pruned_model(stage1_ft, stage2_scores, prune_ratio=0.225)
    stage2_ft = train_model(
        stage2, bundle.train_loader, epochs=finetune_epochs, lr=6e-4, device=dev
    )
    methods["structured_taylor_40_iter"] = _summarize(stage2_ft, bundle, dev)

    dense_ref = methods["dense_baseline"]
    for name, m in methods.items():
        m["macs_reduction_pct"] = round((1.0 - m["macs"] / max(dense_ref["macs"], 1)) * 100.0, 1)
        m["cpu_speedup"] = round(dense_ref["latency_p50_ms"] / max(m["latency_p50_ms"], 1e-6), 2)
        m["verdict"] = check_compression_gates(m, dense_ref)

    report = {
        "dataset": bundle.dataset_label,
        "architecture": "CompactVGGNet (Conv-BN-ReLU)",
        "device": str(dev),
        "class_names": bundle.class_names,
        "base_epochs": base_epochs,
        "finetune_epochs": finetune_epochs,
        "methods": methods,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

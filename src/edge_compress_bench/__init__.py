"""Structured channel pruning, FLOPs accounting, and latency benchmark suite."""

from .benchmark import run_pruning_benchmark
from .models import CompactVGGNet
from .pruners import apply_unstructured_l1_pruning, build_pruned_model, compute_channel_importance

__all__ = [
    "CompactVGGNet",
    "apply_unstructured_l1_pruning",
    "build_pruned_model",
    "compute_channel_importance",
    "run_pruning_benchmark",
]

"""Unit and end-to-end tests for structured channel pruning and benchmarking."""

from __future__ import annotations

from pathlib import Path

from edge_compress_bench.benchmark import run_pruning_benchmark
from edge_compress_bench.datasets import build_synthetic_vision_bundle
from edge_compress_bench.models import CompactVGGNet, count_params, estimate_convnet_macs
from edge_compress_bench.plots import generate_all_plots
from edge_compress_bench.pruners import build_pruned_model, compute_channel_importance


def test_physical_channel_pruning_shrinks_params_and_macs() -> None:
    model = CompactVGGNet()
    scores = compute_channel_importance(model, criterion="l1")
    pruned = build_pruned_model(model, scores, prune_ratio=0.40)

    assert count_params(pruned) < count_params(model) * 0.50
    assert estimate_convnet_macs(pruned) < estimate_convnet_macs(model) * 0.50
    assert all(a < b for a, b in zip(pruned.widths, model.widths))


def test_synthetic_pruning_pipeline_and_plots(tmp_path: Path) -> None:
    bundle = build_synthetic_vision_bundle(n_train=256, n_val=96, seed=7)
    out = tmp_path / "bench.json"
    rep = run_pruning_benchmark(
        bundle,
        base_epochs=2,
        finetune_epochs=1,
        use_mps=False,
        out_path=out,
    )
    assert out.is_file()
    dense_macs = rep["methods"]["dense_baseline"]["macs"]
    taylor_macs = rep["methods"]["structured_taylor_40_iter"]["macs"]
    assert taylor_macs < dense_macs * 0.55
    paths = generate_all_plots(rep, tmp_path / "plots")
    assert all(p.is_file() and p.stat().st_size > 1000 for p in paths)

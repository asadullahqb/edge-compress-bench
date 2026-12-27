"""CLI entrypoint for edge-compress-bench."""

from __future__ import annotations

import argparse
from typing import Sequence

from .benchmark import run_pruning_benchmark
from .datasets import build_synthetic_vision_bundle, load_cifar10_bundle
from .plots import generate_all_plots


def _print_summary(report: dict) -> None:
    print(f"\n=== edge-compress-bench: {report['dataset']} ({report['device']}) ===")
    hdr = (
        f"{'method':<28} {'top1':>7} {'worst':>7} {'params':>8} {'MACs(M)':>8} "
        f"{'p50ms':>7} {'spd':>6} {'gate':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, m in report["methods"].items():
        gate = "PASS" if m["verdict"]["all_pass"] else "FAIL"
        print(
            f"{name:<28} {m['top1_accuracy']*100:>6.2f}% {m['worst_class_accuracy']*100:>6.2f}% "
            f"{m['params']:>8,} {m['macs_m']:>8.2f} {m['latency_p50_ms']:>7.3f} "
            f"{m['cpu_speedup']:>5.2f}x {gate:>5}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="edge-compress-bench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="Run pruning & latency benchmark.")
    run_p.add_argument("--backend", choices=("cifar10", "synthetic"), default="synthetic")
    run_p.add_argument("--base-epochs", type=int, default=8)
    run_p.add_argument("--finetune-epochs", type=int, default=4)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--out", default="results/benchmark.json")
    run_p.add_argument("--plots-dir", default="docs/assets")

    args = parser.parse_args(argv)
    if args.backend == "cifar10":
        bundle = load_cifar10_bundle(seed=args.seed)
        base_ep, ft_ep = args.base_epochs, args.finetune_epochs
    else:
        bundle = build_synthetic_vision_bundle(seed=args.seed)
        base_ep, ft_ep = min(args.base_epochs, 4), min(args.finetune_epochs, 2)

    report = run_pruning_benchmark(
        bundle,
        base_epochs=base_ep,
        finetune_epochs=ft_ep,
        seed=args.seed,
        out_path=args.out,
    )
    plots = generate_all_plots(report, args.plots_dir)
    _print_summary(report)
    print(f"\nSaved JSON: {args.out}")
    print("Saved plots:", ", ".join(str(p) for p in plots))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

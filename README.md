# edge-compress-bench

**Physical structured channel pruning (`L1` vs. iterative first-order Taylor importance), exact MACs accounting, and real CPU latency benchmarking on CIFAR-10.**

[![CI](https://github.com/asadullahqb/edge-compress-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/asadullahqb/edge-compress-bench/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

---

## Why This Matters

Unstructured magnitude pruning zeros out weights in place — which looks impressive on paper ("50% sparse!"), yet leaves tensor shapes, FLOPs/MACs, and real dense-kernel CPU latency virtually unchanged. Worse, aggressive one-shot structured pruning collapses accuracy catastrophically without recovery fine-tuning.

`edge-compress-bench` implements **true physical tensor surgery** on a BatchNorm-aware `CompactVGGNet` (`Conv → BN → ReLU`), physically slicing output channels of each layer and matching input channels of the next layer, then benchmarking:

1. **Unstructured L1 Magnitude Masking (50% zeros)** — proves why sparsity ≠ speedup.
2. **One-Shot Structured L1 Pruning (35% physical removal, no fine-tune)** — isolates recovery loss.
3. **Structured L1 Pruning (35% physical removal + fine-tuning)** — clean uniform compression baseline.
4. **2-Stage Iterative First-Order Taylor Pruning (~40% cumulative physical removal + fine-tuning)** — ranks channels by $|w \cdot \nabla_w \mathcal{L}|$ rather than weight magnitude alone.

Every method is evaluated against hard deployment release gates: **Top-1 drop `≤ 3.0 pp`**, **MACs reduction `≥ 35%`**, and **real p50 CPU speedup `≥ 1.15×`**.

---

## Key Results — CIFAR-10 (20,000 train / 4,000 val, Apple Silicon MPS train → single-thread CPU latency)

| Method | Top-1 Acc | Worst Class | Params | Size (MB) | MACs (M) | MACs Δ | p50 CPU (ms) | Speedup | Release Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_baseline` | 78.85% | 57.81% | 517,914 | 1.976 | 78.01 | 0.0% | 0.689 | 1.00× | FAIL (compute) |
| `unstructured_l1_50` *(50% zeros)* | 66.17% | 47.67% | 517,914 | 1.976 | 78.01 | **0.0%** | 0.643 | 1.07× | FAIL |
| `structured_l1_35_oneshot` | 14.75% | 0.00% | 218,594 | 0.834 | 32.94 | -57.8% | 0.435 | 1.58× | FAIL (accuracy) |
| `structured_l1_35_finetuned` | 78.83% | 54.17% | 218,594 | 0.834 | 32.94 | **-57.8%** | **0.437** | **1.58×** | **PASS** |
| **`structured_taylor_40_iter`** | **78.85%** | **57.29%** | **186,360** | **0.711** | **28.31** | **-63.7%** | 0.532 | 1.30× | **PASS** |

### Key Findings

- **Sparsity ≠ Speedup:** 50% unstructured L1 masking loses **`-12.68 pp`** Top-1 accuracy while saving **`0.0%`** MACs and only `1.07×` CPU latency.
- **Physical Pruning Requires Recovery:** Removing 35% of channels physically cuts MACs by `57.8%` and speeds up CPU inference by `1.58×`, but collapses accuracy to `14.75%` (`0.00%` on 7 of 10 classes) without fine-tuning. Recovery fine-tuning restores `78.83%` (`-0.02 pp`).
- **Iterative Taylor Dominates on Efficiency & Tail Accuracy:** Two-stage Taylor importance pruning cuts **`64.0%` of parameters** and **`63.7%` of MACs** (`[48, 48, 96, 96, 160, 160] → [29, 29, 57, 57, 96, 96]`) while **matching the dense baseline (`78.85%`)** and beating L1 fine-tuned on worst-class (`cat`) accuracy (**`57.29%` vs. `54.17%`**, `+3.12 pp`).
- **Real Systems Tradeoff (MACs vs. Wall-Clock Latency):** Despite having `14%` fewer MACs (`28.31M` vs. `32.94M`), `structured_taylor_40_iter` runs slightly slower on single-threaded CPU (`0.532 ms` vs. `0.437 ms` p50) because odd channel widths (`29`, `57`) lose some SIMD lane alignment compared to (`31`, `62`, `104`). Measuring **actual hardware latency** alongside FLOPs/MACs is essential.

---

## Visual Diagnostics

### Accuracy vs. Compute Frontier
![Pareto Frontier](docs/assets/pareto_flops_accuracy.png)

### Physical Channel Widths (Before vs. After Surgery)
![Channel Retention](docs/assets/channel_retention.png)

### Per-Class Accuracy Retention
![Per-Class Accuracy](docs/assets/per_class_accuracy.png)

---

## Architecture

```mermaid
flowchart LR
    A["Dense CompactVGGNet<br/>(Conv-BN-ReLU, 518K params)"] --> B["Importance Scoring<br/>L1 Norm or |w · ∂L/∂w| Taylor"]
    B --> C["Physical Tensor Surgery<br/>Slice Conv out, BN stats, next Conv in"]
    C --> D["Recovery Fine-Tuning<br/>(1-shot or 2-stage iterative)"]
    D --> E["Audit Suite<br/>Top-1, Worst-Class, MACs, p50/p95 CPU"]
    E --> F{"Release Gates<br/>ΔTop-1 ≤ 3pp, MACs ≤ -35%, Speed ≥ 1.15x"}
```

---

## Quickstart

```bash
git clone https://github.com/asadullahqb/edge-compress-bench.git
cd edge-compress-bench
pip install -e ".[dev]"

# Fast offline CI benchmark (synthetic 10-class vision dataset)
edge-compress-bench run --backend synthetic \
  --out results/synthetic_ci_benchmark.json \
  --plots-dir docs/assets

# Full CIFAR-10 benchmark (auto-uses MPS / CUDA if available, CPU otherwise)
edge-compress-bench run --backend cifar10 \
  --base-epochs 8 --finetune-epochs 4 \
  --out results/cifar10_pruning_benchmark.json \
  --plots-dir docs/assets

# Run linter and unit tests
ruff check src tests
pytest -v
```

---

## Repository Structure

```text
edge-compress-bench/
├── src/edge_compress_bench/
│   ├── models.py       # CompactVGGNet (Conv-BN-ReLU) + exact MACs/latency profilers
│   ├── pruners.py      # Unstructured L1, physical L1 & first-order Taylor channel surgery
│   ├── datasets.py     # CIFAR-10 + fast offline synthetic vision dataloaders
│   ├── benchmark.py    # Training, pruning pipeline & deployment release gate checks
│   ├── plots.py        # Pareto frontier, physical channel width & per-class plots
│   └── cli.py          # `edge-compress-bench` CLI entry point
├── tests/
│   └── test_pruning.py # Shape invariants, MACs reduction & end-to-end smoke tests
├── results/            # Reproducible JSON benchmark outputs
└── docs/assets/        # Generated publication-grade PNG charts
```

---

## License

MIT License — see [LICENSE](LICENSE).

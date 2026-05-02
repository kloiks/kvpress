# Branch changes for CS546 Project

**CS546 term project** — This document summarizes what is implemented on **this branch** for the project **“A Comparative Study of KV Cache Eviction Methods Using KVPress.”** The work extends the upstream **KVPress** codebase so we can run controlled comparisons of eviction-style KV cache compression methods, measure quality–resource tradeoffs, and analyze where in the model compression hurts most.

Three main additions: **(1)** a stronger evaluation and plotting pipeline for cross-method comparison; **(2)** **per-layer** and **mixed-algorithm** presses that let us study heterogeneous eviction strategies across depth; and **(3)** **attention-focused diagnostics** to relate numerical sensitivity to what happens inside attention under compression.

---

## 1. Comparative evaluation infrastructure

**Goal:** Run many presses and configurations on the same benchmarks with consistent metrics, memory accounting and reproducible configs.

- **`evaluation/evaluate.py`** — Expanded, configuration-driven evaluator aligned with **`evaluation/evaluate_config.yaml`** (per-layer ratios, query-aware runs, dtype / FP8 options).
- **`evaluation/evaluate_config.yaml`** — Documents how to specify global vs. **per-layer compression ratios**, optional **query-aware** compression, and hardware-related settings used in comparative runs.
- **`evaluation/launch_tasks/`** — Shell scripts to batch evaluations across tasks and settings (including splits and **per-layer** / hybrid-style job layouts), so large comparative studies can be launched on a cluster or multi-GPU setup.
- **`evaluation/summarize_results.py`** — Aggregates metrics from saved runs and supports plotting/summary tables for the study’s tables and figures.


---

## 2. Per-layer and mixed-method eviction experiments

**Goal:** Ask how **different eviction methods or ratios at different depths** interact—relevant for comparative work when methods behave differently in early vs. late layers.

- **`evaluation/evaluate_registry.py`**
  - Uses a fixed **28-layer** schedule vocabulary (`LAYERS = 28`) and predefined **layer-wise schedules** (`cr_conservative`, `cr_aggressive`, and variants `var1_*`–`var4_*`).
  - Registers **`PerLayerCompressionPress`** + **`ComposedPress`** variants in **`PRESS_REGISTRY`**, for example:
    - **`composed_conservative` / `composed_aggressive`** — **LagKV**-style per-layer eviction combined with **ThinK** key-channel compression.
    - **`LagKV_EA`**, **`TOVA_EA`**, **`LagKV_TOVA`** — **mixed algorithms by layer** (e.g. LagKV vs. Expected Attention vs. TOVA in different depth bands), enabling direct comparison of **homogeneous vs. heterogeneous** eviction stacks.

- **`kvpress/presses/per_layer_compression_press.py`** and **`kvpress/presses/adakv_press.py`** — Small library updates so these experimental presses behave correctly in the evaluation pipeline.


---

## 3. Figures for quality–cost and architectural sensitivity

**Goal:** Produce plots that match how comparative KV cache papers present **accuracy vs. memory** and **layer sensitivity**.

- **`evaluation/generate_fig1.py`** — **Pareto-style** plots (accuracy vs. peak GPU memory), with optional end-to-end evaluation and aggregate plots under `results/pareto_plot/`.
- **`evaluation/generate_fig2.py`** — **Architectural sensitivity heatmaps**: isolated 4-layer blocks vs. **cumulative** compression from the bottom of the network upward, for **ScorerPress**-compatible methods—useful for arguing *which layers* drive accuracy loss for each eviction family.

**`evaluation/merge_gpu_utilization_samples.py`** merges GPU utilization traces across runs into one table for utilization-focused analysis (you may need to adjust paths for your environment).

---

## 4. Attention-level analysis (sensitivity vs. full-model metrics)

**Goal:** Connect aggregate benchmark scores to **changes in attention patterns** when KV cache is evicted—supporting interpretability in a comparative study.

- **`evaluation/attention/compare_attention_sensitivity.py`** — Aligns baseline vs. compressed **attention** dumps using metadata, computes **sensitivity metrics**, and writes CSV summaries from `attention_outputs.pt` and companion metadata.
- **`evaluation/attention/evaluate_attention_results.py`** — Compares stored attention tensors to an uncompressed baseline (e.g. cosine similarity) and exports CSVs (directory patterns inside the script may be tied to a specific dataset/run layout).

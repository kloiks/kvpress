#!/usr/bin/env python3
"""
Fig 2: Architectural Sensitivity Heatmap
=========================================

For each ScorerPress-compatible compression method, measures the accuracy
impact of compressing layers in two distinct modes:
1. **Isolated Chunks**: Compresses specific 4-layer blocks (e.g., layers 0-3) while keeping the rest uncompressed.
2. **Cumulative**: Progressively compresses layers from the first layer to the Nth layer (e.g., layers 0-3, then 0-7, up to 0-31).

Output
------
results/
  heatmap/
    ruler/
      heatmap_data.csv              # Raw data (press, mode, chunk, task, accuracy)
      chunk_sensitivity.png         # Sensitivity heatmap for isolated chunks (drop from baseline)
      chunk_accuracy.png            # Absolute accuracy heatmap for isolated chunks
      cumulative_sensitivity.png    # Sensitivity heatmap for cumulative progressive compression
      cumulative_accuracy.png       # Absolute accuracy heatmap for cumulative progressive compression

Usage
-----
    # 1. Run Isolated Chunk Evaluation (Default)
    python generate_fig2.py --dataset ruler --fraction 0.05 --num_gpus 4

    # 2. Run Cumulative Chunk Evaluation (Progressive)
    python generate_fig2.py --cumulative --dataset ruler --fraction 0.05 --num_gpus 4

    # 3. Re-generate Plots from existing data (skip evaluation)
    python generate_fig2.py --plot_only

Runtime estimate:  ~60-90 min with 4 GPUs at 5% fraction (4 presses × 8 chunks × 2 modes).
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


from datasets import load_dataset
from evaluate_registry import DATASET_REGISTRY, SCORER_REGISTRY
from transformers import pipeline as hf_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MODEL = "Qwen/Qwen3-1.7B"
DATASET = "ruler"
# DATASET = "longbench"
DATA_DIR = "4096"
# DATA_DIR = "qasper"
FRACTION = 0.01
MAX_CONTEXT = 4096
TARGET_CR = 0.8       # Compression ratio applied to each target chunk
CHUNK_SIZE = 7        # Number of layers per chunk (32 layers / 4 = 8 chunks)


PRESSES = {
    "KnormPress":        "knorm",
    "SnapKVPress":       "snapkv",
    "StreamingLLMPress": "streaming_llm",
    "LagKVPress":        "lagkv",
    "CURPress": "cur",
    "CompactorPress": "compactor", 
    "ExpectedAttentionPress": "expected_attention",
    "TOVAPress": "tova",
}

from kvpress import KnormPress, SnapKVPress, StreamingLLMPress, LagKVPress
from kvpress import CompactorPress, ExpectedAttentionPress, CURPress, TOVAPress
PRESS_CLASSES = {
    "knorm":         KnormPress,
    "snapkv":        SnapKVPress,
    "streaming_llm": StreamingLLMPress,
    "lagkv":         LagKVPress,
    "cur":  CURPress, 
    "compactor": CompactorPress, 
    "expected_attention": ExpectedAttentionPress,
    "tova": TOVAPress,

}

# Task categories for sub-heatmaps
DATASET_TASKS = {
    "ruler": {
        "niah": "Needle-In-A-Haystack",
        "vt":   "Variable Tracking",
        "cwe":  "Common Word Extraction",
        "fwe":  "Frequent Word Extraction",
        "qa":   "Question Answering",
    },
    "longbench": {
        "qasper": "qasper",
        "2wikimqa": "2wikimqa",
        "trec": "trec",
        "lcc": "lcc"  

    },
}



def get_results_dir(dataset, cumulative=False):
    suffix = "_cumulative" if cumulative else ""
    d = Path(f"results/heatmap{suffix}/{dataset}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_plots_dir(dataset, cumulative=False):
    d = get_results_dir(dataset, cumulative) / "plots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def compute_aggregate_accuracy(metrics: dict) -> float:
    """Average string_match across all tasks."""
    scores = [v["string_match"] for v in metrics.values()]
    return sum(scores) / len(scores) if scores else 0.0


def compute_task_category_accuracy(metrics: dict) -> dict:
    """Group per-task scores into category averages (niah, qa, vt, ...)."""
    from collections import defaultdict
    cats = defaultdict(list)
    for task_key, task_metrics in metrics.items():
        cat = task_key.split("_")[0]  # e.g. "niah_single_1" -> "niah"
        cats[cat].append(task_metrics["string_match"])
    return {cat: sum(v) / len(v) for cat, v in cats.items()}



def evaluate_press_all_chunks(
    press_label,
    press_key,
    pipe,
    df,
    num_layers,
    target_cr,
    max_context,
    dataset,
    chunk_size=10,
    cumulative=False,
):
    """
    Evaluate one press by compressing chunks of layers.

    If cumulative=False (default): compress one chunk at a time
      [0-3], [4-7], [8-11], ...
    If cumulative=True: compress cumulatively
      [0-3], [0-7], [0-11], ..., [0-31]

    Returns a list of dicts, one per chunk.
    """
    from kvpress import PerLayerCompressionPress, ScorerPress

    results = []
    chunks = [(start, min(start + chunk_size, num_layers))
              for start in range(0, num_layers, chunk_size)]
    mode_label = "cumulative" if cumulative else "isolated"
    logger.info(f"  [{press_label}] Evaluating {len(chunks)} {mode_label} chunks of {chunk_size} layers")

    for chunk_start, chunk_end in chunks:
        if cumulative:
            # Cumulative: compress layers [0 .. chunk_end-1]
            chunk_label = f"0-{chunk_end - 1}"
            compression_ratios = [0.0] * num_layers
            for layer_idx in range(0, chunk_end):
                compression_ratios[layer_idx] = target_cr
        else:
            # Isolated: compress only this chunk
            chunk_label = f"{chunk_start}-{chunk_end - 1}"
            compression_ratios = [0.0] * num_layers
            for layer_idx in range(chunk_start, chunk_end):
                compression_ratios[layer_idx] = target_cr

        press_cls = PRESS_CLASSES[press_key]
        base_press = press_cls()
        if not isinstance(base_press, ScorerPress):
            logger.warning(
                f"Press '{press_label}' is not a ScorerPress, "
                f"cannot use PerLayerCompressionPress. Skipping."
            )
            return []

        per_layer_press = PerLayerCompressionPress(
            press=base_press,
            compression_ratios=compression_ratios,
        )

        # Run inference
        df_run = df.copy()
        df_run["predicted_answer"] = None

        df_context_grouped = df_run.groupby("context")
        for context, df_group in df_context_grouped:
            questions = df_group["question"].to_list()
            max_new_tokens = df_group["max_new_tokens"].iloc[0]
            answer_prefix = df_group["answer_prefix"].iloc[0]

            output = pipe(
                context,
                questions=questions,
                answer_prefix=answer_prefix,
                press=per_layer_press,
                max_new_tokens=max_new_tokens,
                max_context_length=max_context,
            )
            df_run.loc[df_group.index, "predicted_answer"] = output["answers"]
            torch.cuda.empty_cache()

        # Calculate metrics
        scorer = SCORER_REGISTRY[dataset]
        metrics = scorer(df_run)
        agg = compute_aggregate_accuracy(metrics)
        cat_scores = compute_task_category_accuracy(metrics)

        row = {
            "press": press_label,
            "chunk": chunk_label,
            "aggregate": round(agg, 2),
        }
        row.update({k: round(v, 2) for k, v in cat_scores.items()})
        results.append(row)

        logger.info(
            f"  [{press_label}] Chunk {chunk_label}: aggregate={agg:.2f}"
        )

    return results


def evaluate_baseline(pipe, df, max_context, dataset):
    """Run no-press baseline to get reference accuracy."""
    logger.info("Running baseline (no compression)...")
    df_run = df.copy()
    df_run["predicted_answer"] = None

    df_context_grouped = df_run.groupby("context")
    for context, df_group in df_context_grouped:
        questions = df_group["question"].to_list()
        max_new_tokens = df_group["max_new_tokens"].iloc[0]
        answer_prefix = df_group["answer_prefix"].iloc[0]

        output = pipe(
            context,
            questions=questions,
            answer_prefix=answer_prefix,
            press=None,
            max_new_tokens=max_new_tokens,
            max_context_length=max_context,
        )
        df_run.loc[df_group.index, "predicted_answer"] = output["answers"]
        torch.cuda.empty_cache()

    scorer = SCORER_REGISTRY[dataset]
    metrics = scorer(df_run)
    agg = compute_aggregate_accuracy(metrics)
    cat_scores = compute_task_category_accuracy(metrics)
    logger.info(f"Baseline aggregate accuracy: {agg:.2f}")
    return agg, cat_scores, metrics


def gpu_worker(
    gpu_id,
    press_assignments,  # list of (press_label, press_registry_key)
    dataset,
    data_dir,
    fraction,
    max_context,
    target_cr,
    results_dir,
    chunk_size=4,
    cumulative=False,
):
    """
    Worker function that runs on a single GPU.
    Loads the model once, then evaluates all assigned presses across all layers.
    """
    device = f"cuda:{gpu_id}"
    logger.info(f"[GPU {gpu_id}] Starting worker on {device}")


    model_kwargs = {}
    try:
        import flash_attn  # noqa: F401
        model_kwargs["attn_implementation"] = "flash_attention_2"
        logger.info(f"[GPU {gpu_id}] Using Flash Attention 2")
    except ImportError:
        logger.info(f"[GPU {gpu_id}] Flash Attention 2 not available")

    pipe = hf_pipeline(
        "kv-press-text-generation",
        model=MODEL,
        device=device,
        model_kwargs={**model_kwargs, "dtype": "auto"},
        trust_remote_code=True,
    )
    pipe.model.eval()
    num_layers = pipe.model.config.num_hidden_layers
    logger.info(f"[GPU {gpu_id}] Model loaded. num_layers={num_layers}")

    hf_name = DATASET_REGISTRY.get(dataset, dataset)
    df = load_dataset(hf_name, data_dir=data_dir, split="test").to_pandas()
    if fraction < 1.0:
        df = df.sample(frac=fraction, random_state=42)
        logger.info(f"[GPU {gpu_id}] Sampled {len(df)} rows ({fraction:.0%})")

    os.environ["HF_HUB_OFFLINE"] = "1"

    baseline_csv = results_dir / "baseline.json"
    if gpu_id == 0 and not baseline_csv.exists():
        baseline_agg, baseline_cats, baseline_metrics = evaluate_baseline(
            pipe, df, max_context, dataset
        )
        baseline_data = {
            "aggregate": baseline_agg,
            **baseline_cats,
            "per_task": baseline_metrics,
        }
        with open(baseline_csv, "w") as f:
            json.dump(baseline_data, f, indent=2)
        logger.info(f"[GPU {gpu_id}] Baseline saved to {baseline_csv}")
    else:
        logger.info(f"[GPU {gpu_id}] Baseline already exists or handled by GPU 0")


    all_results = []
    for press_label, press_key in press_assignments:
        press_csv = results_dir / f"{press_key}_chunks.csv"
        if press_csv.exists():
            logger.info(
                f"[GPU {gpu_id}] ⏭  Skipping {press_label} — "
                f"results already exist at {press_csv}"
            )
            continue

        logger.info(f"[GPU {gpu_id}] Evaluating {press_label} ({press_key})...")
        rows = evaluate_press_all_chunks(
            press_label=press_label,
            press_key=press_key,
            pipe=pipe,
            df=df,
            num_layers=num_layers,
            target_cr=target_cr,
            max_context=max_context,
            dataset=dataset,
            chunk_size=chunk_size,
            cumulative=cumulative,
        )

        if rows:
            press_df = pd.DataFrame(rows)
            press_df.to_csv(press_csv, index=False)
            all_results.extend(rows)
            logger.info(
                f"[GPU {gpu_id}] ✅ {press_label} complete → {press_csv}"
            )


    del pipe
    torch.cuda.empty_cache()
    os.environ.pop("HF_HUB_OFFLINE", None)

    return all_results



def plot_heatmaps(dataset, cumulative=False):
    """Load all per-press CSVs and baseline, generate heatmaps."""
    results_dir = get_results_dir(dataset, cumulative)
    plots_dir = get_plots_dir(dataset, cumulative)

    mode_str = "Cumulative" if cumulative else "Chunk"
    baseline_path = results_dir / "baseline.json"
    if not baseline_path.exists():
        fallback = Path(f"results/heatmap/{dataset}/baseline.json")
        if fallback.exists():
            baseline_path = fallback
        else:
            logger.error("Baseline not found. Run evaluation first.")
            return
    with open(baseline_path) as f:
        baseline = json.load(f)
    baseline_agg = baseline["aggregate"]

    all_dfs = []
    for csv_path in sorted(results_dir.glob("*_chunks.csv")):
        df = pd.read_csv(csv_path)
        all_dfs.append(df)

    if not all_dfs:
        logger.error("No per-press CSV files found. Run evaluation first.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(results_dir / "heatmap_data.csv", index=False)
    logger.info(f"Combined data saved to {results_dir / 'heatmap_data.csv'}")

    press_names = combined["press"].unique()
    chunks = list(combined["chunk"].unique())  # e.g., ["0-3", "4-7", ...]

    chunk_to_col = {chunk: idx for idx, chunk in enumerate(chunks)}

    def build_matrix(column):
        matrix = np.full((len(press_names), len(chunks)), np.nan)
        for i, press in enumerate(press_names):
            pdf = combined[combined["press"] == press]
            for _, row in pdf.iterrows():
                j = chunk_to_col[row["chunk"]]
                matrix[i, j] = row[column]
        return matrix

    agg_matrix = build_matrix("aggregate")
    _plot_single_heatmap(
        matrix=agg_matrix,
        press_names=press_names,
        layers=chunks,
        title=f"{mode_str} Compression Accuracy — {dataset.upper()} (CR={TARGET_CR})",
        cbar_label="Aggregate Accuracy (%)",
        save_path=plots_dir / "heatmap_accuracy.png",
        vmin=None,
        vmax=None,
        cmap="RdYlGn",
        baseline_val=baseline_agg,
        center=baseline_agg,
        xlabel="Layer Chunk",
    )

    sensitivity_matrix = baseline_agg - agg_matrix
    _plot_single_heatmap(
        matrix=sensitivity_matrix,
        press_names=press_names,
        layers=chunks,
        title=f"{mode_str} Sensitivity (Accuracy Drop) — {dataset.upper()} (CR={TARGET_CR})",
        cbar_label="Accuracy Drop from Baseline (%)",
        save_path=plots_dir / "heatmap_sensitivity.png",
        vmin=None,
        vmax=None,
        cmap="coolwarm",
        baseline_val=None,
        center=0,
        xlabel="Layer Chunk",
    )

    task_cats = DATASET_TASKS.get(dataset, {})
    for cat_key, cat_name in task_cats.items():
        if cat_key not in combined.columns:
            continue
        cat_matrix = build_matrix(cat_key)
        cat_baseline = baseline.get(cat_key, baseline_agg)
        sens_matrix = cat_baseline - cat_matrix
        _plot_single_heatmap(
            matrix=sens_matrix,
            press_names=press_names,
            layers=chunks,
            title=f"{cat_name} — {mode_str} Sensitivity (CR={TARGET_CR})",
            cbar_label="Accuracy Drop (%)",
            save_path=plots_dir / f"heatmap_{cat_key}.png",
            vmin=None,
            vmax=None,
            cmap="coolwarm",
            baseline_val=None,
            center=0,
            xlabel="Layer Chunk",
        )

    logger.info(f"All heatmaps saved to {plots_dir}")


def _plot_single_heatmap(
    matrix,
    press_names,
    layers,
    title,
    cbar_label,
    save_path,
    vmin=None,
    vmax=None,
    cmap="RdYlGn",
    baseline_val=None,
    center=None,
    xlabel="Transformer Layer Index",
):
    """Render a single heatmap with matplotlib."""
    import matplotlib.colors as mcolors

    fig, ax = plt.subplots(
        figsize=(max(12, len(layers) * 1.4), max(3.5, len(press_names) * 1.0 + 1.5))
    )

    valid = matrix[~np.isnan(matrix)]
    if len(valid) == 0:
        logger.warning(f"No valid data for heatmap: {title}")
        plt.close(fig)
        return

    data_min, data_max = float(valid.min()), float(valid.max())

    if center is not None:
        abs_range = max(abs(data_max - center), abs(data_min - center), 0.5)
        norm = mcolors.TwoSlopeNorm(vcenter=center,
                                     vmin=center - abs_range,
                                     vmax=center + abs_range)
    else:
        if vmin is None:
            vmin = data_min - 0.5
        if vmax is None:
            vmax = data_max + 0.5
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )

    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([str(l) for l in layers], fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(press_names)))
    ax.set_yticklabels(press_names, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=12, fontweight="bold")
    ax.set_ylabel("Compression Method", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)

    for edge in range(len(layers) + 1):
        ax.axvline(edge - 0.5, color="white", linewidth=1.5)
    for edge in range(len(press_names) + 1):
        ax.axhline(edge - 0.5, color="white", linewidth=1.5)


    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if np.isnan(val):
                continue

            normalized = norm(val)
            color = "white" if normalized < 0.3 or normalized > 0.7 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=color)


    if baseline_val is not None:
        ax.text(
            len(layers) - 0.5, -1.0,
            f"▶ Baseline: {baseline_val:.1f}%",
            fontsize=10, color="#2e7d32", va="center", ha="right",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#2e7d32"),
        )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(cbar_label, fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {save_path}")




def run_evaluations(dataset, data_dir, fraction, max_context, target_cr, num_gpus, chunk_size, cumulative):
    """Launch GPU workers and run all evaluations."""

    results_dir = get_results_dir(dataset, cumulative)

    hf_name = DATASET_REGISTRY.get(dataset, dataset)
    logger.info(f"Pre-caching dataset '{hf_name}'...")
    load_dataset(hf_name, data_dir=data_dir, split="test")
    logger.info("Dataset cached.")

    press_list = list(PRESSES.items())
    gpu_assignments = [[] for _ in range(num_gpus)]
    for i, (label, key) in enumerate(press_list):
        gpu_assignments[i % num_gpus].append((label, key))

    for gpu_id, assignments in enumerate(gpu_assignments):
        names = [a[0] for a in assignments]
        logger.info(f"GPU {gpu_id}: {names}")

    import concurrent.futures

    if num_gpus == 1:

        gpu_worker(
            gpu_id=0 if not torch.cuda.is_available() else torch.cuda.current_device(),
            press_assignments=press_list,
            dataset=dataset,
            data_dir=data_dir,
            fraction=fraction,
            max_context=max_context,
            target_cr=target_cr,
            results_dir=results_dir,
            chunk_size=chunk_size,
            cumulative=cumulative,
        )
    else:
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_gpus, mp_context=ctx) as executor:
            futures = []
            for gpu_id in range(num_gpus):
                if not gpu_assignments[gpu_id]:
                    continue
                futures.append(
                    executor.submit(
                        gpu_worker,
                        gpu_id=gpu_id,
                        press_assignments=gpu_assignments[gpu_id],
                        dataset=dataset,
                        data_dir=data_dir,
                        fraction=fraction,
                        max_context=max_context,
                        target_cr=target_cr,
                        results_dir=results_dir,
                        chunk_size=chunk_size,
                        cumulative=cumulative,
                    )
                )
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    logger.error(f"Worker failed: {e}", exc_info=True)



def main():
    global TARGET_CR

    parser = argparse.ArgumentParser(
        description="Fig 2: Architectural Sensitivity Heatmap"
    )
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--fraction", type=float, default=FRACTION)
    parser.add_argument("--max_context", type=int, default=MAX_CONTEXT)
    parser.add_argument("--target_cr", type=float, default=TARGET_CR,
                        help="Compression ratio applied to the single target layer")
    parser.add_argument("--num_gpus", type=int, default=4,
                        help="Number of GPUs to use in parallel")
    parser.add_argument("--chunk_size", type=int, default=CHUNK_SIZE,
                        help="Number of layers per chunk (e.g., 4 = 8 chunks of 4 layers)")
    parser.add_argument("--cumulative", action="store_true",
                        help="Use cumulative chunks: [0-3], [0-7], [0-11], ..., [0-31]")
    parser.add_argument("--plot_only", action="store_true",
                        help="Skip evaluation, just re-generate plots from existing data")
    args = parser.parse_args()

    TARGET_CR = args.target_cr

    if not args.plot_only:
        logger.info("=" * 60)
        logger.info("Fig 2: Architectural Sensitivity Heatmap")
        logger.info(f"  Dataset:    {args.dataset}")
        logger.info(f"  Model:      {MODEL}")
        logger.info(f"  Target CR:  {args.target_cr}")
        logger.info(f"  Fraction:   {args.fraction}")
        logger.info(f"  GPUs:       {args.num_gpus}")
        logger.info(f"  Chunk size: {args.chunk_size}")
        logger.info(f"  Cumulative: {args.cumulative}")
        logger.info(f"  Presses:    {list(PRESSES.keys())}")
        logger.info("=" * 60)

        run_evaluations(
            dataset=args.dataset,
            data_dir=args.data_dir,
            fraction=args.fraction,
            max_context=args.max_context,
            target_cr=args.target_cr,
            num_gpus=args.num_gpus,
            chunk_size=args.chunk_size,
            cumulative=args.cumulative,
        )

    logger.info("Generating heatmaps...")
    plot_heatmaps(args.dataset, cumulative=args.cumulative)
    logger.info("Done!")


if __name__ == "__main__":
    main()

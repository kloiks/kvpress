#!/usr/bin/env python
"""
Generate Pareto plots (Accuracy vs. Peak GPU Memory) for KV cache compression methods.

Usage:
    python generate_fig1.py                          # Run evaluations + plot all tasks
    python generate_fig1.py --skip-eval              # Plot from existing results only
    python generate_fig1.py --tasks niah vt           # Only plot specific task categories
    python generate_fig1.py --dataset longbench       # Use a different dataset
    python generate_fig1.py --fraction 1.0            # Evaluate on 100% of data

Folder structure produced:
    results/pareto_plot/{dataset}/
        {eval_run_dirs}/                # Raw evaluation outputs from evaluate.py
            metrics.json, resource_usage.json, config.yaml, predictions.csv
        plots/
            pareto_{task_category}.png  # Per-task Pareto plots
            pareto_aggregate.png        # Aggregate across all task categories
"""

import json
import os
import subprocess
import time
import concurrent.futures
import queue
import argparse
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd



DATASET = "ruler"
DATA_DIR = "4096"
# MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MODEL = "Qwen/Qwen3-1.7B"
# MODEL="meta-llama/Llama-3.2-3B"
FRACTION = 0.05   # 5% for quick benchmarks; set to 1.0 for full evaluation
MAX_CONTEXT = 4096

# How many GPUs to use for evaluate.py workers (each job uses one device).
NUM_GPUS = 1

# Presses that accept compression_ratio — run once per ratio
PRESSES = {
    "ThinKPress": "think",
    "DuoAttentionPress": "duo_attention",
    "FinchPress": "finch",
    "KnormPress": "knorm",
    "LagKVPress": "lagkv",
    "SnapKVPress": "snapkv",
    "StreamingLLMPress": "streaming_llm",
    "CompactorPress": "compactor",
    "ExpectedAttentionPress": "expected_attention",
    "TOVAPress": "tova",
    "CURPress": "cur",
    "Composed-Conservative": "composed_conservative",
    "Composed-Aggressive": "composed_aggressive",
    # "LagKV_TOVA": "LagKV_TOVA",
    # "LagKV_EA": "LagKV_EA",
    # "TOVA_EA": "TOVA_EA",
    
}
# COMPRESSION_RATIOS = [0.2, 0.4, 0.6, 0.8]
COMPRESSION_RATIOS = [0.1, 0.2, 0.3, 0.4]

# ---------------------------------------------------------------------------
# Task categories per dataset.
# Keys = short category code, Values = human-readable name.
# For ruler the metric keys are like "niah_single_1", "qa_1", "vt", etc.
# The category is derived via key.split("_")[0].
# ---------------------------------------------------------------------------
DATASET_TASKS = {
    "ruler": {
        "niah": "Needle-In-A-Haystack",
        "vt":   "Variable Tracking",
        "cwe":  "Common Word Extraction",
        "fwe":  "Frequent Word Extraction",
        "qa":   "Question Answering",
    },
    # Extend for other datasets as needed:
    # "longbench": {
    #     "single_doc_qa": "Single Document QA",
    #     "multi_doc_qa":  "Multi Document QA",
    #     ...
    # },
}

HF_DATASET_NAMES = {
    "ruler":             "simonjegou/ruler",
    "longbench":         "Xnhyacinth/LongBench",
    "longbench-e":       "Xnhyacinth/LongBench",
    "longbench-v2":      "simonjegou/LongBench-v2",
    "loogle":            "simonjegou/loogle",
    "zero_scrolls":      "simonjegou/zero_scrolls",
    "infinitebench":     "MaxJeblick/InfiniteBench",
    "needle_in_haystack": "alessiodevoto/paul_graham_essays",
}


def get_results_dir(dataset):
    """Base directory where evaluate.py stores raw results for this dataset."""
    return Path(f"results/pareto_plot/{dataset}")


def get_plots_dir(dataset):
    """Directory where we save the generated plots."""
    d = get_results_dir(dataset) / "plots"
    d.mkdir(parents=True, exist_ok=True)
    return d

def _build_expected_dir_name(dataset, data_dir, press_name, cr, fraction, max_context):
    """
    Mirror the directory-naming logic from evaluate.py's EvaluationConfig.get_results_dir()
    so we can check for existing results *before* launching evaluate.py.
    """
    components = [
        dataset,
        str(data_dir) if data_dir else "",
        MODEL.replace("/", "--"),
        press_name,
        f"{cr:.2f}",
    ]
    if fraction < 1.0:
        components.append(f"fraction{fraction:.3f}")
    if max_context is not None:
        components.append(f"max_context{max_context}")
    if press_name == "finch":
        components.append("query_aware")
    if press_name == "think":
        components.append(f"key_channel_cr{cr:.2f}")
    return "__".join(filter(None, components))


def _has_completed_results(dataset, data_dir, press_name, cr, fraction, max_context):
    """
    Check whether a successful run (with metrics.json) already exists for this
    configuration.  Searches both the base directory and any numbered
    subdirectories (1/, 2/, …) that evaluate.py may have created.
    """
    results_dir = get_results_dir(dataset)
    dir_name = _build_expected_dir_name(dataset, data_dir, press_name, cr, fraction, max_context)
    base_dir = results_dir / dir_name

    if not base_dir.exists():
        return False

    if (base_dir / "metrics.json").exists():
        return True

    for child in sorted(base_dir.iterdir()):
        if child.is_dir() and (child / "metrics.json").exists():
            return True

    return False


def run_single_eval(press_label, press_name, cr, available_gpus,
                    dataset, data_dir, fraction, max_context):
    """Run a single evaluate.py invocation on the next free GPU."""

    if _has_completed_results(dataset, data_dir, press_name, cr, fraction, max_context):
        print(f"⏭  Skipping {press_label} ({press_name}) at CR={cr} — results already exist.")
        return

    gpu_id = available_gpus.get()
    try:
        print(f"Starting {press_label} ({press_name}) at CR={cr} on cuda:{gpu_id}...")

        extra_flags = []
        if press_name == "finch":
            extra_flags.append("--query_aware true")
        if press_name == "think" or press_name == "composed_conservative" or press_name == "composed_aggressive":
            # ThinKPress ignores --compression_ratio; it uses --key_channel_compression_ratio
            extra_flags.append(f"--key_channel_compression_ratio {cr}")
        output_dir = get_results_dir(dataset)

        cmd = (
            f"python evaluate.py "
            f"--dataset {dataset} "
            f"--data_dir {data_dir} "
            f"--model {MODEL} "
            f"--press_name {press_name} "
            f"--compression_ratio {cr} "
            f"--fraction {fraction} "
            f"--max_context_length {max_context} "
            f"--needle_depth 50 "
            f"--device cuda:{gpu_id} "
            f"--output_dir {output_dir} "
            + " ".join(extra_flags)
        )

        subprocess.run(cmd, shell=True, check=True)
        print(f"Finished {press_label} ({press_name}) at CR={cr} on cuda:{gpu_id}!")
    except subprocess.CalledProcessError as e:
        print(f"Error running {press_name} at {cr} on cuda:{gpu_id}: {e}")
    finally:
        available_gpus.put(gpu_id)


def run_evaluations(dataset, data_dir, fraction, max_context):
    """Launch evaluations across NUM_GPUS device(s) (sequential when NUM_GPUS == 1)."""

    # --- Pre-cache dataset AND model/tokenizer so workers use only local cache
    hf_name = HF_DATASET_NAMES.get(dataset, dataset)
    print(f"Pre-caching dataset '{hf_name}' and model '{MODEL}'...")
    cache_cmd = (
        f"python -c \""
        f"from datasets import load_dataset; "
        f"load_dataset('{hf_name}', data_dir='{data_dir}', split='test'); "
        f"from transformers import AutoTokenizer, AutoModelForCausalLM; "
        f"AutoTokenizer.from_pretrained('{MODEL}'); "
        f"print('Model and tokenizer cached successfully.')"
        f"\""
    )
    subprocess.run(cache_cmd, shell=True)
    print(f"Starting evaluations across {NUM_GPUS} GPU(s)...")
    available_gpus = queue.Queue()
    for i in range(NUM_GPUS):
        available_gpus.put(i)

    tasks = []
    composed_presses = {
        "Composed-Conservative": ("composed_conservative", 0.55),
        "Composed-Aggressive": ("composed_aggressive", 0.70),
    }

    for press_label, press_name in PRESSES.items():
        if press_label in composed_presses:
            _, effective_cr = composed_presses[press_label]
            tasks.append((press_label, press_name, effective_cr))
        else:
            for cr in COMPRESSION_RATIOS:
                tasks.append((press_label, press_name, cr))

    # NoPress baseline (compression_ratio = 0.0 → full KV cache)
    tasks.append(("NoPress", "no_press", 0.0))

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = []
        for p_label, p_name, cr in tasks:
            futures.append(
                executor.submit(
                    run_single_eval,
                    p_label, p_name, cr, available_gpus,
                    dataset, data_dir, fraction, max_context,
                )
            )
            # Stagger launches to avoid HuggingFace API rate limits
            time.sleep(5)
        for future in concurrent.futures.as_completed(futures):
            future.result()



def parse_results(dataset):
    """
    Walk through every metrics.json under the dataset's results directory and
    return a DataFrame with one row per (press, compression_ratio, task_category).

    Columns: Press | Compression Ratio | Memory (GB) | Task | Accuracy
    """
    import yaml

    results_dir = get_results_dir(dataset)
    if not results_dir.exists():
        print(f"No results directory found at {results_dir}")
        return pd.DataFrame()

    inv_press_map = {v: k for k, v in PRESSES.items()}
    rows = []

    for metrics_file in results_dir.rglob("metrics.json"):
        exp_dir = metrics_file.parent
        resource_file = exp_dir / "resource_usage.json"
        config_file   = exp_dir / "config.yaml"

        if not (resource_file.exists() and config_file.exists()):
            continue

        with open(metrics_file) as f:
            metrics = json.load(f)
        with open(resource_file) as f:
            resources = json.load(f)
        with open(config_file) as f:
            config = yaml.safe_load(f)

        if config.get("dataset") != dataset:
            continue

        press_name = config.get("press_name")
        press_label = inv_press_map.get(press_name, press_name)
        cr = config.get("compression_ratio")
        memory_gb = resources.get("peak_gpu_memory_total_gb", 0)

        if not isinstance(metrics, dict):
            continue

        # Group metric keys by task category (e.g. "niah_single_1" → "niah")
        category_scores = {}
        for metric_key, metric_val in metrics.items():
            if not isinstance(metric_val, dict):
                continue
            cat = metric_key.split("_")[0]
            category_scores.setdefault(cat, []).append(
                metric_val.get("string_match", 0.0)
            )

        for cat, scores in category_scores.items():
            rows.append({
                "Press": press_label,
                "Compression Ratio": cr,
                "Memory (GB)": memory_gb,
                "Task": cat,
                "Accuracy": sum(scores) / len(scores),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(
            subset=["Press", "Compression Ratio", "Task"], keep="last"
        )

    return df



def _plot_single_pareto(df, title, save_path):
    """Core plotting helper — one Pareto plot for the given (already filtered) df."""
    if df.empty:
        print(f"  ⏭  No data for: {title}")
        return

    plt.figure(figsize=(12, 7))

    presses = sorted(df["Press"].unique())
    cmap = plt.cm.tab20
    colors = {p: cmap(i) for i, p in enumerate(presses)}

    for press in presses:
        pdf = df[df["Press"] == press].sort_values("Compression Ratio")
        plt.plot(
            pdf["Memory (GB)"],
            pdf["Accuracy"],
            marker="o",
            linewidth=2.5,
            markersize=8,
            label=press,
            color=colors[press],
        )

    plt.grid(True, linestyle="--", alpha=0.7)
    plt.title(title, fontsize=16, fontweight="bold")
    plt.xlabel("Peak GPU Memory (GB)", fontsize=14)
    plt.ylabel("Accuracy (%)", fontsize=14)
    plt.legend(
        title="KV Cache Compression Method",
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"  ✅ Saved: {save_path}")
    plt.close()


def generate_plots(df, dataset, tasks_to_plot=None):
    """
    Generate:
      1. One Pareto plot per task category found in the data.
      2. An aggregate Pareto plot (average accuracy across all categories).
    """
    plots_dir = get_plots_dir(dataset)
    task_info = DATASET_TASKS.get(dataset, {})
    available_tasks = sorted(df["Task"].unique())

    if tasks_to_plot:
        tasks = [t for t in tasks_to_plot if t in available_tasks]
        missing = set(tasks_to_plot) - set(available_tasks)
        if missing:
            print(f"  ⚠️  Requested tasks not found in data: {missing}")
    else:
        tasks = available_tasks

    # --- Per-task plots ---
    print(f"\nGenerating per-task Pareto plots for dataset '{dataset}'...")
    for task in tasks:
        task_df = df[df["Task"] == task]
        nice_name = task_info.get(task, task)
        title = f"Pareto Plot — {dataset.upper()} / {nice_name}\n(Accuracy vs. Peak GPU Memory)"
        save_path = plots_dir / f"pareto_{task}.png"
        _plot_single_pareto(task_df, title, save_path)

    # --- Aggregate plot (only if we have data for ≥ 1 task) ---
    if len(available_tasks) >= 1:
        print(f"\nGenerating aggregate Pareto plot...")
        agg_df = (
            df.groupby(["Press", "Compression Ratio", "Memory (GB)"], as_index=False)
            ["Accuracy"]
            .mean()
        )
        title = (
            f"Pareto Plot — {dataset.upper()} / Aggregate ({len(available_tasks)} tasks)"
            f"\n(Mean Accuracy vs. Peak GPU Memory)"
        )
        save_path = plots_dir / "pareto_aggregate.png"
        _plot_single_pareto(agg_df, title, save_path)



def main():
    parser = argparse.ArgumentParser(
        description="Generate Pareto plots for KV cache compression methods.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Skip running evaluations; only parse + plot existing results.",
    )
    parser.add_argument(
        "--dataset", default=DATASET,
        help=f"Dataset name (default: {DATASET})",
    )
    parser.add_argument(
        "--data-dir", default=DATA_DIR,
        help=f"data_dir passed to evaluate.py (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--fraction", type=float, default=FRACTION,
        help=f"Fraction of data to evaluate (default: {FRACTION})",
    )
    parser.add_argument(
        "--max-context", type=int, default=MAX_CONTEXT,
        help=f"Max context length (default: {MAX_CONTEXT})",
    )
    parser.add_argument(
        "--tasks", nargs="*", default=None,
        help="Task categories to plot (e.g. niah vt qa). Default: all available.",
    )
    args = parser.parse_args()

    if not args.skip_eval:
        run_evaluations(args.dataset, args.data_dir, args.fraction, args.max_context)
    print(f"Parsing results... {args.dataset}")
    df = parse_results(args.dataset)
    print(f"\nParsed {len(df)} result rows:")
    if not df.empty:
        print(df.to_string(index=False))
        generate_plots(df, args.dataset, tasks_to_plot=args.tasks)
    else:
        print("No data to plot.")


if __name__ == "__main__":
    main()

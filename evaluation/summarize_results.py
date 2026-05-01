# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import yaml


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_score(metrics_payload: Any) -> float | None:
    if metrics_payload is None:
        return None
    if isinstance(metrics_payload, (int, float)):
        return float(metrics_payload)
    if isinstance(metrics_payload, dict):
        for key in ["score", "metric", "value", "mean", "exact_match", "f1"]:
            value = metrics_payload.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _canonicalize_per_layer_ratios(value: Any) -> str | None:
    if value is None:
        return None

    items: list[Any] | None = None
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, str):
        parsed = yaml.safe_load(value)
        if isinstance(parsed, list):
            items = parsed
        else:
            items = [part.strip() for part in value.split(",") if part.strip()]

    if items is None:
        return None

    try:
        ratios = [float(item) for item in items]
    except (TypeError, ValueError):
        return None

    return json.dumps(ratios, separators=(",", ":"))


def _collect_run(run_dir: Path) -> dict[str, Any] | None:
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        return None

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    metrics_payload = _read_json(run_dir / "metrics.json")
    timing = _read_json(run_dir / "generation_time_metrics.json") or {}
    resource = _read_json(run_dir / "resource_usage.json") or {}
    per_layer_raw = config.get("per_layer_ratios")
    if per_layer_raw is None:
        per_layer_raw = config.get("per_layer_compression_ratios")

    row: dict[str, Any] = {
        "run_dir": run_dir.name,
        "dataset": config.get("dataset"),
        "task": config.get("data_dir"),
        "model": config.get("model"),
        "press_name": config.get("press_name"),
        "compression_ratio": config.get("compression_ratio"),
        "per_layer_ratios": _canonicalize_per_layer_ratios(per_layer_raw),
        "threshold": config.get("threshold"),
        "query_aware": config.get("query_aware"),
        "score": _extract_score(metrics_payload),
        "num_calls": timing.get("count"),
        "mean_generation_ms": timing.get("mean_ms"),
        "p50_generation_ms": timing.get("p50_ms"),
        "p90_generation_ms": timing.get("p90_ms"),
        "p95_generation_ms": timing.get("p95_ms"),
        "total_generated_tokens": timing.get("total_generated_tokens"),
        "throughput_tokens_per_s": timing.get("throughput_tokens_per_s"),
        "total_generation_s": timing.get("total_generation_s"),
        "peak_gpu_memory_gb": resource.get("peak_gpu_memory_total_gb"),
        "torch_peak_allocated_gb": _extract_first_device_value(resource.get("torch_peak_allocated_by_device_gb")),
    }
    return row


def _extract_first_device_value(value: Any) -> float | None:
    if not isinstance(value, dict) or not value:
        return None
    first_key = sorted(value.keys())[0]
    first_value = value.get(first_key)
    if isinstance(first_value, (int, float)):
        return float(first_value)
    return None


def collect_results(results_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for config_path in sorted(results_root.rglob("config.yaml")):
        row = _collect_run(config_path.parent)
        if row is not None:
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    for col in [
        "compression_ratio",
        "threshold",
        "score",
        "mean_generation_ms",
        "p50_generation_ms",
        "p90_generation_ms",
        "p95_generation_ms",
        "throughput_tokens_per_s",
        "peak_gpu_memory_gb",
        "torch_peak_allocated_gb",
        "total_generation_s"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _plot_score_vs_compression(df: pd.DataFrame, output_path: Path, top_k: int = 10) -> None:
    plot_df = df.dropna(subset=["score", "compression_ratio", "press_name"]).copy()
    if plot_df.empty:
        return

    grouped = (
        plot_df.groupby(["press_name", "compression_ratio"], as_index=False)["score"]
        .mean()
        .sort_values(["press_name", "compression_ratio"])
    )

    best_by_press = grouped.groupby("press_name", as_index=False)["score"].max().sort_values("score", ascending=False)
    selected_presses = best_by_press["press_name"].head(top_k).tolist()
    grouped = grouped[grouped["press_name"].isin(selected_presses)]

    plt.figure(figsize=(10, 6))
    for press_name, press_df in grouped.groupby("press_name"):
        plt.plot(
            press_df["compression_ratio"],
            press_df["score"],
            marker="o",
            linewidth=1.8,
            markersize=4,
            label=str(press_name),
        )

    plt.title(f"Score vs Compression Ratio (Top {len(selected_presses)} Presses)")
    plt.xlabel("Compression Ratio")
    plt.ylabel("Score")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _plot_score_vs_throughput(df: pd.DataFrame, output_path: Path) -> None:
    plot_df = df.dropna(subset=["score", "throughput_tokens_per_s", "press_name"]).copy()
    if plot_df.empty:
        return

    best_idx = plot_df.groupby("press_name")["score"].idxmax()
    best_df = plot_df.loc[best_idx].sort_values("score", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.scatter(best_df["throughput_tokens_per_s"], best_df["score"], alpha=0.8)

    for _, row in best_df.iterrows():
        plt.annotate(
            str(row["press_name"]),
            (row["throughput_tokens_per_s"], row["score"]),
            fontsize=7,
            alpha=0.9,
            xytext=(3, 3),
            textcoords="offset points",
        )

    plt.title("Best Score Per Press vs Throughput")
    plt.xlabel("Throughput (tokens/s)")
    plt.ylabel("Score")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _plot_score_vs_memory(df: pd.DataFrame, output_path: Path) -> None:
    plot_df = df.dropna(subset=["score", "peak_gpu_memory_gb", "press_name"]).copy()
    if plot_df.empty:
        return

    best_idx = plot_df.groupby("press_name")["score"].idxmax()
    best_df = plot_df.loc[best_idx].sort_values("score", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.scatter(best_df["peak_gpu_memory_gb"], best_df["score"], alpha=0.8)

    for _, row in best_df.iterrows():
        plt.annotate(
            str(row["press_name"]),
            (row["peak_gpu_memory_gb"], row["score"]),
            fontsize=7,
            alpha=0.9,
            xytext=(3, 3),
            textcoords="offset points",
        )

    plt.title("Best Score Per Press vs Peak GPU Memory")
    plt.xlabel("Peak GPU Memory (GB)")
    plt.ylabel("Score")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results_summary.csv"
    df.sort_values(["dataset", "task", "press_name", "compression_ratio"], na_position="last").to_csv(
        csv_path, index=False
    )

    _plot_score_vs_compression(df, output_dir / "score_vs_compression_ratio.png")
    _plot_score_vs_throughput(df, output_dir / "score_vs_throughput.png")
    _plot_score_vs_memory(df, output_dir / "score_vs_peak_gpu_memory.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect KVPress evaluation results and visualize summaries.")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Root directory searched recursively for run folders (each with config.yaml and metrics.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results_summary",
        help="Directory where the summary CSV and plots are written.",
    )
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset filter (e.g., longbench).")
    parser.add_argument("--model", type=str, default=None, help="Optional model filter.")
    parser.add_argument(
        "--per-layer-ratios",
        type=str,
        default=None,
        help=(
            "Optional per-layer ratios filter. Accepts JSON list (e.g., '[0.5, 0.3, 0.1]') "
            "or CSV (e.g., '0.5,0.3,0.1')."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.results_root.exists():
        raise FileNotFoundError(f"Results directory not found: {args.results_root}")

    df = collect_results(args.results_root)
    if df.empty:
        print(f"No result folders with config.yaml found in {args.results_root}")
        return

    if args.dataset is not None:
        df = df[df["dataset"] == args.dataset]
    if args.model is not None:
        df = df[df["model"] == args.model]
    if args.per_layer_ratios is not None:
        target_per_layer = _canonicalize_per_layer_ratios(args.per_layer_ratios)
        if target_per_layer is None:
            raise ValueError(
                "--per-layer-ratios must be a JSON list or comma-separated numeric values."
            )
        df = df[df["per_layer_ratios"] == target_per_layer]

    if df.empty:
        print("No rows remain after applying filters.")
        return

    save_outputs(df, args.output_dir)
    print(f"Collected {len(df)} runs")
    print(f"Summary CSV: {args.output_dir / 'results_summary.csv'}")
    print(f"Plots written to: {args.output_dir}")


if __name__ == "__main__":
    main()

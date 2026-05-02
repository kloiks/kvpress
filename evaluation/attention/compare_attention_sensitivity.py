"""Compare baseline and compressed attention outputs and export sensitivity tables.

This script reads:
- attention_outputs.pt
- attention_output_metadata.csv (preferred)

It aligns baseline/compressed captures using metadata keys:
(sample_id, layer_idx, phase, occurrence_in_group)
then computes per-capture sensitivity metrics and writes CSV summaries.
"""

from __future__ import annotations

import argparse
import gc
import glob
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CaptureKey:
    sample_id: str
    layer_idx: int
    phase: str
    occurrence: int


@dataclass
class CaptureRecord:
    key: CaptureKey
    tensor: torch.Tensor


def _find_candidate_runs(compare_globs: list[str]) -> list[Path]:
    # Accept both quoted patterns and shell-expanded paths.
    paths: list[Path] = []
    for pattern in compare_globs:
        matches = [Path(p) for p in glob.glob(pattern)]
        if matches:
            paths.extend(matches)
        else:
            paths.append(Path(pattern))
    run_dirs: list[Path] = []

    for path in paths:
        if path.is_file():
            continue

        attn_file = path / "attention_outputs.pt"
        if attn_file.exists():
            run_dirs.append(path)
            continue

        for child in sorted(path.iterdir()):
            if child.is_dir() and (child / "attention_outputs.pt").exists():
                run_dirs.append(child)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for run_dir in run_dirs:
        resolved = run_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(run_dir)

    return deduped


def _load_attention_outputs(run_dir: Path) -> dict[int, list[torch.Tensor]]:
    tensor_path = run_dir / "attention_outputs.pt"
    if not tensor_path.exists():
        raise FileNotFoundError(f"Missing attention outputs: {tensor_path}")

    data = torch.load(tensor_path, map_location="cpu")
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict in {tensor_path}, got {type(data)}")

    normalized: dict[int, list[torch.Tensor]] = {}
    for layer_key, values in data.items():
        try:
            layer_idx = int(layer_key)
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid layer key in {tensor_path}: {layer_key}") from exc

        if not isinstance(values, list):
            raise TypeError(f"Expected list for layer {layer_idx} in {tensor_path}, got {type(values)}")

        tensors: list[torch.Tensor] = []
        for item in values:
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"Expected tensor in layer {layer_idx} values, got {type(item)}")
            tensors.append(item)

        normalized[layer_idx] = tensors

    return normalized


def _load_metadata(run_dir: Path) -> pd.DataFrame | None:
    metadata_path = run_dir / "attention_output_metadata.csv"
    if not metadata_path.exists():
        return None

    meta = pd.read_csv(metadata_path)
    required = {"sample_id", "layer_idx", "phase", "tensor_shape"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"Missing metadata columns in {metadata_path}: {sorted(missing)}")

    meta = meta.copy()
    meta["sample_id"] = meta["sample_id"].astype(str)
    meta["layer_idx"] = meta["layer_idx"].astype(int)
    meta["phase"] = meta["phase"].astype(str)
    meta["occurrence"] = meta.groupby(["sample_id", "layer_idx", "phase"]).cumcount().astype(int)
    meta["global_order"] = range(len(meta))
    return meta


def _records_from_outputs_with_metadata(
    outputs: dict[int, list[torch.Tensor]],
    metadata: pd.DataFrame,
) -> list[CaptureRecord]:
    records: list[CaptureRecord] = []

    for layer_idx, tensors in outputs.items():
        layer_rows = metadata[metadata["layer_idx"] == layer_idx].copy()
        if len(layer_rows) != len(tensors):
            raise ValueError(
                "Metadata/tensor length mismatch for layer "
                f"{layer_idx}: metadata={len(layer_rows)} tensors={len(tensors)}"
            )

        layer_rows = layer_rows.sort_values("global_order")
        for tensor, (_, row) in zip(tensors, layer_rows.iterrows()):
            key = CaptureKey(
                sample_id=str(row["sample_id"]),
                layer_idx=int(row["layer_idx"]),
                phase=str(row["phase"]),
                occurrence=int(row["occurrence"]),
            )
            records.append(CaptureRecord(key=key, tensor=tensor))

    return records


def _records_from_outputs_without_metadata(outputs: dict[int, list[torch.Tensor]]) -> list[CaptureRecord]:
    records: list[CaptureRecord] = []
    for layer_idx, tensors in outputs.items():
        for i, tensor in enumerate(tensors):
            key = CaptureKey(sample_id="unknown", layer_idx=layer_idx, phase="unknown", occurrence=i)
            records.append(CaptureRecord(key=key, tensor=tensor))
    return records


def _build_capture_map(records: list[CaptureRecord]) -> dict[CaptureKey, torch.Tensor]:
    capture_map: dict[CaptureKey, torch.Tensor] = {}
    for rec in records:
        if rec.key in capture_map:
            raise ValueError(f"Duplicate capture key encountered: {rec.key}")
        capture_map[rec.key] = rec.tensor
    return capture_map


def _compute_pair_metrics(
    baseline_tensor: torch.Tensor,
    compressed_tensor: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    if baseline_tensor.ndim != 3 or compressed_tensor.ndim != 3:
        raise ValueError(
            "Expected 3D attention output tensors [batch, seq_len, hidden_dim], got "
            f"{tuple(baseline_tensor.shape)} and {tuple(compressed_tensor.shape)}"
        )

    min_batch = min(baseline_tensor.shape[0], compressed_tensor.shape[0])
    min_seq = min(baseline_tensor.shape[1], compressed_tensor.shape[1])
    min_hidden = min(baseline_tensor.shape[2], compressed_tensor.shape[2])

    # Use float for stable metric ops (quantile/cosine) across fp16/bf16 checkpoints.
    b = baseline_tensor[:min_batch, :min_seq, :min_hidden].to(device=device, dtype=torch.float32)
    c = compressed_tensor[:min_batch, :min_seq, :min_hidden].to(device=device, dtype=torch.float32)

    b2 = b.reshape(-1, min_hidden)
    c2 = c.reshape(-1, min_hidden)
    del b, c

    cosine_per_token = F.cosine_similarity(b2, c2, dim=-1)
    diff = b2 - c2

    mse = torch.mean(diff.pow(2)).item()
    rmse = float(math.sqrt(mse))
    mean_cosine = cosine_per_token.mean().item()
    p10_cosine = torch.quantile(cosine_per_token, 0.10).item()
    max_abs = torch.max(torch.abs(diff)).item()

    rel_l2 = (torch.linalg.vector_norm(diff) / (torch.linalg.vector_norm(b2) + 1e-12)).item()

    metrics = {
        "mean_cosine_similarity": float(mean_cosine),
        "p10_cosine_similarity": float(p10_cosine),
        "sensitivity_cosine": float(1.0 - mean_cosine),
        "mse": float(mse),
        "rmse": rmse,
        "relative_l2": float(rel_l2),
        "max_abs_diff": float(max_abs),
        "seq_len_used": int(min_seq),
        "hidden_used": int(min_hidden),
        "batch_used": int(min_batch),
        "baseline_shape": str(list(baseline_tensor.shape)),
        "compressed_shape": str(list(compressed_tensor.shape)),
    }
    del b2, c2, cosine_per_token, diff
    return metrics


def _compare_run_against_baseline(
    baseline_map: dict[CaptureKey, torch.Tensor],
    compressed_map: dict[CaptureKey, torch.Tensor],
    run_name: str,
    device: torch.device,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    matched_keys = sorted(set(baseline_map.keys()) & set(compressed_map.keys()), key=lambda k: (k.layer_idx, k.sample_id, k.phase, k.occurrence))
    if not matched_keys:
        raise ValueError(f"No matched capture keys found for run {run_name}")

    for key in matched_keys:
        compressed_tensor = compressed_map.pop(key)
        metrics = _compute_pair_metrics(
            baseline_tensor=baseline_map[key],
            compressed_tensor=compressed_tensor,
            device=device,
        )
        del compressed_tensor

        rows.append(
            {
                "run_name": run_name,
                "sample_id": key.sample_id,
                "layer_idx": key.layer_idx,
                "phase": key.phase,
                "occurrence": key.occurrence,
                **metrics,
            }
        )

    return pd.DataFrame(rows)


def _summaries_from_detailed(detailed_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    layer_phase = (
        detailed_df.groupby(["run_name", "layer_idx", "phase"], as_index=False)
        .agg(
            n_captures=("mean_cosine_similarity", "count"),
            mean_cosine_similarity=("mean_cosine_similarity", "mean"),
            mean_sensitivity_cosine=("sensitivity_cosine", "mean"),
            p90_sensitivity_cosine=("sensitivity_cosine", lambda s: s.quantile(0.90)),
            mean_relative_l2=("relative_l2", "mean"),
            p90_relative_l2=("relative_l2", lambda s: s.quantile(0.90)),
            mean_rmse=("rmse", "mean"),
        )
        .sort_values(["run_name", "phase", "mean_sensitivity_cosine", "layer_idx"], ascending=[True, True, False, True])
    )

    layer_only = (
        detailed_df.groupby(["run_name", "layer_idx"], as_index=False)
        .agg(
            n_captures=("mean_cosine_similarity", "count"),
            mean_cosine_similarity=("mean_cosine_similarity", "mean"),
            mean_sensitivity_cosine=("sensitivity_cosine", "mean"),
            p90_sensitivity_cosine=("sensitivity_cosine", lambda s: s.quantile(0.90)),
            mean_relative_l2=("relative_l2", "mean"),
            mean_rmse=("rmse", "mean"),
        )
        .sort_values(["run_name", "mean_sensitivity_cosine", "layer_idx"], ascending=[True, False, True])
    )

    run_summary = (
        detailed_df.groupby("run_name", as_index=False)
        .agg(
            n_captures=("mean_cosine_similarity", "count"),
            mean_cosine_similarity=("mean_cosine_similarity", "mean"),
            mean_sensitivity_cosine=("sensitivity_cosine", "mean"),
            p90_sensitivity_cosine=("sensitivity_cosine", lambda s: s.quantile(0.90)),
            mean_relative_l2=("relative_l2", "mean"),
            mean_rmse=("rmse", "mean"),
        )
        .sort_values("mean_sensitivity_cosine", ascending=False)
    )

    return layer_phase, layer_only, run_summary


def _prepare_records_for_run(run_dir: Path) -> list[CaptureRecord]:
    outputs = _load_attention_outputs(run_dir)
    metadata = _load_metadata(run_dir)

    if metadata is not None:
        return _records_from_outputs_with_metadata(outputs, metadata)

    return _records_from_outputs_without_metadata(outputs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare compressed attention outputs against a baseline.")
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        required=True,
        help="Directory containing baseline attention_outputs.pt (and optionally metadata CSV).",
    )
    parser.add_argument(
        "--compare-glob",
        type=str,
        nargs="+",
        required=True,
        help="One or more glob patterns or run directories for compressed runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where comparison CSVs will be written.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for metric computations.",
    )
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    baseline_dir = args.baseline_dir
    if not baseline_dir.exists():
        raise FileNotFoundError(f"Baseline directory does not exist: {baseline_dir}")

    compare_dirs = _find_candidate_runs(args.compare_glob)
    if not compare_dirs:
        raise FileNotFoundError(f"No compare run directories found for input: {args.compare_glob}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_records = _prepare_records_for_run(baseline_dir)
    baseline_map = _build_capture_map(baseline_records)
    del baseline_records

    detailed_tables: list[pd.DataFrame] = []
    for run_dir in compare_dirs:
        print(f"Comparing {run_dir.name} against baseline") 
        if run_dir.resolve() == baseline_dir.resolve():
            continue

        compressed_records = _prepare_records_for_run(run_dir)
        compressed_map = _build_capture_map(compressed_records)
        del compressed_records

        run_name = run_dir.name
        detailed_df = _compare_run_against_baseline(
            baseline_map=baseline_map,
            compressed_map=compressed_map,
            run_name=run_name,
            device=device,
        )
        detailed_tables.append(detailed_df)
        del compressed_map
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not detailed_tables:
        raise ValueError("No compressed runs left to compare after filtering baseline directory.")

    detailed = pd.concat(detailed_tables, ignore_index=True)
    layer_phase, layer_only, run_summary = _summaries_from_detailed(detailed)

    detailed_path = args.output_dir / "attention_sensitivity_detailed.csv"
    layer_phase_path = args.output_dir / "attention_sensitivity_layer_phase.csv"
    layer_only_path = args.output_dir / "attention_sensitivity_layer.csv"
    run_summary_path = args.output_dir / "attention_sensitivity_run_summary.csv"

    detailed.to_csv(detailed_path, index=False)
    layer_phase.to_csv(layer_phase_path, index=False)
    layer_only.to_csv(layer_only_path, index=False)
    run_summary.to_csv(run_summary_path, index=False)

    print(f"Saved detailed comparisons to: {detailed_path}")
    print(f"Saved layer+phase summary to: {layer_phase_path}")
    print(f"Saved layer summary to: {layer_only_path}")
    print(f"Saved run summary to: {run_summary_path}")


if __name__ == "__main__":
    main()

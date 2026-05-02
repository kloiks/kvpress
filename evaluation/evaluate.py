# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import hashlib
import logging
import os
import random
from copy import deepcopy
import threading
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from benchmarks.needle_in_haystack.utils import insert_needle_in_haystack
from datasets import load_dataset
from evaluate_registry import DATASET_REGISTRY, PRESS_REGISTRY, SCORER_REGISTRY
from fire import Fire
from tqdm import tqdm
from transformers import FineGrainedFP8Config, Pipeline, pipeline

try:
    import pynvml
except ImportError:
    pynvml = None

from kvpress import (
    AdaKVPress,
    BasePress,
    ComposedPress,
    DecodingPress,
    DMSPress,
    DuoAttentionPress,
    FinchPress,
    # HybridPerLayerPress,
    ObservedAttentionPress,
    PerLayerCompressionPress,
    ScorerPress,
    ThinKPress,
)

logger = logging.getLogger(__name__)


class GPUMemoryTracker:
    """Tracks peak per-process GPU memory usage during evaluation."""

    def __init__(self, sample_interval_seconds: float = 0.2):
        self.sample_interval_seconds = sample_interval_seconds
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._nvml_initialized = False
        self._device_count = 0
        self._peak_total_bytes = 0
        self._peak_by_device_bytes: Dict[int, int] = {}
        self._backend = "none"
        self._torch_device_indices: list[int] = []
        self._start_time: float = 0.0
        self._gpu_utilization_samples: list[Dict[str, Any]] = []

    def start(self):
        if not torch.cuda.is_available():
            self._backend = "none"
            logger.info("CUDA not available. GPU memory tracking disabled.")
            return

        self._torch_device_indices = []
        for device_idx in range(torch.cuda.device_count()):
            device = torch.device(f"cuda:{device_idx}")
            try:
                # Ensure this index is actually usable in this process.
                torch.cuda.get_device_properties(device)
                torch.cuda.reset_peak_memory_stats(device)
                self._torch_device_indices.append(device_idx)
            except Exception as e:
                logger.warning(f"Skipping unusable CUDA device cuda:{device_idx} ({e}).")

        if not self._torch_device_indices:
            self._backend = "none"
            logger.warning("No usable CUDA devices found for memory tracking. Disabling tracker.")
            return

        if pynvml is None:
            self._backend = "torch"
            logger.warning(
                "pynvml not installed. Falling back to torch CUDA allocator stats for peak memory tracking."
            )
            return

        try:
            pynvml.nvmlInit()
            self._nvml_initialized = True
            self._device_count = pynvml.nvmlDeviceGetCount()
            self._backend = "pynvml"
            self._start_time = time.perf_counter()
            self._running = True
            self._thread = threading.Thread(target=self._poll_nvml, daemon=True)
            self._thread.start()
            logger.info("GPU memory tracking enabled with pynvml.")
        except Exception as e:
            self._backend = "torch"
            logger.warning(
                f"Failed to initialize pynvml ({e}). Falling back to torch CUDA allocator stats for peak memory tracking."
            )

    def _poll_nvml(self):
        pid = os.getpid()

        while self._running:
            now = time.perf_counter()
            elapsed_s = now - self._start_time
            total_for_pid = 0
            for device_idx in range(self._device_count):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
                    processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                except Exception:
                    continue

                device_for_pid = 0
                for process in processes:
                    used_gpu_memory = getattr(process, "usedGpuMemory", 0)
                    if process.pid == pid and isinstance(used_gpu_memory, int) and used_gpu_memory >= 0:
                        device_for_pid += used_gpu_memory

                total_for_pid += device_for_pid
                self._peak_by_device_bytes[device_idx] = max(
                    self._peak_by_device_bytes.get(device_idx, 0), device_for_pid
                )

                gpu_utilization_pct = None
                memory_utilization_pct = None
                memory_used_bytes = None
                memory_total_bytes = None

                try:
                    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu_utilization_pct = float(utilization.gpu)
                    memory_utilization_pct = float(utilization.memory)
                except Exception:
                    pass

                try:
                    memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    memory_used_bytes = int(memory_info.used)
                    memory_total_bytes = int(memory_info.total)
                except Exception:
                    pass

                self._gpu_utilization_samples.append(
                    {
                        "elapsed_s": round(elapsed_s, 4),
                        "device_idx": device_idx,
                        "gpu_utilization_pct": gpu_utilization_pct,
                        "memory_utilization_pct": memory_utilization_pct,
                        "device_memory_used_bytes": memory_used_bytes,
                        "device_memory_total_bytes": memory_total_bytes,
                        "process_memory_used_bytes": device_for_pid,
                    }
                )

            self._peak_total_bytes = max(self._peak_total_bytes, total_for_pid)
            time.sleep(self.sample_interval_seconds)

    @staticmethod
    def _bytes_to_gb(num_bytes: int) -> float:
        return round(num_bytes / (1024**3), 4)

    def stop(self) -> Dict[str, Any]:
        if self._backend == "pynvml" and self._thread is not None:
            self._running = False
            self._thread.join(timeout=max(1.0, self.sample_interval_seconds * 5))

        torch_peaks: Dict[int, int] = {}
        for device_idx in self._torch_device_indices:
            try:
                torch_peaks[device_idx] = int(
                    torch.cuda.max_memory_allocated(torch.device(f"cuda:{device_idx}"))
                )
            except Exception:
                torch_peaks[device_idx] = 0

        if self._backend == "pynvml":
            peak_by_device_bytes = self._peak_by_device_bytes
            peak_total_bytes = self._peak_total_bytes
        elif self._backend == "torch":
            peak_by_device_bytes = torch_peaks
            peak_total_bytes = sum(torch_peaks.values())
        else:
            peak_by_device_bytes = {}
            peak_total_bytes = 0

        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

        return {
            "tracker_backend": self._backend,
            "sample_interval_seconds": self.sample_interval_seconds,
            "peak_gpu_memory_total_bytes": peak_total_bytes,
            "peak_gpu_memory_total_gb": self._bytes_to_gb(peak_total_bytes),
            "peak_gpu_memory_by_device_bytes": {str(k): v for k, v in peak_by_device_bytes.items()},
            "peak_gpu_memory_by_device_gb": {str(k): self._bytes_to_gb(v) for k, v in peak_by_device_bytes.items()},
            "torch_peak_allocated_by_device_bytes": {str(k): v for k, v in torch_peaks.items()},
            "torch_peak_allocated_by_device_gb": {str(k): self._bytes_to_gb(v) for k, v in torch_peaks.items()},
            "gpu_utilization_sample_count": len(self._gpu_utilization_samples),
            "gpu_utilization_samples": self._gpu_utilization_samples,
        }


@dataclass
class EvaluationConfig:
    """Dataclass to handle all the configuration for the evaluation."""

    # Core evaluation parameters
    dataset: str = "ruler"
    data_dir: Optional[str] = None
    model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    device: Optional[str] = None
    press_name: str = "knorm"
    compression_ratio: float = 1.0
    per_layer_compression_ratios: Optional[Any] = None
    per_layer_press_names: Optional[Any] = None
    key_channel_compression_ratio: Optional[float] = None
    threshold: Optional[float] = None

    # Dataset and generation parameters
    fraction: float = 1.0
    max_new_tokens: Optional[int] = None
    max_context_length: Optional[int] = None
    query_aware: bool = False
    needle_depth: Optional[int] = None

    # Decoding parameters
    compression_interval: Optional[int] = None
    target_size: Optional[int] = None
    hidden_states_buffer_size: Optional[int] = None

    # Output and logging
    output_dir: str = "./results"
    log_level: str = "INFO"
    gpu_sample_interval_seconds: float = 2.0
    record_attention_outputs: bool = False

    # Model-specific parameters
    model_kwargs: Optional[Dict[str, Any]] = None

    # Press information (will be set after press setup)
    press_init_command: Optional[str] = None

    # For reproducibility
    seed: int = 42

    # Quantization
    fp8: bool = False

    @staticmethod
    def _parse_bool(value: Any, field_name: str) -> bool:
        """Parses bools passed as native bools or common CLI string forms."""
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "t", "yes", "y", "on"}:
                return True
            if normalized in {"0", "false", "f", "no", "n", "off"}:
                return False
        raise ValueError(f"{field_name} must be a boolean, got {value!r}")

    def __post_init__(self):
        """Validate configuration after initialization."""
        self.record_attention_outputs = self._parse_bool(
            self.record_attention_outputs, "record_attention_outputs"
        )

        # Validate dataset
        assert self.dataset in DATASET_REGISTRY, f"No dataset found for {self.dataset}"
        assert self.dataset in SCORER_REGISTRY, f"No scorer found for {self.dataset}"

        # Validate press
        assert self.press_name in PRESS_REGISTRY, f"Press '{self.press_name}' not found in PRESS_REGISTRY"

        if self.press_name == "no_press":
            # override compression_ratio to 0.0
            logger.info("Using 'no_press' configuration. Overriding compression_ratio to 0.0")
            self.compression_ratio = 0.0

        # Only validate key_channel_compression_ratio if it's not None
        if self.key_channel_compression_ratio is not None:
            assert (
                0.0 <= self.key_channel_compression_ratio <= 1.0
            ), f"key_channel_compression_ratio must be between 0.0 and 1.0, got {self.key_channel_compression_ratio}"

        # Validate fraction
        assert 0.0 < self.fraction <= 1.0, f"fraction must be between 0.0 and 1.0, got {self.fraction}"
        assert self.gpu_sample_interval_seconds > 0.0, "gpu_sample_interval_seconds must be > 0"

        # Initialize model_kwargs if None
        if self.model_kwargs is None:
            self.model_kwargs = {}

        self.per_layer_compression_ratios = self._parse_per_layer_compression_ratios(
            self.per_layer_compression_ratios
        )
        if self.per_layer_compression_ratios is not None:
            assert all(
                0.0 <= ratio <= 1.0 for ratio in self.per_layer_compression_ratios
            ), "per_layer_compression_ratios values must be between 0.0 and 1.0"

        self.per_layer_press_names = self._parse_per_layer_press_names(self.per_layer_press_names)
        if self.per_layer_press_names is not None:
            for press_name in self.per_layer_press_names:
                assert press_name in PRESS_REGISTRY, f"Press '{press_name}' not found in PRESS_REGISTRY"
                assert PRESS_REGISTRY[press_name] is not None, "per_layer_press_names cannot contain 'no_press'"

        if self.dataset == "needle_in_haystack":
            assert self.needle_depth is not None, "needle_depth must be set for needle_in_haystack"
            assert self.max_context_length is not None, "max_context_length must be set for needle_in_haystack"

    def get_results_dir(self, output_dir: Path) -> Path:
        """
        Generates the unique save directory and filenames based on configuration parameters.

        Parameters
        ----------
        output_dir : Path
            The output directory path

        Returns
        -------
        Path
            The path to the results directory
        """
        # Build directory name components
        components = [
            self.dataset,
            str(self.data_dir) if self.data_dir else "",
            self.model.replace("/", "--"),
            self.press_name,
            f"{self.compression_ratio:.2f}",
        ]

        if self.threshold is not None:
            components[-1] = f"{self.threshold:.2f}"
        if self.fraction < 1.0:
            components.append(f"fraction{self.fraction:.3f}")
        if self.max_context_length is not None:
            components.append(f"max_context{self.max_context_length}")
        if self.query_aware:
            components.append("query_aware")
        if self.key_channel_compression_ratio is not None:
            components.append(f"key_channel_cr{self.key_channel_compression_ratio:.2f}")
        if self.needle_depth is not None and self.dataset == "needle_in_haystack":
            components.append(f"needle_depth{self.needle_depth}")
        if self.per_layer_compression_ratios is not None:
            components.append(self._per_layer_ratio_tag(self.per_layer_compression_ratios))
        if self.per_layer_press_names is not None:
            components.append(self._per_layer_press_tag(self.per_layer_press_names))

        dir_name = "__".join(filter(None, components))  # Filter None/empty strings
        config_dir = output_dir / dir_name

        # Make sure the directory does not exist, if it does, add a number to the end
        # This is to avoid overwriting results
        if config_dir.exists():
            i = 1
            while (config_dir / f"{i}").exists():
                i += 1
            config_dir = config_dir / f"{i}"

        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir

    @staticmethod
    def _parse_per_layer_compression_ratios(value: Optional[Any]) -> Optional[list[float]]:
        """Parses per-layer compression ratios from list/tuple or CLI string."""
        if value is None:
            return None

        parsed: Any = value
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return None

            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = yaml.safe_load(raw)

        if isinstance(parsed, tuple):
            parsed = list(parsed)

        assert isinstance(
            parsed, list
        ), "per_layer_compression_ratios must be a list (or a JSON/YAML list string)"
        assert parsed, "per_layer_compression_ratios cannot be an empty list"

        return [float(ratio) for ratio in parsed]

    @staticmethod
    def _per_layer_ratio_tag(ratios: list[float]) -> str:
        serialized = ",".join(f"{ratio:.6f}" for ratio in ratios)
        digest = hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:8]
        return f"per_layer_n{len(ratios)}_h{digest}"

    @staticmethod
    def _parse_per_layer_press_names(value: Optional[Any]) -> Optional[list[str]]:
        """Parses per-layer press names from list/tuple or CLI string."""
        if value is None:
            return None

        parsed: Any = value
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return None
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = yaml.safe_load(raw)

        if isinstance(parsed, tuple):
            parsed = list(parsed)

        assert isinstance(parsed, list), "per_layer_press_names must be a list (or a JSON/YAML list string)"
        assert parsed, "per_layer_press_names cannot be an empty list"

        parsed_names = [str(press_name) for press_name in parsed]
        assert all(press_name for press_name in parsed_names), "per_layer_press_names cannot contain empty strings"
        return parsed_names

    @staticmethod
    def _per_layer_press_tag(press_names: list[str]) -> str:
        serialized = ",".join(press_names)
        digest = hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:8]
        return f"per_layer_press_n{len(press_names)}_h{digest}"

    def save_config(self, config_filename: Path):
        """
        Saves the evaluation configuration to a YAML file.
        """
        with open(str(config_filename), "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False, indent=2, sort_keys=False)


def _load_yaml_config(path: str | Path) -> dict:
    """Loads a YAML file. Returns an empty dict if it doesn't exist."""
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.warning(f"Config file not found at {path}. Using only command-line arguments and defaults.")
        return {}


class EvaluationRunner:
    """
    EvaluationRunner class that orchestrates the entire evaluation process.

    Parameters
    ----------
    config : EvaluationConfig
        The configuration for the evaluation run.

    The final output will be predictions_<config>.csv and metrics_<config>.json in the output_dir.
    If the evaluation files already exist, evaluation will be skipped.

    """

    def __init__(self, config: EvaluationConfig):
        """
        Initializes the EvaluationRunner with a given configuration.

        Parameters
        ----------
        config : EvaluationConfig
            The configuration for the evaluation run.
        """
        self.config = config
        self.pipeline: Optional[Pipeline] = None  # Will be set by _setup_model_pipeline()
        self.press: None | BasePress = None  # Will be set by _setup_press()
        self.df: Optional[pd.DataFrame] = None  # Will be set by _load_dataset()
        self.latency_rows: list[Dict[str, Any]] = []
        self.generation_time_rows: list[Dict[str, Any]] = []
        self.attention_scores: Dict[int, list[torch.Tensor]] = {}
        self.attention_outputs: Dict[int, list[torch.Tensor]] = {}
        self.attention_output_records: list[Dict[str, Any]] = []
        self._current_attention_sample_id: Optional[str] = None
        self._hook_layer_seen_in_call: Dict[int, int] = {}
        self._attention_hook_handles: list[Any] = []
        self._setup_logging()
        self._setup_deterministic_seeds()
        logger.info(f"Initialized EvaluationRunner with config:\n{json.dumps(asdict(self.config), indent=2)}")

    @staticmethod
    def _cuda_sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _timed_call(self, fn):
        self._cuda_sync()
        start = time.perf_counter()
        out = fn()
        self._cuda_sync()
        elapsed = time.perf_counter() - start
        return out, elapsed

    def _count_generated_tokens(self, text: str) -> int:
        tokenized = self.pipeline.tokenizer(text, add_special_tokens=False)  # type: ignore[union-attr]
        return len(tokenized["input_ids"])

    def _record_latency(self, sample_id: int, ttft_s: float, total_s: float, generated_tokens: int):
        itl_ms = None
        if generated_tokens > 1:
            itl_ms = ((total_s - ttft_s) / (generated_tokens - 1)) * 1000.0

        self.latency_rows.append(
            {
                "sample_id": sample_id,
                "ttft_ms": ttft_s * 1000.0,
                "total_generation_ms": total_s * 1000.0,
                "generated_tokens": generated_tokens,
                "itl_ms": itl_ms,
            }
        )

    def _record_generation_time(
        self,
        call_id: str,
        generation_s: float,
        generated_tokens: int,
        num_answers: int = 1,
    ):
        self.generation_time_rows.append(
            {
                "call_id": call_id,
                "generation_ms": generation_s * 1000.0,
                "generated_tokens": generated_tokens,
                "num_answers": num_answers,
            }
        )

    def _setup_deterministic_seeds(self):
        """Set deterministic seeds for reproducible results."""
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        random.seed(self.config.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.config.seed)
            torch.cuda.manual_seed_all(self.config.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        logger.info(f"Set deterministic seeds to {self.config.seed}")

    def _setup_logging(self):
        """Configures the logging level based on the config."""
        log_level = self.config.log_level.upper()

        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(log_level)

    def _setup_directories(self) -> Path:
        """
        Creates the output directory for saving results if it doesn't exist.

        Returns
        -------
        Path
            The path to the output directory.
        """
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory set to: {output_dir}")
        return output_dir

    def _setup_press(self):
        """
        Initializes the KVPress instance and applies compression ratios based on its type.
        """
        press_name = self.config.press_name
        compression_ratio = self.config.compression_ratio
        key_channel_compression_ratio = self.config.key_channel_compression_ratio

        def _configure_press(target_press: BasePress, context: str = ""):
            context_prefix = f"[{context}] " if context else ""
            if isinstance(target_press, DuoAttentionPress):
                target_press.head_compression_ratio = compression_ratio
                logger.info("%sSet DuoAttentionPress head_compression_ratio to %s", context_prefix, compression_ratio)
            elif isinstance(target_press, DMSPress):
                threshold = self.config.threshold
                if threshold is None:
                    threshold = compression_ratio
                    self.config.threshold = threshold
                    logger.info(
                        "%sNo threshold provided for DMSPress; using compression_ratio %.4f as threshold.",
                        context_prefix,
                        threshold,
                    )
                target_press.threshold = threshold
                logger.info("%sSet DMSPress threshold to %s", context_prefix, target_press.threshold)
            elif isinstance(target_press, ComposedPress):
                for idx, sub_press in enumerate(target_press.presses):
                    _configure_press(sub_press, f"{context}composed[{idx}]")
            elif isinstance(target_press, ThinKPress):
                assert (
                    key_channel_compression_ratio is not None
                ), "key_channel_compression_ratio must be set for ThinKPress"
                target_press.key_channel_compression_ratio = key_channel_compression_ratio
                logger.info(
                    "%sSet ThinKPress key_channel_compression_ratio to %s",
                    context_prefix,
                    key_channel_compression_ratio,
                )
            elif isinstance(target_press, DecodingPress):
                target_press.compression_interval = (
                    self.config.compression_interval or target_press.compression_interval
                )
                target_press.target_size = self.config.target_size or target_press.target_size
                target_press.hidden_states_buffer_size = (
                    self.config.hidden_states_buffer_size or target_press.hidden_states_buffer_size
                )
                logger.info(
                    "%sSet DecodingPress compression_interval=%s, target_size=%s, hidden_states_buffer_size=%s",
                    context_prefix,
                    self.config.compression_interval,
                    self.config.target_size,
                    self.config.hidden_states_buffer_size,
                )
            elif isinstance(target_press, PerLayerCompressionPress):
                # PerLayerCompressionPress exposes a read-only compression_ratio (mean of list).
                # Rescale the per-layer schedule so that mean matches the CLI compression_ratio.
                ratios = target_press.compression_ratios
                n = len(ratios)
                if n == 0:
                    logger.warning(
                        "%sPerLayerCompressionPress has empty compression_ratios; skipping CR configure.",
                        context_prefix,
                    )
                else:
                    mean_r = sum(ratios) / n
                    if mean_r > 1e-12:
                        scale = compression_ratio / mean_r
                        target_press.compression_ratios = [
                            min(1.0, max(0.0, r * scale)) for r in ratios
                        ]
                    else:
                        target_press.compression_ratios = [compression_ratio] * n
                    logger.info(
                        "%sScaled PerLayerCompressionPress compression_ratios to mean %s (target %s)",
                        context_prefix,
                        sum(target_press.compression_ratios) / n,
                        compression_ratio,
                    )
            else:
                if hasattr(target_press, "compression_ratio"):
                    target_press.compression_ratio = compression_ratio
                    logger.info(
                        "%sSet %s compression_ratio to %s",
                        context_prefix,
                        target_press.__class__.__name__,
                        compression_ratio,
                    )
                else:
                    logger.warning(
                        "%sPress %s has no 'compression_ratio' attribute.",
                        context_prefix,
                        target_press.__class__.__name__,
                    )

        registry_press = PRESS_REGISTRY[press_name]
        if registry_press is None and self.config.per_layer_press_names is None:
            self.press = None
            self.config.press_init_command = "None"
            logger.info("No press configured (press_name='no_press').")
            return

        press = deepcopy(registry_press) if registry_press is not None else None
        if press is not None:
            _configure_press(press)

        if self.config.per_layer_press_names is not None:
            hybrid_presses: list[BasePress] = []
            for idx, per_layer_press_name in enumerate(self.config.per_layer_press_names):
                candidate_press = deepcopy(PRESS_REGISTRY[per_layer_press_name])
                assert candidate_press is not None, "per_layer_press_names cannot contain 'no_press'"
                assert not isinstance(
                    candidate_press, DecodingPress
                ), "DecodingPress is not supported in per_layer_press_names."
                _configure_press(candidate_press, context=f"per_layer[{idx}]")
                hybrid_presses.append(candidate_press)

            # press = HybridPerLayerPress(
            #     presses=hybrid_presses,
            #     compression_ratios=self.config.per_layer_compression_ratios,
            # )
            logger.info(
                "Enabled hybrid per-layer press routing with %d configured presses.",
                len(hybrid_presses),
            )
        elif self.config.per_layer_compression_ratios is not None:
            assert press is not None, "per_layer_compression_ratios requires a non-null press"
            if isinstance(press, AdaKVPress):
                press.per_layer_compression_ratios = self.config.per_layer_compression_ratios
                logger.info(
                    "Enabled per-layer compression for AdaKVPress with %d configured ratios.",
                    len(self.config.per_layer_compression_ratios),
                )
            else:
                assert isinstance(
                    press, ScorerPress
                ), f"per_layer_compression_ratios requires a ScorerPress or AdaKVPress, got {press.__class__.__name__}"
                press = PerLayerCompressionPress(
                    press=press,
                    compression_ratios=self.config.per_layer_compression_ratios,
                )
                logger.info(
                    "Enabled per-layer compression with %d configured ratios.",
                    len(self.config.per_layer_compression_ratios),
                )

        self.press = press
        # Set the press info in the config for saving to YAML
        self.config.press_init_command = str(press)
        logger.info(f"KV Press '{press_name}' setup.")

    def _load_and_prepare_dataset(self):
        """
        Loads the dataset specified in the config and applies sampling/filtering.
        """
        dataset_name = self.config.dataset
        data_dir = str(self.config.data_dir) if self.config.data_dir else None
        fraction = self.config.fraction

        logger.info(f"Loading dataset: {DATASET_REGISTRY[dataset_name]} (data_dir: {data_dir})")
        df = load_dataset(DATASET_REGISTRY[dataset_name], data_dir=data_dir, split="test").to_pandas()

        if fraction < 1.0:
            original_len = len(df)
            df = df.sample(frac=fraction, random_state=self.config.seed)
            logger.info(f"Sampled {len(df)} samples ({fraction:.2f}) from original {original_len} samples.")

        logger.info(f"Dataset loaded with {len(df)} entries.")

        # if we have needle in a haystack, we need to insert it in the context
        if self.config.dataset == "needle_in_haystack":
            df = insert_needle_in_haystack(
                df, self.pipeline.tokenizer, self.config.max_context_length, self.config.needle_depth
            )

        if isinstance(self.press, FinchPress):
            if not self.config.query_aware:
                logger.error("FinchPress requires 'query_aware' to be set to True.")
                raise ValueError("FinchPress requires query_aware to be set to True")
            # FinchPress uses a delimiter token to separate context and question
            # So we need to update the tokenizer and the model embeddings.
            logger.info("FinchPress detected, updating model and tokenizer with delimiter token.")
            self.press.update_model_and_tokenizer(self.pipeline.model, self.pipeline.tokenizer)  # type: ignore[attr-defined]
            df["context"] = df["context"] + self.press.delimiter_token  # type: ignore[attr-defined, index]

        if self.config.query_aware:
            logger.info("Query-aware compression: including question in context for compression.")
            df["context"] = df["context"] + df["question"]  # type: ignore[index]
            df["question"] = ""  # type: ignore[index]

        self.df = df
        logger.info(f"Dataset processed with {len(self.df)} entries.")

    def _setup_model_pipeline(self):
        def _expand_to_num_layers(values: list[Any], n_layers: int, label: str) -> list[Any]:
            if len(values) == 1:
                return [values[0]] * n_layers
            if len(values) == 3:
                split_1 = n_layers // 3
                split_2 = (2 * n_layers) // 3
                return [
                    *([values[0]] * split_1),
                    *([values[1]] * (split_2 - split_1)),
                    *([values[2]] * (n_layers - split_2)),
                ]
            if len(values) != n_layers:
                raise ValueError(
                    f"{label} length mismatch: "
                    f"expected 1, 3 (early/middle/late), or {n_layers}, got {len(values)}"
                )
            return values

        model_name = self.config.model
        device = self.config.device

        if device is None:
            device = "auto" if torch.cuda.is_available() else "cpu"
            logger.info(f"No device specified, auto-detected device: {device}")

        model_kwargs = self.config.model_kwargs or {}

        if self.config.fp8:
            model_kwargs["quantization_config"] = FineGrainedFP8Config()
            logger.info("FP8 quantization enabled.")

        is_observed_attention = isinstance(self.press, ObservedAttentionPress) or (
            isinstance(self.press, PerLayerCompressionPress) and isinstance(self.press.press, ObservedAttentionPress)
        )
        # or (
        #     isinstance(self.press, HybridPerLayerPress)
        #     and any(isinstance(press, ObservedAttentionPress) for press in self.press.presses)
        # )
        if is_observed_attention:
            model_kwargs["attn_implementation"] = "eager"
            logger.info("ObservedAttentionPress detected, setting attn_implementation to 'eager'.")
        else:
            try:
                import flash_attn  # noqa: F401
                print("self.press", self.press)
                model_kwargs["attn_implementation"] = "flash_attention_2"
                logger.info("Flash Attention 2 detected, setting attn_implementation to 'flash_attention_2'.")
            except ImportError:
                logger.info("Flash Attention 2 not available, using default attn_implementation.")
                pass


        logger.info(f"Loading model pipeline for: {model_name} on device: {device} with model_kwargs: {model_kwargs}")
        pipeline_kwargs = {
            "model": model_name,
            "model_kwargs": model_kwargs,
            "trust_remote_code": True,
        }
        if device == "auto":
            pipeline_kwargs["device_map"] = "auto"
        else:
            pipeline_kwargs["device"] = device
        self.pipeline = pipeline("kv-press-text-generation", **pipeline_kwargs)

        if isinstance(self.press, (PerLayerCompressionPress, AdaKVPress)) and (
            self.config.per_layer_compression_ratios is not None
        ):
            n_layers = self.pipeline.model.config.num_hidden_layers
            if isinstance(self.press, PerLayerCompressionPress):
                ratios = self.press.compression_ratios
            elif isinstance(self.press, AdaKVPress):
                ratios = self.press.per_layer_compression_ratios
                assert ratios is not None
            else:
                ratios = self.press.compression_ratios
                assert ratios is not None

            ratios = _expand_to_num_layers(ratios, n_layers, "per_layer_compression_ratios")

            if isinstance(self.press, PerLayerCompressionPress):
                self.press.compression_ratios = ratios
            elif isinstance(self.press, AdaKVPress):
                self.press.per_layer_compression_ratios = ratios
            else:
                self.press.compression_ratios = ratios
            self.config.per_layer_compression_ratios = ratios
            logger.info(
                "Per-layer compression ratios resolved to model depth (%d layers). Example first 8: %s",
                n_layers,
                ratios[:8],
            )
            logger.info(
                "Example last 8: %s",
                ratios[-8:],
            )
        # if isinstance(self.press, HybridPerLayerPress) and self.config.per_layer_press_names is not None:
            # n_layers = self.pipeline.model.config.num_hidden_layers
            # self.config.per_layer_press_names = _expand_to_num_layers(
        #         self.config.per_layer_press_names, n_layers, "per_layer_press_names"
        #     )
        #     if len(self.press.presses) != n_layers:
        #         expanded_presses = _expand_to_num_layers(self.press.presses, n_layers, "per_layer_presses")
        #         self.press.presses = [deepcopy(press) for press in expanded_presses]
        #     logger.info(
        #         "Per-layer press names resolved to model depth (%d layers). Example first 8: %s",
        #         n_layers,
        #         self.config.per_layer_press_names[:8],
        #     )
        #     logger.info("Example last 8: %s", self.config.per_layer_press_names[-8:])
        self.pipeline.model.eval()
        logger.info("Model pipeline loaded.")

        if self.config.record_attention_outputs:
        
            # # Layers to record
            layers_to_record = [0, 1, 8, 9, 26, 27]
            layers_to_record = [0, 1, 5, 6, 14, 15]
            self.attention_outputs = {i: [] for i in layers_to_record}
            self.attention_output_records = []

            # def get_attention_hook(layer_idx):
            #     def hook(module, input, output):
            #         # output[1] is usually attention weights, but check your model!
            #         attn = None
            #         if isinstance(output, (tuple, list)) and len(output) > 1:
            #             attn = output[1]
            #         if attn is not None:
            #             self.attention_scores[layer_idx].append(attn.detach().cpu())
            #     return hook
            
            def get_attention_output_hook(layer_idx, storage_dict):
                def hook(module, args, output):
                    # Some attention implementations return tensor directly, others a tuple.
                    attention_output = output[0] if isinstance(output, (tuple, list)) else output
                    if not isinstance(attention_output, torch.Tensor):
                        return

                    # We detach and move to CPU to save GPU RAM.
                    attention_output_cpu = attention_output.detach().cpu()
                    storage_dict[layer_idx].append(attention_output_cpu)

                    seen_count = self._hook_layer_seen_in_call.get(layer_idx, 0)
                    phase = "prefill" if seen_count == 0 else "decode"
                    self._hook_layer_seen_in_call[layer_idx] = seen_count + 1

                    self.attention_output_records.append(
                        {
                            "sample_id": self._current_attention_sample_id or "unknown",
                            "layer_idx": layer_idx,
                            "phase": phase,
                            "tensor_shape": list(attention_output_cpu.shape),
                        }
                    )

                return hook

            logger.info("Adding hook. Recording attention outputs for layers: %s", layers_to_record)
            for idx in layers_to_record:
                # self.pipeline.model.model.layers[idx].self_attn.register_forward_hook(get_attention_hook(idx))
                handle = self.pipeline.model.model.layers[idx].self_attn.register_forward_hook(
                    get_attention_output_hook(idx, self.attention_outputs)
                )
                self._attention_hook_handles.append(handle)


    @torch.inference_mode()
    def _run_inference(self):
        """
        Executes the inference process on the prepared dataset using the model pipeline.
        """

        self.df["predicted_answer"] = None  # type: ignore[index]

        if isinstance(self.press, DecodingPress):
            logger.info("DecodingPress detected, running inference for each context-question pair.")
            for index, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Running Inference"):
                context = row["context"]
                question = row["question"]
                answer_prefix = row["answer_prefix"]
                max_new_tokens = self.config.max_new_tokens or row["max_new_tokens"]
                self._current_attention_sample_id = f"sample_{index}"
                self._hook_layer_seen_in_call = {}
                output, total_s = self._timed_call(
                    lambda: self.pipeline(
                        context,
                        question=question,
                        answer_prefix=answer_prefix,
                        press=self.press,
                        max_new_tokens=max_new_tokens,
                        max_context_length=self.config.max_context_length,
                        # output_attentions=True,
                    )
                )
                answer = output["answer"]
                self.df.loc[index, "predicted_answer"] = answer  # type: ignore[union-attr]
                generated_tokens = self._count_generated_tokens(answer)
                self._record_generation_time(
                    call_id=f"sample_{index}",
                    generation_s=total_s,
                    generated_tokens=generated_tokens,
                    num_answers=1,
                )
                torch.cuda.empty_cache()  # Clear CUDA cache to free up memory
            self._current_attention_sample_id = None

        else:
            df_context_grouped = self.df.groupby("context")  # type: ignore[union-attr]
            assert all(
                df_context_grouped["answer_prefix"].nunique() == 1
            ), "Inconsistent 'answer_prefix' within the same context group detected."

            logger.info("Starting inference...")
            for context, df_group in tqdm(
                df_context_grouped, total=self.df["context"].nunique(), desc="Running Inference"
            ):  # type: ignore[union-attr]
                questions = df_group["question"].to_list()
                # Use max_new_tokens from config, or fallback to dataset's default for the task
                max_new_tokens = self.config.max_new_tokens or df_group["max_new_tokens"].iloc[0]
                answer_prefix = df_group["answer_prefix"].iloc[0]
                self._current_attention_sample_id = f"context_group_{df_group.index.min()}"
                self._hook_layer_seen_in_call = {}

                output, total_s = self._timed_call(
                    lambda: self.pipeline(  # type: ignore[misc]
                        context,
                        questions=questions,
                        answer_prefix=answer_prefix,
                        press=self.press,
                        max_new_tokens=max_new_tokens,
                        max_context_length=self.config.max_context_length,
                        # output_attentions=True,
                    )
                )
                self.df.loc[df_group.index, "predicted_answer"] = output["answers"]  # type: ignore[union-attr]
                # Store the actual compression ratio used (if the press has one)
                self.df.loc[df_group.index, "compression_ratio"] = (
                    self.press.compression_ratio if self.press is not None else 0.0  # type: ignore[attr-defined]
                )  # type: ignore[union-attr, attr-defined]
                generated_tokens = sum(self._count_generated_tokens(answer) for answer in output["answers"])
                self._record_generation_time(
                    call_id=f"context_group_{df_group.index.min()}",
                    generation_s=total_s,
                    generated_tokens=generated_tokens,
                    num_answers=len(output["answers"]),
                )
                torch.cuda.empty_cache()  # Clear CUDA cache to free up memory
            self._current_attention_sample_id = None

        logger.info("Inference completed.")

    def _save_attention_output_metadata(self, save_filename: Path):
        """Saves attention output metadata records to a CSV file."""
        if not self.attention_output_records:
            logger.info("No attention output metadata recorded; skipping attention metadata CSV export.")
            return

        pd.DataFrame(self.attention_output_records).to_csv(str(save_filename), index=False)
        logger.info(f"Attention output metadata saved to {save_filename}")

    def _save_latency_measurements(self, results_dir: Path):
        """Saves TTFT/ITL per-sample data and aggregate metrics to separate files."""
        if not self.latency_rows:
            return

        latency_df = pd.DataFrame(self.latency_rows)

        ttft_samples_filename = results_dir / "ttft_samples.csv"
        itl_samples_filename = results_dir / "itl_samples.csv"
        ttft_metrics_filename = results_dir / "ttft_metrics.json"
        itl_metrics_filename = results_dir / "itl_metrics.json"

        latency_df[["sample_id", "ttft_ms", "generated_tokens", "total_generation_ms"]].to_csv(
            str(ttft_samples_filename), index=False
        )
        latency_df[["sample_id", "itl_ms", "generated_tokens"]].to_csv(str(itl_samples_filename), index=False)

        ttft = latency_df["ttft_ms"].dropna()
        itl = latency_df["itl_ms"].dropna()

        ttft_metrics = {
            "count": int(ttft.shape[0]),
            "mean_ms": float(ttft.mean()) if len(ttft) else None,
            "p50_ms": float(ttft.quantile(0.50)) if len(ttft) else None,
            "p90_ms": float(ttft.quantile(0.90)) if len(ttft) else None,
            "p95_ms": float(ttft.quantile(0.95)) if len(ttft) else None,
        }
        itl_metrics = {
            "count": int(itl.shape[0]),
            "mean_ms": float(itl.mean()) if len(itl) else None,
            "p50_ms": float(itl.quantile(0.50)) if len(itl) else None,
            "p90_ms": float(itl.quantile(0.90)) if len(itl) else None,
            "p95_ms": float(itl.quantile(0.95)) if len(itl) else None,
        }

        with open(str(ttft_metrics_filename), "w") as f:
            json.dump(ttft_metrics, f, indent=4)

        with open(str(itl_metrics_filename), "w") as f:
            json.dump(itl_metrics, f, indent=4)

        logger.info(f"Saved TTFT samples to {ttft_samples_filename}")
        logger.info(f"Saved ITL samples to {itl_samples_filename}")
        logger.info(f"Saved TTFT metrics to {ttft_metrics_filename}")
        logger.info(f"Saved ITL metrics to {itl_metrics_filename}")

    def _save_generation_time_measurements(self, results_dir: Path):
        """Saves generation-time per-call data and aggregate metrics."""
        if not self.generation_time_rows:
            return

        generation_df = pd.DataFrame(self.generation_time_rows)

        samples_filename = results_dir / "generation_time_samples.csv"
        metrics_filename = results_dir / "generation_time_metrics.json"

        generation_df.to_csv(str(samples_filename), index=False)

        generation_ms = generation_df["generation_ms"].dropna()
        total_tokens = int(generation_df["generated_tokens"].sum())
        total_s = float(generation_df["generation_ms"].sum() / 1000.0)

        metrics = {
            "count": int(generation_ms.shape[0]),
            "mean_ms": float(generation_ms.mean()) if len(generation_ms) else None,
            "p50_ms": float(generation_ms.quantile(0.50)) if len(generation_ms) else None,
            "p90_ms": float(generation_ms.quantile(0.90)) if len(generation_ms) else None,
            "p95_ms": float(generation_ms.quantile(0.95)) if len(generation_ms) else None,
            "total_generated_tokens": total_tokens,
            "total_generation_s": total_s,
            "throughput_tokens_per_s": (total_tokens / total_s) if total_s > 0 else None,
        }

        with open(str(metrics_filename), "w") as f:
            json.dump(metrics, f, indent=4)

        logger.info(f"Saved generation-time samples to {samples_filename}")
        logger.info(f"Saved generation-time metrics to {metrics_filename}")

    def _save_results(self, save_filename: Path):
        """
        Saves the predicted answers and compression ratios to a CSV file.

        Parameters
        ----------
        save_filename : Path
            The full path including filename to save the CSV.
        """
        if save_filename.exists():
            logger.warning(f"Results CSV already exists at {save_filename}. Overwriting.")

        self.df[list(set(self.df.columns) - set(["context"]))].to_csv(
            str(save_filename), index=False
        )  # type: ignore[index]
        logger.info(f"Results saved to {save_filename}")

    def _calculate_and_save_metrics(self, save_filename: Path):
        """
        Calculates evaluation metrics and saves them to a JSON file.

        Parameters
        ----------
        save_filename : Path
            The base filename (e.g., CSV path) to derive the JSON path from.
        """
        dataset_name = self.config.dataset
        scorer = SCORER_REGISTRY[dataset_name]

        logger.info(f"Calculating metrics for dataset: {dataset_name}")
        metrics = scorer(self.df)  # type: ignore[call-arg]

        with open(str(save_filename), "w") as f:
            json.dump(metrics, f, indent=4)  # Pretty print JSON

        logger.info(f"Metrics saved to {save_filename}")
        logger.info(f"Metrics:\n{json.dumps(metrics, indent=2)}")

    def _save_resource_usage(self, resource_usage: Dict[str, Any], save_filename: Path):
        """Saves resource usage metrics (e.g., peak GPU memory) to a JSON file."""
        with open(str(save_filename), "w") as f:
            json.dump(resource_usage, f, indent=4)

        logger.info(f"Resource usage saved to {save_filename}")
        logger.info(f"Resource usage:\n{json.dumps(resource_usage, indent=2)}")

    def _save_gpu_utilization_samples(self, samples: list[Dict[str, Any]], save_filename: Path):
        """Saves sampled GPU utilization time series to a CSV file."""
        if not samples:
            logger.info("No GPU utilization samples recorded; skipping GPU utilization CSV export.")
            return

        pd.DataFrame(samples).to_csv(str(save_filename), index=False)
        logger.info(f"GPU utilization samples saved to {save_filename}")

    def run_evaluation(self):
        """
        Orchestrates the entire evaluation process.
        """
        logger.info("Starting evaluation run...")
        output_dir = self._setup_directories()

        results_dir = self.config.get_results_dir(output_dir)
        predictions_filename = results_dir / "predictions.csv"
        metrics_filename = results_dir / "metrics.json"
        resource_usage_filename = results_dir / "resource_usage.json"
        gpu_utilization_samples_filename = results_dir / "gpu_utilization_samples.csv"
        attention_output_metadata_filename = results_dir / "attention_output_metadata.csv"
        config_filename = results_dir / "config.yaml"

        if predictions_filename.exists() and metrics_filename.exists():
            logger.info(
                f"Evaluation files already exist at \n {predictions_filename} \n {metrics_filename}.\nSkipping..."
            )
            return

        gpu_memory_tracker = GPUMemoryTracker(sample_interval_seconds=self.config.gpu_sample_interval_seconds)
        gpu_memory_tracker.start()

        self._setup_press()
        try:
            self._setup_model_pipeline()
            self._load_and_prepare_dataset()

            self._run_inference()
            self._save_results(predictions_filename)
            self._calculate_and_save_metrics(metrics_filename)
            self._save_latency_measurements(results_dir)
            self._save_generation_time_measurements(results_dir)
            self._save_attention_output_metadata(attention_output_metadata_filename)
            self.config.save_config(config_filename)
        finally:
            resource_usage = gpu_memory_tracker.stop()
            gpu_utilization_samples = resource_usage.pop("gpu_utilization_samples", [])
            self._save_gpu_utilization_samples(gpu_utilization_samples, gpu_utilization_samples_filename)
            self._save_resource_usage(resource_usage, resource_usage_filename)
            for handle in self._attention_hook_handles:
                handle.remove()
            self._attention_hook_handles = []
            if self.config.record_attention_outputs:
                print("Saving attention outputs...")
                torch.save(self.attention_outputs, results_dir / "attention_outputs.pt")
        logger.info("Evaluation run completed successfully.")


# --- Command-Line Interface ---
class CliEntryPoint:
    """
    CLI entry point for building configuration and running the evaluation.

    This class provides a command-line interface for running KVPress evaluations.
    Configuration can be specified via:
    1. YAML config file (default: "./evaluate_config.yaml")
    2. Command-line arguments (highest priority)
    """

    def __call__(self, config_file: Optional[str] = "./evaluate_config.yaml", **cli_overrides):
        """
        Builds the configuration and runs the evaluation.

        Configuration is built by layering:
        1. Default values from EvaluationConfig
        2. Values from YAML config file
        3. Command-line arguments (highest priority)
        """
        # 1. Start with dataclass defaults.
        final_args = asdict(EvaluationConfig())

        # 2. Layer YAML values on top.
        yaml_config = _load_yaml_config(config_file)
        final_args.update(yaml_config)

        # 3. Layer CLI arguments on top (highest priority).
        # Filter out None values from CLI overrides
        cli_args = {k: v for k, v in cli_overrides.items() if v is not None}
        final_args.update(cli_args)

        # 4. Create and validate the final config object.
        try:
            config = EvaluationConfig(**final_args)
        except TypeError as e:
            # Provide a user-friendly error for bad arguments.
            print(f"Error: Invalid configuration argument provided. {e}", file=sys.stderr)
            sys.exit(1)

        runner = EvaluationRunner(config)
        runner.run_evaluation()


if __name__ == "__main__":
    Fire(CliEntryPoint)

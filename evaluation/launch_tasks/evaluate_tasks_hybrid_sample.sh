#!/usr/bin/env bash
set -euo pipefail

# Example hybrid setup:
# - first third of layers: CUR
# - middle third: Knorm
# - last third: Knorm
#
# You can pass 1, 3, or num_layers entries for each per-layer option.

dataset="longbench"
task="qasper"
model="meta-llama/Llama-3.2-3B"
device="cuda:0"
output_dir="/home/irina/data2/kvpress/results"
compression_ratio=0.6

# Required fallback press_name for current evaluate.py interface.
press_name="knorm"

# 3 entries => early/middle/late thirds.
per_layer_press_names='["cur","knorm","knorm"]'
per_layer_compression_ratios='[0.60,0.50,0.40]'

gpu_count=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$gpu_count" -lt 1 ]; then
  echo "No CUDA GPUs visible. Use --device cpu or fix CUDA setup."
  exit 1
fi

echo "Running hybrid per-layer evaluation on ${dataset}/${task} with model ${model}"
python evaluate.py \
  --dataset "$dataset" \
  --data_dir "$task" \
  --model "$model" \
  --device "$device" \
  --press_name "$press_name" \
  --per_layer_press_names "$per_layer_press_names" \
  --per_layer_compression_ratios "$per_layer_compression_ratios" \
  --output_dir "$output_dir" \
  --compression_ratio "$compression_ratio"

echo "Hybrid evaluation completed."

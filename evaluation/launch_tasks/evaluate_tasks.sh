dataset="longbench"
# dataset
# data_dir="narrativeqa"

# limit model context length in the default parameter

tasks=(
  2wikimqa narrativeqa qasper multifieldqa_en multifieldqa_zh hotpotqa musique
  dureader gov_report qmsum multi_news vcsum trec triviaqa samsum lsht
  passage_retrieval_en passage_count passage_retrieval_zh lcc repobench-p
)
# tasks=(
#   narrativeqa qasper multifieldqa_en multifieldqa_zh multifieldqa_zh hotpotqa musique
#   dureader gov_report qmsum multi_news vcsum trec triviaqa samsum lsht
#   passage_retrieval_en passage_count passage_retrieval_zh lcc repobench-p
# )
# tasks=(
#   qmsum multi_news vcsum trec triviaqa samsum lsht
#   passage_retrieval_en passage_count passage_retrieval_zh lcc repobench-p
# )
model="meta-llama/Llama-3.2-3B"
# model="meta-llama/Llama-3.1-8B" # 1.28K
# compression_ratios=(0.1 0.25 0.5)
compression_ratios=(0.8 0.0 0.1 0.2 0.4 0.6)
thresholds=(0.8 0.0 0.1 0.2 0.4 0.6)
compression_ratios=(0.2 0.4 0.6)
compression_ratios=(0.0)
# press_names=("tova" "expected_attention" "knorm" "streaming_llm" "snapkv" "qfilter")
# press_names=("qfilter" "tova" "expected_attention" "knorm" "streaming_llm" "snapkv")
# press_names=("qfilter" "tova")
# press_names=("expected_attention" "knorm" "streaming_llm" "snapkv")

# press_names=("random"  "lagkv" "keydiff" "compactor" "cur" "kvzap_linear" "kvzap_mlp" "kvzap_mlp_head" "kvzap_mlp_layer" "fastkvzip")
# "no_press"
press_names=("random" "lagkv" "keydiff" "compactor" "cur" "fastkvzip" "no_press")
press_names=("compactor")
press_names=("no_press")
# error: "kvzap_linear" "kvzap_mlp" "kvzap_mlp_head" "kvzap_mlp_layer" "observed_attention" "pyramidkv"
# "fastkvzip": https://huggingface.co/Jang-Hyun/Fast-KVzip/tree/main
# observed_attention: OOM
# 

# Per-layer experiment helpers.
# Set `run_per_layer=true` to compare a fixed ratio against a 3-stage layer-wise setup.
# The 3-stage list is interpreted as [early_layers, middle_layers, late_layers].
run_per_layer=false
per_layer_ratios='[0.50, 0.30, 0.10]'

set -euo pipefail

gpu_count=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$gpu_count" -lt 1 ]; then
  echo "No CUDA GPUs visible. Use --device cpu or fix CUDA setup."
  exit 1
fi

device="cuda:0"

for press in "${press_names[@]}"; do
  for task in "${tasks[@]}"; do
    for compression_ratio in "${compression_ratios[@]}"; do
      echo "Running press_name: $press with compression_ratio: $compression_ratio on $device for task: $task"
      python evaluate.py \
        --dataset "$dataset" \
        --data_dir "$task" \
        --model "$model" \
        --press_name "$press" \
        --compression_ratio "$compression_ratio" \
        --device "$device"

      # if [ "$run_per_layer" = true ]; then
      #   echo "Running per-layer variant for $press on $task with ratios $per_layer_ratios"
      #   python evaluate.py \
      #     --dataset "$dataset" \
      #     --data_dir "$task" \
      #     --model "$model" \
      #     --press_name "$press" \
      #     --compression_ratio "$compression_ratio" \
      #     --per_layer_compression_ratios "$per_layer_ratios" \
      #     --device "$device"
      # fi
    done
  done
done

# --threshold "$compression_ratio" \

# Wait for all background jobs to finish
wait
echo "All evaluations completed."

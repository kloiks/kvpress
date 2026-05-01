dataset="longbench"
# dataset
# data_dir="narrativeqa"

# limit model context length in the default parameter

tasks=(
  2wikimqa narrativeqa qasper multifieldqa_en multifieldqa_zh hotpotqa musique
  dureader gov_report qmsum multi_news vcsum trec triviaqa samsum lsht
  passage_retrieval_en passage_count passage_retrieval_zh lcc repobench-p
)
tasks=(
  narrativeqa qasper multifieldqa_en multifieldqa_zh multifieldqa_zh hotpotqa musique
  dureader gov_report qmsum multi_news vcsum trec triviaqa samsum lsht
  passage_retrieval_en passage_count passage_retrieval_zh lcc repobench-p
)
tasks=(
  lcc 2wikimqa trec multi_news qasper passage_retrieval_en
)
tasks=(
  lcc #trec multi_news qasper
)

model="meta-llama/Llama-3.2-3B"
compression_ratios=(0.0)


press_names=("cur" "streaming_llm"  "qfilter" "tova" "snapkv" "knorm"  "lagkv" "compactor") # "expected_attention"
# "expected_attention" AssertionError: per_layer_compression_ratios requires a ScorerPress, got AdaKVPress
# error: "kvzap_linear" "kvzap_mlp" "kvzap_mlp_head" "kvzap_mlp_layer" "fastkvzip" 

set -euo pipefail

gpu_count=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$gpu_count" -lt 1 ]; then
  echo "No CUDA GPUs visible. Use --device cpu or fix CUDA setup."
  exit 1
fi

device="cuda:0"
# "random" "lagkv" "keydiff" "compactor" "cur" "streaming_llm"  "qfilter"
press_names=( "tova" "snapkv" "knorm") # "expected_attention"
# Per-layer experiment helpers.
# Set `run_per_layer=true` to compare a fixed ratio against a 3-stage layer-wise setup.
# The 3-stage list is interpreted as [early_layers, middle_layers, late_layers].

run_per_layer=true
per_layer_ratios_list=(
  '[0.50, 0.30, 0.50]'
  '[0.30, 0.80, 0.30]'
  '[0.50, 0.30, 0.50]'
  '[0.80, 0.30, 0.80]'
  '[0.50, 0.80, 0.30]'
  '[0.80, 0.80, 0.30]'
  '[0.80, 0.30, 0.50]'
)
compression_ratio=0.0

for task in "${tasks[@]}"; do
  for press in "${press_names[@]}"; do
    for per_layer_ratios in "${per_layer_ratios_list[@]}"; do
      if [ "$run_per_layer" = true ]; then
        echo "Running per-layer variant for $press on $task with ratios $per_layer_ratios"
        python evaluate.py \
          --dataset "$dataset" \
          --data_dir "$task" \
          --model "$model" \
          --press_name "$press" \
          --compression_ratio "$compression_ratio" \
          --per_layer_compression_ratios "$per_layer_ratios" \
          --device "$device"
      fi
    done
  done
done

press_names=( "expected_attention" )

for press in "${press_names[@]}"; do
  for task in "${tasks[@]}"; do
    for per_layer_ratios in "${per_layer_ratios_list[@]}"; do
      if [ "$run_per_layer" = true ]; then
        echo "Running per-layer variant for $press on $task with ratios $per_layer_ratios"
        python evaluate.py \
          --dataset "$dataset" \
          --data_dir "$task" \
          --model "$model" \
          --press_name "$press" \
          --compression_ratio "$compression_ratio" \
          --per_layer_compression_ratios "$per_layer_ratios" \
          --device "$device"
      fi
    done
  done
done


wait
echo "All evaluations completed."

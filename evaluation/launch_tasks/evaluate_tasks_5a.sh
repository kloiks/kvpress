dataset="longbench"
tasks=( 2wikimqa trec )
model="meta-llama/Llama-3.2-3B"
# press_names=("knorm" "random" "compactor" "cur" "streaming_llm")
press_names=("tova" "qfilter" "lagkv" "expected_attention")
compression_ratios=(0.0)
run_per_layer=true
record_attention_outputs=false

per_layer_ratios_list=(
'[0.2, 0.8, 0.2]'
'[0.2, 0.8, 0.8]'
'[0.8, 0.2, 0.8]'
'[0.8, 0.2, 0.2]'
'[0.6, 0.2, 0.8]'
'[0.2, 0.6, 0.8]'
)

compression_ratio=0.0


set -euo pipefail

gpu_count=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$gpu_count" -lt 1 ]; then
  echo "No CUDA GPUs visible. Use --device cpu or fix CUDA setup."
  exit 1
fi

device="cuda:0"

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
          --record_attention_outputs "$record_attention_outputs" \
          --output_dir "/home/irina/data2/kvpress/results/results/mixed" \
          --device "$device"
      fi
    done
  done
done


# Wait for all background jobs to finish
wait
echo "All evaluations completed."

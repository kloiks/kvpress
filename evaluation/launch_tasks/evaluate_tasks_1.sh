dataset="longbench"

tasks=(
   qasper 2wikimqa # trec #lcc  
)
# tasks=(
#    qasper
# )
# gov_report  multi_news
model="meta-llama/Llama-3.2-3B"
# model="Qwen/Qwen3-1.7B"
# model="meta-llama/Llama-3.2-1B"

# press_names=("random" "expected_attention" "streaming_llm" "compactor" "qfilter" "tova") 
# "knorm"  "compactor"
press_names=("lagkv")
compression_ratios=(0.6)

# compression_ratios=(0.0) # (0.0 0.1 0.2 0.4 0.6 0.8) 
# press_names=("no_press") 
record_attention_outputs=false

set -euo pipefail

gpu_count=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$gpu_count" -lt 1 ]; then
  echo "No CUDA GPUs visible. Use --device cpu or fix CUDA setup."
  exit 1
fi

device="cuda:0"

# repeat 5 times 
for i in {1..3}; do
  echo "Starting evaluation run $i..."
  for task in "${tasks[@]}"; do
    for press in "${press_names[@]}"; do
      for compression_ratio in "${compression_ratios[@]}"; do
        echo "Running press_name: $press with compression_ratio: $compression_ratio on $device for task: $task"
        python evaluate.py \
          --dataset "$dataset" \
          --data_dir "$task" \
          --model "$model" \
          --press_name "$press" \
          --compression_ratio "$compression_ratio" \
          --record_attention_outputs "$record_attention_outputs" \
          --device "$device" \
          --output_dir "/home/irina/data2/kvpress/results"
          # --output_dir "../evaluation/attention" 
          
      done
    done
  done
done




wait
echo "All evaluations completed."

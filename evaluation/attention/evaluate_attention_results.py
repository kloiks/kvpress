"""
Script to compare attention_outputs.pt from each 'random' directory to the baseline (no_press) using cosine similarity.
Saves results to a CSV. Reads each matrix one by one to avoid memory issues.
"""
import os
import torch
import torch.nn.functional as F
import pandas as pd
from glob import glob

# Select device: use GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Set base directory
BASE_DIR = os.path.join(os.path.dirname(__file__), '../../evaluation/attention')

# Find baseline and random directories
baseline_dir = glob(os.path.join(BASE_DIR, 'longbench__2wikimqa__meta-llama--Llama-3.2-3B__no_press__0.00'))[0]
random_dirs = sorted(glob(os.path.join(BASE_DIR, 'longbench__2wikimqa__meta-llama--Llama-3.2-3B__random__*')))
random_dirs = sorted(glob(os.path.join(BASE_DIR, 'longbench__2wikimqa__meta-llama--Llama-3.2-3B__random__0.20')))
idx = 0

print(f'Baseline dir: {baseline_dir}')
print(f'Random dirs: {random_dirs}')
# Find all subdirs with attention_outputs.pt in random_dirs
random_attention_paths = []
for rdir in random_dirs: 
# for rdir in random_dirs[idx:idx+1]:  # Process one directory at a time
    # Check for direct file
    attn_path = os.path.join(rdir, 'attention_outputs.pt')
    if os.path.isfile(attn_path):
        random_attention_paths.append((rdir, attn_path))
    # Check for subdirectories (e.g., 1/, 2/, ...)
    for sub in os.listdir(rdir):
        sub_path = os.path.join(rdir, sub, 'attention_outputs.pt')
        if os.path.isfile(sub_path):
            random_attention_paths.append((os.path.join(rdir, sub), sub_path))

# Baseline attention_outputs.pt (assume only one file)
baseline_path = os.path.join(baseline_dir, 'attention_outputs.pt')
if not os.path.isfile(baseline_path):
    raise FileNotFoundError(f'Baseline not found: {baseline_path}')

print(f'Baseline: {baseline_path}')
print(f'Randoms: {[p for _, p in random_attention_paths]}')

# Function to compute cosine similarity for two lists of tensors
def compute_cosine_similarities(baseline_list, random_list):
    similarities = []
    for i, (b, r) in enumerate(zip(baseline_list, random_list)):
        # b, r: [1, seq_len, hidden_dim]
        min_len = min(b.shape[1], r.shape[1])
        b_trim = b[:, :min_len, :].to(device)
        r_trim = r[:, :min_len, :].to(device)
        # Remove batch dim
        b_trim = b_trim.squeeze(0)
        r_trim = r_trim.squeeze(0)
        sim = F.cosine_similarity(b_trim, r_trim, dim=-1)  # [seq_len]
        similarities.append(sim.mean().item())
        # Free up GPU memory
        del b_trim, r_trim, b, r, sim
        torch.cuda.empty_cache()
    return similarities

 # Load baseline (list of tensors) to CPU first, then move to device as needed
baseline = torch.load(baseline_path, map_location='cpu')
if isinstance(baseline, dict):
    print('Keys:', baseline.keys())

# Prepare results
results = []

for i, tmp in enumerate(random_attention_paths):
    rdir, rpath = tmp
    print(f'Processing: {rpath}')
    random_attn = torch.load(rpath, map_location='cpu')
    if isinstance(random_attn, dict):
        print('Keys:', random_attn.keys())

    for key in baseline.keys():
        if key not in random_attn:
            print(f'Warning: Key {key} not found in random attention from {rpath}')
            continue
        else:
            print(f'Processing key: {key}')
            # Compute similarities layer by layer (tensors moved to device in function)
            similarities = compute_cosine_similarities(baseline[key], random_attn[key])
            for layer_idx, sim in enumerate(similarities):
                results.append({
                    'random_dir': rdir,
                    'layer': layer_idx,
                    'key': key,
                    'mean_cosine_similarity': sim
                })
    del random_attn  # Free memory
    torch.cuda.empty_cache()

    # Save to CSV
    df = pd.DataFrame(results)
    out_csv = os.path.join(BASE_DIR, f'attention_cosine_similarity_results_{i}.csv')
    df.to_csv(out_csv, index=False)
    print(f'Results saved to {out_csv}')

# Save to CSV
df = pd.DataFrame(results)
out_csv = os.path.join(BASE_DIR, f'attention_cosine_similarity_results.csv')
df.to_csv(out_csv, index=False)
print(f'Results saved to {out_csv}')

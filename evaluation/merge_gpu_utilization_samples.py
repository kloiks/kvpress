#!/usr/bin/env python3
import os
import csv
import yaml

# Root directory to start search (current directory)
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = "/media/Data_2/irina/kvpress/results/results"
OUTPUT_FILE = os.path.join(ROOT_DIR, "gpu_utilization_samples_merged.csv")

def read_config(config_path):
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return {
            'model': config.get('model', ''),
            'task': config.get('data_dir', ''),
            'compressor': config.get('press_name', ''),
            'compression_ratio': config.get('compression_ratio', ''),
        }
    except Exception as e:
        return {'model': '', 'task': '', 'compressor': '', 'compression_ratio': ''}

# List to hold all rows
all_rows = []
header = None
combo_counter = {}

for dirpath, dirnames, filenames in os.walk(ROOT_DIR):
    for filename in filenames:
        if filename == "gpu_utilization_samples.csv":
            file_path = os.path.join(dirpath, filename)
            rel_dir = os.path.relpath(dirpath, ROOT_DIR)
            config_path = os.path.join(dirpath, "config.yaml")
            config_info = read_config(config_path) if os.path.exists(config_path) else {'model': '', 'task': '', 'compressor': '', 'compression_ratio': ''}
            combo_key = (
                config_info['model'],
                config_info['task'],
                config_info['compressor'],
                config_info['compression_ratio'],
                    )

            combo_counter.setdefault(combo_key, 0)
            combo_counter[combo_key] += 1
            combo_index = combo_counter[combo_key]
            if config_info['compressor'] == 'compactor' and config_info['task'] == '2wikimqa' and config_info['compression_ratio'] == 0.2:
                print(config_path, combo_index)
            with open(file_path, newline="") as f:
                reader = csv.reader(f)
                try:
                    file_header = next(reader)
                    # Add new columns if not already present
                    if header is None:
                        header = file_header + ["model", "task", "compressor", "compression_ratio", "source_dir", "combo_index"]
                        all_rows.append(header)
                    for row in reader:
                        all_rows.append(row + [
                            config_info['model'],
                            config_info['task'],
                            config_info['compressor'],
                            config_info['compression_ratio'],
                            rel_dir,
                            combo_index
                        ])
                except StopIteration:
                    print(f"Warning: {file_path} is empty. Skipping.")

# Write all rows to output file
with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(all_rows)

print(f"Merged {len(all_rows)-1} rows into {OUTPUT_FILE}")

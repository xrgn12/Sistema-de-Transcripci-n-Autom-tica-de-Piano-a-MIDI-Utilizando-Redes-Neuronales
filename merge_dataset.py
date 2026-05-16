import os
import shutil
import json
import pickle
import numpy as np
from tqdm import tqdm

# Configuration
BASE_DIR = r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre'
OUTPUT_DIR = os.path.join(BASE_DIR, 'combined_all_years')

YEAR_FOLDERS = [
    '2004_chunked(npy)', '2006_chunked(npy)', '2008_chunked(npy)', '2009_chunked(npy)', '2011_chunked(npy)',
    '2013_chunked(npy)', '2014_chunked(npy)', '2015_chunked(npy)', '2017_chunked(npy)', '2018_chunked(npy)'
]

print("MERGING ALL DATASETS")

for split in ['train', 'validation', 'test']:
    for subdir in ['spectrograms', 'pitch_labels', 'onset_labels', 'metadata']:
        os.makedirs(os.path.join(OUTPUT_DIR, split, subdir), exist_ok=True)

def merge_split(split_name):
    print(f"MERGING {split_name.upper()}")

    all_metadata = []
    sample_counter = 0
    year_counts = {}

    for year_folder in YEAR_FOLDERS:
        year_path = os.path.join(BASE_DIR, year_folder, split_name)

        if not os.path.exists(year_path):
            continue

        metadata_file = os.path.join(year_path, 'metadata', 'metadata.json')
        if not os.path.exists(metadata_file):
            continue

        with open(metadata_file, 'r') as f:
            year_metadata = json.load(f)

        print(f"  {year_folder}: {len(year_metadata)} samples")
        year_counts[year_folder] = len(year_metadata)

        for meta in tqdm(year_metadata, desc=f"  Copying", leave=False):
            old_name = meta['sample_name']
            new_name = f"sample_{sample_counter:05d}"

            for file_type in ['spectrograms', 'pitch_labels', 'onset_labels']:
                old_file = os.path.join(year_path, file_type, f"{old_name}.npy")
                new_file = os.path.join(OUTPUT_DIR, split_name, file_type, f"{new_name}.npy")
                shutil.copy2(old_file, new_file)

            new_meta = meta.copy()
            new_meta['idx'] = sample_counter
            new_meta['sample_name'] = new_name
            new_meta['source_year'] = year_folder
            all_metadata.append(new_meta)

            sample_counter += 1

    json_path = os.path.join(OUTPUT_DIR, split_name, 'metadata', 'metadata.json')
    with open(json_path, 'w') as f:
        json.dump(all_metadata, f, indent=2)

    pickle_path = os.path.join(OUTPUT_DIR, split_name, 'metadata', 'metadata.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(all_metadata, f)

    config = {
        'sample_rate': 16000,
        'n_fft': 2048,
        'hop_length': 512,
        'n_mels': 229,
        'num_pitches': 88,
        'max_time_steps': 100,
        'min_midi_pitch': 21,
        'max_midi_pitch': 108,
        'num_samples': len(all_metadata),
        'source_years': YEAR_FOLDERS,
        'merged': True
    }

    config_path = os.path.join(OUTPUT_DIR, split_name, 'metadata', 'preprocessing_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    stats = {
        'total_samples': len(all_metadata),
        'samples_per_year': year_counts
    }

    stats_path = os.path.join(OUTPUT_DIR, split_name, 'metadata', 'summary_statistics.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"  Total: {len(all_metadata)} samples")
    return len(all_metadata)

train_count = merge_split('train')
val_count = merge_split('validation')
test_count = merge_split('test')

print("MERGE COMPLETE!")
print(f"Train:      {train_count:,} samples")
print(f"Validation: {val_count:,} samples")
print(f"Test:       {test_count:,} samples")
print(f"TOTAL:      {train_count + val_count + test_count:,} samples")

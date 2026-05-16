import os
import numpy as np
import json
import pickle
from tqdm import tqdm
import gc

def consolidate_split(input_dir, output_dir, samples_per_batch=1000):
    print(f"CONSOLIDATING: {input_dir}")
    
    metadata_path = os.path.join(input_dir, 'metadata', 'metadata.json')
    print("Loading metadata...")
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    total_samples = len(metadata)
    num_batches_total = (total_samples + samples_per_batch - 1) // samples_per_batch
    
    print(f"Total samples: {total_samples:,}")
    print(f"Samples per batch: {samples_per_batch}")
    print(f"Total batches to create: {num_batches_total}")
    print(f"Estimated time: {num_batches_total * 0.1:.1f} minutes\n")
    
    batches_dir = os.path.join(output_dir, 'batches')
    os.makedirs(batches_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'metadata'), exist_ok=True)
    
    num_batches = 0
    batch_metadata = []
    
    pbar = tqdm(total=total_samples, desc="Processing", unit="samples")
    
    for batch_start in range(0, total_samples, samples_per_batch):
        batch_end = min(batch_start + samples_per_batch, total_samples)
        batch_size = batch_end - batch_start
        
        spectrograms_batch = None
        pitch_labels_batch = None
        onset_labels_batch = None
        
        for i in range(batch_start, batch_end):
            sample_name = metadata[i]['sample_name']
            
            spec = np.load(os.path.join(input_dir, 'spectrograms', f"{sample_name}.npy"))
            pitch = np.load(os.path.join(input_dir, 'pitch_labels', f"{sample_name}.npy"))
            onset = np.load(os.path.join(input_dir, 'onset_labels', f"{sample_name}.npy"))
            
            if spectrograms_batch is None:
                spectrograms_batch = np.zeros((batch_size, *spec.shape), dtype=np.float32)
                pitch_labels_batch = np.zeros((batch_size, *pitch.shape), dtype=np.float32)
                onset_labels_batch = np.zeros((batch_size, *onset.shape), dtype=np.float32)
            
            local_idx = i - batch_start
            spectrograms_batch[local_idx] = spec
            pitch_labels_batch[local_idx] = pitch
            onset_labels_batch[local_idx] = onset
            
            pbar.update(1)
        
        batch_filename = f"batch_{num_batches:05d}.npz"
        batch_path = os.path.join(batches_dir, batch_filename)
        
        np.savez_compressed(
            batch_path,
            spectrograms=spectrograms_batch,
            pitch_labels=pitch_labels_batch,
            onset_labels=onset_labels_batch
        )
        
        batch_info = {
            'batch_id': num_batches,
            'batch_filename': batch_filename,
            'batch_size': batch_size,
            'start_idx': batch_start,
            'end_idx': batch_end
        }
        batch_metadata.append(batch_info)
        num_batches += 1
        
        del spectrograms_batch, pitch_labels_batch, onset_labels_batch
        gc.collect()
    
    pbar.close()
    
    metadata_output = {
        'total_samples': total_samples,
        'num_batches': num_batches,
        'samples_per_batch': samples_per_batch,
        'batches': batch_metadata
    }
    
    print("\nSaving metadata...")
    json_path = os.path.join(output_dir, 'metadata', 'batch_metadata.json')
    with open(json_path, 'w') as f:
        json.dump(metadata_output, f, indent=2)
    
    pickle_path = os.path.join(output_dir, 'metadata', 'batch_metadata.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(metadata_output, f)
    
    import shutil
    config_src = os.path.join(input_dir, 'metadata', 'preprocessing_config.json')
    config_dst = os.path.join(output_dir, 'metadata', 'preprocessing_config.json')
    if os.path.exists(config_src):
        shutil.copy2(config_src, config_dst)
    
    print(f"\n Consolidation complete!")
    print(f"   Created {num_batches} batch files")
    print(f"   Saved to: {batches_dir}\n")
    
    return num_batches

if __name__ == '__main__':
    import time
    
    BASE_DIR = r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre'
    
    total_start = time.time()
    
    for split in ['train', 'validation', 'test']:
        print(f"PROCESSING: {split.upper()}")
        
        input_dir = os.path.join(BASE_DIR, 'combined_all_years', split)
        output_dir = os.path.join(BASE_DIR, 'combined_all_years_consolidated', split)
        
        if os.path.exists(input_dir):
            split_start = time.time()
            
            num_batches = consolidate_split(
                input_dir=input_dir,
                output_dir=output_dir,
                samples_per_batch=1000
            )
            
            split_time = time.time() - split_start
            print(f" {split.upper()} completed in {split_time / 60:.1f} minutes")
        else:
            print(f" ERROR: Directory not found!")
            print(f"   Looking for: {input_dir}")
            print(f"   Make sure 'combined_all_years_chunked' exists!")
    
    total_time = time.time() - total_start
    
    print("CONSOLIDATION COMPLETE!")
    print(f"Total time: {total_time / 3600:.1f} hours")
    print(f"\nOutput location:")
    print(f"  {os.path.join(BASE_DIR, 'combined_all_years_consolidated')}")
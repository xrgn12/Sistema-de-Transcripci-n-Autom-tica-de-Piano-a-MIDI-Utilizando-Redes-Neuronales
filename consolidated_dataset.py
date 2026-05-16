import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pickle
import json
import random
import scipy.ndimage

class AdvancedAugmentation:
    def __init__(self, 
                 pitch_shift_range=(-2, 2),
                 time_stretch_range=(0.95, 1.05),
                 spec_augment_prob=0.5,
                 noise_std=0.01):

        self.pitch_shift_range = pitch_shift_range
        self.time_stretch_range = time_stretch_range
        self.spec_augment_prob = spec_augment_prob
        self.noise_std = noise_std
    
    def pitch_shift(self, spectrogram, pitch_labels, onset_labels, n_steps):
        if n_steps == 0:
            return spectrogram, pitch_labels, onset_labels
        
        shift_amount = n_steps * 3
        
        shifted_spec = np.zeros_like(spectrogram)
        for c in range(spectrogram.shape[0]):
            shifted_spec[c] = scipy.ndimage.shift(
                spectrogram[c], 
                shift=(shift_amount, 0), 
                mode='constant',
                cval=spectrogram.min()
            )
        
        num_pitches = pitch_labels.shape[1]
        shifted_pitch = np.zeros_like(pitch_labels)
        shifted_onset = np.zeros_like(onset_labels)
        
        if n_steps > 0:
            if n_steps < num_pitches:
                shifted_pitch[:, n_steps:] = pitch_labels[:, :-n_steps]
                shifted_onset[:, n_steps:] = onset_labels[:, :-n_steps]
        else:
            n_steps = abs(n_steps)
            if n_steps < num_pitches:
                shifted_pitch[:, :-n_steps] = pitch_labels[:, n_steps:]
                shifted_onset[:, :-n_steps] = onset_labels[:, n_steps:]
        
        return shifted_spec, shifted_pitch, shifted_onset
    
    def time_stretch(self, spectrogram, pitch_labels, onset_labels, factor):
        if abs(factor - 1.0) < 0.01:
            return spectrogram, pitch_labels, onset_labels
        
        time_steps = spectrogram.shape[2]
        new_time_steps = int(time_steps * factor)
        
        stretched_spec = np.zeros((spectrogram.shape[0], spectrogram.shape[1], new_time_steps))
        for c in range(spectrogram.shape[0]):
            for f in range(spectrogram.shape[1]):
                stretched_spec[c, f, :] = np.interp(
                    np.linspace(0, time_steps - 1, new_time_steps),
                    np.arange(time_steps),
                    spectrogram[c, f, :]
                )
        
        stretched_pitch = np.zeros((new_time_steps, pitch_labels.shape[1]))
        stretched_onset = np.zeros((new_time_steps, onset_labels.shape[1]))
        
        for p in range(pitch_labels.shape[1]):
            indices = np.round(np.linspace(0, time_steps - 1, new_time_steps)).astype(int)
            stretched_pitch[:, p] = pitch_labels[indices, p]
            stretched_onset[:, p] = onset_labels[indices, p]
        
        if new_time_steps > time_steps:
            stretched_spec = stretched_spec[:, :, :time_steps]
            stretched_pitch = stretched_pitch[:time_steps, :]
            stretched_onset = stretched_onset[:time_steps, :]
        else:
            pad_amount = time_steps - new_time_steps
            stretched_spec = np.pad(stretched_spec, ((0, 0), (0, 0), (0, pad_amount)), mode='constant')
            stretched_pitch = np.pad(stretched_pitch, ((0, pad_amount), (0, 0)), mode='constant')
            stretched_onset = np.pad(stretched_onset, ((0, pad_amount), (0, 0)), mode='constant')
        
        return stretched_spec, stretched_pitch, stretched_onset
    
    def spec_augment(self, spectrogram):
        spec = spectrogram.copy()
        
        if random.random() < self.spec_augment_prob:
            time_steps = spec.shape[2]
            mask_size = random.randint(1, min(20, time_steps // 10))
            mask_start = random.randint(0, time_steps - mask_size)
            spec[:, :, mask_start:mask_start + mask_size] = spec.min()
        
        if random.random() < self.spec_augment_prob:
            freq_bins = spec.shape[1]
            mask_size = random.randint(1, min(30, freq_bins // 10))
            mask_start = random.randint(0, freq_bins - mask_size)
            spec[:, mask_start:mask_start + mask_size, :] = spec.min()
        
        return spec
    
    def add_noise(self, spectrogram):
        if random.random() < 0.5:
            noise = np.random.normal(0, self.noise_std, spectrogram.shape).astype(np.float32)
            return spectrogram + noise
        return spectrogram
    
    def apply(self, spectrogram, pitch_labels, onset_labels):
        if random.random() < 0.5:
            n_steps = random.randint(*self.pitch_shift_range)
            spectrogram, pitch_labels, onset_labels = self.pitch_shift(
                spectrogram, pitch_labels, onset_labels, n_steps
            )
        
        if random.random() < 0.3:
            factor = random.uniform(*self.time_stretch_range)
            spectrogram, pitch_labels, onset_labels = self.time_stretch(
                spectrogram, pitch_labels, onset_labels, factor
            )
        
        spectrogram = self.spec_augment(spectrogram)
        spectrogram = self.add_noise(spectrogram)
        return spectrogram, pitch_labels, onset_labels


class ConsolidatedAMTDataset(Dataset):
    def __init__(self, 
                 base_dir,
                 split='train',
                 augment=False,
                 augmentation_config=None,
                 normalize=True):

        self.base_dir = base_dir
        self.split = split
        self.augment = augment and (split == 'train')
        self.normalize = normalize
        
        split_dir = os.path.join(base_dir, split)
        self.batches_dir = os.path.join(split_dir, 'batches')
        metadata_path = os.path.join(split_dir, 'metadata', 'batch_metadata.pkl')
        
        print(f"Loading metadata from: {metadata_path}")
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        self.total_samples = self.metadata['total_samples']
        self.num_batches = self.metadata['num_batches']
        self.samples_per_batch = self.metadata['samples_per_batch']
        self._current_batch_id = None
        self._current_batch_data = None
        
        if self.augment:
            if augmentation_config is None:
                augmentation_config = {
                    'pitch_shift_range': (-2, 2),
                    'time_stretch_range': (0.95, 1.05),
                    'spec_augment_prob': 0.5,
                    'noise_std': 0.01
                }
            self.augmentation = AdvancedAugmentation(**augmentation_config)
        else:
            self.augmentation = None
        
        print(f"ConsolidatedAMTDataset initialized")
        print(f"   Split: {split.upper()}")
        print(f"   Base directory: {base_dir}")
        print(f"   Total samples: {self.total_samples:,}")
        print(f"   Number of batch files: {self.num_batches}")
        print(f"   Samples per batch file: {self.samples_per_batch}")
        print(f"   Augmentation: {'ON' if self.augment else 'OFF'}")
        if self.augment:
            print(f"      - Pitch shift: {augmentation_config['pitch_shift_range']} semitones")
            print(f"      - Time stretch: {augmentation_config['time_stretch_range']}")
            print(f"      - SpecAugment probability: {augmentation_config['spec_augment_prob']}")
            print(f"      - Noise std: {augmentation_config['noise_std']}")
        print(f"   Normalization: {'ON' if self.normalize else 'OFF'}")
        print(f"   Smart caching: ENABLED")
    
    def __len__(self):
        return self.total_samples
    
    def _load_batch(self, batch_id):
        if self._current_batch_id == batch_id and self._current_batch_data is not None:
            return self._current_batch_data
        
        batch_filename = f"batch_{batch_id:05d}.npz"
        batch_path = os.path.join(self.batches_dir, batch_filename)
        
        data = np.load(batch_path)
        batch_data = {
            'spectrograms': data['spectrograms'],
            'pitch_labels': data['pitch_labels'],
            'onset_labels': data['onset_labels']
        }
        
        self._current_batch_id = batch_id
        self._current_batch_data = batch_data
        
        return batch_data
    
    def __getitem__(self, idx):
        batch_id = idx // self.samples_per_batch
        local_idx = idx % self.samples_per_batch
        batch_data = self._load_batch(batch_id)
        spectrogram = batch_data['spectrograms'][local_idx].copy()
        pitch_labels = batch_data['pitch_labels'][local_idx].copy()
        onset_labels = batch_data['onset_labels'][local_idx].copy()
        
        if self.augment and self.augmentation is not None:
            spectrogram, pitch_labels, onset_labels = self.augmentation.apply(
                spectrogram, pitch_labels, onset_labels
            )
        
        if self.normalize:
            mean = spectrogram.mean()
            std = spectrogram.std() + 1e-8
            spectrogram = (spectrogram - mean) / std
        
        spectrogram = torch.from_numpy(spectrogram).float()
        pitch_labels = torch.from_numpy(pitch_labels).float()
        onset_labels = torch.from_numpy(onset_labels).float()
        
        return spectrogram, pitch_labels, onset_labels

def create_consolidated_dataloaders(base_dir,
                                   batch_size=32,
                                   num_workers=0,
                                   augmentation_config=None,
                                   **kwargs):
    print("CREATING DATALOADERS WITH ADVANCED AUGMENTATION")
    
    train_dataset = ConsolidatedAMTDataset(
        base_dir=base_dir,
        split='train',
        augment=True,
        augmentation_config=augmentation_config,
        normalize=True
    )
    print()
    
    val_dataset = ConsolidatedAMTDataset(
        base_dir=base_dir,
        split='validation',
        augment=False,
        normalize=True
    )
    print()
    
    test_dataset = ConsolidatedAMTDataset(
        base_dir=base_dir,
        split='test',
        augment=False,
        normalize=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=False
    )
    
    print(f"\nDataloaders created successfully!")
    print(f"   Training batches per epoch: {len(train_loader):,}")
    print(f"   Validation batches: {len(val_loader):,}")
    print(f"   Test batches: {len(test_loader):,}")
    print(f"   Batch size: {batch_size}")
    print(f"   Workers: {num_workers}")
    print("="*80 + "\n")
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    print("CONSOLIDATED DATASET WITH ADVANCED AUGMENTATION")

    base_dir = '/content/drive/MyDrive/maestro_dataset/combined_all_years_consolidated'
    
    train_loader, val_loader, test_loader = create_consolidated_dataloaders(
        base_dir=base_dir,
        batch_size=32,
        num_workers=0
    )
    
    print("EXAMPLE 2: Custom Augmentation")
    
    custom_augmentation = {
        'pitch_shift_range': (-3, 3),
        'time_stretch_range': (0.9, 1.1),
        'spec_augment_prob': 0.7,
        'noise_std': 0.02
    }
    
    train_loader_custom, _, _ = create_consolidated_dataloaders(
        base_dir=base_dir,
        batch_size=32,
        num_workers=0,
        augmentation_config=custom_augmentation
    )
    
    print("EXAMPLE 3: Testing Loading Speed")
    
    import time
    
    start = time.time()
    for i, (spectrograms, pitch_labels, onset_labels) in enumerate(train_loader):
        if i == 0:
            print(f"\nFirst batch loaded:")
            print(f"  Spectrograms: {spectrograms.shape}")
            print(f"  Pitch labels: {pitch_labels.shape}")
            print(f"  Onset labels: {onset_labels.shape}")
        if i >= 9:
            break
    
    elapsed = time.time() - start
    print(f"\nLoaded 10 batches in {elapsed:.2f} seconds")
    print(f"   Speed: {elapsed/10:.3f} seconds per batch")
    print(f"   Estimated epoch time: {(elapsed/10) * len(train_loader) / 60:.1f} minutes") 
    print("All examples completed successfully!")
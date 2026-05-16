import torch
from torch.utils.data import Dataset
import numpy as np
import os
import json
import pickle
import random
import scipy.ndimage

class AdvancedAugmentation:
    def __init__(self, 
                 pitch_shift_range=(-2, 2),
                 time_stretch_range=(0.9, 1.1),
                 spec_augment_prob=0.5,
                 mixup_alpha=0.2):

        self.pitch_shift_range = pitch_shift_range
        self.time_stretch_range = time_stretch_range
        self.spec_augment_prob = spec_augment_prob
        self.mixup_alpha = mixup_alpha
    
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
        
        # Stretch spectrogram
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
    
    def add_noise(self, spectrogram, noise_std=0.01):
        if random.random() < 0.5:
            noise = np.random.normal(0, noise_std, spectrogram.shape).astype(np.float32)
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

class EnhancedPreprocessedAMTDataset(Dataset):
    def __init__(self, 
                 base_dir='/content/drive/MyDrive/maestro_dataset/combined_all_years',
                 split='train',
                 use_augmentation=None,
                 augmentation_config=None,
                 normalize=True):
        assert split in ['train', 'validation', 'test'], \
            f"split must be 'train', 'validation', or 'test', got '{split}'"
        
        self.split = split
        self.normalize = normalize       
        self.preprocessed_dir = os.path.join(base_dir, split)

        if use_augmentation is None:
            self.use_augmentation = (split == 'train')
        else:
            self.use_augmentation = use_augmentation
        
        self.spectrograms_dir = os.path.join(self.preprocessed_dir, 'spectrograms')
        self.pitch_labels_dir = os.path.join(self.preprocessed_dir, 'pitch_labels')
        self.onset_labels_dir = os.path.join(self.preprocessed_dir, 'onset_labels')
        self.metadata_dir = os.path.join(self.preprocessed_dir, 'metadata')
        
        if not os.path.exists(self.preprocessed_dir):
            raise FileNotFoundError(
                f"Preprocessed directory not found: {self.preprocessed_dir}\n"
                f"Make sure you've run the preprocessing script for the '{split}' split."
            )
        
        metadata_path = os.path.join(self.metadata_dir, 'metadata.pkl')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            json_path = os.path.join(self.metadata_dir, 'metadata.json')
            with open(json_path, 'r') as f:
                self.metadata = json.load(f)
        
        config_path = os.path.join(self.metadata_dir, 'preprocessing_config.json')
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        if self.use_augmentation:
            if augmentation_config is None:
                augmentation_config = {
                    'pitch_shift_range': (-2, 2),
                    'time_stretch_range': (0.95, 1.05),
                    'spec_augment_prob': 0.5,
                    'mixup_alpha': 0.0  # Disable mixup for now
                }
            self.augmentation = AdvancedAugmentation(**augmentation_config)
        else:
            self.augmentation = None
        
        print(f" EnhancedPreprocessedAMTDataset initialized")
        print(f"   Split: {split.upper()}")
        print(f"   Base directory: {base_dir}")
        print(f"   Preprocessed directory: {self.preprocessed_dir}")
        print(f"   Number of samples: {len(self.metadata)}")
        print(f"   Augmentation: {'ON' if self.use_augmentation else 'OFF'}")
        print(f"   Normalization: {'ON' if normalize else 'OFF'}")
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        sample_meta = self.metadata[idx]
        sample_name = sample_meta['sample_name']
        spectrogram = np.load(os.path.join(self.spectrograms_dir, f"{sample_name}.npy"))
        pitch_labels = np.load(os.path.join(self.pitch_labels_dir, f"{sample_name}.npy"))
        onset_labels = np.load(os.path.join(self.onset_labels_dir, f"{sample_name}.npy"))
        
        if self.use_augmentation and self.augmentation is not None:
            spectrogram, pitch_labels, onset_labels = self.augmentation.apply(
                spectrogram, pitch_labels, onset_labels
            )
        
        if self.normalize:
            mean = spectrogram.mean()
            std = spectrogram.std() + 1e-8
            spectrogram = (spectrogram - mean) / std
        
        spectrogram_tensor = torch.from_numpy(spectrogram).float()
        pitch_labels_tensor = torch.from_numpy(pitch_labels).float()
        onset_labels_tensor = torch.from_numpy(onset_labels).float()
        
        return spectrogram_tensor, pitch_labels_tensor, onset_labels_tensor
    
    def get_sample_info(self, idx):
        return self.metadata[idx]
    
    def get_statistics(self):
        stats_path = os.path.join(self.metadata_dir, 'summary_statistics.json')
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                return json.load(f)
        return None


# For backward compatibility, create an alias
PreprocessedAMTDataset = EnhancedPreprocessedAMTDataset

def create_dataloaders(base_dir='/content/drive/MyDrive/maestro_dataset/combined_all_years',
                       batch_size=16,
                       num_workers=2,
                       augmentation_config=None):

    from torch.utils.data import DataLoader
    print("CREATING DATASETS")
    
    train_dataset = EnhancedPreprocessedAMTDataset(
        base_dir=base_dir,
        split='train',
        use_augmentation=True,
        augmentation_config=augmentation_config,
        normalize=True
    )   
    print()
    
    val_dataset = EnhancedPreprocessedAMTDataset(
        base_dir=base_dir,
        split='validation',
        use_augmentation=False,
        normalize=True
    )
    print()
    
    test_dataset = EnhancedPreprocessedAMTDataset(
        base_dir=base_dir,
        split='test',
        use_augmentation=False,
        normalize=True
    )

    print("CREATING DATALOADERS")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f" Train loader: {len(train_loader)} batches ({len(train_dataset)} samples)")
    print(f" Validation loader: {len(val_loader)} batches ({len(val_dataset)} samples)")
    print(f" Test loader: {len(test_loader)} batches ({len(test_dataset)} samples)")
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    
    print("EXAMPLE 1: Creating individual datasets")
    
    train_dataset = EnhancedPreprocessedAMTDataset(
        base_dir='/content/drive/MyDrive/maestro_dataset/2018(npy)',
        split='train',
        normalize=True
    )
    
    val_dataset = EnhancedPreprocessedAMTDataset(
        base_dir='/content/drive/MyDrive/maestro_dataset/2018(npy)',
        split='validation',
        normalize=True
    )

    test_dataset = EnhancedPreprocessedAMTDataset(
        base_dir='/content/drive/MyDrive/maestro_dataset/2018(npy)',
        split='test',
        normalize=True
    )
    
    print("EXAMPLE 2: Creating all dataloaders at once")
    
    train_loader, val_loader, test_loader = create_dataloaders(
        base_dir='/content/drive/MyDrive/maestro_dataset/combined_all_years',
        batch_size=16,
        num_workers=2,
        augmentation_config={
            'pitch_shift_range': (-2, 2),
            'time_stretch_range': (0.95, 1.05),
            'spec_augment_prob': 0.5,
            'mixup_alpha': 0.0
        }
    )

    print("EXAMPLE 3: Testing sample loading")
    
    train_spec, train_pitch, train_onset = train_dataset[0]
    val_spec, val_pitch, val_onset = val_dataset[0]
    test_spec, test_pitch, test_onset = test_dataset[0]
    
    print("Training sample:")
    print(f"  Spectrogram shape: {train_spec.shape}")
    print(f"  Pitch labels shape: {train_pitch.shape}")
    print(f"  Onset labels shape: {train_onset.shape}")
    print(f"  Spectrogram range: [{train_spec.min():.2f}, {train_spec.max():.2f}]")
    
    print("\nValidation sample:")
    print(f"  Spectrogram shape: {val_spec.shape}")
    print(f"  Pitch labels shape: {val_pitch.shape}")
    print(f"  Onset labels shape: {val_onset.shape}")
    
    print("\nTest sample:")
    print(f"  Spectrogram shape: {test_spec.shape}")
    print(f"  Pitch labels shape: {test_pitch.shape}")
    print(f"  Onset labels shape: {test_onset.shape}")
    print("EXAMPLE 4: Dataset statistics")
    
    train_stats = train_dataset.get_statistics()
    if train_stats:
        print("Training dataset statistics:")
        for key, value in train_stats.items():
            print(f"  {key}: {value}")

print("enhanced_dataset_multi_split.py loaded successfully!")
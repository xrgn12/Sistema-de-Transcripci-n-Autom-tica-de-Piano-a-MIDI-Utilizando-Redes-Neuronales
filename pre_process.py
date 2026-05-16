import os
import pandas as pd
import numpy as np
import librosa
import pretty_midi
from tqdm import tqdm
import json
import pickle

YEAR = '2004'  # Set year: 2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018

print(f"STEP 1: IMPORTING DATA FOR YEAR {YEAR}")

# Paths
base_dir = rf'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre\{YEAR}'
csv_path = r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre\maestro-v3.0.0.csv'

print(f"\nLoading CSV from: {csv_path}")
try:
    df = pd.read_csv(csv_path)
    print(f"CSV loaded successfully with {len(df)} entries")
except FileNotFoundError:
    print(f"ERROR: CSV file not found at {csv_path}")
    exit()

csv_audio_files = set(df['audio_filename'].values)
csv_midi_files = set(df['midi_filename'].values)


# Find all .wav and .midi files
print(f"\nSearching for .wav and .midi files in: {base_dir}")
filesystem_wav_files = []
filesystem_midi_files = []

for root, _, files in os.walk(base_dir):
    for filename in files:
        full_path = os.path.join(root, filename)
        relative_path = os.path.relpath(
            full_path,
            r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre'
        ).replace(os.sep, '/')

        if filename.endswith('.wav'):
            filesystem_wav_files.append(relative_path)
        elif filename.endswith('.midi'):
            filesystem_midi_files.append(relative_path)

print(f"Found {len(filesystem_wav_files)} .wav files")
print(f"Found {len(filesystem_midi_files)} .midi files")

# Initialize containers
train_pairs = []
validation_pairs = []
test_pairs = []
files_not_in_csv = []

# Process each wav file
for wav_relative in filesystem_wav_files:
    if wav_relative in csv_audio_files:
        row = df[df['audio_filename'] == wav_relative].iloc[0]
        split = row['split']
        midi_relative = row['midi_filename']

        wav_path = os.path.join(r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre', wav_relative)
        midi_path = os.path.join(r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre', midi_relative)

        if os.path.exists(midi_path):
            if split == 'train':
                train_pairs.append((wav_path, midi_path))
            elif split == 'validation':
                validation_pairs.append((wav_path, midi_path))
            elif split == 'test':
                test_pairs.append((wav_path, midi_path))
    else:
        files_not_in_csv.append(wav_relative)

# Print statistics
print("\n" + "="*60)
print("IMPORT RESULTS")
print("="*60)
print(f"Training pairs:   {len(train_pairs)}")
print(f"Validation pairs: {len(validation_pairs)}")
print(f"Test pairs:       {len(test_pairs)}")
print(f"Total pairs:      {len(train_pairs) + len(validation_pairs) + len(test_pairs)}")
print("="*60)

class ChunkedOfflinePreprocessor:
    def __init__(self, file_pairs, output_dir, sample_rate=16000, n_fft=2048,
                 hop_length=512, n_mels=229, num_pitches=88, chunk_size=100,
                 chunk_hop=50, min_midi_pitch=21, max_midi_pitch=108):

        self.file_pairs = file_pairs
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.num_pitches = num_pitches
        self.chunk_size = chunk_size
        self.chunk_hop = chunk_hop
        self.min_midi_pitch = min_midi_pitch
        self.max_midi_pitch = max_midi_pitch
        self.time_per_chunk = (chunk_size * hop_length) / sample_rate

        # Create directories
        self.spectrograms_dir = os.path.join(output_dir, 'spectrograms')
        self.pitch_labels_dir = os.path.join(output_dir, 'pitch_labels')
        self.onset_labels_dir = os.path.join(output_dir, 'onset_labels')
        self.metadata_dir = os.path.join(output_dir, 'metadata')

        os.makedirs(self.spectrograms_dir, exist_ok=True)
        os.makedirs(self.pitch_labels_dir, exist_ok=True)
        os.makedirs(self.onset_labels_dir, exist_ok=True)
        os.makedirs(self.metadata_dir, exist_ok=True)

        print(f"Preprocessor initialized")
        print(f"   Output: {output_dir}")
        print(f"   Files: {len(file_pairs)}")
        print(f"   Chunk: {chunk_size} frames ({self.time_per_chunk:.2f}s)")

    def preprocess_single_file(self, file_idx, wav_path, midi_path, global_sample_counter):
        try:
            # Load audio
            audio, _ = librosa.load(wav_path, sr=self.sample_rate)
            audio_duration = len(audio) / self.sample_rate

            # Compute spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio, sr=self.sample_rate, n_fft=self.n_fft,
                hop_length=self.hop_length, n_mels=self.n_mels
            )
            log_mel = librosa.power_to_db(mel_spec, ref=np.max)
            spectrogram = log_mel[np.newaxis, :, :]
            total_frames = spectrogram.shape[2]

            # Load MIDI
            midi_data = pretty_midi.PrettyMIDI(midi_path)
            pitch_labels = np.zeros((total_frames, self.num_pitches), dtype=np.float32)
            onset_labels = np.zeros((total_frames, self.num_pitches), dtype=np.float32)
            time_per_frame = self.hop_length / self.sample_rate

            for instrument in midi_data.instruments:
                for note in instrument.notes:
                    start_frame = int(np.round(note.start / time_per_frame))
                    end_frame = int(np.round(note.end / time_per_frame))
                    start_frame = min(max(0, start_frame), total_frames - 1)
                    end_frame = min(max(0, end_frame), total_frames - 1)
                    pitch_idx = note.pitch - self.min_midi_pitch

                    if 0 <= pitch_idx < self.num_pitches:
                        if start_frame <= end_frame:
                            pitch_labels[start_frame:end_frame + 1, pitch_idx] = 1.0
                        onset_labels[start_frame, pitch_idx] = 1.0

            # Create chunks
            chunks_metadata = []
            num_chunks = 0

            for start_frame in range(0, total_frames - self.chunk_size + 1, self.chunk_hop):
                end_frame = start_frame + self.chunk_size

                spec_chunk = spectrogram[:, :, start_frame:end_frame]
                pitch_chunk = pitch_labels[start_frame:end_frame, :]
                onset_chunk = onset_labels[start_frame:end_frame, :]

                sample_name = f"sample_{global_sample_counter:06d}"

                np.save(os.path.join(self.spectrograms_dir, f"{sample_name}.npy"), spec_chunk)
                np.save(os.path.join(self.pitch_labels_dir, f"{sample_name}.npy"), pitch_chunk)
                np.save(os.path.join(self.onset_labels_dir, f"{sample_name}.npy"), onset_chunk)

                metadata = {
                    'idx': global_sample_counter,
                    'sample_name': sample_name,
                    'source_file_idx': file_idx,
                    'wav_path': wav_path,
                    'chunk_start_frame': int(start_frame),
                    'chunk_start_time': float(start_frame * time_per_frame),
                    'spectrogram_shape': list(spec_chunk.shape)
                }

                chunks_metadata.append(metadata)
                global_sample_counter += 1
                num_chunks += 1

            return chunks_metadata, global_sample_counter

        except Exception as e:
            print(f"Error: {wav_path}: {e}")
            return [], global_sample_counter

    def preprocess_all(self):
        print(f"\n{'='*80}")
        print(f"Processing {len(self.file_pairs)} files...")
        print(f"{'='*80}\n")

        all_metadata = []
        global_sample_counter = 0
        successful = 0
        total_chunks = 0

        for file_idx, (wav_path, midi_path) in enumerate(tqdm(self.file_pairs, desc="Processing")):
            chunks_meta, global_sample_counter = self.preprocess_single_file(
                file_idx, wav_path, midi_path, global_sample_counter
            )

            if chunks_meta:
                all_metadata.extend(chunks_meta)
                successful += 1
                total_chunks += len(chunks_meta)

        # Save metadata
        json_path = os.path.join(self.metadata_dir, 'metadata.json')
        with open(json_path, 'w') as f:
            json.dump(all_metadata, f, indent=2)

        pickle_path = os.path.join(self.metadata_dir, 'metadata.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(all_metadata, f)

        config = {
            'sample_rate': self.sample_rate,
            'chunk_size': self.chunk_size,
            'chunk_hop': self.chunk_hop,
            'num_samples': len(all_metadata),
            'chunked': True
        }

        config_path = os.path.join(self.metadata_dir, 'preprocessing_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"\n{'='*80}")
        print(f"Processed {successful} files → {total_chunks} chunks")
        print(f"{'='*80}\n")

        return all_metadata

print("\n" + "="*80)
print(f"STEP 2: CHUNKED PREPROCESSING FOR YEAR {YEAR}")
print("="*80)

BASE_OUTPUT_DIR = rf'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre\{YEAR}_chunked(npy)'

splits = {
    'train': train_pairs,
    'validation': validation_pairs,
    'test': test_pairs
}

for split_name, file_pairs in splits.items():
    if len(file_pairs) == 0:
        print(f"\n Skipping {split_name} (no files)")
        continue

    print(f"PROCESSING: {split_name.upper()}")
    print(f"Files: {len(file_pairs)}")

    # Construct FULL absolute path
    split_output_dir = os.path.join(BASE_OUTPUT_DIR, split_name)

    # Verify path is correct
    print(f"Output directory: {split_output_dir}")

    if not split_output_dir.startswith(r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre'):
        print(f"ERROR: Invalid output path!")
        print(rf"   Expected to start with: C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre")
        print(f"   Got: {split_output_dir}")
        break

    # Create preprocessor
    preprocessor = ChunkedOfflinePreprocessor(
        file_pairs=file_pairs,
        output_dir=split_output_dir,
        sample_rate=16000,
        n_fft=2048,
        hop_length=512,
        n_mels=229,
        num_pitches=88,
        chunk_size=100,
        chunk_hop=50,
        min_midi_pitch=21,
        max_midi_pitch=108
    )

    # Verify directories
    print(f"   Spectrograms: {preprocessor.spectrograms_dir}")

    if not preprocessor.spectrograms_dir.startswith(r'C:\Users\rafae\Downloads\UACJ\Ingeneria\Pre'):
        print(f"ERROR: Preprocessor created wrong paths!")
        break

    # Process
    metadata = preprocessor.preprocess_all()
    print(f"{split_name}: Created {len(metadata)} chunks")

print("\n" + "="*80)
print("VERIFICATION")
print("="*80)

# Check folder structure
for split_name in ['train', 'validation', 'test']:
    split_dir = os.path.join(BASE_OUTPUT_DIR, split_name)

    if os.path.exists(split_dir):
        spec_dir = os.path.join(split_dir, 'spectrograms')
        if os.path.exists(spec_dir):
            num_files = len([f for f in os.listdir(spec_dir) if f.endswith('.npy')])
            print(f" {split_name:12s}: {num_files:,} samples at {split_dir}")
        else:
            print(f"  {split_name:12s}: No spectrograms folder")
    else:
        print(f" {split_name:12s}: Directory not found")

print(f" YEAR {YEAR} COMPLETE!")
print("="*80)
print(f"\nOutput location:")
print(f"  {BASE_OUTPUT_DIR}/")
print(f"  ├── train/")
print(f"  ├── validation/")
print(f"  └── test/")
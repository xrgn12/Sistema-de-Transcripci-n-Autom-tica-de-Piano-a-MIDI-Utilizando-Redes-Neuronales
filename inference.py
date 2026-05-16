import torch
import numpy as np
import librosa
import pretty_midi

MODEL_PATH = '/content/drive/MyDrive/maestro_dataset/checkpoints/best_model.pth'
AUDIO_PATH = '/content/drive/MyDrive/maestro_dataset/WAV_Pruebas/C_Major.wav'
OUTPUT_MIDI = 'transcription.midi'

SAMPLE_RATE = 16000
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 229
PITCH_THRESHOLD = 0.5
ONSET_THRESHOLD = 0.5
MIN_NOTE_DURATION = 0.05
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("LOADING MODEL")

from amt_model import create_medium_model

model = create_medium_model()

print(f"\nLoading weights from: {MODEL_PATH}")
state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

print(f"Model loaded and moved to {device}")
print("PREPROCESSING AUDIO")
print(f"\nLoading audio: {AUDIO_PATH}")
audio, _ = librosa.load(AUDIO_PATH, sr=SAMPLE_RATE)
duration = len(audio) / SAMPLE_RATE
print(f"  Duration: {duration:.2f} seconds")

mel_spec = librosa.feature.melspectrogram(
    y=audio,
    sr=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)

log_mel = librosa.power_to_db(mel_spec, ref=np.max)
mean = log_mel.mean()
std = log_mel.std() + 1e-8
log_mel = (log_mel - mean) / std
spectrogram = torch.from_numpy(log_mel[np.newaxis, np.newaxis, :, :]).float()
print(f"  Spectrogram shape: {spectrogram.shape}")
print("RUNNING MODEL")

chunk_size = 100
total_frames = spectrogram.shape[3]

all_pitch_probs = []
all_onset_probs = []

with torch.no_grad():
    for start in range(0, total_frames, chunk_size):
        end = min(start + chunk_size, total_frames)
        chunk = spectrogram[:, :, :, start:end]
        if chunk.shape[3] < chunk_size:
            pad_width = chunk_size - chunk.shape[3]
            chunk = torch.nn.functional.pad(chunk, (0, pad_width))
        chunk = chunk.to(device)
        pitch_logits, onset_logits = model(chunk)
        pitch_probs = torch.sigmoid(pitch_logits).cpu().numpy()[0]
        onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]
        valid_frames = end - start
        all_pitch_probs.append(pitch_probs[:valid_frames])
        all_onset_probs.append(onset_probs[:valid_frames])
        
        print(f"  Processed frames {start} to {end}")

pitch_probs_full = np.concatenate(all_pitch_probs, axis=0)
onset_probs_full = np.concatenate(all_onset_probs, axis=0)

print(f"\nPrediction complete!")
print(f"  Shape: {pitch_probs_full.shape}")
print("POST-PROCESSING TO MIDI")

pitch_binary = (pitch_probs_full > PITCH_THRESHOLD).astype(float)
onset_binary = (onset_probs_full > ONSET_THRESHOLD).astype(float)

time_per_frame = HOP_LENGTH / SAMPLE_RATE

midi_data = pretty_midi.PrettyMIDI()
piano = pretty_midi.Instrument(program=0)

notes_created = 0
for pitch_idx in range(88):  # 88 piano keys
    pitch_frames = pitch_binary[:, pitch_idx]
    onset_frames = onset_binary[:, pitch_idx]
    
    onset_positions = np.where(onset_frames > 0)[0]
    
    for onset_frame in onset_positions:
        offset_frame = onset_frame + 1
        
        while (offset_frame < len(pitch_frames) and 
               pitch_frames[offset_frame] > 0):
            offset_frame += 1
        
        start_time = onset_frame * time_per_frame
        end_time = offset_frame * time_per_frame
        duration = end_time - start_time
        
        if duration >= MIN_NOTE_DURATION:
            midi_pitch = pitch_idx + 21
            
            note = pretty_midi.Note(
                velocity=80,
                pitch=midi_pitch,
                start=start_time,
                end=end_time
            )
            piano.notes.append(note)
            notes_created += 1

midi_data.instruments.append(piano)

midi_data.write(OUTPUT_MIDI)

print(f"\nMIDI file created!")
print(f"  File: {OUTPUT_MIDI}")
print(f"  Total notes: {notes_created}")
print(f"  Duration: {duration:.2f} seconds")
print("TRANSCRIPTION COMPLETE!")
print(f"\nInput:  {AUDIO_PATH}")
print(f"Output: {OUTPUT_MIDI}")
print(f"Notes:  {notes_created}")
print("\nYou can now open the MIDI file in any music software!")
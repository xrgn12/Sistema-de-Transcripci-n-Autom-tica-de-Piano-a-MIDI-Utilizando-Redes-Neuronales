import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import torch
import numpy as np
import librosa
import pretty_midi
import os
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class PianoTranscriptionApp:
    def __init__(self, root, model_path):
        self.root = root
        self.root.title("Piano Transcription - Audio to MIDI")
        
        # Window Size
        window_width = 1300
        window_height = 840
        
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")
        self.root.resizable(True, True)
        
        style = ttk.Style()
        style.theme_use('clam')
        
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.SAMPLE_RATE = 16000
        self.N_FFT = 2048
        self.HOP_LENGTH = 512
        self.N_MELS = 229
        
        self.current_audio_path = None
        self.current_midi_path = None
        self.current_midi_data = None
        self.model = None
        self.is_processing = False
        
        self.create_widgets()
        
        self.load_model()
    
    def create_widgets(self):
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=70)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="Piano Transcription with Visualizer",
            font=('Arial', 20, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)

        main_container = tk.Frame(self.root, bg='#ecf0f1')
        main_container.pack(fill=tk.BOTH, expand=True)
        
        left_panel = tk.Frame(main_container, bg='#ecf0f1', width=420)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 5), pady=10)
        left_panel.pack_propagate(False)
        
        canvas = tk.Canvas(left_panel, bg='#ecf0f1', highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_panel, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#ecf0f1')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        file_frame = tk.LabelFrame(
            scrollable_frame,
            text="1. Select Audio File",
            font=('Arial', 11, 'bold'),
            bg='#ecf0f1',
            padx=10,
            pady=10
        )
        file_frame.pack(fill=tk.X, pady=(5, 10), padx=5)
        
        self.file_path_var = tk.StringVar(value="No file selected")
        
        file_label = tk.Label(
            file_frame,
            textvariable=self.file_path_var,
            font=('Arial', 9),
            bg='white',
            anchor='w',
            relief=tk.SUNKEN,
            padx=10,
            pady=5,
            wraplength=350
        )
        file_label.pack(fill=tk.X, pady=(0, 5))
        
        browse_btn = tk.Button(
            file_frame,
            text="Browse Audio File",
            command=self.browse_file,
            font=('Arial', 10, 'bold'),
            bg='#3498db',
            fg='white',
            cursor='hand2',
            padx=15,
            pady=5
        )
        browse_btn.pack()
        
        # Settings
        settings_frame = tk.LabelFrame(
            scrollable_frame,
            text="2. Transcription Settings",
            font=('Arial', 11, 'bold'),
            bg='#ecf0f1',
            padx=10,
            pady=10
        )
        settings_frame.pack(fill=tk.X, pady=(0, 10), padx=5)
        
        # Pitch threshold
        tk.Label(
            settings_frame,
            text="Pitch Threshold:",
            font=('Arial', 9, 'bold'),
            bg='#ecf0f1',
            anchor='w'
        ).pack(fill=tk.X)
        
        pitch_frame = tk.Frame(settings_frame, bg='#ecf0f1')
        pitch_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.pitch_threshold_var = tk.DoubleVar(value=0.5)
        pitch_scale = tk.Scale(
            pitch_frame,
            from_=0.1,
            to=0.9,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.pitch_threshold_var,
            bg='#ecf0f1',
            showvalue=False
        )
        pitch_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.pitch_value_label = tk.Label(
            pitch_frame,
            text="0.5",
            font=('Arial', 9, 'bold'),
            bg='#ecf0f1',
            width=4
        )
        self.pitch_value_label.pack(side=tk.LEFT, padx=5)
        
        self.pitch_threshold_var.trace('w', self.update_pitch_label)
        
        # Onset threshold
        tk.Label(
            settings_frame,
            text="Onset Threshold:",
            font=('Arial', 9, 'bold'),
            bg='#ecf0f1',
            anchor='w'
        ).pack(fill=tk.X)
        
        onset_frame = tk.Frame(settings_frame, bg='#ecf0f1')
        onset_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.onset_threshold_var = tk.DoubleVar(value=0.5)
        onset_scale = tk.Scale(
            onset_frame,
            from_=0.1,
            to=0.9,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.onset_threshold_var,
            bg='#ecf0f1',
            showvalue=False
        )
        onset_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.onset_value_label = tk.Label(
            onset_frame,
            text="0.5",
            font=('Arial', 9, 'bold'),
            bg='#ecf0f1',
            width=4
        )
        self.onset_value_label.pack(side=tk.LEFT, padx=5)
        
        self.onset_threshold_var.trace('w', self.update_onset_label)
        
        # Min note duration
        tk.Label(
            settings_frame,
            text="Min Note Duration (seconds):",
            font=('Arial', 9, 'bold'),
            bg='#ecf0f1',
            anchor='w'
        ).pack(fill=tk.X)
        
        duration_frame = tk.Frame(settings_frame, bg='#ecf0f1')
        duration_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.min_duration_var = tk.DoubleVar(value=0.05)
        duration_scale = tk.Scale(
            duration_frame,
            from_=0.01,
            to=0.20,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.min_duration_var,
            bg='#ecf0f1',
            showvalue=False
        )
        duration_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.duration_value_label = tk.Label(
            duration_frame,
            text="0.05",
            font=('Arial', 9, 'bold'),
            bg='#ecf0f1',
            width=4
        )
        self.duration_value_label.pack(side=tk.LEFT, padx=5)
        
        self.min_duration_var.trace('w', self.update_duration_label)
        
        # Transcribe button
        transcribe_frame = tk.Frame(scrollable_frame, bg='#ecf0f1')
        transcribe_frame.pack(fill=tk.X, pady=(0, 10), padx=5)
        
        self.transcribe_btn = tk.Button(
            transcribe_frame,
            text="Transcribe to MIDI",
            command=self.start_transcription,
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white',
            cursor='hand2',
            padx=15,
            pady=12
        )
        self.transcribe_btn.pack()
        
        # Progress Bar
        progress_frame = tk.LabelFrame(
            scrollable_frame,
            text="3. Progress",
            font=('Arial', 11, 'bold'),
            bg='#ecf0f1',
            padx=10,
            pady=10
        )
        progress_frame.pack(fill=tk.X, pady=(0, 10), padx=5)
        
        self.progress_var = tk.StringVar(value="Ready to transcribe")
        progress_label = tk.Label(
            progress_frame,
            textvariable=self.progress_var,
            font=('Arial', 9),
            bg='#ecf0f1',
            anchor='w'
        )
        progress_label.pack(fill=tk.X, pady=5)
        
        self.progress_bar = ttk.Progressbar(
            progress_frame,
            mode='indeterminate'
        )
        self.progress_bar.pack(fill=tk.X)
        
        #Results Box
        results_frame = tk.LabelFrame(
            scrollable_frame,
            text="4. Results",
            font=('Arial', 11, 'bold'),
            bg='#ecf0f1',
            padx=10,
            pady=10
        )
        results_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 10))
        
        self.results_text = tk.Text(
            results_frame,
            height=8,
            font=('Courier', 8),
            bg='white',
            relief=tk.SUNKEN,
            state=tk.DISABLED,
            wrap=tk.WORD
        )
        results_text_scroll = ttk.Scrollbar(results_frame, command=self.results_text.yview)
        self.results_text.config(yscrollcommand=results_text_scroll.set)
        
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        results_text_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Save button
        self.save_btn = tk.Button(
            scrollable_frame,
            text="Save MIDI File",
            command=self.save_midi,
            font=('Arial', 10, 'bold'),
            bg='#e74c3c',
            fg='white',
            cursor='hand2',
            state=tk.DISABLED,
            padx=20,
            pady=8
        )
        self.save_btn.pack(pady=(0, 15), padx=5)
        
        # Right Panel
        right_panel = tk.Frame(main_container, bg='white')
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 10), pady=10)
        
        visualizer_container = tk.Frame(right_panel, bg='white')
        visualizer_container.pack(fill=tk.BOTH, expand=True)
        
        visualizer_label = tk.Label(
            visualizer_container,
            text="MIDI Piano Roll Visualizer",
            font=('Arial', 14, 'bold'),
            bg='white',
            fg='#2c3e50'
        )
        visualizer_label.pack(pady=10)
        
        # Piano Roll
        self.fig = Figure(figsize=(10, 7), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#f8f9fa')
        self.fig.patch.set_facecolor('white')

        self.ax.text(0.5, 0.5, 'No transcription yet\n\nTranscribe audio to see piano roll',
                    ha='center', va='center', fontsize=14, color='gray',
                    transform=self.ax.transAxes)
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(21, 109)
        self.ax.set_xlabel('Time (seconds)', fontsize=10)
        self.ax.set_ylabel('MIDI Pitch', fontsize=10)
        self.ax.grid(True, alpha=0.3)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=visualizer_container)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Status Bar
        status_frame = tk.Frame(self.root, bg='#34495e', height=25)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)
        
        self.status_var = tk.StringVar(value="Ready")
        status_label = tk.Label(
            status_frame,
            textvariable=self.status_var,
            font=('Arial', 9),
            bg='#34495e',
            fg='white',
            anchor='w',
            padx=10
        )
        status_label.pack(fill=tk.BOTH)
    
    def update_pitch_label(self, *args):
        self.pitch_value_label.config(text=f"{self.pitch_threshold_var.get():.1f}")
    
    def update_onset_label(self, *args):
        self.onset_value_label.config(text=f"{self.onset_threshold_var.get():.1f}")
    
    def update_duration_label(self, *args):
        self.duration_value_label.config(text=f"{self.min_duration_var.get():.2f}")
    
    def load_model(self):
        try:
            self.status_var.set("Loading model...")
            self.root.update()
            
            import sys
            sys.path.append(os.path.dirname(self.model_path))
            from amt_model import create_medium_model
            
            self.model = create_medium_model()
            state_dict = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model = self.model.to(self.device)
            self.model.eval()
            
            device_name = "GPU" if self.device.type == 'cuda' else "CPU"
            self.status_var.set(f"Model loaded on {device_name}")
            
            self.append_results(f"Model loaded successfully on {device_name}\n")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{str(e)}")
            self.status_var.set("Model loading failed")
    
    def browse_file(self):
        filetypes = (
            ('Audio files', '*.wav *.mp3 *.flac'),
            ('All files', '*.*')
        )
        
        filename = filedialog.askopenfilename(
            title='Select audio file',
            filetypes=filetypes
        )
        
        if filename:
            self.current_audio_path = filename
            self.file_path_var.set(filename)
            self.status_var.set(f"Selected: {os.path.basename(filename)}")
            self.append_results(f"\nLoaded: {os.path.basename(filename)}\n")
    
    def start_transcription(self):
        if not self.current_audio_path:
            messagebox.showwarning("No File", "Please select an audio file first")
            return
        
        if self.is_processing:
            messagebox.showwarning("Busy", "Transcription already in progress")
            return
        
        thread = threading.Thread(target=self.transcribe)
        thread.daemon = True
        thread.start()
    
    def transcribe(self):
        try:
            self.is_processing = True
            self.transcribe_btn.config(state=tk.DISABLED, bg='#95a5a6')
            self.progress_bar.start(10)
            
            self.progress_var.set("Loading audio...")
            self.root.update()
            
            audio, _ = librosa.load(self.current_audio_path, sr=self.SAMPLE_RATE)
            duration = len(audio) / self.SAMPLE_RATE
            
            self.append_results(f"  Duration: {duration:.2f} seconds\n")
            
            # Compute spectrogram
            self.progress_var.set("Computing spectrogram...")
            self.root.update()
            
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.SAMPLE_RATE,
                n_fft=self.N_FFT,
                hop_length=self.HOP_LENGTH,
                n_mels=self.N_MELS
            )
            
            log_mel = librosa.power_to_db(mel_spec, ref=np.max)
            mean = log_mel.mean()
            std = log_mel.std() + 1e-8
            log_mel = (log_mel - mean) / std
            
            spectrogram = torch.from_numpy(log_mel[np.newaxis, np.newaxis, :, :]).float()
            
            self.progress_var.set("Running model...")
            self.root.update()
            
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
                    
                    chunk = chunk.to(self.device)
                    pitch_logits, onset_logits = self.model(chunk)
                    
                    pitch_probs = torch.sigmoid(pitch_logits).cpu().numpy()[0]
                    onset_probs = torch.sigmoid(onset_logits).cpu().numpy()[0]
                    
                    valid_frames = end - start
                    all_pitch_probs.append(pitch_probs[:valid_frames])
                    all_onset_probs.append(onset_probs[:valid_frames])
            
            pitch_probs_full = np.concatenate(all_pitch_probs, axis=0)
            onset_probs_full = np.concatenate(all_onset_probs, axis=0)
            
            self.progress_var.set("Creating MIDI...")
            self.root.update()
            
            pitch_threshold = self.pitch_threshold_var.get()
            onset_threshold = self.onset_threshold_var.get()
            min_duration = self.min_duration_var.get()
            
            pitch_binary = (pitch_probs_full > pitch_threshold).astype(float)
            onset_binary = (onset_probs_full > onset_threshold).astype(float)
            
            time_per_frame = self.HOP_LENGTH / self.SAMPLE_RATE
            
            midi_data = pretty_midi.PrettyMIDI()
            piano = pretty_midi.Instrument(program=0)
            
            notes_created = 0
            
            for pitch_idx in range(88):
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
                    dur = end_time - start_time
                    
                    if dur >= min_duration:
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
            
            temp_dir = os.path.dirname(self.current_audio_path)
            temp_filename = "temp_transcription.midi"
            self.current_midi_path = os.path.join(temp_dir, temp_filename)
            midi_data.write(self.current_midi_path)
            
            self.current_midi_data = midi_data
            
            self.progress_var.set("Generating visualization...")
            self.root.update()
            self.visualize_midi(midi_data)
            
            self.progress_var.set("Transcription complete!")
            self.append_results(f"\nTranscription complete!\n")
            self.append_results(f"  Notes detected: {notes_created}\n")
            self.append_results(f"  Duration: {duration:.2f} seconds\n")
            self.append_results(f"  Settings:\n")
            self.append_results(f"    - Pitch threshold: {pitch_threshold}\n")
            self.append_results(f"    - Onset threshold: {onset_threshold}\n")
            self.append_results(f"    - Min duration: {min_duration}s\n")
            
            self.save_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Complete! {notes_created} notes detected")
            
        except Exception as e:
            messagebox.showerror("Error", f"Transcription failed:\n{str(e)}")
            self.append_results(f"\n Error: {str(e)}\n")
            self.status_var.set("Transcription failed")
            
        finally:
            self.is_processing = False
            self.transcribe_btn.config(state=tk.NORMAL, bg='#27ae60')
            self.progress_bar.stop()
    
    def visualize_midi(self, midi_data):
        try:
            self.ax.clear()
            
            all_notes = []
            for instrument in midi_data.instruments:
                all_notes.extend(instrument.notes)
            
            if not all_notes:
                self.ax.text(0.5, 0.5, 'No notes detected',
                            ha='center', va='center', fontsize=14, color='red',
                            transform=self.ax.transAxes)
                self.canvas.draw()
                return

            all_notes.sort(key=lambda x: x.start)
            
            colors = plt.cm.viridis(np.linspace(0.2, 0.9, 88))
            
            for note in all_notes:
                pitch_idx = note.pitch - 21  # A0 = 21
                if 0 <= pitch_idx < 88:

                    self.ax.barh(
                        note.pitch,
                        note.end - note.start,
                        left=note.start,
                        height=0.8,
                        color=colors[pitch_idx],
                        edgecolor='black',
                        linewidth=0.5,
                        alpha=0.8
                    )
            
            self.ax.set_xlabel('Time (seconds)', fontsize=11, fontweight='bold')
            self.ax.set_ylabel('MIDI Pitch', fontsize=11, fontweight='bold')
            self.ax.set_title('Piano Roll Visualization', fontsize=13, fontweight='bold', pad=15)
            
            self.ax.set_ylim(21, 109)
            
            piano_c_notes = [21 + i*12 for i in range(8)]
            self.ax.set_yticks(piano_c_notes)
            self.ax.set_yticklabels([f'C{i}' for i in range(8)])
            
            max_time = max(note.end for note in all_notes)
            self.ax.set_xlim(0, max_time * 1.05)
            
            self.ax.grid(True, alpha=0.3, linestyle='--')
            self.ax.set_facecolor('#f8f9fa')
            
            self.fig.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"Visualization error: {e}")
            self.ax.text(0.5, 0.5, f'Visualization error:\n{str(e)}',
                        ha='center', va='center', fontsize=10, color='red',
                        transform=self.ax.transAxes)
            self.canvas.draw()
    
    def save_midi(self):
        if not self.current_midi_path:
            return
        
        filetypes = (('MIDI files', '*.midi *.mid'), ('All files', '*.*'))
        
        filename = filedialog.asksaveasfilename(
            title='Save MIDI file',
            defaultextension='.midi',
            filetypes=filetypes
        )
        
        if filename:
            import shutil
            shutil.copy2(self.current_midi_path, filename)
            self.append_results(f"\n Saved to: {filename}\n")
            self.status_var.set(f"Saved: {os.path.basename(filename)}")
            messagebox.showinfo("Success", f"MIDI file saved!\n{filename}")
    
    def append_results(self, text):
        self.results_text.config(state=tk.NORMAL)
        self.results_text.insert(tk.END, text)
        self.results_text.see(tk.END)
        self.results_text.config(state=tk.DISABLED)


def main():
    MODEL_PATH = r'C:\Users\rafae\Downloads\UACJ\Ingeneria\files\App\best_model.pth'

    if not os.path.exists(MODEL_PATH):
        print(f" Model not found at: {MODEL_PATH}")
        print("Please update MODEL_PATH in the script!")
        return
    
    root = tk.Tk()
    app = PianoTranscriptionApp(root, MODEL_PATH)
    root.mainloop()


if __name__ == "__main__":
    main()
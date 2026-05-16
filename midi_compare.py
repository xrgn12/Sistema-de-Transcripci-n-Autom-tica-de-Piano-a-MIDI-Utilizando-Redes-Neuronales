import pretty_midi
import numpy as np
import sys

def midi_to_note_roll(midi_file, fs=100, duration=None):
    if isinstance(midi_file, str):
        midi_data = pretty_midi.PrettyMIDI(midi_file)
    else:
        midi_data = midi_file
    
    if duration is None:
        duration = midi_data.get_end_time()
    
    times = np.arange(0, duration, 1.0/fs)
    note_roll = np.zeros((len(times), 128), dtype=bool)
    
    for instrument in midi_data.instruments:
        if instrument.is_drum:
            continue
            
        for note in instrument.notes:
            start_idx = int(note.start * fs)
            end_idx = int(note.end * fs)
            
            if start_idx < len(times) and end_idx > 0:
                start_idx = max(0, start_idx)
                end_idx = min(len(times), end_idx)
                note_roll[start_idx:end_idx, note.pitch] = True
    
    return note_roll, times


def calculate_frame_metrics(reference_roll, predicted_roll):
    ref_flat = reference_roll.flatten()
    pred_flat = predicted_roll.flatten()
    
    true_positives = np.sum((ref_flat == 1) & (pred_flat == 1))
    true_negatives = np.sum((ref_flat == 0) & (pred_flat == 0))
    false_positives = np.sum((ref_flat == 0) & (pred_flat == 1))
    false_negatives = np.sum((ref_flat == 1) & (pred_flat == 0))
    
    total = len(ref_flat)
    accuracy = (true_positives + true_negatives) / total
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_positives': true_positives,
        'true_negatives': true_negatives,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }


def extract_notes(midi_file):
    if isinstance(midi_file, str):
        midi_data = pretty_midi.PrettyMIDI(midi_file)
    else:
        midi_data = midi_file
    
    notes = []
    for instrument in midi_data.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            notes.append((note.pitch, note.start, note.end, note.end - note.start))
    
    notes.sort(key=lambda x: x[1])
    return notes


def calculate_note_metrics(reference_notes, predicted_notes, onset_tolerance=0.05):
    matched_ref = set()
    matched_pred = set()
    
    for pred_idx, (pred_pitch, pred_start, pred_end, pred_dur) in enumerate(predicted_notes):
        for ref_idx, (ref_pitch, ref_start, ref_end, ref_dur) in enumerate(reference_notes):
            if ref_idx in matched_ref:
                continue
            
            pitch_match = abs(pred_pitch - ref_pitch) <= 1
            
            onset_match = abs(pred_start - ref_start) <= onset_tolerance
            
            if pitch_match and onset_match:
                matched_ref.add(ref_idx)
                matched_pred.add(pred_idx)
                break
    
    true_positives = len(matched_pred)  
    false_positives = len(predicted_notes) - len(matched_pred) 
    false_negatives = len(reference_notes) - len(matched_ref) 
    
    precision = true_positives / len(predicted_notes) if len(predicted_notes) > 0 else 0
    recall = true_positives / len(reference_notes) if len(reference_notes) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'total_reference_notes': len(reference_notes),
        'total_predicted_notes': len(predicted_notes)
    }

def compare_midi_files(reference_path, predicted_path, onset_tolerance=0.05, verbose=True):
    reference_midi = pretty_midi.PrettyMIDI(reference_path)
    predicted_midi = pretty_midi.PrettyMIDI(predicted_path)
    
    ref_duration = reference_midi.get_end_time()
    pred_duration = predicted_midi.get_end_time()
    duration = max(ref_duration, pred_duration)
    
    ref_roll, times = midi_to_note_roll(reference_midi, fs=100, duration=duration)
    pred_roll, _ = midi_to_note_roll(predicted_midi, fs=100, duration=duration)
    
    frame_metrics = calculate_frame_metrics(ref_roll, pred_roll)
    
    ref_notes = extract_notes(reference_midi)
    pred_notes = extract_notes(predicted_midi)
    
    note_metrics = calculate_note_metrics(ref_notes, pred_notes, onset_tolerance)
    
    results = {
        'file_info': {
            'reference': reference_path,
            'predicted': predicted_path,
            'duration': duration,
            'reference_duration': ref_duration,
            'predicted_duration': pred_duration
        },
        'frame_metrics': frame_metrics,
        'note_metrics': note_metrics
    }
    
    if verbose:
        print_comparison_results(results)
    
    return results

def print_comparison_results(results):    
    print("MIDI COMPARISON RESULTS")
    
    info = results['file_info']
    print(f"\nFiles:")
    print(f"   Reference: {info['reference']}")
    print(f"   Predicted: {info['predicted']}")
    print(f"   Duration:  {info['duration']:.2f} seconds")
    
    frame = results['frame_metrics']
    print(f"\nFRAME-LEVEL METRICS (every 10ms):")
    print(f"   Accuracy:  {frame['accuracy']*100:.2f}%")
    print(f"   Precision: {frame['precision']*100:.2f}%")
    print(f"   Recall:    {frame['recall']*100:.2f}%")
    print(f"   F1-Score:  {frame['f1_score']*100:.2f}%")
    print(f"\n   Breakdown:")
    print(f"   True Positives:  {frame['true_positives']:,} frames")
    print(f"   True Negatives:  {frame['true_negatives']:,} frames")
    print(f"   False Positives: {frame['false_positives']:,} frames (extra notes)")
    print(f"   False Negatives: {frame['false_negatives']:,} frames (missed notes)")
    
    note = results['note_metrics']
    print(f"\nNOTE-LEVEL METRICS (discrete notes):")
    print(f"   Precision: {note['precision']*100:.2f}% (of predicted notes, how many were correct?)")
    print(f"   Recall:    {note['recall']*100:.2f}% (of actual notes, how many were found?)")
    print(f"   F1-Score:  {note['f1_score']*100:.2f}%")
    print(f"\n   Note Counts:")
    print(f"   Reference notes:  {note['total_reference_notes']:,}")
    print(f"   Predicted notes:  {note['total_predicted_notes']:,}")
    print(f"   Correctly found:  {note['true_positives']:,}")
    print(f"   Extra notes:      {note['false_positives']:,}")
    print(f"   Missed notes:     {note['false_negatives']:,}")
    
    print(f"\nSUMMARY:")
    note_accuracy = (note['true_positives'] / note['total_reference_notes'] * 100) if note['total_reference_notes'] > 0 else 0
    print(f"   Overall Note Detection Rate: {note_accuracy:.1f}%")
    
    if note['false_positives'] > 0:
        print(f"Model added {note['false_positives']} extra notes (hallucinations)")
    if note['false_negatives'] > 0:
        print(f"Model missed {note['false_negatives']} notes")
    
    print(f"\nQUALITY ASSESSMENT:")
    if note['f1_score'] >= 0.9:
        print(f"EXCELLENT - Professional quality transcription!")
    elif note['f1_score'] >= 0.8:
        print(f"VERY GOOD - Suitable for most applications")
    elif note['f1_score'] >= 0.7:
        print(f"GOOD - Usable but needs refinement")
    elif note['f1_score'] >= 0.6:
        print(f"FAIR - Basic transcription working")
    else:
        print(f"POOR - Needs more training")

if __name__ == "__main__":
    print("MIDI COMPARISON TOOL - USAGE EXAMPLES")
    
    # Check command line arguments
    if len(sys.argv) == 3:
        reference_midi = sys.argv[1]
        predicted_midi = sys.argv[2]
        
        print(f"\nComparing MIDI files:")
        print(f"  Reference: {reference_midi}")
        print(f"  Predicted: {predicted_midi}\n")
        
        results = compare_midi_files(reference_midi, predicted_midi)
        
    else:
        print("\nUsage:")
        print("  python midi_compare.py <reference.mid> <predicted.mid>")
        print("\nExample:")
        print("  python midi_compare.py ground_truth.mid model_output.mid")
        print("\n" + "="*80)
        print("\nOr use in Python:")
        print("""
from midi_compare import compare_midi_files

# Compare two MIDI files
results = compare_midi_files(
    reference_path='ground_truth.mid',
    predicted_path='model_output.mid',
    onset_tolerance=0.05,  # 50ms tolerance for note timing
    verbose=True
)

# Access specific metrics
print(f"Note F1-Score: {results['note_metrics']['f1_score']:.3f}")
print(f"Frame Accuracy: {results['frame_metrics']['accuracy']:.3f}")
print(f"Notes Found: {results['note_metrics']['true_positives']}")
print(f"Notes Missed: {results['note_metrics']['false_negatives']}")
        """)
        print("="*80)

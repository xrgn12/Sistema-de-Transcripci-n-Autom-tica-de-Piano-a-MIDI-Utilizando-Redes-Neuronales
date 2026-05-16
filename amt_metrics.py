import torch
import numpy as np


def calculate_metrics(predictions, labels, threshold=0.5):
    pred_binary = (predictions > threshold).float()
    
    true_positives = ((pred_binary == 1) & (labels == 1)).sum().item()
    true_negatives = ((pred_binary == 0) & (labels == 0)).sum().item()
    false_positives = ((pred_binary == 1) & (labels == 0)).sum().item()
    false_negatives = ((pred_binary == 0) & (labels == 1)).sum().item()
    
    total = true_positives + true_negatives + false_positives + false_negatives
    
    accuracy = (true_positives + true_negatives) / max(total, 1)
    
    precision = true_positives / max(true_positives + false_positives, 1)
    
    recall = true_positives / max(true_positives + false_negatives, 1)
    
    f1 = 2 * (precision * recall) / max(precision + recall, 1e-8)
    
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


def evaluate_model_with_metrics(model, data_loader, criterion, device, threshold=0.5):
    model.eval()
    
    total_loss = 0
    num_batches = 0
    
    # Accumulators for metrics
    all_pitch_preds = []
    all_pitch_labels = []
    all_onset_preds = []
    all_onset_labels = []
    
    with torch.no_grad():
        for spec, pitch_labels, onset_labels in data_loader:
            spec = spec.to(device)
            pitch_labels = pitch_labels.to(device)
            onset_labels = onset_labels.to(device)
            
            pitch_logits, onset_logits = model(spec)
            
            loss_pitch = criterion(pitch_logits, pitch_labels)
            loss_onset = criterion(onset_logits, onset_labels)
            total_loss += (loss_pitch + loss_onset).item()
            num_batches += 1
            
            pitch_probs = torch.sigmoid(pitch_logits)
            onset_probs = torch.sigmoid(onset_logits)
            
            all_pitch_preds.append(pitch_probs.cpu())
            all_pitch_labels.append(pitch_labels.cpu())
            all_onset_preds.append(onset_probs.cpu())
            all_onset_labels.append(onset_labels.cpu())
    
    all_pitch_preds = torch.cat(all_pitch_preds, dim=0)
    all_pitch_labels = torch.cat(all_pitch_labels, dim=0)
    all_onset_preds = torch.cat(all_onset_preds, dim=0)
    all_onset_labels = torch.cat(all_onset_labels, dim=0)
    
    pitch_metrics = calculate_metrics(all_pitch_preds, all_pitch_labels, threshold)
    onset_metrics = calculate_metrics(all_onset_preds, all_onset_labels, threshold)
    
    avg_loss = total_loss / num_batches
    
    return {
        'loss': avg_loss,
        'pitch_accuracy': pitch_metrics['accuracy'],
        'pitch_precision': pitch_metrics['precision'],
        'pitch_recall': pitch_metrics['recall'],
        'pitch_f1': pitch_metrics['f1_score'],
        'onset_accuracy': onset_metrics['accuracy'],
        'onset_precision': onset_metrics['precision'],
        'onset_recall': onset_metrics['recall'],
        'onset_f1': onset_metrics['f1_score'],
        'pitch_metrics_detail': pitch_metrics,
        'onset_metrics_detail': onset_metrics
    }

def print_metrics(metrics, title="Model Metrics"):
    print("\n" + "="*80)
    print(f"{title}")
    print("="*80)
    
    print(f"\nLoss: {metrics['loss']:.4f}")
    
    print(f"\nPITCH DETECTION:")
    print(f"   Accuracy:  {metrics['pitch_accuracy']*100:.2f}%")
    print(f"   Precision: {metrics['pitch_precision']*100:.2f}%")
    print(f"   Recall:    {metrics['pitch_recall']*100:.2f}%")
    print(f"   F1-Score:  {metrics['pitch_f1']*100:.2f}%")
    
    print(f"\nONSET DETECTION:")
    print(f"   Accuracy:  {metrics['onset_accuracy']*100:.2f}%")
    print(f"   Precision: {metrics['onset_precision']*100:.2f}%")
    print(f"   Recall:    {metrics['onset_recall']*100:.2f}%")
    print(f"   F1-Score:  {metrics['onset_f1']*100:.2f}%")
    
    print("\n" + "="*80)
    
    # Detailed breakdown
    pitch_detail = metrics['pitch_metrics_detail']
    onset_detail = metrics['onset_metrics_detail']
    
    print(f"\nDetailed Statistics:")
    print(f"\nPitch Detection:")
    print(f"   True Positives:  {pitch_detail['true_positives']:,}")
    print(f"   True Negatives:  {pitch_detail['true_negatives']:,}")
    print(f"   False Positives: {pitch_detail['false_positives']:,}")
    print(f"   False Negatives: {pitch_detail['false_negatives']:,}")
    
    print(f"\nOnset Detection:")
    print(f"   True Positives:  {onset_detail['true_positives']:,}")
    print(f"   True Negatives:  {onset_detail['true_negatives']:,}")
    print(f"   False Positives: {onset_detail['false_positives']:,}")
    print(f"   False Negatives: {onset_detail['false_negatives']:,}")
    
    print("\n" + "="*80)

def print_metrics_simple(metrics):
    print(f"   Loss: {metrics['loss']:.4f} | "
          f"Pitch Acc: {metrics['pitch_accuracy']*100:.1f}% | "
          f"Onset Acc: {metrics['onset_accuracy']*100:.1f}% | "
          f"Pitch F1: {metrics['pitch_f1']*100:.1f}% | "
          f"Onset F1: {metrics['onset_f1']*100:.1f}%")

if __name__ == "__main__":
    import sys
    import os
    
    print("AMT MODEL METRICS EVALUATION TOOL")  
    print()
    print("Enter best model file path (best_model.pth):")
    
    model_path = input("Model path: ").strip().strip('"').strip("'")
    
    if not os.path.exists(model_path):
        print(f"\nERROR: Model file not found: {model_path}")
        input("\nPress Enter to exit...")
        sys.exit(1)
    
    print(f"Model found: {model_path}\n")

    print("Enter the path of consolidated dataset directory")
    
    data_dir = input("Data directory: ").strip().strip('"').strip("'")
    
    if not os.path.exists(data_dir):
        print(f"\nERROR: Data directory not found: {data_dir}")
        input("\nPress Enter to exit...")
        sys.exit(1)
    
    # Check for test split
    test_dir = os.path.join(data_dir, 'test')
    if not os.path.exists(test_dir):
        print(f"\nWARNING: 'test' folder not found in {data_dir}")
        print("Using 'validation' folder instead...")
        test_dir = os.path.join(data_dir, 'validation')
        
        if not os.path.exists(test_dir):
            print(f"\nERROR: Neither 'test' nor 'validation' folder found!")
            input("\nPress Enter to exit...")
            sys.exit(1)
    
    print(f"Data directory found: {data_dir}\n")
    print("Loading model and data...")
    
    try:
        import torch
        import torch.nn as nn
        from consolidated_dataset import create_consolidated_dataloaders
        from amt_model import create_medium_model
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        print("\nLoading model architecture...")
        model = create_medium_model()
        
        print(f"Loading weights from: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        print("Model loaded successfully")
        print(f"\nLoading test data from: {data_dir}")
        _, _, test_loader = create_consolidated_dataloaders(
            base_dir=data_dir,
            batch_size=32,
            num_workers=0
        )
        print("Data loaded successfully")
        
        criterion = nn.BCEWithLogitsLoss()

        print("EVALUATING MODEL...")
        
        metrics = evaluate_model_with_metrics(
            model=model,
            data_loader=test_loader,
            criterion=criterion,
            device=device,
            threshold=0.5
        )
        
        # Print results
        print_metrics(metrics, title="TEST SET EVALUATION RESULTS")
        
        # Save results to file
        results_file = os.path.join(os.path.dirname(model_path), 'evaluation_results.txt')
        
        with open(results_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("AMT MODEL EVALUATION RESULTS\n")
            f.write("="*80 + "\n\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Data: {data_dir}\n")
            f.write(f"Device: {device}\n\n")
            f.write(f"Loss: {metrics['loss']:.4f}\n\n")
            f.write("PITCH DETECTION:\n")
            f.write(f"   Accuracy:  {metrics['pitch_accuracy']*100:.2f}%\n")
            f.write(f"   Precision: {metrics['pitch_precision']*100:.2f}%\n")
            f.write(f"   Recall:    {metrics['pitch_recall']*100:.2f}%\n")
            f.write(f"   F1-Score:  {metrics['pitch_f1']*100:.2f}%\n\n")
            f.write("ONSET DETECTION:\n")
            f.write(f"   Accuracy:  {metrics['onset_accuracy']*100:.2f}%\n")
            f.write(f"   Precision: {metrics['onset_precision']*100:.2f}%\n")
            f.write(f"   Recall:    {metrics['onset_recall']*100:.2f}%\n")
            f.write(f"   F1-Score:  {metrics['onset_f1']*100:.2f}%\n")
        
        print(f"\nResults saved to: {results_file}")
        
        print("\n" + "=" * 80)
        print("EVALUATION COMPLETE!")
        print("=" * 80)
        
    except ImportError as e:
        print(f"\nERROR: Missing required module: {e}")
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        print("\nFull error details:")
        import traceback
        traceback.print_exc()
    
    input("\n\nPress Enter to exit...")
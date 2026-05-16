import torch


def calculate_accuracy(predictions, labels, threshold=0.5):
    pred_binary = (predictions > threshold).float()
    correct = (pred_binary == labels).float()
    accuracy = correct.mean().item()
    return accuracy


def calculate_f1_score(predictions, labels, threshold=0.5):
    pred_binary = (predictions > threshold).float()
    
    true_positives = ((pred_binary == 1) & (labels == 1)).sum().item()
    false_positives = ((pred_binary == 1) & (labels == 0)).sum().item()
    false_negatives = ((pred_binary == 0) & (labels == 1)).sum().item()
    
    precision = true_positives / max(true_positives + false_positives, 1e-8)
    recall = true_positives / max(true_positives + false_negatives, 1e-8)
    f1 = 2 * (precision * recall) / max(precision + recall, 1e-8)
    
    return f1, precision, recall


def validate_one_epoch(model, val_loader, criterion, device, epoch_num=None):
    model.eval()
    
    total_loss = 0
    total_pitch_loss = 0
    total_onset_loss = 0
    num_batches = 0
    
    # Accumulators for accuracy calculation
    total_pitch_acc = 0
    total_onset_acc = 0
    total_pitch_f1 = 0
    total_onset_f1 = 0
    
    with torch.no_grad():
        for batch_idx, (spec, pitch_labels, onset_labels) in enumerate(val_loader):
            # Move to device
            spec = spec.to(device)
            pitch_labels = pitch_labels.to(device)
            onset_labels = onset_labels.to(device)
            
            # Forward pass
            pitch_pred, onset_pred = model(spec)
            
            # Calculate losses
            loss_pitch = criterion(pitch_pred, pitch_labels)
            loss_onset = criterion(onset_pred, onset_labels)
            total_loss_batch = loss_pitch + loss_onset
            
            # Accumulate losses
            total_loss += total_loss_batch.item()
            total_pitch_loss += loss_pitch.item()
            total_onset_loss += loss_onset.item()
            
            # Calculate accuracies (convert logits to probabilities first)
            pitch_probs = torch.sigmoid(pitch_pred)
            onset_probs = torch.sigmoid(onset_pred)
            
            pitch_acc = calculate_accuracy(pitch_probs, pitch_labels)
            onset_acc = calculate_accuracy(onset_probs, onset_labels)
            
            # Calculate F1 scores
            pitch_f1, pitch_prec, pitch_rec = calculate_f1_score(pitch_probs, pitch_labels)
            onset_f1, onset_prec, onset_rec = calculate_f1_score(onset_probs, onset_labels)
            
            total_pitch_acc += pitch_acc
            total_onset_acc += onset_acc
            total_pitch_f1 += pitch_f1
            total_onset_f1 += onset_f1
            
            num_batches += 1
    
    # Calculate averages
    avg_val_loss = total_loss / num_batches
    avg_pitch_loss = total_pitch_loss / num_batches
    avg_onset_loss = total_onset_loss / num_batches
    avg_pitch_acc = total_pitch_acc / num_batches
    avg_onset_acc = total_onset_acc / num_batches
    avg_pitch_f1 = total_pitch_f1 / num_batches
    avg_onset_f1 = total_onset_f1 / num_batches
    
    # Print summary with metrics
    if epoch_num is not None:
        print(f"  Validation | Loss: {avg_val_loss:.4f} | "
              f"Pitch Acc: {avg_pitch_acc*100:.1f}% | "
              f"Onset Acc: {avg_onset_acc*100:.1f}% | "
              f"Pitch F1: {avg_pitch_f1*100:.1f}% | "
              f"Onset F1: {avg_onset_f1*100:.1f}%")
    
    # Return metrics
    metrics = {
        'total_loss': avg_val_loss,
        'pitch_loss': avg_pitch_loss,
        'onset_loss': avg_onset_loss,
        'pitch_accuracy': avg_pitch_acc,
        'onset_accuracy': avg_onset_acc,
        'pitch_f1': avg_pitch_f1,
        'onset_f1': avg_onset_f1,
        'num_batches': num_batches
    }
    
    return avg_val_loss, metrics


def validate_one_epoch_simple(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for spec, pitch_labels, onset_labels in val_loader:
            # Move to device
            spec = spec.to(device)
            pitch_labels = pitch_labels.to(device)
            onset_labels = onset_labels.to(device)
            
            # Validation step (no gradient calculation)
            pitch_pred, onset_pred = model(spec)
            loss = criterion(pitch_pred, pitch_labels) + criterion(onset_pred, onset_labels)
            
            total_loss += loss.item()
    
    return total_loss / len(val_loader)


def test_model(model, test_loader, criterion, device):
    model.eval()
    
    total_loss = 0
    total_pitch_loss = 0
    total_onset_loss = 0
    num_batches = 0
    
    total_pitch_acc = 0
    total_onset_acc = 0
    total_pitch_f1 = 0
    total_onset_f1 = 0
    
    print("\n" + "="*80)
    print("TESTING MODEL ON TEST SET")
    print("="*80)
    
    with torch.no_grad():
        for spec, pitch_labels, onset_labels in test_loader:
            # Move to device
            spec = spec.to(device)
            pitch_labels = pitch_labels.to(device)
            onset_labels = onset_labels.to(device)
            
            # Forward pass
            pitch_pred, onset_pred = model(spec)
            
            # Calculate losses
            loss_pitch = criterion(pitch_pred, pitch_labels)
            loss_onset = criterion(onset_pred, onset_labels)
            total_loss_batch = loss_pitch + loss_onset
            
            total_loss += total_loss_batch.item()
            total_pitch_loss += loss_pitch.item()
            total_onset_loss += loss_onset.item()
            
            # Calculate metrics
            pitch_probs = torch.sigmoid(pitch_pred)
            onset_probs = torch.sigmoid(onset_pred)
            
            pitch_acc = calculate_accuracy(pitch_probs, pitch_labels)
            onset_acc = calculate_accuracy(onset_probs, onset_labels)
            pitch_f1, _, _ = calculate_f1_score(pitch_probs, pitch_labels)
            onset_f1, _, _ = calculate_f1_score(onset_probs, onset_labels)
            
            total_pitch_acc += pitch_acc
            total_onset_acc += onset_acc
            total_pitch_f1 += pitch_f1
            total_onset_f1 += onset_f1
            
            num_batches += 1
    
    # Calculate averages
    avg_test_loss = total_loss / num_batches
    avg_pitch_loss = total_pitch_loss / num_batches
    avg_onset_loss = total_onset_loss / num_batches
    avg_pitch_acc = total_pitch_acc / num_batches
    avg_onset_acc = total_onset_acc / num_batches
    avg_pitch_f1 = total_pitch_f1 / num_batches
    avg_onset_f1 = total_onset_f1 / num_batches
    
    # Print results
    print(f"\nTest Results:")
    print(f"   Total Loss:  {avg_test_loss:.4f}")
    print(f"   Pitch Loss:  {avg_pitch_loss:.4f}")
    print(f"   Onset Loss:  {avg_onset_loss:.4f}")
    print(f"\nPitch Detection:")
    print(f"   Accuracy: {avg_pitch_acc*100:.2f}%")
    print(f"   F1-Score: {avg_pitch_f1*100:.2f}%")
    print(f"\nOnset Detection:")
    print(f"   Accuracy: {avg_onset_acc*100:.2f}%")
    print(f"   F1-Score: {avg_onset_f1*100:.2f}%")
    print("="*80 + "\n")
    
    metrics = {
        'total_loss': avg_test_loss,
        'pitch_loss': avg_pitch_loss,
        'onset_loss': avg_onset_loss,
        'pitch_accuracy': avg_pitch_acc,
        'onset_accuracy': avg_onset_acc,
        'pitch_f1': avg_pitch_f1,
        'onset_f1': avg_onset_f1,
        'num_batches': num_batches
    }
    
    return avg_test_loss, metrics

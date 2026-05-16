import torch


def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch_num=None):
    model.train()  # Set model to training mode
    
    total_loss = 0
    total_pitch_loss = 0
    total_onset_loss = 0
    num_batches = 0
    
    for batch_idx, (spec, pitch_labels, onset_labels) in enumerate(train_loader):
        # Move data to device (GPU/CPU)
        spec = spec.to(device)
        pitch_labels = pitch_labels.to(device)
        onset_labels = onset_labels.to(device)
        
        # Zero gradients from previous iteration
        optimizer.zero_grad()
        
        # Forward pass - get predictions
        pitch_pred, onset_pred = model(spec)
        
        # Calculate losses
        loss_pitch = criterion(pitch_pred, pitch_labels)
        loss_onset = criterion(onset_pred, onset_labels)
        total_loss_batch = loss_pitch + loss_onset
        
        # Backward pass - calculate gradients
        total_loss_batch.backward()
        
        # Update model weights
        optimizer.step()
        
        # Accumulate losses for logging
        total_loss += total_loss_batch.item()
        total_pitch_loss += loss_pitch.item()
        total_onset_loss += loss_onset.item()
        num_batches += 1
        
        # Optional: Print progress every 10 batches
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
            avg_loss_so_far = total_loss / num_batches
            if epoch_num is not None:
                print(f"  Epoch {epoch_num} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {avg_loss_so_far:.4f}")
    
    # Calculate average losses
    avg_train_loss = total_loss / num_batches
    avg_pitch_loss = total_pitch_loss / num_batches
    avg_onset_loss = total_onset_loss / num_batches
    
    # Return metrics
    metrics = {
        'total_loss': avg_train_loss,
        'pitch_loss': avg_pitch_loss,
        'onset_loss': avg_onset_loss,
        'num_batches': num_batches
    }
    
    return avg_train_loss, metrics


def train_one_epoch_simple(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    
    for spec, pitch_labels, onset_labels in train_loader:
        # Move to device
        spec = spec.to(device)
        pitch_labels = pitch_labels.to(device)
        onset_labels = onset_labels.to(device)
        
        # Training step
        optimizer.zero_grad()
        pitch_pred, onset_pred = model(spec)
        
        loss = criterion(pitch_pred, pitch_labels) + criterion(onset_pred, onset_labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)

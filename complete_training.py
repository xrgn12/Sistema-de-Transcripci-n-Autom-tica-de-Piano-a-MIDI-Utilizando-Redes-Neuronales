import sys
import math
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
import csv
import json
import traceback
from datetime import datetime
import os

# Import custom modules
from consolidated_dataset import create_consolidated_dataloaders
from train_epoch import train_one_epoch
from validate_epoch import validate_one_epoch, test_model
from amt_model import create_medium_model, save_checkpoint, load_checkpoint, save_best_model, load_best_model

# Paths
BASE_DIR = r'C:\Users\Rafael\Downloads\combined_all_years_consolidated'
CHECKPOINT_DIR = r'C:\Users\Rafael\Downloads\checkpoints'

# Training hyperparameters
NUM_EPOCHS = 100
BATCH_SIZE = 32
NUM_WORKERS = 0  # 0 for Windows
LEARNING_RATE = 0.00005
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 0.001
GRADIENT_CLIP_VALUE = 1.0
SAVE_CHECKPOINT_EVERY = 5
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, 'checkpoint_epoch_{}.pth')
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
BATCH_LOG_PATH = os.path.join(CHECKPOINT_DIR, 'batch_log.csv')
EPOCH_LOG_PATH = os.path.join(CHECKPOINT_DIR, 'epoch_log.csv')
TRAINING_SUMMARY_PATH = os.path.join(CHECKPOINT_DIR, 'training_summary.txt')
ERROR_LOG_PATH = os.path.join(CHECKPOINT_DIR, 'error_log.txt')

# Resume from checkpoint (set to None to from 0)
RESUME_CHECKPOINT = None  # example: r'C:\...\checkpoints\checkpoint_epoch_10.pth'

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"DEVICE: {device}")

def compute_pos_weight(train_loader, device, num_pitches=88, max_batches=100):
    print("Calculating pos_weight from training set...")
    
    pos_counts = torch.zeros(num_pitches)
    neg_counts = torch.zeros(num_pitches)
    
    for i, (_, pitch_labels, _) in enumerate(train_loader):
        if i >= max_batches:
            break
        
        batch_pos = pitch_labels.sum(dim=(0, 1))
        batch_neg = (1 - pitch_labels).sum(dim=(0, 1))
        
        pos_counts += batch_pos
        neg_counts += batch_neg
    
    pos_counts = torch.clamp(pos_counts, min=1.0)
    pos_weight = neg_counts / pos_counts
    pos_weight = torch.clamp(pos_weight, min=1.0, max=100.0)
    
    print(f"  Calculated from {min(max_batches, len(train_loader))} batches")
    print(f"  Weight range: [{pos_weight.min():.1f}, {pos_weight.max():.1f}]")
    print(f"  Average weight: {pos_weight.mean():.1f}")
    
    return pos_weight.to(device)

def get_scheduler_with_warmup(optimizer, train_loader, num_epochs, warmup_epochs=5):
    total_steps = len(train_loader) * num_epochs
    warmup_steps = len(train_loader) * warmup_epochs
    
    print(f"\nLearning Rate Schedule:")
    print(f"  Total training steps: {total_steps:,}")
    print(f"  Warmup steps: {warmup_steps:,} ({warmup_epochs} epochs)")
    print(f"  Decay steps: {total_steps - warmup_steps:,}")
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        else:
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def main():
    print("AMT TRAINING")
    print("CREATING DATALOADERS")
    train_loader, val_loader, test_loader = create_consolidated_dataloaders(
        base_dir=BASE_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )
    print("CREATING MODEL")
    model = create_medium_model()
    model = model.to(device)
    print(f"\nModel moved to {device}")
    print("TRAINING SETUP")
    pos_weight = compute_pos_weight(train_loader, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW([
        {'params': model.conv_stack.parameters(),  'lr': LEARNING_RATE * 5},
        {'params': model.pos_encoder.parameters(), 'lr': LEARNING_RATE},
        {'params': model.encoder.parameters(),     'lr': LEARNING_RATE},
        {'params': model.onset_head.parameters(),  'lr': LEARNING_RATE},
        {'params': model.pitch_head.parameters(),  'lr': LEARNING_RATE},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = get_scheduler_with_warmup(
        optimizer, train_loader, NUM_EPOCHS, warmup_epochs=5
    )

    with open(BATCH_LOG_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'batch', 'loss', 'time_seconds', 'time_formatted'])
    
    with open(EPOCH_LOG_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'pitch_acc', 'onset_acc', 
                        'pitch_f1', 'onset_f1', 'epoch_time_seconds', 'epoch_time_formatted', 'learning_rate'])
    
    print(f"\n{'='*80}")
    print("CONFIGURATION")
    print(f"{'='*80}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate (transformer): {LEARNING_RATE}")
    print(f"  Learning rate (CNN): {LEARNING_RATE * 5} (5x)")
    print(f"  Weight decay: {WEIGHT_DECAY} (improved!)")
    print(f"  Gradient clipping: {GRADIENT_CLIP_VALUE}")
    print(f"  Early stopping patience: {EARLY_STOP_PATIENCE} epochs")
    print(f"  Optimizer: AdamW")
    print(f"  Scheduler: Linear warmup (5 epochs) + Cosine decay")
    print(f"  Loss: BCEWithLogitsLoss (with pos_weight)")
    print(f"  Checkpoints: {CHECKPOINT_DIR}")
    print(f"{'='*80}")
    
    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    
    if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
        print("RESUMING FROM CHECKPOINT")
        start_epoch, _, _ = load_checkpoint(RESUME_CHECKPOINT, model, optimizer, device)
        print(f"Resuming from epoch {start_epoch}")
    print("STARTING TRAINING")
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rates': [],
        'pitch_accuracy': [],
        'onset_accuracy': [],
        'pitch_f1': [],
        'onset_f1': [],
        'epoch_times': []
    }
    
    training_start_time = time.time()
    
    try:
        for epoch in range(start_epoch, NUM_EPOCHS):
            epoch_start_time = time.time()
            
            print(f"\n{'='*80}")
            print(f"EPOCH {epoch + 1}/{NUM_EPOCHS}")
            print(f"{'='*80}")
            model.train()
            total_loss = 0
            num_batches = 0
            
            for batch_idx, (spec, pitch_labels, onset_labels) in enumerate(train_loader):
                batch_start_time = time.time()
                spec = spec.to(device)
                pitch_labels = pitch_labels.to(device)
                onset_labels = onset_labels.to(device)
                optimizer.zero_grad()
                pitch_pred, onset_pred = model(spec)
                loss_pitch = criterion(pitch_pred, pitch_labels)
                loss_onset = criterion(onset_pred, onset_labels)
                total_loss_batch = loss_pitch + loss_onset
                total_loss_batch.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_VALUE)
                optimizer.step()
                scheduler.step()
                total_loss += total_loss_batch.item()
                num_batches += 1
                batch_time = time.time() - batch_start_time
                batch_minutes = int(batch_time // 60)
                batch_seconds = int(batch_time % 60)
                batch_time_formatted = f"{batch_minutes:02d}:{batch_seconds:02d}"
                with open(BATCH_LOG_PATH, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([epoch + 1, batch_idx + 1, total_loss_batch.item(), 
                                   batch_time, batch_time_formatted])
                
                if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(train_loader):
                    avg_loss = total_loss / num_batches
                    current_lr = optimizer.param_groups[1]['lr']
                    print(f"  Batch {batch_idx+1}/{len(train_loader)} | "
                          f"Loss: {avg_loss:.4f} | "
                          f"LR: {current_lr:.6f} | "
                          f"Time: {batch_time:.2f}s")
            
            train_loss = total_loss / num_batches
            val_loss, val_metrics = validate_one_epoch(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                epoch_num=epoch + 1
            )
            
            epoch_time = time.time() - epoch_start_time
            hours = int(epoch_time // 3600)
            minutes = int((epoch_time % 3600) // 60)
            seconds = int(epoch_time % 60)
            time_formatted = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

            current_lr = optimizer.param_groups[1]['lr']
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['learning_rates'].append(current_lr)
            history['pitch_accuracy'].append(val_metrics['pitch_accuracy'])
            history['onset_accuracy'].append(val_metrics['onset_accuracy'])
            history['pitch_f1'].append(val_metrics['pitch_f1'])
            history['onset_f1'].append(val_metrics['onset_f1'])
            history['epoch_times'].append(epoch_time)

            with open(EPOCH_LOG_PATH, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch + 1,
                    train_loss,
                    val_loss,
                    val_metrics['pitch_accuracy'],
                    val_metrics['onset_accuracy'],
                    val_metrics['pitch_f1'],
                    val_metrics['onset_f1'],
                    epoch_time,
                    time_formatted,
                    current_lr
                ])
            
            print(f"\n{'─'*80}")
            print(f"EPOCH {epoch + 1} SUMMARY")
            print(f"{'─'*80}")
            print(f"  Train Loss:   {train_loss:.4f}")
            print(f"  Val Loss:     {val_loss:.4f}")
            print(f"  Pitch Acc:    {val_metrics['pitch_accuracy']*100:.2f}%")
            print(f"  Onset Acc:    {val_metrics['onset_accuracy']*100:.2f}%")
            print(f"  Pitch F1:     {val_metrics['pitch_f1']*100:.2f}%")
            print(f"  Onset F1:     {val_metrics['onset_f1']*100:.2f}%")
            print(f"  Epoch Time:   {time_formatted}")
            print(f"  LR (trans):   {current_lr:.6f}")
            print(f"  LR (CNN):     {optimizer.param_groups[0]['lr']:.6f}")
            
            improvement = best_val_loss - val_loss
            
            if improvement > EARLY_STOP_MIN_DELTA:
                best_val_loss = val_loss
                patience_counter = 0
                save_best_model(model, BEST_MODEL_PATH)
                print(f"NEW BEST MODEL! (Val Loss: {val_loss:.4f}, Improvement: {improvement:.4f})")
            else:
                patience_counter += 1
                print(f"  No improvement ({patience_counter}/{EARLY_STOP_PATIENCE})")
            
            print(f"{'─'*80}")

            if (epoch + 1) % SAVE_CHECKPOINT_EVERY == 0:
                checkpoint_path = CHECKPOINT_PATH.format(epoch + 1)
                save_checkpoint(model, optimizer, epoch + 1, train_loss, val_loss, checkpoint_path)
            
            if epoch == NUM_EPOCHS - 1:
                final_checkpoint = os.path.join(CHECKPOINT_DIR, 'final_checkpoint.pth')
                save_checkpoint(model, optimizer, epoch + 1, train_loss, val_loss, final_checkpoint)
            
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"EARLY STOPPING TRIGGERED")
                print(f"  No improvement for {EARLY_STOP_PATIENCE} epochs")
                print(f"  Best val loss: {best_val_loss:.4f}")
                print(f"  Stopping at epoch {epoch + 1}")
                break
    
    except Exception as e:
        with open(ERROR_LOG_PATH, 'w') as f:
            f.write(f"Error occurred during training\n")
            f.write(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Epoch: {epoch + 1 if 'epoch' in locals() else 'Unknown'}\n")
            f.write(f"Batch: {batch_idx + 1 if 'batch_idx' in locals() else 'Unknown'}\n\n")
            f.write("FULL TRACEBACK:\n")
            f.write(traceback.format_exc())
        
        print(f"ERROR!")
        print(f"Error log saved to: {ERROR_LOG_PATH}")
        print(f"\nError details:")
        print(traceback.format_exc())
        raise
    total_training_time = time.time() - training_start_time
    print("TRAINING COMPLETE - RUNNING FINAL TEST")
    model = load_best_model(BEST_MODEL_PATH, model, device)
    
    test_loss, test_metrics = test_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device
    )
    
    history_path = os.path.join(CHECKPOINT_DIR, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    total_hours = int(total_training_time // 3600)
    total_minutes = int((total_training_time % 3600) // 60)
    total_seconds = int(total_training_time % 60)
    
    summary = f"""
                        TRAINING SUMMARY

Training Configuration:
  Start Time:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  Total Epochs:     {len(history['train_loss'])}
  Planned Epochs:   {NUM_EPOCHS}
  Batch Size:       {BATCH_SIZE}
  Learning Rate:    {LEARNING_RATE}
  Weight Decay:     {WEIGHT_DECAY}
  Gradient Clip:    {GRADIENT_CLIP_VALUE}
  Early Stopping:   {EARLY_STOP_PATIENCE} epochs patience
  Dataset:          {BASE_DIR}

Training Results:
  Best Val Loss:        {best_val_loss:.4f} (Epoch {history['val_loss'].index(min(history['val_loss'])) + 1})
  Final Train Loss:     {history['train_loss'][-1]:.4f}
  Final Val Loss:       {history['val_loss'][-1]:.4f}
  
  Best Pitch Accuracy:  {max(history['pitch_accuracy'])*100:.2f}%
  Best Onset Accuracy:  {max(history['onset_accuracy'])*100:.2f}%
  Best Pitch F1:        {max(history['pitch_f1'])*100:.2f}%
  Best Onset F1:        {max(history['onset_f1'])*100:.2f}%

Final Test Metrics:
  Test Loss:        {test_loss:.4f}
  Pitch Accuracy:   {test_metrics['pitch_accuracy']*100:.2f}%
  Onset Accuracy:   {test_metrics['onset_accuracy']*100:.2f}%
  Pitch F1:         {test_metrics['pitch_f1']*100:.2f}%
  Onset F1:         {test_metrics['onset_f1']*100:.2f}%

Training Time:
  Total Time:       {total_hours}h {total_minutes}m {total_seconds}s
  Average/Epoch:    {total_training_time/len(history['train_loss'])/60:.1f} minutes

Saved Files:
  Best Model:           {BEST_MODEL_PATH}
  Training History:     {history_path}
  Batch Log (CSV):      {BATCH_LOG_PATH}
  Epoch Log (CSV):      {EPOCH_LOG_PATH}
  Checkpoints:          {CHECKPOINT_DIR}

"""
    with open(TRAINING_SUMMARY_PATH, 'w') as f:
        f.write(summary)
    print(summary)
    print(f"Training summary saved to: {TRAINING_SUMMARY_PATH}")

if __name__ == "__main__":
    main()

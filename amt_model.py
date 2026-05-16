import torch
import torch.nn as nn
import math


class ATMTransformer(nn.Module):
    def __init__(self, 
                 n_mels=229,           # Number of mel frequency bins
                 n_pitches=88,         # 88 piano keys
                 d_model=512,          # Model dimension
                 n_heads=8,            # Number of attention heads
                 enc_layers=6,         # Number of transformer layers
                 dropout=0.1,          # Dropout rate
                 max_len=3000):        # Maximum sequence length
        super().__init__()
        
        self.n_mels = n_mels
        self.n_pitches = n_pitches
        self.d_model = d_model
        
        # Convolutional front-end for local spectral patterns
        self.conv_stack = nn.Sequential(
            nn.Conv1d(n_mels, d_model//2, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model//2, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len)
        
        # Transformer encoder for temporal modeling
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=4*d_model,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation='gelu'
            ),
            num_layers=enc_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # Multi-task heads
        self.onset_head = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, n_pitches)
        )
        
        self.pitch_head = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, n_pitches)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, spectrograms):
        # Handle input shape: (B, 1, n_mels, T) -> (B, T, n_mels)
        B, C, F, T = spectrograms.shape
        
        # Remove channel dimension and transpose to (B, T, F)
        x = spectrograms.squeeze(1).transpose(1, 2)  # (B, T, n_mels)
        
        # Apply convolutions (need to transpose for Conv1d: B, F, T)
        x_conv = x.transpose(1, 2)  # (B, n_mels, T)
        x_conv = self.conv_stack(x_conv)  # (B, d_model, T)
        x = x_conv.transpose(1, 2)  # (B, T, d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.encoder(x)  # (B, T, d_model)
        
        # Multi-task predictions
        pitch_logits = self.pitch_head(x)    # (B, T, n_pitches)
        onset_logits = self.onset_head(x)    # (B, T, n_pitches)
        
        return pitch_logits, onset_logits
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

def create_amt_model(n_mels=229, n_pitches=88, d_model=512, n_heads=8, 
                     enc_layers=6, dropout=0.1):

    model = ATMTransformer(
        n_mels=n_mels,
        n_pitches=n_pitches,
        d_model=d_model,
        n_heads=n_heads,
        enc_layers=enc_layers,
        dropout=dropout
    )
    
    num_params = model.get_num_params()
    print(f"   AMT Transformer model created")
    print(f"   Parameters: {num_params:,} ({num_params/1e6:.2f}M)")
    print(f"   Model dimension: {d_model}")
    print(f"   Attention heads: {n_heads}")
    print(f"   Encoder layers: {enc_layers}")
    
    return model

def create_small_model():
    return create_amt_model(
        n_mels=229,
        n_pitches=88,
        d_model=256,
        n_heads=4,
        enc_layers=3,
        dropout=0.1
    )

def create_medium_model():
    return create_amt_model(
        n_mels=229,
        n_pitches=88,
        d_model=512,
        n_heads=8,
        enc_layers=6,
        dropout=0.1
    )

def create_large_model():
    return create_amt_model(
        n_mels=229,
        n_pitches=88,
        d_model=768,
        n_heads=12,
        enc_layers=8,
        dropout=0.1
    )

def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, filepath):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'model_config': {
            'n_mels': model.n_mels,
            'n_pitches': model.n_pitches,
            'd_model': model.d_model
        }
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath, model, optimizer=None, device='cuda'):
    checkpoint = torch.load(filepath, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    train_loss = checkpoint.get('train_loss', 0)
    val_loss = checkpoint.get('val_loss', 0)
    
    print(f"   Checkpoint loaded from {filepath}")
    print(f"   Epoch: {epoch}")
    print(f"   Train Loss: {train_loss:.4f}")
    print(f"   Val Loss: {val_loss:.4f}")
    
    return epoch, train_loss, val_loss

def save_best_model(model, filepath='best_model.pth'):
    torch.save(model.state_dict(), filepath)
    print(f"Best model saved to {filepath}")

def load_best_model(filepath, model, device='cuda'):
    model.load_state_dict(torch.load(filepath, map_location=device))
    print(f"Model loaded from {filepath}")
    return model

if __name__ == "__main__":
    print("AMT TRANSFORMER MODEL")
    print("\n1. Creating small model:")
    small_model = create_small_model()
    print("\n2. Creating medium model:")
    medium_model = create_medium_model()
    print("\n3. Creating large model:")
    large_model = create_large_model()
    print("\n4. Testing forward pass:")
    batch_size = 4
    n_mels = 229
    time_steps = 100
    
    dummy_input = torch.randn(batch_size, 1, n_mels, time_steps)
    pitch_pred, onset_pred = small_model(dummy_input)
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Pitch prediction shape: {pitch_pred.shape}")
    print(f"   Onset prediction shape: {onset_pred.shape}")
    print("Model tests passed!")
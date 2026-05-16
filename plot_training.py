import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import sys

def setup_style():
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (15, 10)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9


def load_data(checkpoint_dir):
    epoch_path = os.path.join(checkpoint_dir, 'epoch_log.csv')
    batch_path = os.path.join(checkpoint_dir, 'batch_log.csv')
    
    epoch_df = None
    batch_df = None
    
    if os.path.exists(epoch_path):
        epoch_df = pd.read_csv(epoch_path)
        print(f"Loaded epoch log: {len(epoch_df)} epochs")
    else:
        print(f"Epoch log not found: {epoch_path}")
    
    if os.path.exists(batch_path):
        batch_df = pd.read_csv(batch_path)
        print(f"Loaded batch log: {len(batch_df)} batches")
    else:
        print(f"Batch log not found: {batch_path}")
    
    return epoch_df, batch_df


def plot_loss_curves(epoch_df, output_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(epoch_df['epoch'], epoch_df['train_loss'], 
            label='Training Loss', linewidth=2, marker='o', markersize=4)
    ax.plot(epoch_df['epoch'], epoch_df['val_loss'], 
            label='Validation Loss', linewidth=2, marker='s', markersize=4)
    
    best_epoch = epoch_df.loc[epoch_df['val_loss'].idxmin(), 'epoch']
    best_val_loss = epoch_df['val_loss'].min()
    
    ax.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5, 
               label=f'Best Model (Epoch {best_epoch})')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training and Validation Loss Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax.annotate(f'Best: {best_val_loss:.4f}',
                xy=(best_epoch, best_val_loss),
                xytext=(10, 10),
                textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    return fig

def plot_accuracy_metrics(epoch_df, output_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(epoch_df['epoch'], epoch_df['pitch_acc'] * 100, 
            label='Pitch Accuracy', linewidth=2, marker='o', markersize=4)
    ax1.plot(epoch_df['epoch'], epoch_df['onset_acc'] * 100, 
            label='Onset Accuracy', linewidth=2, marker='s', markersize=4)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Pitch and Onset Accuracy Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epoch_df['epoch'], epoch_df['pitch_f1'] * 100, 
            label='Pitch F1-Score', linewidth=2, marker='o', markersize=4)
    ax2.plot(epoch_df['epoch'], epoch_df['onset_f1'] * 100, 
            label='Onset F1-Score', linewidth=2, marker='s', markersize=4)
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1-Score (%)')
    ax2.set_title('Pitch and Onset F1-Score Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    return fig

def plot_learning_rate(epoch_df, output_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(epoch_df['epoch'], epoch_df['learning_rate'], 
            linewidth=2, marker='o', markersize=4, color='orange')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.set_yscale('log')  # Log scale for LR
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    return fig

def plot_epoch_time(epoch_df, output_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Convert to hours
    epoch_hours = epoch_df['epoch_time_seconds'] / 3600
    
    ax.bar(epoch_df['epoch'], epoch_hours, alpha=0.7, color='steelblue')
    ax.axhline(y=epoch_hours.mean(), color='red', linestyle='--', 
               label=f'Average: {epoch_hours.mean():.2f}h')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Time (hours)')
    ax.set_title('Training Time Per Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    return fig


def plot_batch_loss_progression(batch_df, num_epochs_to_show=5, output_path=None):
    if batch_df is None or len(batch_df) == 0:
        print("No batch data available")
        return None
    
    fig, ax = plt.subplots(figsize=(15, 6))
    
    epochs = sorted(batch_df['epoch'].unique())
    epochs_to_plot = epochs[:num_epochs_to_show]
    
    for epoch in epochs_to_plot:
        epoch_data = batch_df[batch_df['epoch'] == epoch]
        ax.plot(epoch_data['batch'], epoch_data['loss'], 
               label=f'Epoch {epoch}', linewidth=2, alpha=0.7)
    
    ax.set_xlabel('Batch Number')
    ax.set_ylabel('Loss')
    ax.set_title(f'Loss Progression Within Epochs (First {num_epochs_to_show} Epochs)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    return fig

def plot_batch_time_analysis(batch_df, output_path=None):
    if batch_df is None or len(batch_df) == 0:
        print("No batch data available")
        return None
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    ax1.hist(batch_df['time_seconds'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.axvline(x=batch_df['time_seconds'].mean(), color='red', linestyle='--', 
                label=f'Mean: {batch_df["time_seconds"].mean():.2f}s')
    ax1.axvline(x=batch_df['time_seconds'].median(), color='orange', linestyle='--', 
                label=f'Median: {batch_df["time_seconds"].median():.2f}s')
    
    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Batch Processing Times')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    ax2.plot(range(len(batch_df)), batch_df['time_seconds'], 
            alpha=0.5, linewidth=1, color='steelblue')
    
    window = 100
    if len(batch_df) > window:
        rolling_mean = batch_df['time_seconds'].rolling(window=window).mean()
        ax2.plot(range(len(batch_df)), rolling_mean, 
                color='red', linewidth=2, label=f'{window}-batch moving average')
    
    ax2.set_xlabel('Batch Number (Global)')
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Batch Processing Time Over Training')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    return fig

def plot_comprehensive_dashboard(epoch_df, batch_df=None, output_path=None):
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Loss curves
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(epoch_df['epoch'], epoch_df['train_loss'], label='Train Loss', linewidth=2)
    ax1.plot(epoch_df['epoch'], epoch_df['val_loss'], label='Val Loss', linewidth=2)
    best_epoch = epoch_df.loc[epoch_df['val_loss'].idxmin(), 'epoch']
    ax1.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Learning rate
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(epoch_df['epoch'], epoch_df['learning_rate'], linewidth=2, color='orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Learning Rate')
    ax2.set_title('Learning Rate Schedule')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # 3. Accuracy
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(epoch_df['epoch'], epoch_df['pitch_acc'] * 100, label='Pitch', linewidth=2)
    ax3.plot(epoch_df['epoch'], epoch_df['onset_acc'] * 100, label='Onset', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title('Accuracy')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. F1-Score
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(epoch_df['epoch'], epoch_df['pitch_f1'] * 100, label='Pitch', linewidth=2)
    ax4.plot(epoch_df['epoch'], epoch_df['onset_f1'] * 100, label='Onset', linewidth=2)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('F1-Score (%)')
    ax4.set_title('F1-Score')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Epoch time
    ax5 = fig.add_subplot(gs[1, 2])
    epoch_hours = epoch_df['epoch_time_seconds'] / 3600
    ax5.bar(epoch_df['epoch'], epoch_hours, alpha=0.7, color='steelblue')
    ax5.axhline(y=epoch_hours.mean(), color='red', linestyle='--', linewidth=2)
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Time (hours)')
    ax5.set_title('Time Per Epoch')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Training summary text
    ax6 = fig.add_subplot(gs[2, :])
    ax6.axis('off')
    
    # Calculate statistics
    best_val_loss = epoch_df['val_loss'].min()
    best_val_epoch = epoch_df.loc[epoch_df['val_loss'].idxmin(), 'epoch']
    final_pitch_acc = epoch_df['pitch_acc'].iloc[-1] * 100
    final_onset_acc = epoch_df['onset_acc'].iloc[-1] * 100
    final_pitch_f1 = epoch_df['pitch_f1'].iloc[-1] * 100
    final_onset_f1 = epoch_df['onset_f1'].iloc[-1] * 100
    avg_epoch_time = epoch_df['epoch_time_seconds'].mean() / 3600
    total_time = epoch_df['epoch_time_seconds'].sum() / 3600
    
    summary_text = f"""
    TRAINING SUMMARY
    ════════════════════════════════════════════════════════════════════════════════
    
    EPOCHS COMPLETED: {len(epoch_df)}
    
    BEST MODEL:
       • Best Validation Loss: {best_val_loss:.4f} (Epoch {best_val_epoch})
       • Current Validation Loss: {epoch_df['val_loss'].iloc[-1]:.4f}
    
    CURRENT PERFORMANCE:
       • Pitch Accuracy: {final_pitch_acc:.2f}%  |  Pitch F1: {final_pitch_f1:.2f}%
       • Onset Accuracy: {final_onset_acc:.2f}%  |  Onset F1: {final_onset_f1:.2f}%
    
    TRAINING TIME:
       • Average per epoch: {avg_epoch_time:.2f} hours
       • Total time so far: {total_time:.1f} hours ({total_time/24:.1f} days)
    
    TRENDS:
       • Loss trend: {'Decreasing' if epoch_df['val_loss'].iloc[-1] < epoch_df['val_loss'].iloc[0] else 'Increasing'}
       • Accuracy trend: {'Improving' if epoch_df['pitch_acc'].iloc[-1] > epoch_df['pitch_acc'].iloc[0] else 'Declining'}
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
            fontsize=11, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.suptitle('AMT Training Dashboard', fontsize=16, fontweight='bold', y=0.995)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    return fig

def generate_all_plots(checkpoint_dir, output_dir=None):
    print("GENERATING TRAINING VISUALIZATIONS")
    
    if output_dir is None:
        output_dir = os.path.join(checkpoint_dir, 'plots')
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}\n")
    setup_style()
    epoch_df, batch_df = load_data(checkpoint_dir)
    if epoch_df is None:
        print("No epoch data found. Cannot generate plots.")
        return
    print()

    print("Generating plots...\n")
    
    # 1. Loss curves
    plot_loss_curves(epoch_df, os.path.join(output_dir, '1_loss_curves.png'))
    
    # 2. Accuracy metrics
    plot_accuracy_metrics(epoch_df, os.path.join(output_dir, '2_accuracy_metrics.png'))
    
    # 3. Learning rate
    plot_learning_rate(epoch_df, os.path.join(output_dir, '3_learning_rate.png'))
    
    # 4. Epoch time
    plot_epoch_time(epoch_df, os.path.join(output_dir, '4_epoch_time.png'))
    
    # 5. Batch loss progression (if batch data available)
    if batch_df is not None:
        plot_batch_loss_progression(batch_df, 
                                    num_epochs_to_show=5,
                                    output_path=os.path.join(output_dir, '5_batch_loss_progression.png'))
        plot_batch_time_analysis(batch_df, 
                                 output_path=os.path.join(output_dir, '6_batch_time_analysis.png'))
    
    # 6. Comprehensive dashboard
    plot_comprehensive_dashboard(epoch_df, batch_df,
                                 output_path=os.path.join(output_dir, '0_dashboard.png'))
    
    print("\n" + "="*80)
    print("ALL PLOTS GENERATED SUCCESSFULLY!")
    print("="*80)
    print(f"\nPlots saved to: {output_dir}")
    print("\nGenerated files:")
    for file in sorted(os.listdir(output_dir)):
        if file.endswith('.png'):
            print(f"   • {file}")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    print("\n" + "="*80)
    print("AMT TRAINING VISUALIZATION TOOL")
    print("="*80 + "\n")
    
    if len(sys.argv) > 1:
        checkpoint_dir = sys.argv[1]
        print(f"Using checkpoint directory from command line: {checkpoint_dir}")
    else:
        print("Please enter the path to your checkpoint directory")
        print("(where epoch_log.csv and batch_log.csv are located)")
        print("\nExample paths:")
        
        checkpoint_dir = input("Enter checkpoint directory path: ").strip()
        
        checkpoint_dir = checkpoint_dir.strip('"').strip("'")
        
        if not os.path.exists(checkpoint_dir):
            print(f"\nERROR: Directory does not exist: {checkpoint_dir}")
            print("\nPlease check the path and try again.")
            input("\nPress Enter to exit...")
            sys.exit(1)
        
        epoch_log = os.path.join(checkpoint_dir, 'epoch_log.csv')
        batch_log = os.path.join(checkpoint_dir, 'batch_log.csv')
        
        if not os.path.exists(epoch_log):
            print(f"\nWARNING: epoch_log.csv not found in {checkpoint_dir}")
            print("Make sure you're pointing to the correct checkpoint directory.")
            
            response = input("\nContinue anyway? (y/n): ").lower()
            if response != 'y':
                print("\nExiting...")
                sys.exit(0)
    
    print()
    
    try:
        generate_all_plots(checkpoint_dir)
        
        print("\nSUCCESS! All plots generated.")
        print("\nOpen the 'plots' folder in your checkpoint directory to view them!")
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        print("\nFull error details:")
        import traceback
        traceback.print_exc()
    
    input("\n\nPress Enter to exit...")
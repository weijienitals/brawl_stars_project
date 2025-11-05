import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class VideoDataset(Dataset):
    def __init__(self, data_files, processor=None):
        self.data_files = data_files
        self.processor = processor
    
    def __len__(self):
        return len(self.data_files)
    
    def __getitem__(self, idx):
        # Load preprocessed video tensor
        data = torch.load(self.data_files[idx]['file'])
        frames = data['frames']  # (C, T, H, W)
        label = data['label']
        
        # Rearrange to (T, C, H, W) for VideoMAE
        frames = frames.permute(1, 0, 2, 3)
        
        # Normalize using ImageNet stats (VideoMAE expects this)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frames = (frames - mean) / std
        
        return frames, label

class FrozenVideoClassifier(nn.Module):
    """
    Video classifier with FROZEN backbone
    Only the classification head is trainable
    """
    def __init__(self, num_classes, model_name="MCG-NJU/videomae-base"):
        super().__init__()
        
        # Load pre-trained VideoMAE
        print(f"Loading pre-trained model: {model_name}")
        self.model = VideoMAEForVideoClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )
        
        # FREEZE the entire backbone
        for name, param in self.model.named_parameters():
            if 'classifier' not in name:  # Don't freeze classifier
                param.requires_grad = False
        
        # Count trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    def forward(self, pixel_values):
        return self.model(pixel_values).logits

def train_model(model, train_loader, val_loader, num_epochs=30, device='cuda'):
    """Train the model"""
    model = model.to(device)
    
    # Only optimize the classifier head
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,  # Higher LR since we're only training the head
        weight_decay=1e-4
    )
    
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0
    patience = 7
    
    train_losses = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for frames, labels in pbar:
            frames = frames.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(frames)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            preds = outputs.argmax(dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for frames, labels in pbar:
                frames = frames.to(device)
                labels = labels.to(device)
                
                outputs = model(frames)
                preds = outputs.argmax(dim=1)
                
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_acc = accuracy_score(val_labels, val_preds)
        val_accuracies.append(val_acc)
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Acc: {val_acc:.4f}")
        
        # Learning rate scheduling
        scheduler.step(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"✅ New best model! Val Acc: {val_acc:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{patience})")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n⏹️ Early stopping triggered after {epoch+1} epochs")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✅ Loaded best model with Val Acc: {best_val_acc:.4f}")
    
    return model, train_losses, val_accuracies

def evaluate_model(model, test_loader, class_names, device='cuda'):
    """Evaluate model on test set"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for frames, labels in tqdm(test_loader, desc="Testing"):
            frames = frames.to(device)
            outputs = model(frames)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=class_names)
    cm = confusion_matrix(all_labels, all_preds)
    
    print("\n" + "="*50)
    print("TEST SET RESULTS")
    print("="*50)
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix (Accuracy: {accuracy:.4f})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("\n✅ Confusion matrix saved to confusion_matrix.png")
    
    return accuracy, report, cm

def main():
    # Configuration
    PROCESSED_DATA_DIR = "../processed_videos"  # Where prepare_data.py saved files
    BATCH_SIZE = 4  # Small batch size for memory efficiency
    NUM_EPOCHS = 30
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Using device: {DEVICE}")
    
    # Load metadata
    metadata_path = Path(PROCESSED_DATA_DIR) / 'metadata.json'
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"\nDataset Info:")
    print(f"Total videos: {metadata['num_videos']}")
    print(f"Classes: {metadata['classes']}")
    
    # Split data
    data = metadata['data']
    train_val_data, test_data = train_test_split(data, test_size=0.15, random_state=42, 
                                                   stratify=[d['label'] for d in data])
    train_data, val_data = train_test_split(train_val_data, test_size=0.18, random_state=42,
                                             stratify=[d['label'] for d in train_val_data])
    
    print(f"\nData splits:")
    print(f"Train: {len(train_data)} videos")
    print(f"Val: {len(val_data)} videos")
    print(f"Test: {len(test_data)} videos")
    
    # Create datasets
    train_dataset = VideoDataset(train_data)
    val_dataset = VideoDataset(val_data)
    test_dataset = VideoDataset(test_data)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Create model
    model = FrozenVideoClassifier(num_classes=metadata['num_classes'])
    
    # Train
    print("\n" + "="*50)
    print("STARTING TRAINING")
    print("="*50)
    model, train_losses, val_accuracies = train_model(
        model, train_loader, val_loader, 
        num_epochs=NUM_EPOCHS, device=DEVICE
    )
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'metadata': metadata,
        'train_losses': train_losses,
        'val_accuracies': val_accuracies
    }, 'video_classifier.pth')
    print("\n✅ Model saved to video_classifier.pth")
    
    # Evaluate on test set
    accuracy, report, cm = evaluate_model(model, test_loader, metadata['classes'], device=DEVICE)
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies)
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    print("✅ Training curves saved to training_curves.png")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)

if __name__ == "__main__":
    main()
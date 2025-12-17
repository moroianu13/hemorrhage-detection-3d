#!/usr/bin/env python3
"""
Train 3D Hemorrhage Detection Model with Data Augmentation
Augmentation increases effective training data size
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm
import random

# Configuration
DATA_DIR = "../data/ct-with-masks/computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0"
PATIENTS_DIR = os.path.join(DATA_DIR, "Patients_CT")
LABELS_FILE = os.path.join(DATA_DIR, "hemorrhage_diagnosis.csv")
CHECKPOINT_DIR = "../checkpoints"
BATCH_SIZE = 6
NUM_EPOCHS = 25  # More epochs with augmentation
LEARNING_RATE = 0.0001
SLICES_PER_VOLUME = 16

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Augmentation transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    # Data augmentation
    transforms.RandomRotation(10),  # Slight rotation
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Slight shifts
    transforms.RandomHorizontalFlip(p=0.5),  # Flip (brain symmetry)
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Brightness/contrast variation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

class CTVolumeDatasetAugmented(Dataset):
    """Dataset with data augmentation and slice sampling"""
    
    def __init__(self, patient_ids, labels_df, data_dir, transform=None, augment=False):
        self.patient_ids = patient_ids
        self.labels_df = labels_df
        self.data_dir = data_dir
        self.transform = transform
        self.augment = augment
    
    def __len__(self):
        # With augmentation, each epoch sees different slice selections
        return len(self.patient_ids) * (3 if self.augment else 1)
    
    def __getitem__(self, idx):
        # Map augmented index back to patient
        patient_idx = idx % len(self.patient_ids)
        patient_id = self.patient_ids[patient_idx]
        patient_dir = os.path.join(self.data_dir, f"{patient_id:03d}", "brain")
        
        # Get all slices
        slice_files = sorted([f for f in os.listdir(patient_dir) if f.endswith('.jpg') and 'HGE' not in f])
        total_slices = len(slice_files)
        
        # Random starting point for augmentation
        if self.augment and total_slices > SLICES_PER_VOLUME:
            max_start = total_slices - SLICES_PER_VOLUME
            start_idx = random.randint(0, max_start)
        else:
            start_idx = max(0, (total_slices - SLICES_PER_VOLUME) // 2)
        
        end_idx = start_idx + SLICES_PER_VOLUME
        selected_files = slice_files[start_idx:end_idx]
        
        # Load and transform slices
        volume = []
        for slice_file in selected_files[:SLICES_PER_VOLUME]:
            img_path = os.path.join(patient_dir, slice_file)
            img = Image.open(img_path).convert('RGB')
            
            if self.transform:
                img_tensor = self.transform(img)
            else:
                img_tensor = transforms.ToTensor()(img)
            
            volume.append(img_tensor)
        
        # Pad if necessary
        while len(volume) < SLICES_PER_VOLUME:
            volume.append(torch.zeros_like(volume[0]))
        
        volume_tensor = torch.stack(volume)
        
        # Get label
        patient_labels = self.labels_df[self.labels_df['PatientNumber'] == patient_id]
        has_hemorrhage = (patient_labels['No_Hemorrhage'] == 0).any()
        label = 1 if has_hemorrhage else 0
        
        return volume_tensor, label, patient_id

class CNN3DModel(nn.Module):
    """3D CNN with dropout for regularization"""
    
    def __init__(self, dropout=0.5):
        super(CNN3DModel, self).__init__()
        
        resnet = models.resnet18(pretrained=True)
        self.slice_encoder = nn.Sequential(*list(resnet.children())[:-1])
        
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        batch_size, num_slices, c, h, w = x.shape
        x = x.view(batch_size * num_slices, c, h, w)
        features = self.slice_encoder(x)
        features = features.view(batch_size, num_slices, -1)
        features = features.permute(0, 2, 1)
        features = self.temporal_conv(features)
        features = features.squeeze(-1)
        output = self.classifier(features)
        return output.squeeze(-1)

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for volumes, labels, patient_ids in tqdm(dataloader, desc="Training"):
        volumes = volumes.to(device)
        labels = labels.float().to(device)
        
        optimizer.zero_grad()
        outputs = model(volumes)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        all_preds.extend((outputs > 0.5).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), accuracy

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for volumes, labels, patient_ids in tqdm(dataloader, desc="Validating"):
            volumes = volumes.to(device)
            labels = labels.float().to(device)
            
            outputs = model(volumes)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            all_probs.extend(outputs.cpu().numpy())
            all_preds.extend((outputs > 0.5).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'loss': total_loss / len(dataloader),
        'accuracy': accuracy,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity
    }

def main():
    print("🧠 Training 3D Hemorrhage Model with Data Augmentation")
    print("=" * 60)
    
    # Load labels
    print("\n📊 Loading dataset...")
    labels_df = pd.read_csv(LABELS_FILE)
    all_patients = sorted(labels_df['PatientNumber'].unique())
    print(f"Total patients: {len(all_patients)}")
    
    # Count cases
    hemorrhage_patients = []
    normal_patients = []
    for patient_id in all_patients:
        patient_labels = labels_df[labels_df['PatientNumber'] == patient_id]
        if (patient_labels['No_Hemorrhage'] == 0).any():
            hemorrhage_patients.append(patient_id)
        else:
            normal_patients.append(patient_id)
    
    print(f"Hemorrhage cases: {len(hemorrhage_patients)}")
    print(f"Normal cases: {len(normal_patients)}")
    
    # Split
    train_patients, val_patients = train_test_split(
        all_patients, test_size=0.2, random_state=42,
        stratify=[1 if p in hemorrhage_patients else 0 for p in all_patients]
    )
    
    print(f"Training: {len(train_patients)} patients")
    print(f"Validation: {len(val_patients)} patients")
    print(f"With augmentation: {len(train_patients) * 3} effective training samples per epoch")
    
    # Create datasets with augmentation
    train_dataset = CTVolumeDatasetAugmented(
        train_patients, labels_df, PATIENTS_DIR, 
        transform=train_transform, augment=True
    )
    val_dataset = CTVolumeDatasetAugmented(
        val_patients, labels_df, PATIENTS_DIR,
        transform=val_transform, augment=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Using device: {device}")
    
    model = CNN3DModel(dropout=0.5).to(device)
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    # Training loop
    print(f"\n🎯 Training for {NUM_EPOCHS} epochs with augmentation...")
    best_auc = 0
    patience_counter = 0
    patience_limit = 7
    
    train_losses, val_losses = [], []
    train_accs, val_accs, val_aucs = [], [], []
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_metrics['loss'])
        train_accs.append(train_acc)
        val_accs.append(val_metrics['accuracy'])
        val_aucs.append(val_metrics['auc'])
        
        print(f"Train Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"AUC: {val_metrics['auc']:.4f}, Sensitivity: {val_metrics['sensitivity']:.4f}, Specificity: {val_metrics['specificity']:.4f}")
        
        # Learning rate scheduling
        scheduler.step(val_metrics['auc'])
        
        # Save best model
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'auc': best_auc,
                'metrics': val_metrics
            }, os.path.join(CHECKPOINT_DIR, 'hemorrhage_3d_augmented_model.pth'))
            print(f"✅ Saved best model (AUC: {best_auc:.4f})")
        else:
            patience_counter += 1
            print(f"Patience: {patience_counter}/{patience_limit}")
            
            if patience_counter >= patience_limit:
                print("\n⏹️  Early stopping triggered")
                break
    
    # Plot training curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(train_losses, label='Train Loss', linewidth=2)
    axes[0].plot(val_losses, label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].set_title('Training and Validation Loss')
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(train_accs, label='Train Accuracy', linewidth=2)
    axes[1].plot(val_accs, label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].grid(alpha=0.3)
    
    axes[2].plot(val_aucs, label='Validation AUC', color='purple', linewidth=2)
    axes[2].axhline(y=best_auc, color='red', linestyle='--', label=f'Best AUC: {best_auc:.3f}')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('AUC')
    axes[2].legend()
    axes[2].set_title('Validation AUC over Training')
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'training_curves_augmented.png'), dpi=300)
    print(f"\n📈 Training curves saved")
    
    print(f"\n✅ Training complete! Best AUC: {best_auc:.4f}")
    print(f"Model saved to {CHECKPOINT_DIR}/hemorrhage_3d_augmented_model.pth")
    print(f"\n💡 Data augmentation summary:")
    print(f"   - Original training patients: {len(train_patients)}")
    print(f"   - Effective samples per epoch: {len(train_patients) * 3}")
    print(f"   - Augmentations: rotation, translation, flip, brightness/contrast")

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Train 3D Hemorrhage Detection Model
Uses CT volumes (multi-slice) for realistic clinical AI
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

# Configuration
DATA_DIR = "../data/ct-with-masks/computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0"
PATIENTS_DIR = os.path.join(DATA_DIR, "Patients_CT")
LABELS_FILE = os.path.join(DATA_DIR, "hemorrhage_diagnosis.csv")
CHECKPOINT_DIR = "../checkpoints"
BATCH_SIZE = 8
NUM_EPOCHS = 15
LEARNING_RATE = 0.0001
SLICES_PER_VOLUME = 16  # Use middle 16 slices from each patient

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class CTVolumeDataset(Dataset):
    """Dataset that loads CT volumes (multiple slices per patient)"""
    
    def __init__(self, patient_ids, labels_df, data_dir, transform=None):
        self.patient_ids = patient_ids
        self.labels_df = labels_df
        self.data_dir = data_dir
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),  # Convert to 3 channels
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def __len__(self):
        return len(self.patient_ids)
    
    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        patient_dir = os.path.join(self.data_dir, f"{patient_id:03d}", "brain")
        
        # Get all slices for this patient
        slice_files = sorted([f for f in os.listdir(patient_dir) if f.endswith('.jpg') and 'HGE' not in f])
        
        # Select middle slices (most likely to contain hemorrhage)
        total_slices = len(slice_files)
        start_idx = max(0, (total_slices - SLICES_PER_VOLUME) // 2)
        end_idx = start_idx + SLICES_PER_VOLUME
        selected_files = slice_files[start_idx:end_idx]
        
        # Load and stack slices
        volume = []
        for slice_file in selected_files[:SLICES_PER_VOLUME]:
            img_path = os.path.join(patient_dir, slice_file)
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(img)
            volume.append(img_tensor)
        
        # Pad if fewer slices
        while len(volume) < SLICES_PER_VOLUME:
            volume.append(torch.zeros_like(volume[0]))
        
        # Stack into 4D tensor (slices, channels, height, width)
        volume_tensor = torch.stack(volume)
        
        # Get label (any hemorrhage in this patient?)
        patient_labels = self.labels_df[self.labels_df['PatientNumber'] == patient_id]
        has_hemorrhage = (patient_labels['No_Hemorrhage'] == 0).any()
        label = 1 if has_hemorrhage else 0
        
        return volume_tensor, label, patient_id

class CNN3DModel(nn.Module):
    """3D CNN for processing CT volumes"""
    
    def __init__(self):
        super(CNN3DModel, self).__init__()
        
        # Use ResNet18 as slice encoder
        resnet = models.resnet18(pretrained=True)
        self.slice_encoder = nn.Sequential(*list(resnet.children())[:-1])  # Remove final FC layer
        
        # 3D aggregation
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x shape: (batch, slices, channels, height, width)
        batch_size, num_slices, c, h, w = x.shape
        
        # Process each slice independently
        x = x.view(batch_size * num_slices, c, h, w)
        features = self.slice_encoder(x)  # (batch*slices, 512, 1, 1)
        features = features.view(batch_size, num_slices, -1)  # (batch, slices, 512)
        
        # Aggregate across slices
        features = features.permute(0, 2, 1)  # (batch, 512, slices)
        features = self.temporal_conv(features)  # (batch, 128, 1)
        features = features.squeeze(-1)  # (batch, 128)
        
        # Classify
        output = self.classifier(features)
        return output.squeeze(-1)  # Always return 1D tensor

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
    print("🧠 Training 3D Hemorrhage Detection Model")
    print("=" * 60)
    
    # Load labels
    print("\n📊 Loading dataset...")
    labels_df = pd.read_csv(LABELS_FILE)
    
    # Get unique patients
    all_patients = sorted(labels_df['PatientNumber'].unique())
    print(f"Total patients: {len(all_patients)}")
    
    # Count hemorrhage cases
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
    
    # Split into train/val
    train_patients, val_patients = train_test_split(
        all_patients, test_size=0.2, random_state=42,
        stratify=[1 if p in hemorrhage_patients else 0 for p in all_patients]
    )
    
    print(f"Training: {len(train_patients)} patients")
    print(f"Validation: {len(val_patients)} patients")
    
    # Create datasets
    train_dataset = CTVolumeDataset(train_patients, labels_df, PATIENTS_DIR)
    val_dataset = CTVolumeDataset(val_patients, labels_df, PATIENTS_DIR)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Using device: {device}")
    
    model = CNN3DModel().to(device)
    
    # Loss and optimizer (use BCELoss since model has sigmoid)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    print(f"\n🎯 Training for {NUM_EPOCHS} epochs...")
    best_auc = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_metrics['loss'])
        train_accs.append(train_acc)
        val_accs.append(val_metrics['accuracy'])
        
        print(f"Train Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"AUC: {val_metrics['auc']:.4f}, Sensitivity: {val_metrics['sensitivity']:.4f}, Specificity: {val_metrics['specificity']:.4f}")
        
        # Save best model
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'auc': best_auc,
                'metrics': val_metrics
            }, os.path.join(CHECKPOINT_DIR, 'hemorrhage_3d_model.pth'))
            print(f"✅ Saved best model (AUC: {best_auc:.4f})")
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Training and Validation Accuracy')
    
    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'training_curves.png'))
    print(f"\n📈 Training curves saved to {CHECKPOINT_DIR}/training_curves.png")
    
    print(f"\n✅ Training complete! Best AUC: {best_auc:.4f}")
    print(f"Model saved to {CHECKPOINT_DIR}/hemorrhage_3d_model.pth")

if __name__ == '__main__':
    main()

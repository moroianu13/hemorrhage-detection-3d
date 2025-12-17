#!/usr/bin/env python3
"""
Evaluate trained hemorrhage detection model with detailed metrics and visualizations
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    average_precision_score, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Import dataset and model from training script
import sys
sys.path.append('.')

# Configuration
DATA_DIR = "../data/ct-with-masks/computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0"
PATIENTS_DIR = os.path.join(DATA_DIR, "Patients_CT")
LABELS_FILE = os.path.join(DATA_DIR, "hemorrhage_diagnosis.csv")
CHECKPOINT_FILE = "../checkpoints/hemorrhage_3d_model.pth"
OUTPUT_DIR = "../checkpoints"
BATCH_SIZE = 8
SLICES_PER_VOLUME = 16

class CTVolumeDataset:
    """Dataset that loads CT volumes (multiple slices per patient)"""
    
    def __init__(self, patient_ids, labels_df, data_dir, transform=None):
        self.patient_ids = patient_ids
        self.labels_df = labels_df
        self.data_dir = data_dir
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def __len__(self):
        return len(self.patient_ids)
    
    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        patient_dir = os.path.join(self.data_dir, f"{patient_id:03d}", "brain")
        
        slice_files = sorted([f for f in os.listdir(patient_dir) if f.endswith('.jpg') and 'HGE' not in f])
        total_slices = len(slice_files)
        start_idx = max(0, (total_slices - SLICES_PER_VOLUME) // 2)
        end_idx = start_idx + SLICES_PER_VOLUME
        selected_files = slice_files[start_idx:end_idx]
        
        volume = []
        for slice_file in selected_files[:SLICES_PER_VOLUME]:
            img_path = os.path.join(patient_dir, slice_file)
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(img)
            volume.append(img_tensor)
        
        while len(volume) < SLICES_PER_VOLUME:
            volume.append(torch.zeros_like(volume[0]))
        
        volume_tensor = torch.stack(volume)
        patient_labels = self.labels_df[self.labels_df['PatientNumber'] == patient_id]
        has_hemorrhage = (patient_labels['No_Hemorrhage'] == 0).any()
        label = 1 if has_hemorrhage else 0
        
        return volume_tensor, label, patient_id

class CNN3DModel(nn.Module):
    """3D CNN for processing CT volumes"""
    
    def __init__(self):
        super(CNN3DModel, self).__init__()
        resnet = models.resnet18(pretrained=False)
        self.slice_encoder = nn.Sequential(*list(resnet.children())[:-1])
        
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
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

def evaluate_model(model, dataloader, device):
    """Get predictions and labels for all samples"""
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    all_patient_ids = []
    
    with torch.no_grad():
        for volumes, labels, patient_ids in tqdm(dataloader, desc="Evaluating"):
            volumes = volumes.to(device)
            outputs = model(volumes)
            
            all_probs.extend(outputs.cpu().numpy())
            all_preds.extend((outputs > 0.5).cpu().numpy())
            all_labels.extend(labels.numpy())
            all_patient_ids.extend(patient_ids.numpy())
    
    return np.array(all_probs), np.array(all_preds), np.array(all_labels), np.array(all_patient_ids)

def main():
    print("📊 Evaluating Hemorrhage Detection Model")
    print("=" * 60)
    
    # Load data
    labels_df = pd.read_csv(LABELS_FILE)
    all_patients = sorted(labels_df['PatientNumber'].unique())
    
    hemorrhage_patients = []
    normal_patients = []
    for patient_id in all_patients:
        patient_labels = labels_df[labels_df['PatientNumber'] == patient_id]
        if (patient_labels['No_Hemorrhage'] == 0).any():
            hemorrhage_patients.append(patient_id)
        else:
            normal_patients.append(patient_id)
    
    # Same split as training
    train_patients, val_patients = train_test_split(
        all_patients, test_size=0.2, random_state=42,
        stratify=[1 if p in hemorrhage_patients else 0 for p in all_patients]
    )
    
    val_dataset = CTVolumeDataset(val_patients, labels_df, PATIENTS_DIR)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = CNN3DModel().to(device)
    checkpoint = torch.load(CHECKPOINT_FILE, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded model from epoch {checkpoint['epoch']+1}")
    print(f"   Best AUC: {checkpoint['metrics']['auc']:.4f}")
    
    # Get predictions
    probs, preds, labels, patient_ids = evaluate_model(model, val_loader, device)
    
    # Class distribution
    print(f"\n📈 Class Distribution in Validation Set:")
    print(f"   Hemorrhage cases: {labels.sum()}")
    print(f"   Normal cases: {len(labels) - labels.sum()}")
    print(f"   Total: {len(labels)}")
    
    # Create figure with all plots
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Confusion Matrix
    ax1 = plt.subplot(2, 3, 1)
    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['Normal', 'Hemorrhage'],
                yticklabels=['Normal', 'Hemorrhage'])
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('Actual')
    ax1.set_title('Confusion Matrix')
    
    # Calculate metrics from confusion matrix
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Add text box with metrics
    textstr = f'Accuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\nRecall/Sensitivity: {recall:.3f}\nSpecificity: {specificity:.3f}\nF1-Score: {f1:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.02, 0.98, textstr, transform=fig.transFigure, fontsize=10,
            verticalalignment='top', bbox=props)
    
    # 2. ROC Curve
    ax2 = plt.subplot(2, 3, 2)
    fpr, tpr, thresholds = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve')
    ax2.legend(loc="lower right")
    ax2.grid(alpha=0.3)
    
    # 3. Precision-Recall Curve
    ax3 = plt.subplot(2, 3, 3)
    precision_vals, recall_vals, pr_thresholds = precision_recall_curve(labels, probs)
    avg_precision = average_precision_score(labels, probs)
    ax3.plot(recall_vals, precision_vals, color='blue', lw=2, label=f'PR curve (AP = {avg_precision:.3f})')
    ax3.set_xlim([0.0, 1.0])
    ax3.set_ylim([0.0, 1.05])
    ax3.set_xlabel('Recall')
    ax3.set_ylabel('Precision')
    ax3.set_title('Precision-Recall Curve')
    ax3.legend(loc="lower left")
    ax3.grid(alpha=0.3)
    
    # 4. Class Distribution Bar Chart
    ax4 = plt.subplot(2, 3, 4)
    class_counts = [len(labels) - labels.sum(), labels.sum()]
    bars = ax4.bar(['Normal', 'Hemorrhage'], class_counts, color=['#2ecc71', '#e74c3c'])
    ax4.set_ylabel('Number of Patients')
    ax4.set_title('Validation Set Class Distribution')
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')
    
    # 5. Prediction Probability Distribution
    ax5 = plt.subplot(2, 3, 5)
    ax5.hist(probs[labels == 0], bins=20, alpha=0.6, label='Normal', color='green', edgecolor='black')
    ax5.hist(probs[labels == 1], bins=20, alpha=0.6, label='Hemorrhage', color='red', edgecolor='black')
    ax5.axvline(x=0.5, color='black', linestyle='--', label='Threshold')
    ax5.set_xlabel('Predicted Probability')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Prediction Distribution')
    ax5.legend()
    
    # 6. Performance Metrics Bar Chart
    ax6 = plt.subplot(2, 3, 6)
    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'F1-Score': f1,
        'AUC': roc_auc
    }
    colors = ['#3498db', '#9b59b6', '#e74c3c', '#2ecc71', '#f39c12', '#1abc9c']
    bars = ax6.barh(list(metrics.keys()), list(metrics.values()), color=colors)
    ax6.set_xlim([0, 1])
    ax6.set_xlabel('Score')
    ax6.set_title('Performance Metrics')
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax6.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.3f}',
                ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'evaluation_report.png'), dpi=300, bbox_inches='tight')
    print(f"\n✅ Evaluation report saved to {OUTPUT_DIR}/evaluation_report.png")
    
    # Print detailed classification report
    print("\n📋 Classification Report:")
    print(classification_report(labels, preds, target_names=['Normal', 'Hemorrhage'], digits=3))
    
    # Print summary statistics
    print("\n📊 Summary Statistics:")
    print(f"   True Positives: {tp}")
    print(f"   True Negatives: {tn}")
    print(f"   False Positives: {fp}")
    print(f"   False Negatives: {fn}")
    print(f"\n   ROC-AUC: {roc_auc:.4f}")
    print(f"   Average Precision: {avg_precision:.4f}")

if __name__ == '__main__':
    main()

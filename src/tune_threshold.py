#!/usr/bin/env python3
"""
Threshold Tuning for Hemorrhage Detection Model
Find optimal classification threshold based on different objectives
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
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Configuration
DATA_DIR = "../data/ct-with-masks/computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0"
PATIENTS_DIR = os.path.join(DATA_DIR, "Patients_CT")
LABELS_FILE = os.path.join(DATA_DIR, "hemorrhage_diagnosis.csv")
CHECKPOINT_FILE = "../checkpoints/hemorrhage_3d_model.pth"
OUTPUT_DIR = "../checkpoints"
BATCH_SIZE = 8
SLICES_PER_VOLUME = 16

class CTVolumeDataset:
    """Dataset that loads CT volumes"""
    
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

def evaluate_threshold(y_true, y_probs, threshold):
    """Evaluate metrics at a specific threshold"""
    y_pred = (y_probs >= threshold).astype(int)
    
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        # Handle edge cases where all predictions are one class
        if len(np.unique(y_pred)) == 1:
            if y_pred[0] == 0:
                tn = np.sum(y_true == 0)
                fp = 0
                fn = np.sum(y_true == 1)
                tp = 0
            else:
                tn = 0
                fp = np.sum(y_true == 0)
                fn = 0
                tp = np.sum(y_true == 1)
        else:
            return None
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Youden's J statistic (sensitivity + specificity - 1)
    youden = recall + specificity - 1
    
    return {
        'threshold': threshold,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'f1': f1,
        'youden': youden,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn
    }

def get_predictions(model, dataloader, device):
    """Get predictions and labels"""
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for volumes, labels, patient_ids in tqdm(dataloader, desc="Getting predictions"):
            volumes = volumes.to(device)
            outputs = model(volumes)
            all_probs.extend(outputs.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(all_probs), np.array(all_labels)

def main():
    print("🎯 Threshold Tuning for Hemorrhage Detection")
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
    
    train_patients, val_patients = train_test_split(
        all_patients, test_size=0.2, random_state=42,
        stratify=[1 if p in hemorrhage_patients else 0 for p in all_patients]
    )
    
    val_dataset = CTVolumeDataset(val_patients, labels_df, PATIENTS_DIR)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    model = CNN3DModel().to(device)
    checkpoint = torch.load(CHECKPOINT_FILE, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Get predictions
    probs, labels = get_predictions(model, val_loader, device)
    
    print(f"Validation set: {len(labels)} patients")
    print(f"  Hemorrhage: {labels.sum()}")
    print(f"  Normal: {len(labels) - labels.sum()}\n")
    
    # Test thresholds from 0.1 to 0.9
    thresholds = np.arange(0.1, 0.95, 0.05)
    results = []
    
    for thresh in thresholds:
        metrics = evaluate_threshold(labels, probs, thresh)
        if metrics:
            results.append(metrics)
    
    results_df = pd.DataFrame(results)
    
    # Find optimal thresholds for different objectives
    best_f1_idx = results_df['f1'].idxmax()
    best_acc_idx = results_df['accuracy'].idxmax()
    best_youden_idx = results_df['youden'].idxmax()
    
    # High sensitivity (catch all hemorrhages, minimize FN)
    high_sens_df = results_df[results_df['recall'] >= 0.85]
    if len(high_sens_df) > 0:
        best_high_sens_idx = high_sens_df['f1'].idxmax()
    else:
        best_high_sens_idx = results_df['recall'].idxmax()
    
    # High specificity (minimize false alarms, minimize FP)
    high_spec_df = results_df[results_df['specificity'] >= 0.85]
    if len(high_spec_df) > 0:
        best_high_spec_idx = high_spec_df['f1'].idxmax()
    else:
        best_high_spec_idx = results_df['specificity'].idxmax()
    
    print("🎯 Optimal Thresholds for Different Objectives:")
    print("=" * 60)
    
    print(f"\n1. Best F1-Score (Balance precision & recall):")
    print(f"   Threshold: {results_df.loc[best_f1_idx, 'threshold']:.3f}")
    print(f"   F1: {results_df.loc[best_f1_idx, 'f1']:.3f} | Acc: {results_df.loc[best_f1_idx, 'accuracy']:.3f}")
    print(f"   Recall: {results_df.loc[best_f1_idx, 'recall']:.3f} | Precision: {results_df.loc[best_f1_idx, 'precision']:.3f}")
    print(f"   FN: {results_df.loc[best_f1_idx, 'fn']:.0f} | FP: {results_df.loc[best_f1_idx, 'fp']:.0f}")
    
    print(f"\n2. Best Accuracy:")
    print(f"   Threshold: {results_df.loc[best_acc_idx, 'threshold']:.3f}")
    print(f"   Accuracy: {results_df.loc[best_acc_idx, 'accuracy']:.3f} | F1: {results_df.loc[best_acc_idx, 'f1']:.3f}")
    print(f"   Recall: {results_df.loc[best_acc_idx, 'recall']:.3f} | Precision: {results_df.loc[best_acc_idx, 'precision']:.3f}")
    print(f"   FN: {results_df.loc[best_acc_idx, 'fn']:.0f} | FP: {results_df.loc[best_acc_idx, 'fp']:.0f}")
    
    print(f"\n3. Best Youden's Index (Clinical balance):")
    print(f"   Threshold: {results_df.loc[best_youden_idx, 'threshold']:.3f}")
    print(f"   Youden: {results_df.loc[best_youden_idx, 'youden']:.3f} | Acc: {results_df.loc[best_youden_idx, 'accuracy']:.3f}")
    print(f"   Sensitivity: {results_df.loc[best_youden_idx, 'recall']:.3f} | Specificity: {results_df.loc[best_youden_idx, 'specificity']:.3f}")
    print(f"   FN: {results_df.loc[best_youden_idx, 'fn']:.0f} | FP: {results_df.loc[best_youden_idx, 'fp']:.0f}")
    
    print(f"\n4. High Sensitivity (Minimize missed hemorrhages - CLINICAL PRIORITY):")
    print(f"   Threshold: {results_df.loc[best_high_sens_idx, 'threshold']:.3f}")
    print(f"   Sensitivity: {results_df.loc[best_high_sens_idx, 'recall']:.3f} | Specificity: {results_df.loc[best_high_sens_idx, 'specificity']:.3f}")
    print(f"   F1: {results_df.loc[best_high_sens_idx, 'f1']:.3f} | Acc: {results_df.loc[best_high_sens_idx, 'accuracy']:.3f}")
    print(f"   FN: {results_df.loc[best_high_sens_idx, 'fn']:.0f} | FP: {results_df.loc[best_high_sens_idx, 'fp']:.0f}")
    
    print(f"\n5. High Specificity (Minimize false alarms):")
    print(f"   Threshold: {results_df.loc[best_high_spec_idx, 'threshold']:.3f}")
    print(f"   Specificity: {results_df.loc[best_high_spec_idx, 'specificity']:.3f} | Sensitivity: {results_df.loc[best_high_spec_idx, 'recall']:.3f}")
    print(f"   F1: {results_df.loc[best_high_spec_idx, 'f1']:.3f} | Acc: {results_df.loc[best_high_spec_idx, 'accuracy']:.3f}")
    print(f"   FN: {results_df.loc[best_high_spec_idx, 'fn']:.0f} | FP: {results_df.loc[best_high_spec_idx, 'fp']:.0f}")
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(18, 10))
    
    # 1. Metrics vs Threshold
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(results_df['threshold'], results_df['accuracy'], 'b-o', label='Accuracy', linewidth=2)
    ax1.plot(results_df['threshold'], results_df['f1'], 'g-s', label='F1-Score', linewidth=2)
    ax1.plot(results_df['threshold'], results_df['recall'], 'r-^', label='Sensitivity', linewidth=2)
    ax1.plot(results_df['threshold'], results_df['specificity'], 'm-v', label='Specificity', linewidth=2)
    ax1.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default (0.5)')
    ax1.axvline(x=results_df.loc[best_f1_idx, 'threshold'], color='green', linestyle='--', alpha=0.7, label=f'Best F1 ({results_df.loc[best_f1_idx, "threshold"]:.2f})')
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('Score')
    ax1.set_title('Metrics vs Threshold')
    ax1.legend(loc='best', fontsize=8)
    ax1.grid(alpha=0.3)
    
    # 2. Precision-Recall Tradeoff
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(results_df['threshold'], results_df['precision'], 'b-o', label='Precision', linewidth=2)
    ax2.plot(results_df['threshold'], results_df['recall'], 'r-s', label='Recall', linewidth=2)
    ax2.axvline(x=results_df.loc[best_f1_idx, 'threshold'], color='green', linestyle='--', alpha=0.7, label=f'Best Balance ({results_df.loc[best_f1_idx, "threshold"]:.2f})')
    ax2.set_xlabel('Threshold')
    ax2.set_ylabel('Score')
    ax2.set_title('Precision-Recall Tradeoff')
    ax2.legend(loc='best')
    ax2.grid(alpha=0.3)
    
    # 3. False Positives vs False Negatives
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(results_df['threshold'], results_df['fp'], 'orange', marker='o', label='False Positives', linewidth=2)
    ax3.plot(results_df['threshold'], results_df['fn'], 'red', marker='s', label='False Negatives', linewidth=2)
    ax3.axvline(x=results_df.loc[best_youden_idx, 'threshold'], color='purple', linestyle='--', alpha=0.7, label=f'Best Clinical ({results_df.loc[best_youden_idx, "threshold"]:.2f})')
    ax3.set_xlabel('Threshold')
    ax3.set_ylabel('Count')
    ax3.set_title('Errors vs Threshold')
    ax3.legend(loc='best')
    ax3.grid(alpha=0.3)
    
    # 4. Confusion matrices at key thresholds
    ax4 = plt.subplot(2, 3, 4)
    default_metrics = evaluate_threshold(labels, probs, 0.5)
    cm_default = np.array([[default_metrics['tn'], default_metrics['fp']], 
                           [default_metrics['fn'], default_metrics['tp']]])
    sns.heatmap(cm_default, annot=True, fmt='d', cmap='Blues', ax=ax4,
                xticklabels=['Normal', 'Hemorrhage'],
                yticklabels=['Normal', 'Hemorrhage'])
    ax4.set_title(f'Default Threshold (0.50)\nAcc: {default_metrics["accuracy"]:.3f}, F1: {default_metrics["f1"]:.3f}')
    
    # 5. Best F1 threshold
    ax5 = plt.subplot(2, 3, 5)
    best_f1_metrics = results_df.loc[best_f1_idx]
    cm_f1 = np.array([[best_f1_metrics['tn'], best_f1_metrics['fp']], 
                      [best_f1_metrics['fn'], best_f1_metrics['tp']]])
    sns.heatmap(cm_f1, annot=True, fmt='.0f', cmap='Greens', ax=ax5,
                xticklabels=['Normal', 'Hemorrhage'],
                yticklabels=['Normal', 'Hemorrhage'])
    ax5.set_title(f'Best F1 Threshold ({best_f1_metrics["threshold"]:.2f})\nAcc: {best_f1_metrics["accuracy"]:.3f}, F1: {best_f1_metrics["f1"]:.3f}')
    
    # 6. High sensitivity threshold (clinical priority)
    ax6 = plt.subplot(2, 3, 6)
    best_sens_metrics = results_df.loc[best_high_sens_idx]
    cm_sens = np.array([[best_sens_metrics['tn'], best_sens_metrics['fp']], 
                        [best_sens_metrics['fn'], best_sens_metrics['tp']]])
    sns.heatmap(cm_sens, annot=True, fmt='.0f', cmap='Reds', ax=ax6,
                xticklabels=['Normal', 'Hemorrhage'],
                yticklabels=['Normal', 'Hemorrhage'])
    ax6.set_title(f'High Sensitivity ({best_sens_metrics["threshold"]:.2f})\nSens: {best_sens_metrics["recall"]:.3f}, FN: {best_sens_metrics["fn"]:.0f}')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'threshold_tuning.png'), dpi=300, bbox_inches='tight')
    print(f"\n✅ Threshold tuning report saved to {OUTPUT_DIR}/threshold_tuning.png")
    
    # Save recommendations
    recommendations = {
        'default': 0.5,
        'best_f1': float(results_df.loc[best_f1_idx, 'threshold']),
        'best_accuracy': float(results_df.loc[best_acc_idx, 'threshold']),
        'best_youden': float(results_df.loc[best_youden_idx, 'threshold']),
        'high_sensitivity': float(results_df.loc[best_high_sens_idx, 'threshold']),
        'high_specificity': float(results_df.loc[best_high_spec_idx, 'threshold']),
        'recommended_clinical': float(results_df.loc[best_high_sens_idx, 'threshold'])  # Prioritize sensitivity
    }
    
    pd.DataFrame([recommendations]).to_csv(os.path.join(OUTPUT_DIR, 'optimal_thresholds.csv'), index=False)
    print(f"✅ Optimal thresholds saved to {OUTPUT_DIR}/optimal_thresholds.csv")
    
    print(f"\n💡 RECOMMENDATION for Clinical Use:")
    print(f"   Use threshold = {recommendations['high_sensitivity']:.3f}")
    print(f"   This maximizes sensitivity (catches hemorrhages) while maintaining reasonable specificity.")
    print(f"   In medical diagnosis, it's better to have false positives than miss a hemorrhage!")

if __name__ == '__main__':
    main()

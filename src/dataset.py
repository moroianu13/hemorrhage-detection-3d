"""
Dataset classes for loading CT volumes for hemorrhage detection.

Supports loading from PhysioNet CT-ICH dataset format.
"""

import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class CTVolumeDataset(Dataset):
    """
    Dataset for loading 3D CT volumes for hemorrhage detection.
    
    Loads middle 16 slices from each patient's CT volume and corresponding labels.
    
    Args:
        data_path (str): Path to dataset root (e.g., 'ct-with-masks/')
        transform (callable, optional): Optional transform to apply to images
        num_slices (int): Number of slices to extract per patient (default: 16)
    """
    
    def __init__(self, data_path, transform=None, num_slices=16):
        self.data_path = data_path
        self.transform = transform
        self.num_slices = num_slices
        
        # Load patient data
        self.patients = self._load_patients()
        
        print(f"Loaded {len(self.patients)} patients")
        
    def _load_patients(self):
        """Load all patient directories and labels."""
        patients = []
        
        # Path to labels CSV
        label_path = os.path.join(
            self.data_path,
            'computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0',
            'hemorrhage_diagnosis.csv'
        )
        
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Labels file not found: {label_path}")
        
        # Load labels
        labels_df = pd.read_csv(label_path)
        
        # Get patient directories
        patients_dir = os.path.join(
            self.data_path,
            'computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0',
            'Patients_CT'
        )
        
        # Process each patient directory
        for patient_dir in sorted(glob.glob(os.path.join(patients_dir, '*'))):
            if not os.path.isdir(patient_dir):
                continue
            
            patient_id = os.path.basename(patient_dir)
            
            # Get brain folder
            brain_dir = os.path.join(patient_dir, 'brain')
            if not os.path.exists(brain_dir):
                continue
            
            # Get all slice files
            slice_files = sorted(glob.glob(os.path.join(brain_dir, '*.jpg')))
            
            if len(slice_files) < self.num_slices:
                continue  # Skip if not enough slices
            
            # Determine label: 1 if any slice has hemorrhage, 0 otherwise
            patient_slices = labels_df[labels_df['PatientNumber'] == int(patient_id)]
            
            if len(patient_slices) == 0:
                continue
            
            # Label is 1 if any slice has Hemorrhage=1
            label = 1 if patient_slices['Hemorrhage'].max() == 1 else 0
            
            patients.append({
                'patient_id': patient_id,
                'slice_files': slice_files,
                'label': label
            })
        
        return patients
    
    def __len__(self):
        return len(self.patients)
    
    def __getitem__(self, idx):
        """
        Get a patient's CT volume and label.
        
        Returns:
            volume (torch.Tensor): Shape (num_slices, 3, 224, 224)
            label (int): 0 (no hemorrhage) or 1 (hemorrhage)
        """
        patient = self.patients[idx]
        slice_files = patient['slice_files']
        label = patient['label']
        
        # Select middle slices
        total_slices = len(slice_files)
        start_idx = (total_slices - self.num_slices) // 2
        end_idx = start_idx + self.num_slices
        selected_files = slice_files[start_idx:end_idx]
        
        # Load and transform slices
        volume = []
        for slice_file in selected_files:
            img = Image.open(slice_file).convert('RGB')
            
            if self.transform:
                img = self.transform(img)
            
            volume.append(img)
        
        # Stack into volume: (num_slices, 3, 224, 224)
        volume = torch.stack(volume)
        
        return volume, label


class CTVolumeDatasetAugmented(Dataset):
    """
    Augmented dataset that applies random transformations to increase training data.
    
    Effectively multiplies dataset size by 3x through different augmentations.
    
    Args:
        data_path (str): Path to dataset root
        transform (callable): Transform to apply (should include augmentation)
        num_slices (int): Number of slices per patient
        augment (bool): Whether to use augmentation multiplier
    """
    
    def __init__(self, data_path, transform=None, num_slices=16, augment=False):
        self.data_path = data_path
        self.transform = transform
        self.num_slices = num_slices
        self.augment = augment
        
        # Load patient data
        self.patients = self._load_patients()
        
        print(f"Loaded {len(self.patients)} patients")
        if self.augment:
            print(f"With augmentation: {len(self)} effective samples")
    
    def _load_patients(self):
        """Load all patient directories and labels (same as CTVolumeDataset)."""
        # Same implementation as CTVolumeDataset._load_patients
        patients = []
        
        label_path = os.path.join(
            self.data_path,
            'computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0',
            'hemorrhage_diagnosis.csv'
        )
        
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Labels file not found: {label_path}")
        
        labels_df = pd.read_csv(label_path)
        
        patients_dir = os.path.join(
            self.data_path,
            'computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.0.0',
            'Patients_CT'
        )
        
        for patient_dir in sorted(glob.glob(os.path.join(patients_dir, '*'))):
            if not os.path.isdir(patient_dir):
                continue
            
            patient_id = os.path.basename(patient_dir)
            brain_dir = os.path.join(patient_dir, 'brain')
            
            if not os.path.exists(brain_dir):
                continue
            
            slice_files = sorted(glob.glob(os.path.join(brain_dir, '*.jpg')))
            
            if len(slice_files) < self.num_slices:
                continue
            
            patient_slices = labels_df[labels_df['PatientNumber'] == int(patient_id)]
            
            if len(patient_slices) == 0:
                continue
            
            label = 1 if patient_slices['Hemorrhage'].max() == 1 else 0
            
            patients.append({
                'patient_id': patient_id,
                'slice_files': slice_files,
                'label': label
            })
        
        return patients
    
    def __len__(self):
        """Return dataset size (3x larger if augmentation enabled)."""
        if self.augment:
            return len(self.patients) * 3
        return len(self.patients)
    
    def __getitem__(self, idx):
        """
        Get augmented patient volume.
        
        Augmentation is applied randomly on each access for variety.
        """
        # Map augmented index back to patient index
        patient_idx = idx % len(self.patients)
        patient = self.patients[patient_idx]
        
        slice_files = patient['slice_files']
        label = patient['label']
        
        # Random slice window selection for augmentation variety
        total_slices = len(slice_files)
        if self.augment and total_slices > self.num_slices:
            max_start = total_slices - self.num_slices
            start_idx = np.random.randint(0, max_start)
        else:
            start_idx = (total_slices - self.num_slices) // 2
        
        end_idx = start_idx + self.num_slices
        selected_files = slice_files[start_idx:end_idx]
        
        # Load and transform slices
        volume = []
        for slice_file in selected_files:
            img = Image.open(slice_file).convert('RGB')
            
            if self.transform:
                img = self.transform(img)
            
            volume.append(img)
        
        volume = torch.stack(volume)
        
        return volume, label


if __name__ == "__main__":
    # Test dataset loading
    from torchvision import transforms
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Test on sample data
    data_path = '../data/ct-with-masks'  # Adjust path as needed
    
    if os.path.exists(data_path):
        dataset = CTVolumeDataset(data_path, transform=transform)
        
        print(f"\nDataset size: {len(dataset)} patients")
        
        if len(dataset) > 0:
            volume, label = dataset[0]
            print(f"Volume shape: {volume.shape}")
            print(f"Label: {label} ({'Hemorrhage' if label == 1 else 'Normal'})")
    else:
        print(f"Data path not found: {data_path}")
        print("Run download_data.sh to get the dataset")

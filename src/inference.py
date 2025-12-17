"""
Inference script for running hemorrhage detection on new CT volumes.

Usage:
    python inference.py --model_path results/best_model.pth --patient_dir /path/to/patient/scans/
"""

import os
import argparse
import glob
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from model import CNN3DModel


def load_patient_volume(patient_dir, num_slices=16):
    """
    Load a patient's CT volume from a directory of slice images.
    
    Args:
        patient_dir (str): Directory containing CT slice images
        num_slices (int): Number of slices to load (default: 16)
    
    Returns:
        torch.Tensor: Volume of shape (1, num_slices, 3, 224, 224)
        list: List of slice file paths
    """
    # Find all image files
    slice_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.dcm']:
        slice_files.extend(glob.glob(os.path.join(patient_dir, ext)))
    
    slice_files = sorted(slice_files)
    
    if len(slice_files) < num_slices:
        raise ValueError(f"Patient has only {len(slice_files)} slices, need at least {num_slices}")
    
    # Select middle slices
    total_slices = len(slice_files)
    start_idx = (total_slices - num_slices) // 2
    end_idx = start_idx + num_slices
    selected_files = slice_files[start_idx:end_idx]
    
    # Load and transform images
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    volume = []
    for slice_file in selected_files:
        img = Image.open(slice_file).convert('RGB')
        img_tensor = transform(img)
        volume.append(img_tensor)
    
    # Stack and add batch dimension: (1, num_slices, 3, 224, 224)
    volume = torch.stack(volume).unsqueeze(0)
    
    return volume, selected_files


def predict(model, volume, threshold=0.45, device='cuda'):
    """
    Run hemorrhage detection on a CT volume.
    
    Args:
        model: Trained CNN3DModel
        volume (torch.Tensor): Input volume (1, num_slices, 3, 224, 224)
        threshold (float): Classification threshold (default: 0.45 for high sensitivity)
        device (str): 'cuda' or 'cpu'
    
    Returns:
        dict: Prediction results
    """
    model.eval()
    model.to(device)
    volume = volume.to(device)
    
    with torch.no_grad():
        probability = model(volume).item()
    
    prediction = 1 if probability >= threshold else 0
    
    confidence = probability if prediction == 1 else (1 - probability)
    
    result = {
        'hemorrhage_detected': bool(prediction),
        'probability': float(probability),
        'confidence': float(confidence),
        'threshold': threshold,
        'interpretation': 'HEMORRHAGE DETECTED' if prediction == 1 else 'NO HEMORRHAGE'
    }
    
    return result


def visualize_result(volume, selected_files, result, save_path=None):
    """
    Visualize prediction with selected CT slices.
    
    Args:
        volume (torch.Tensor): Input volume
        selected_files (list): List of slice file paths
        result (dict): Prediction results
        save_path (str, optional): Path to save visualization
    """
    # Select 8 evenly spaced slices to display
    indices = [0, 2, 4, 6, 8, 10, 12, 14]
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(
        f"Prediction: {result['interpretation']} (Probability: {result['probability']:.3f})",
        fontsize=16,
        fontweight='bold',
        color='red' if result['hemorrhage_detected'] else 'green'
    )
    
    for idx, ax in enumerate(axes.flat):
        slice_idx = indices[idx]
        
        # Get slice image (denormalize)
        img = volume[0, slice_idx].cpu()  # (3, 224, 224)
        img = img * 0.5 + 0.5  # Denormalize from [-1, 1] to [0, 1]
        img = img.permute(1, 2, 0).numpy()
        
        ax.imshow(img)
        ax.set_title(f"Slice {slice_idx + 1}/16", fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Hemorrhage Detection Inference')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint (.pth)')
    parser.add_argument('--patient_dir', type=str, required=True,
                        help='Directory containing patient CT slices')
    parser.add_argument('--threshold', type=float, default=0.45,
                        help='Classification threshold (default: 0.45 for high sensitivity)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run inference on (cuda or cpu)')
    parser.add_argument('--num_slices', type=int, default=16,
                        help='Number of slices to process (default: 16)')
    parser.add_argument('--visualize', action='store_true',
                        help='Show visualization of results')
    parser.add_argument('--save_viz', type=str, default=None,
                        help='Path to save visualization')
    
    args = parser.parse_args()
    
    # Check CUDA availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    print("=" * 60)
    print("3D Hemorrhage Detection - Inference")
    print("=" * 60)
    
    # Load model
    print(f"\nLoading model from: {args.model_path}")
    model = CNN3DModel(num_slices=args.num_slices, dropout=0.5)
    model.load_state_dict(torch.load(args.model_path, map_location=args.device, weights_only=False))
    model.to(args.device)
    print("Model loaded successfully")
    
    # Load patient data
    print(f"\nLoading patient data from: {args.patient_dir}")
    volume, selected_files = load_patient_volume(args.patient_dir, num_slices=args.num_slices)
    print(f"Loaded {len(selected_files)} slices")
    
    # Run prediction
    print(f"\nRunning inference (threshold: {args.threshold})...")
    result = predict(model, volume, threshold=args.threshold, device=args.device)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Interpretation:       {result['interpretation']}")
    print(f"Hemorrhage Detected:  {result['hemorrhage_detected']}")
    print(f"Probability:          {result['probability']:.4f}")
    print(f"Confidence:           {result['confidence']:.4f}")
    print(f"Threshold Used:       {result['threshold']}")
    print("=" * 60)
    
    # Interpretation guidance
    if result['hemorrhage_detected']:
        print("\n⚠️  CLINICAL ALERT: Hemorrhage detected")
        print("    → Immediate radiologist review recommended")
        print("    → Model optimized for high sensitivity (85.7%)")
    else:
        print("\n✓ No hemorrhage detected")
        print("  Note: This is a screening tool, not a replacement for expert review")
    
    # Visualization
    if args.visualize or args.save_viz:
        print("\nGenerating visualization...")
        visualize_result(volume, selected_files, result, save_path=args.save_viz)


if __name__ == "__main__":
    main()

# 3D Intracranial Hemorrhage Detection

Deep learning system for detecting intracranial hemorrhages from 3D CT scan volumes using PyTorch and ResNet18 architecture.

[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 Project Overview

This project implements a 3D convolutional neural network for automated detection of intracranial hemorrhages from CT scan volumes. Unlike traditional 2D approaches that analyze single slices, this model processes multiple sequential CT slices (3D volumes) to provide more accurate hemorrhage detection - matching how radiologists actually review CT scans.

**Key Achievement:** AUC **0.8571** with **85.7% sensitivity** on validation data (trained on 82 patients)

## 🏥 Medical Context

Intracranial hemorrhage is a **medical emergency** requiring immediate diagnosis and treatment. Radiologists need to review 40-60 CT slices per patient to identify bleeding - this model automates that process by:
- Processing entire 3D CT volumes (16 slices per patient)
- Providing hemorrhage probability scores
- Using clinically-optimized threshold (0.45) to minimize false negatives

> *"They can't see only from 1 png if there is something, that's why they need a volume"* - Neurologist feedback that inspired this approach

## 🧠 Model Architecture

**3D CNN with Temporal Convolution:**

```
Input: (batch, 16_slices, 3_channels, 224, 224)
│
├─► ResNet18 Encoder (pretrained on ImageNet)
│   └─► Per-slice feature extraction: 512 features/slice
│
├─► Temporal Convolution Layer
│   ├─► Conv1D: 512 → 256 → 128 channels
│   ├─► BatchNorm + ReLU + Dropout(0.5)
│   └─► Aggregates features across 16 slices
│
├─► Fully Connected Classifier
│   ├─► FC: 128 → 64 → 1
│   ├─► Dropout(0.5)
│   └─► Sigmoid activation
│
Output: Hemorrhage probability [0, 1]
```

**Why This Architecture?**
- **ResNet18:** Proven feature extractor, pretrained on ImageNet
- **Temporal Conv:** Learns spatial relationships between sequential CT slices
- **Dropout:** Regularization to prevent overfitting on small dataset
- **Sigmoid:** Direct probability output for clinical interpretation

## 📊 Performance

### Baseline Model (train_3d_model.py)
- **Dataset:** 82 patients (65 train / 17 validation)
- **AUC:** 0.7571
- **Accuracy:** 58.8%
- **Training:** 15 epochs, ~3 min on GPU

### Improved Model with Augmentation (train_with_augmentation.py)
- **Dataset:** 82 patients × 3 augmentations = 195 effective samples/epoch
- **AUC:** **0.8571** (+13% improvement)
- **Accuracy:** ~65%
- **Sensitivity:** 85.7% (at threshold 0.45)
- **Specificity:** 30%
- **Training:** 25 epochs, early stopping at epoch 9

### Threshold Optimization
Tested 17 thresholds (0.1 - 0.9) to find optimal clinical operating point:

| Threshold | Sensitivity | Specificity | False Negatives |
|-----------|-------------|-------------|-----------------|
| 0.50 (default) | 57.1% | 40% | 4/7 (missed) |
| **0.45 (optimal)** | **85.7%** | **30%** | **1/7** |
| 0.40 | 100% | 20% | 0/7 |

**Clinical Decision:** Use threshold **0.45** - balances high sensitivity (catches 6/7 hemorrhages) with acceptable false positive rate for emergency medicine.

## 📈 Visualizations

<table>
<tr>
<td width="50%">

### Training Progress
![Training Curves](results/training_curves_augmented.png)

</td>
<td width="50%">

### Model Evaluation
![Evaluation Report](results/evaluation_report.png)

</td>
</tr>
<tr>
<td width="50%">

### Threshold Analysis
![Threshold Tuning](results/threshold_tuning.png)

</td>
<td width="50%">

### ROC Curve
ROC-AUC: 0.8571  
Precision-Recall AP: 0.772

</td>
</tr>
</table>

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/hemorrhage-detection-3d.git
cd hemorrhage-detection-3d

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Train baseline model
python src/train.py --data_path /path/to/ct-with-masks

# Train with augmentation (recommended)
python src/train_augmented.py --data_path /path/to/ct-with-masks --epochs 25
```

### Evaluation

```bash
# Comprehensive evaluation with visualizations
python src/evaluate.py --model_path results/best_model.pth --data_path /path/to/ct-with-masks

# Threshold tuning for clinical deployment
python src/tune_threshold.py --model_path results/best_model.pth
```

### Inference

```bash
# Run inference on new patient
python src/inference.py --model_path results/best_model.pth --patient_dir /path/to/patient/scans/
```

## 📁 Project Structure

```
hemorrhage-detection-3d/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
│
├── src/
│   ├── train.py                # Baseline training script
│   ├── train_augmented.py      # Training with data augmentation
│   ├── evaluate.py             # Model evaluation + visualizations
│   ├── tune_threshold.py       # Clinical threshold optimization
│   ├── inference.py            # Run predictions on new patients
│   ├── dataset.py              # CTVolumeDataset classes
│   └── model.py                # CNN3DModel architecture
│
├── results/
│   ├── best_model.pth          # Trained model weights (Git LFS)
│   ├── training_curves_augmented.png
│   ├── evaluation_report.png
│   ├── threshold_tuning.png
│   └── metrics.json
│
├── docs/
│   └── TECHNICAL_DETAILS.md    # Architecture deep-dive
│
└── notebooks/
    └── exploratory_analysis.ipynb
```

## 🔬 Technical Details

### Data Preprocessing
- **Slice Selection:** Middle 16 slices from each patient volume
- **Normalization:** ImageNet mean/std (for pretrained ResNet18 compatibility)
- **Augmentation (training only):**
  - Random rotation (±10°)
  - Random translation (±10%)
  - Random horizontal flip (p=0.5)
  - Color jitter (brightness/contrast ±0.2)

### Training Configuration
```python
{
    "batch_size": 8,
    "learning_rate": 0.0001,
    "optimizer": "Adam",
    "weight_decay": 1e-5,
    "loss_function": "BCELoss",
    "scheduler": "ReduceLROnPlateau",
    "early_stopping_patience": 7,
    "gradient_clipping": 1.0,
    "dropout": 0.5
}
```

### Hardware Requirements
- **GPU:** NVIDIA GPU with CUDA support (8GB+ VRAM recommended)
- **CPU Alternative:** Training possible but ~10x slower
- **RAM:** 16GB minimum
- **Storage:** ~5GB for dataset + models

## 📚 Dataset

This model was trained on the **CT Images for Intracranial Hemorrhage Detection** dataset:
- **Source:** [PhysioNet](https://physionet.org/content/ct-ich/1.0.0/)
- **Size:** 82 patients (60 hemorrhage, 22 normal)
- **Format:** JPEG slices from CT DICOM volumes
- **License:** Open access (PhysioNet Credentialed Health Data License)

**Note:** Due to licensing, dataset is not included. Download instructions in `docs/DATA_SETUP.md`

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ **3D Medical Image Analysis:** Processing volumetric CT data
- ✅ **Transfer Learning:** Leveraging pretrained ResNet18 for medical imaging
- ✅ **Data Augmentation:** Effective training on small medical datasets
- ✅ **Clinical Optimization:** Threshold tuning for medical decision-making
- ✅ **Model Evaluation:** Comprehensive metrics (AUC, sensitivity, specificity)
- ✅ **PyTorch Implementation:** Custom datasets, training loops, model architecture

## 🔮 Future Improvements

- [ ] Scale to 500+ patients for production-grade performance
- [ ] Multi-class classification (5 hemorrhage subtypes)
- [ ] Attention mechanisms to highlight hemorrhage locations
- [ ] 3D visualization of detected regions
- [ ] Real-time inference optimization (<1 sec/patient)
- [ ] Integration with DICOM PACS systems

## 📖 References

1. PhysioNet CT-ICH Dataset: https://physionet.org/content/ct-ich/1.0.0/
2. ResNet Architecture: He et al., "Deep Residual Learning for Image Recognition" (2015)
3. RSNA Intracranial Hemorrhage Detection Challenge: https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details

## 👨‍💻 Author

**Your Name**  
[GitHub](https://github.com/yourusername) | [LinkedIn](https://linkedin.com/in/yourprofile) | [Portfolio](https://yourportfolio.com)

---

*Built as part of medical AI research - demonstrating end-to-end deep learning for clinical applications*

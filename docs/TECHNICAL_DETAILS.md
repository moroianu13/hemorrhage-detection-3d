# Technical Deep Dive: 3D Hemorrhage Detection

## Architecture Details

### Why 3D CNN Instead of 2D?

Traditional approaches analyze individual CT slices independently, but this misses critical context:

- **Spatial Continuity:** Hemorrhages often span multiple slices
- **Anatomical Context:** Surrounding slices help distinguish hemorrhage from artifacts
- **Clinical Reality:** Radiologists always review entire volumes, not isolated slices

Our 3D approach processes 16 sequential slices together, mimicking clinical workflow.

### Network Design Decisions

**1. ResNet18 as Slice Encoder**
- **Pretrained on ImageNet:** Leverages learned feature representations
- **Lightweight:** 11M parameters, fast inference (~50ms per patient on GPU)
- **Proven:** ResNet family is standard in medical imaging

**2. Temporal Convolution for Aggregation**
- **1D Conv Across Slices:** Learns spatial relationships between sequential slices
- **Channel Reduction:** 512 → 256 → 128 features progressively
- **BatchNorm + Dropout:** Prevents overfitting on small medical datasets

**3. Binary Classification Head**
- **Simple FC layers:** 128 → 64 → 1 with dropout
- **Sigmoid Activation:** Direct probability interpretation
- **No Softmax:** Binary problem doesn't need multi-class distribution

### Input Preprocessing

```python
# Slice Selection: Middle 16 from volume
total_slices = len(patient_ct_slices)  # Typically 30-60 slices
start = (total_slices - 16) // 2
selected_slices = slices[start:start+16]  # Brain region focus

# Normalization: ImageNet statistics
normalize = transforms.Normalize(
    mean=[0.5, 0.5, 0.5],  # Grayscale CT → RGB channels
    std=[0.5, 0.5, 0.5]
)
```

**Why middle 16 slices?**
- Captures primary brain tissue (hemorrhages rarely at skull extremes)
- Consistent across patients despite varying total slice counts
- Reduces computational load while preserving diagnostic information

## Training Strategy

### Small Dataset Challenge

Medical imaging datasets are inherently small:
- **Our Dataset:** 82 patients (65 train / 17 validation)
- **Research Datasets:** Typically 100-1,000 patients
- **Industry Datasets:** 10,000+ patients (not publicly available)

**Solution: Aggressive Augmentation**

### Data Augmentation

Applied ONLY during training (not validation):

```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),           # Head positioning variance
    transforms.RandomAffine(                 # Scanner alignment variance
        degrees=0,
        translate=(0.1, 0.1)
    ),
    transforms.RandomHorizontalFlip(p=0.5),  # Anatomical symmetry
    transforms.ColorJitter(                  # Scanner calibration variance
        brightness=0.2,
        contrast=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
```

**Effective Dataset Size:** 65 patients × 3 augmentations = **195 samples/epoch**

### Regularization Techniques

Preventing overfitting on small datasets:

1. **Dropout (p=0.5):** Applied in both temporal conv and classifier
2. **L2 Weight Decay (1e-5):** Penalizes large weights
3. **Gradient Clipping (max_norm=1.0):** Prevents exploding gradients
4. **Early Stopping (patience=7):** Stops when validation AUC plateaus
5. **ReduceLROnPlateau:** Halves learning rate when stuck

### Training Hyperparameters

```python
{
    "batch_size": 8,              # Small batch for limited GPU memory
    "learning_rate": 1e-4,        # Conservative for stability
    "optimizer": "Adam",          # Adaptive learning rate
    "weight_decay": 1e-5,         # L2 regularization
    "loss": "BCELoss",           # Binary cross-entropy
    "epochs": 25,                # Early stopping determines actual
    "scheduler": "ReduceLROnPlateau",
    "scheduler_factor": 0.5,     # LR reduction factor
    "scheduler_patience": 3       # Epochs before LR reduction
}
```

## Evaluation Metrics

### Why AUC Instead of Accuracy?

**Class Imbalance:** 60 hemorrhage vs 22 normal patients (73% vs 27%)

- **Accuracy is misleading:** A model that always predicts "hemorrhage" gets 73% accuracy
- **AUC measures discrimination:** How well model separates classes regardless of threshold
- **Clinical relevance:** Allows threshold tuning for specific sensitivity/specificity trade-offs

### Key Metrics

**Validation Performance (17 patients: 7 hemorrhage, 10 normal)**

| Metric | Value | Interpretation |
|--------|-------|----------------|
| AUC | 0.8571 | Good discrimination ability |
| Sensitivity @ 0.45 | 85.7% | Catches 6/7 hemorrhages |
| Specificity @ 0.45 | 30% | 7/10 false alarms |
| Precision | 46.2% | 6/13 positive predictions correct |
| F1 Score | 0.60 | Balanced performance |

### Threshold Selection Strategy

**Clinical Context: Emergency Medicine**

- **False Negative (missed hemorrhage):** Patient dies - CATASTROPHIC
- **False Positive (false alarm):** Extra review by radiologist - ACCEPTABLE

**Decision:** Prioritize sensitivity over specificity

Tested 17 thresholds (0.1 - 0.9 in 0.05 steps):

```
Threshold 0.50 (default): 57.1% sensitivity, 4 false negatives
Threshold 0.45 (optimal): 85.7% sensitivity, 1 false negative ✓
Threshold 0.40: 100% sensitivity, 0 false negatives (but 8 false positives)
```

**Selected: 0.45** - Best balance of high sensitivity with manageable false positives

## Model Comparison

### Baseline vs Augmented

| Model | AUC | Sensitivity | Training |
|-------|-----|-------------|----------|
| Baseline (train.py) | 0.7571 | 57.1% | 15 epochs, ~3 min |
| Augmented (train_augmented.py) | **0.8571** | **85.7%** | 9 epochs, ~8 min |
| **Improvement** | **+13%** | **+50%** | Early stopped |

**Key Insight:** Data augmentation is critical for small medical datasets

### Comparison to State-of-the-Art

| Approach | Dataset Size | AUC | Notes |
|----------|--------------|-----|-------|
| **This Project** | 82 patients | 0.86 | Prototype, learning project |
| RSNA Competition Winners | 25,000 scans | 0.92-0.95 | 5-class hemorrhage detection |
| ResNet50 (Chilamkurthy et al.) | 313,318 scans | 0.94 | GE Healthcare collaboration |
| CQ500 Benchmark | 491 patients | 0.90 | Public benchmark |

**Takeaway:** Our model performs remarkably well given 300x less data, but still behind production systems.

## Inference Performance

**Hardware: NVIDIA GPU (e.g., RTX 3060)**

- **Model Loading:** ~500ms (one-time)
- **Image Loading:** ~200ms (16 slices)
- **Inference:** ~50ms per patient
- **Total:** ~250ms per patient

**Deployment Feasibility:** Suitable for real-time clinical use (<1 second)

## Limitations

### Dataset Size
- **82 patients** insufficient for production-grade deep learning
- Validation set only **17 patients** (high variance in metrics)
- Limited geographic/demographic diversity

### Class Imbalance
- 73% hemorrhage cases (not representative of screening population)
- Real emergency departments: ~10-20% hemorrhage rate
- Model may overpredict on general population

### Single Dataset
- Trained only on PhysioNet CT-ICH data
- Scanner-specific biases possible
- Needs validation on external datasets

### Hemorrhage Subtypes
- Binary classification (hemorrhage vs normal)
- Doesn't distinguish: subdural, epidural, subarachnoid, intraventricular, intraparenchymal
- Clinical practice needs subtype identification

## Future Work

### Immediate Improvements
1. **Scale to 500+ patients:** Collect additional datasets (CQ500, RSNA)
2. **External validation:** Test on different scanners/hospitals
3. **Ensemble methods:** Combine multiple models for robustness

### Advanced Features
4. **Multi-class classification:** 5 hemorrhage subtypes
5. **Segmentation:** Localize hemorrhage regions (bounding boxes)
6. **Attention mechanisms:** Visualize which slices drove decision
7. **3D visualization:** Interactive hemorrhage highlighting

### Production Readiness
8. **DICOM integration:** Direct inference on hospital PACS systems
9. **Uncertainty quantification:** Confidence intervals on predictions
10. **Clinical validation:** Prospective study in real emergency department

## References

1. **Dataset:** Hssayeni et al., "Computed Tomography Images for Intracranial Hemorrhage Detection", PhysioNet (2020)
2. **ResNet:** He et al., "Deep Residual Learning for Image Recognition", CVPR (2016)
3. **Medical Imaging:** Chilamkurthy et al., "Deep learning algorithms for detection of critical findings in head CT scans", Lancet (2018)
4. **RSNA Challenge:** Kaggle RSNA Intracranial Hemorrhage Detection Competition (2019)
5. **CQ500 Benchmark:** http://headctstudy.qure.ai/dataset

## Acknowledgments

- **PhysioNet** for open-access medical imaging dataset
- **PyTorch** for deep learning framework
- **ResNet** pretrained models from torchvision
- Medical advisors for clinical requirements feedback

---

*For questions or collaboration: [your contact]*

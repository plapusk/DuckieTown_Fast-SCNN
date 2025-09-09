# Lane Segmentation with Fast-SCNN

This notebook implements a **semantic segmentation pipeline** for lane detection using the **Fast-SCNN** architecture. It covers dataset preparation, augmentations, model customization, training, validation, and evaluation.

---

### 1. **Dependencies & Setup**
- PyTorch, Albumentations, Torchvision, NumPy, Matplotlib.
- Custom Fast-SCNN implementation (`models/fast_scnn.py`).

### 2. **Custom Dataset Class**
- `LaneSegmentationDataset` loads paired images and masks.
- Uses Albumentations for augmentations and normalization.

### 3. **Data Augmentation**
- **Train**:
  - Resize (640×640)
  - Horizontal flip, rotation, scale/shift
  - Brightness/contrast, hue/saturation
- **Validation & Test**: Only resize + normalization.

### 4. **Loss Function**
- **Dice Loss** implemented for multi-class segmentation.

### 5. **Model**
- Base: **Fast-SCNN** (pretrained on Cityscapes).
- Modified classifier head for **4 classes**.
- Xavier initialization applied to new layers.

### 6. **Training Pipeline**
- Uses `DataLoader` with shuffling for training.
- Training loop with:
  - Loss computation
  - Backpropagation
  - Validation after epochs

### 7. **Evaluation**
- Evaluation on **validation and test sets**.
- Metrics include:
  - **Mean IoU**
  - **Dice coefficient**
- Visual inspection of predicted segmentation masks.

---
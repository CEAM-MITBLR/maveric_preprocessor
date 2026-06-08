# Image Restorer Project Report

## Overview
This project implements a deep learning pipeline for image restoration using the OneRestore model. The workflow covers dataset creation, model training, evaluation, and inference, leveraging a custom dataset and modern PyTorch-based architectures.

---

## 1. Dataset Creation
- **Script:** `makedataset.py`
- **Input:** Raw images in `image/CDD-11_train/` (with subfolders for each degradation type)
- **Process:**
  - Extracts patches from high-quality and degraded images
  - Applies data augmentation (flips, rotations)
  - Stores patches in a compressed HDF5 file (`dataset.h5`)
- **Key Parameters:**
  - Patch size, stride, max patches per image
  - Degradation types (16 = clear + 15 combinations): `['clear', 'low', 'haze', 'blur', 'noise', 'low_haze', 'low_blur', 'low_noise', 'haze_blur', 'haze_noise', 'blur_noise', 'low_haze_blur', 'low_haze_noise', 'low_blur_noise', 'haze_blur_noise', 'low_haze_blur_noise']`

---

## 2. Model Architecture
- **Embedder:**
  - Loads word embeddings (GloVe) for degradation types
  - Encodes text/image features for conditioning restoration
- **Restorer (OneRestore):**
  - Deep CNN for image restoration
  - Takes degraded image and embedding as input
- **Loss:**
  - Custom loss combining multiple metrics (weighted sum)

---

## 3. Training Pipeline
- **Script:** `train_OneRestore_single-gpu.py`
- **Device:** Utilizes GPU (e.g., RTX 4050) if available
- **Process:**
  - Loads dataset from `dataset.h5`
  - Initializes models and optimizer
  - Trains for specified epochs, printing loss and metrics
  - Every 5 epochs:
    - Runs evaluation on test set (`image/CDD-11_test/`)
    - Saves output images to `result/`
    - Logs PSNR/SSIM metrics to `mertic_result.xlsx`
    - Saves model checkpoints to `ckpts/`
- **Batch size, learning rate, and other hyperparameters** are configurable

---

## 4. Evaluation & Output
- **Output Images:**
  - Saved in `result/` every 5 epochs
  - Each file is the restored output for a test image
- **Metrics:**
  - PSNR and SSIM for each epoch in `mertic_result.xlsx`
- **Model Checkpoints:**
  - Saved in `ckpts/` with epoch and metric info in filename

---

## 5. Inference
- **Script Example:** `test_inference.py`
- **How to Use:**
  - Load trained model and embedder
  - Pass a degraded image and degradation type
  - Save the restored output

---

## 6. Requirements
- All dependencies are listed in `requirements.txt`
- Key packages: `torch`, `torchvision`, `pandas`, `openpyxl`, `scikit-image`, `h5py`, `einops`, `opencv-python`, `huggingface_hub`, etc.

---

## 7. How to Reproduce
1. **Prepare training images** in `image/CDD-11_train/` and test images in `image/CDD-11_test/`
2. **Generate dataset:**
   ```bash
   python makedataset.py
   ```
3. **Train model:**
   ```bash
   python train_OneRestore_single-gpu.py
   ```
4. **Check results:**
   - Output images: `result/`
   - Metrics: `mertic_result.xlsx`
   - Model: `ckpts/`
5. **Run inference:**
   ```bash
   python test_inference.py
   ```

---

## 8. Example Output
- Example output images and metrics are saved in the respective folders after training.
- The model achieves restoration on various degradations, with quantitative results in the Excel file.

---

## 9. Notes
- Training and evaluation are optimized for single-GPU (RTX 4050 or similar)
- Test phase runs every 5 epochs for efficiency
- All code is modular and can be adapted for new datasets or restoration tasks

---

**End of Report**

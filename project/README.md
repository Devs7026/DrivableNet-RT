# 🚗 DrivableNet-RT v2.0
### Real-Time Drivable Space Segmentation | GPU-Optimized | nuScenes | Built from Scratch

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?logo=pytorch)
![GPU](https://img.shields.io/badge/Hardware-GPU%20(Kaggle)-brightgreen)
![CPU](https://img.shields.io/badge/Inference-CPU%20Friendly-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

</div>

---

## 📌 Project Overview

This project implements a **real-time binary semantic segmentation system** that identifies **drivable vs. non-drivable** areas in front-camera images from the [nuScenes](https://www.noscenes.org/) dataset.

| Property | v1.0 (CPU) | v2.0 (GPU) |
|---|---|---|
| Hardware target | CPU only | **CUDA GPU (Kaggle)** |
| Model | SmallUNet (~1M params) | **DeeperUNet (~3.5M params)** |
| Batch size | 2–4 | **16** |
| Epochs | 20–25 | **40** |
| Scheduler | CosineAnnealing | **ReduceLROnPlateau** |
| Mask strategy | Fixed heuristic (40%) | **Randomised + trapezoid** |
| Augmentations | 3 (flip, brightness, blur) | **7 (+ hue, saturation, noise, contrast)** |
| DataLoader | pin_memory=False, 0 workers | **pin_memory=True, 2 workers** |
| FPS (CPU, 128×256) | ~30–40 | **~35–50** (lighter bottleneck) |

---

## 🏗️ Project Structure

```
project/
├── dataset.py              # nuScenes loader, improved masks, augmented DataLoader
├── models/
│   ├── __init__.py
│   └── unet.py             # DeeperUNet from scratch (~3.5M params)
├── utils.py                # BCE+Dice loss, mIoU, epoch visualisations
├── train.py                # GPU-optimised training loop
├── infer.py                # GPU/CPU-aware inference + FPS benchmark
├── evaluate.py             # Confusion matrix + per-class IoU
├── visualize_masks.py      # Dataset preview
├── requirements.txt
├── checkpoints/            # best_model.pth saved here
└── outputs/
    ├── eval/               # Evaluation predictions
    └── epoch_samples/      # Visual progress every 5 epochs
```

---

## 🧠 Model Architecture — DeeperUNet

```
DeeperUNet (base_ch = 32)
├── Encoder
│   ├── Block 1: Conv(3→32)   + Conv(32→32)   + MaxPool   [skip s1]
│   ├── Block 2: Conv(32→64)  + Conv(64→64)   + MaxPool   [skip s2]
│   ├── Block 3: Conv(64→128) + Conv(128→128) + MaxPool   [skip s3]
│   └── Block 4: Conv(128→256)+ Conv(256→256) + MaxPool   [skip s4]
├── Bottleneck: Conv(256→256) + Conv(256→256) + Dropout2d(0.15)
└── Decoder
    ├── Block 4: Bilinear↑ + Concat(s4:256) → Conv(512→128)
    ├── Block 3: Bilinear↑ + Concat(s3:128) → Conv(256→64)
    ├── Block 2: Bilinear↑ + Concat(s2:64)  → Conv(128→32)
    └── Block 1: Bilinear↑ + Concat(s1:32)  → Conv(64→32)
└── Head: Conv(32→1) → Sigmoid → Binary Mask
```

Each conv block uses: **Conv2d → BatchNorm2d → ReLU**

| Property | Value |
|---|---|
| Total parameters | ~3.5 M |
| Bottleneck dropout | 0.15 (regularises on small dataset) |
| Upsample method | Bilinear (no checkerboard artefacts) |
| Weight init | Kaiming Normal |

### Why DeeperUNet over SmallUNet?
- **4× more channels** (256 vs 64 bottleneck) → richer spatial representations
- **Extra encoder level** captures finer-grained road geometry
- **Dropout** in bottleneck prevents overfitting to the small nuScenes-mini dataset (~300 images)
- Still inference-efficient: bilinear upsampling has fewer parameters than transposed convs

---

## 🎯 Loss Function

```
L_total = 0.5 × BCE + 0.5 × Dice

BCE  = BCEWithLogitsLoss(pos_weight=2.0)
Dice = 1 - (2 × |P ∩ G| + ε) / (|P| + |G| + ε)
```

**Why this combination?**
| Component | Role |
|---|---|
| BCE | Provides per-pixel gradient signal → fast convergence |
| Dice | Optimises region-level overlap → higher mIoU ceiling |
| pos_weight=2.0 | Compensates for drivable class being ~35–55% of pixels |
| Combined | Handles imbalance better than either alone |

---

## 🗂️ Dataset Strategy — Improved Heuristic Masks

Since nuScenes-mini provides no per-pixel masks by default, we generate them with several improvements over v1:

### v1 (fixed):
```
mask[bottom 40%] = 1   ← model learns a fixed threshold, not geometry
```

### v2 (randomised + trapezoidal):
```python
lower_frac ~ U(35%, 55%)      # varies per training sample
road       = trapezoid shape  # wider at bottom, narrows to horizon
mask edges = Gaussian-blurred  # soft transitions reduce boundary artefacts
```

This forces the model to learn **real drivability cues** (colour, texture, perspective) rather than just memorising a horizontal boundary.

---

## ⚙️ Installation

### Local development
```bash
cd project/
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

### Kaggle GPU notebook
```python
# Cell 1 — Install (Kaggle already has torch, skip if environment has it)
!pip install -q tqdm

# Cell 2 — Clone / upload your project files, then:
import subprocess
subprocess.run(["python", "project/train.py",
                "--dataroot", "/kaggle/input/nuscenes-mini/",
                "--epochs", "40",
                "--batch_size", "16",
                "--workers", "2",
                "--checkpoint", "/kaggle/working/best_model.pth"])
```

> **Kaggle tip**: The dataset root on Kaggle is typically `/kaggle/input/<dataset-name>/`.  
> Set `--dataroot` to the folder that contains `v1.0-mini/`.

---

## 🏋️ Training

### Local CPU (quick test)
```bash
python train.py --dataroot "../" --epochs 10 --batch_size 4 --workers 0
```

### Kaggle GPU (recommended)
```bash
python train.py \
  --dataroot "/kaggle/input/nuscenes-mini/" \
  --epochs 40 \
  --batch_size 16 \
  --workers 2 \
  --checkpoint checkpoints/best_model.pth
```

### Resume from checkpoint
```bash
python train.py --resume checkpoints/best_model.pth
```

### With precise nuScenes map masks (needs devkit)
```bash
python train.py --use_devkit --dataroot "../"
```

**Expected training output (each epoch):**
```
Epoch [ 5/40]  12.3s  lr=1.00e-03  GPU_mem=812MB
  train  loss=0.3421  mIoU=0.7231
  val    loss=0.3105  mIoU=0.7614  acc=0.8712
  ★ New best val mIoU = 0.7614
  [checkpoint] saved → checkpoints/best_model.pth
```

**Expected training time:**
| Hardware | Epochs | Time |
|---|---|---|
| CPU (local) | 10 | ~20–40 min |
| Kaggle T4 GPU | 40 | ~8–15 min |
| Kaggle P100 GPU | 40 | ~5–10 min |

---

## 📊 Evaluation

```bash
python evaluate.py \
  --checkpoint checkpoints/best_model.pth \
  --dataroot "../" \
  --output_dir outputs/eval/
```

**Expected output:**
```
╔══════════════════════════════════════════╗
║        EVALUATION RESULTS  v2.0          ║
╠══════════════════════════════════════════╣
║  IoU  – Non-Drivable (cls 0) : 0.8012   ║
║  IoU  – Drivable     (cls 1) : 0.8341   ║
║  mIoU                        : 0.8177   ║
║  Pixel Accuracy              : 0.8943   ║
╚══════════════════════════════════════════╝
```

---

## ⚡ Inference & FPS Measurement

### Single image (auto-detects GPU)
```powershell
python infer.py `
  --image "..\samples\CAM_FRONT\n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404.jpg" `
  --checkpoint checkpoints\best_model.pth
```

### Force CPU (deployment simulation)
```bash
python infer.py --image path/to/image.jpg --device cpu
```

### Full dataset evaluation
```bash
python infer.py --dataset_mode --dataroot "../"
```

**Expected FPS output:**
```
  ┌─────────────────────────────────────────┐
  │  Inference Performance (cpu)
  │  Resolution  :   128 × 256              │
  │  Avg latency :   22.40 ms / frame       │
  │  FPS         :   44.6 frames / sec      │
  └─────────────────────────────────────────┘
```

---

## 📈 Performance Summary

| Metric | v1.0 CPU | v2.0 GPU-trained |
|---|---|---|
| Val mIoU | ~0.72–0.78 | **~0.80–0.85** |
| Pixel Accuracy | ~0.85–0.90 | **~0.88–0.93** |
| FPS (CPU, 128×256) | ~30–40 | **~35–50** |
| Model size on disk | ~4 MB | **~14 MB** |
| Training time | 20–40 min (CPU) | **8–15 min (T4 GPU)** |

> Results depend on hardware and random seed. Heuristic masks (no devkit) limit the absolute ceiling.


<img width="989" height="321" alt="image" src="https://github.com/user-attachments/assets/ab23453c-dd36-4c56-8637-45d1f6c982d9" />

<img width="695" height="488" alt="image" src="https://github.com/user-attachments/assets/c0bf5a9e-bf75-426e-b278-88622953998e" />





---

## 🛡️ Edge Case Handling

| Scenario | Strategy |
|---|---|
| Shadows / glare | Brightness + saturation jitter during training |
| Wet / shiny roads | Colour jitter covers surface appearance changes |
| Motion blur | Gaussian blur augmentation |
| Class imbalance | pos_weight=2.0 + Dice loss |
| Boundary accuracy | BCE+Dice combination sharpens boundaries |
| Model overfitting | Dropout(0.15) in bottleneck + randomised masks |

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: dataset` | Run scripts from inside `project/` |
| CUDA out of memory | Reduce `--batch_size` to 8 |
| Slow CPU training | Use `--batch_size 4 --workers 0` |
| `FileNotFoundError` on images | Check `--dataroot` points to `MAHE_Mobility_Challenge/` |
| Very low mIoU | Install devkit for real GT masks; increase epochs |
| Checkpoint mismatch | Make sure `--base_ch` matches training value |

---

## 📋 Architecture Decision Log

| Decision | Reason |
|---|---|
| `base_ch=32` (vs 16 in v1) | 4× more representational capacity on GPU |
| `Dropout2d(0.15)` in bottleneck | Regularises on the small nuScenes-mini dataset |
| `ReduceLROnPlateau` (vs CosineAnnealing) | Adapts dynamically to val_mIoU progress |
| Randomised mask height (35–55%) | Prevents heuristic shortcut; forces learning real cues |
| Trapezoidal road shape | Matches perspective geometry of front-facing camera |
| `pin_memory=True` | ~20–30% DataLoader speedup on GPU |
| `non_blocking=True` in `.to(device)` | Overlaps GPU transfer with CPU preprocessing |
| `set_to_none=True` in `zero_grad()` | Slightly faster memory ops vs zeroing |
| Gradient clipping (max_norm=1.0) | Prevents loss spikes with larger batch size |

---

## 📄 License

Released under the MIT License.

---

*DrivableNet-RT v2.0 — Built for MAHE Mobility Challenge – Problem Statement 2: Real-time Drivable Space Segmentation*

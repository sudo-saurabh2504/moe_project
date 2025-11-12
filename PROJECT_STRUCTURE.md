# Project Structure

Complete file structure of the Damage-Aware Image Restoration system.

```
moe_project/
│
├── 📋 Configuration & Setup
│   ├── config.yaml                 # Main configuration file
│   ├── requirements.txt            # Python dependencies
│   ├── Dockerfile                  # Docker image definition
│   ├── docker-compose.yml          # Docker Compose config
│   ├── Makefile                    # Build automation
│   └── .dockerignore              # Docker ignore patterns
│
├── 📚 Documentation
│   ├── README.md                   # Main project documentation
│   ├── SETUP.md                    # Detailed setup guide
│   ├── QUICKSTART.md              # Quick start guide
│   ├── PROJECT_STRUCTURE.md       # This file
│   └── Task-Based MVP Implementation Plan.md  # Original plan
│
├── 🧠 Models (models/)
│   ├── __init__.py                # Package initialization
│   ├── rgbd_unet.py               # RGBD-UNet expert architecture
│   ├── damage_classifier.py       # Damage type classifier
│   ├── router.py                  # MoE routing logic
│   ├── moe_system.py              # Complete MoE orchestrator
│   └── depth_fusion.py            # RGBD fusion modules
│
├── 📊 Data Handling (data/)
│   ├── __init__.py                # Package initialization
│   ├── dataset.py                 # PyTorch dataset classes
│   ├── dataloader.py              # DataLoader utilities
│   └── synthetic_damage.py        # Damage generation
│
├── 🛠️ Utilities (utils/)
│   ├── __init__.py                # Package initialization
│   ├── depth_estimator.py         # MiDaS depth estimation wrapper
│   ├── metrics.py                 # Evaluation metrics (PSNR, SSIM, LPIPS)
│   └── visualization.py           # Visualization utilities
│
├── 🚀 Scripts (scripts/)
│   ├── __init__.py                # Package initialization
│   ├── train_classifier.py        # Train damage classifier
│   ├── train_expert.py            # Train individual experts
│   ├── train_all.sh               # Train complete pipeline
│   ├── evaluate_moe.py            # Evaluate MoE system
│   ├── inference.py               # Restore images (CLI)
│   ├── prepare_data.py            # Generate synthetic dataset
│   └── download_datasets.py       # Download required datasets
│
├── 🧪 Tests (tests/)
│   ├── __init__.py                # Package initialization
│   ├── test_models.py             # Model architecture tests
│   └── test_data.py               # Data handling tests
│
├── 🎨 Demo & Deployment
│   └── app.py                     # Gradio web interface
│
└── 📁 Data & Outputs (created at runtime)
    ├── data/                      # Datasets
    │   ├── nyu_depth/            # NYU Depth V2
    │   ├── blur/                 # Synthetic blur damage
    │   ├── noise/                # Synthetic noise damage
    │   ├── scratch/              # Synthetic scratch damage
    │   ├── div2k/                # DIV2K dataset
    │   ├── gopro/                # GoPro blur dataset
    │   ├── sidd/                 # SIDD noise dataset
    │   └── artworks/             # Damaged artworks
    │
    ├── checkpoints/              # Model checkpoints
    │   ├── damage_classifier_best.pth
    │   ├── blur_expert_best.pth
    │   ├── noise_expert_best.pth
    │   └── scratch_expert_best.pth
    │
    ├── logs/                     # Training logs
    │   ├── blur/                 # Deblur expert logs
    │   ├── noise/                # Denoise expert logs
    │   ├── scratch/              # Scratch expert logs
    │   └── evaluation/           # Evaluation results
    │
    ├── outputs/                  # Inference outputs
    │   └── restored_images/
    │
    └── examples/                 # Example damaged images
        ├── blurred.jpg
        ├── noisy.jpg
        └── scratched.jpg
```

## 📦 Key Components

### Models (models/)

**rgbd_unet.py**
- Modified U-Net for 4-channel RGBD input
- Encoder-decoder with skip connections
- Residual output connection
- ~31M parameters per expert

**damage_classifier.py**
- ResNet18 backbone with RGBD input
- 3-class classification (blur/noise/scratch)
- Feature extraction for router
- 95%+ target accuracy

**router.py**
- Rule-based and learnable routing modes
- Top-k expert selection
- Load balancing utilities
- Routing entropy computation

**moe_system.py**
- Complete MoE orchestration
- Parallel and sequential inference modes
- Expert selection and combination
- Detailed output with routing info

**depth_fusion.py**
- Depth-aware fusion module
- Learnable attention weights
- RGB + depth integration

### Data (data/)

**synthetic_damage.py**
- Gaussian blur generation
- Motion blur generation
- Gaussian noise generation
- Random scratch generation
- Mixed damage application

**dataset.py**
- RGBDRestorationDataset class
- MixedDamageDataset class
- Albumentations transforms
- Data augmentation pipeline

**dataloader.py**
- DataLoader creation utilities
- Train/val/test splitting
- Transform pipelines

### Utilities (utils/)

**depth_estimator.py**
- MiDaS DPT_Large wrapper
- Batch depth estimation
- Depth quality checking
- Depth visualization

**metrics.py**
- PSNR computation
- SSIM computation
- LPIPS computation
- Metrics tracking utilities

**visualization.py**
- Restoration visualization
- Batch result visualization
- Side-by-side comparisons
- Depth map colorization

### Scripts (scripts/)

**Training Pipeline:**
1. `prepare_data.py` - Generate synthetic damage
2. `train_classifier.py` - Train classifier (30 epochs)
3. `train_expert.py` - Train each expert (50-60 epochs)
4. `train_all.sh` - Complete pipeline automation

**Evaluation:**
- `evaluate_moe.py` - Full system evaluation
- Metrics per damage type
- Routing accuracy analysis
- Confusion matrix

**Inference:**
- `inference.py` - Restore single/batch images
- Command-line interface
- Automatic depth estimation

**Utilities:**
- `download_datasets.py` - Dataset download automation

### Demo (app.py)

**Gradio Interface Features:**
- Auto restoration tab
- Manual expert selection tab
- About/documentation tab
- Example images
- Real-time inference
- Depth map visualization
- Routing confidence display

## 🔄 Data Flow

```
1. Input RGB Image
   ↓
2. MiDaS Depth Estimation
   ↓
3. RGBD Concatenation [4 channels]
   ↓
4. Damage Classifier
   ├─ Damage Type (0=blur, 1=noise, 2=scratch)
   └─ Feature Vector [512-dim]
   ↓
5. MoE Router
   ├─ Routing Weights [3 probs]
   └─ Selected Expert
   ↓
6. Expert Processing
   ├─ Deblur Expert (if blur)
   ├─ Denoise Expert (if noise)
   └─ Scratch Expert (if scratch)
   ↓
7. Restored RGB Image [3 channels]
```

## 🎯 Training Pipeline

```
Data Preparation → Classifier Training → Expert Training → Evaluation
     (hours)              (30 min)          (6 hours)      (10 min)
```

**Total Training Time (RTX 3090):** ~6-7 hours

**Checkpoints Saved:**
- After each epoch (configurable)
- Best model by validation metric
- Final model at end of training

## 💾 Storage Requirements

**Datasets:**
- NYU Depth V2: ~2.8 GB
- DIV2K: ~7 GB
- Synthetic damage: ~5 GB (3000 samples/type)
- Total: ~15-20 GB

**Models:**
- Classifier: ~45 MB
- Each expert: ~125 MB
- Total: ~420 MB

**Training Artifacts:**
- Logs: ~100 MB
- Checkpoints: ~1-2 GB (multiple epochs)

**Minimum:** 30 GB free disk space
**Recommended:** 50 GB free disk space

## 🚀 Quick Commands

**Setup:**
```bash
pip install -r requirements.txt
```

**Training:**
```bash
bash scripts/train_all.sh
```

**Evaluation:**
```bash
python scripts/evaluate_moe.py
```

**Demo:**
```bash
python app.py
```

**Inference:**
```bash
python scripts/inference.py --input image.jpg --output outputs/
```

**Docker:**
```bash
docker-compose up
```

**Testing:**
```bash
python -m pytest tests/ -v
```

## 📈 Expected Performance

**Training Metrics:**
- Classifier: >95% accuracy
- Deblur: >30 dB PSNR
- Denoise: >38 dB PSNR
- Scratch: >26 dB PSNR

**Inference Speed:**
- GPU (RTX 3090): <3 seconds/image
- CPU (i7): <15 seconds/image

**Memory Usage:**
- GPU: ~6 GB VRAM
- RAM: ~8 GB

## 🔧 Configuration

**config.yaml sections:**
- `data`: Dataset paths and parameters
- `damage`: Synthetic damage parameters
- `model`: Architecture configuration
- `training`: Hyperparameters for each component
- `inference`: Inference settings
- `logging`: Checkpointing and logging config

## 📝 Notes

- All models use PyTorch
- Data augmentation with Albumentations
- Mixed precision training supported
- Distributed training ready (multi-GPU)
- WandB integration for experiment tracking
- Docker support for reproducibility
- Comprehensive test suite included

## 🎓 Learning Resources

1. **Start here:** QUICKSTART.md
2. **Detailed setup:** SETUP.md
3. **Architecture:** README.md
4. **Original plan:** Task-Based MVP Implementation Plan.md

---

**Ready to build?** Start with `QUICKSTART.md` 🚀


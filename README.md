# 🎨 Damage-Aware Image Restoration with MoE

A PyTorch implementation of an intelligent image restoration system using **RGBD processing** and **Mixture of Experts (MoE)** architecture. The system automatically detects damage types (blur, noise, scratches) and routes images to specialized expert models for optimal restoration.

## 🌟 Features

- **Automatic Damage Detection**: ResNet18-based classifier identifies damage types
- **Depth-Aware Processing**: Integrates monocular depth estimation (MiDaS) for spatial context
- **Mixture of Experts**: Three specialized restoration experts (deblur, denoise, scratch removal)
- **Intelligent Routing**: Automatic expert selection based on damage classification
- **Modern Architecture**: U-Net experts modified for 4-channel RGBD input
- **Interactive Demo**: Gradio web interface for easy testing
- **Docker Support**: Containerized deployment for reproducibility

## 🏗️ Architecture

```
Input RGB Image
    ↓
MiDaS Depth Estimation
    ↓
RGBD (4 channels)
    ↓
Damage Classifier (ResNet18)
    ↓
MoE Router
    ↙   ↓   ↘
Deblur  Denoise  Scratch
Expert  Expert   Expert
    ↓
Restored RGB Image
```

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU support)
- 16GB+ RAM
- GPU with 8GB+ VRAM (recommended)

## 🚀 Quick Start

### Using Docker (Recommended)

```bash
# Build Docker image
docker-compose build

# Run demo
docker-compose up

# Access at http://localhost:7860
```

### Manual Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Download datasets (optional)
python scripts/download_datasets.py --dataset all

# Prepare synthetic damage dataset
python scripts/prepare_data.py --input_dir path/to/nyu_depth --num_samples 1000

# Train damage classifier
python scripts/train_classifier.py --config config.yaml

# Train experts
python scripts/train_expert.py --damage_type blur --config config.yaml
python scripts/train_expert.py --damage_type noise --config config.yaml
python scripts/train_expert.py --damage_type scratch --config config.yaml

# Evaluate MoE system
python scripts/evaluate_moe.py --config config.yaml

# Launch demo
python app.py
```

## 📁 Project Structure

```
moe_project/
├── models/                 # Model architectures
│   ├── rgbd_unet.py       # RGBD-UNet expert
│   ├── damage_classifier.py
│   ├── router.py          # MoE router
│   ├── moe_system.py      # Complete MoE system
│   └── depth_fusion.py    # RGBD fusion module
├── data/                   # Data handling
│   ├── dataset.py         # PyTorch datasets
│   ├── dataloader.py      # DataLoader utilities
│   └── synthetic_damage.py # Damage generation
├── utils/                  # Utilities
│   ├── depth_estimator.py # MiDaS wrapper
│   ├── metrics.py         # Evaluation metrics
│   └── visualization.py   # Visualization tools
├── scripts/               # Training & evaluation scripts
│   ├── train_classifier.py
│   ├── train_expert.py
│   ├── evaluate_moe.py
│   ├── prepare_data.py
│   └── download_datasets.py
├── app.py                 # Gradio demo
├── config.yaml            # Configuration file
├── requirements.txt       # Python dependencies
├── Dockerfile            # Docker configuration
├── docker-compose.yml    # Docker Compose config
└── README.md            # This file
```

## 🔧 Configuration

Edit `config.yaml` to customize:

- Dataset paths and parameters
- Model architecture settings
- Training hyperparameters
- Inference settings
- Logging and checkpointing

## 📊 Datasets

The system supports multiple datasets:

1. **NYU Depth V2** (HuggingFace): RGBD images for training
2. **DIV2K**: High-quality images for scratch synthesis
3. **Damaged Artworks** (Kaggle): Real-world damaged images
4. **Synthetic Damage**: Generated blur, noise, and scratches

Download datasets using:
```bash
python scripts/download_datasets.py --dataset all
```

## 🎯 Training Pipeline

### Phase 1: Data Preparation

```bash
# Generate synthetic damage dataset
python scripts/prepare_data.py \
    --input_dir data/nyu_depth \
    --num_samples 3000 \
    --config config.yaml
```

### Phase 2: Train Classifier

```bash
# Train damage classifier on mixed damage types
python scripts/train_classifier.py --config config.yaml
```

### Phase 3: Train Experts

```bash
# Train each expert on specific damage type
python scripts/train_expert.py --damage_type blur --config config.yaml
python scripts/train_expert.py --damage_type noise --config config.yaml
python scripts/train_expert.py --damage_type scratch --config config.yaml
```

### Phase 4: Evaluate System

```bash
# Evaluate complete MoE system
python scripts/evaluate_moe.py --config config.yaml
```

## 🎨 Demo Usage

Launch the Gradio demo:

```bash
python app.py
```

Then open http://localhost:7860 in your browser.

### Demo Features:

- **Auto Restoration**: Upload image, automatic detection and restoration
- **Manual Expert Selection**: Choose specific expert to apply
- **Depth Visualization**: View estimated depth maps
- **Routing Confidence**: See expert selection probabilities

## 📈 Performance

Expected metrics on synthetic test set:

| Damage Type | PSNR (dB) | SSIM | LPIPS |
|-------------|-----------|------|-------|
| Blur        | > 30      | > 0.92 | < 0.15 |
| Noise       | > 38      | > 0.95 | < 0.10 |
| Scratch     | > 26      | > 0.88 | < 0.20 |

| Component | Metric | Target |
|-----------|--------|--------|
| Classifier | Accuracy | > 95% |
| Router | Routing Acc | > 90% |

## 🔬 Technical Details

### Model Architectures

- **Damage Classifier**: ResNet18 modified for RGBD input (4 channels)
- **Experts**: U-Net with 4-channel input, residual connections
- **Router**: Rule-based or learnable MLP (512→128→3)
- **Depth Estimator**: Intel MiDaS DPT_Large

### Loss Functions

- **L1 Loss**: Primary reconstruction loss
- **Perceptual Loss**: VGG16-based feature matching
- **SSIM Loss**: Structural similarity (for denoise expert)

### Training Details

- **Optimizer**: AdamW with weight decay
- **Scheduler**: CosineAnnealingLR
- **Batch Size**: 16
- **Image Size**: 256×256
- **Epochs**: 30 (classifier), 50-60 (experts)

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- Additional damage types (rain, fog, compression artifacts)
- Better synthetic damage generation
- Real-world dataset collection
- Efficiency optimizations (quantization, pruning)
- Multi-scale processing
- Video restoration support

## 📝 Citation

If you use this code, please cite:

```bibtex
@software{damage_aware_restoration_2024,
  title={Damage-Aware Image Restoration with RGBD and MoE},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/moe_project}
}
```

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- [Intel MiDaS](https://github.com/isl-org/MiDaS) for depth estimation
- [PyTorch](https://pytorch.org/) for deep learning framework
- [Gradio](https://gradio.app/) for demo interface
- NYU Depth V2, DIV2K, and other dataset providers

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com](mailto:your-email@example.com).

---

**Built with ❤️ using PyTorch, MiDaS, and Gradio**


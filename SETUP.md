# Setup Guide

This guide will help you set up and run the Damage-Aware Image Restoration system.

## Prerequisites

- Python 3.8+
- CUDA 11.8+ (for GPU support)
- Docker and Docker Compose (optional)
- 16GB+ RAM
- GPU with 8GB+ VRAM (recommended)

## Installation Methods

### Option 1: Docker (Recommended)

```bash
# 1. Clone the repository
cd moe_project

# 2. Build Docker image
docker-compose build

# 3. Run the demo
docker-compose up

# 4. Access at http://localhost:7860
```

### Option 2: Local Installation

```bash
# 1. Create Python environment (optional but recommended)
# If you want a venv, create it:
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Data Preparation

### Step 1: Download Datasets

```bash
# Download all datasets (optional, for training)
python scripts/download_datasets.py --dataset all

# Or download individually
python scripts/download_datasets.py --dataset nyu
python scripts/download_datasets.py --dataset div2k
```

**Manual Downloads:**
- NYU Depth V2: https://huggingface.co/datasets/tanganke/nyuv2
- DIV2K: https://data.vision.ee.ethz.ch/cvl/DIV2K/
- GoPro: https://seungjunnah.github.io/Datasets/gopro.html
- SIDD: https://www.eecs.yorku.ca/~kamel/sidd/

### Step 2: Generate Synthetic Damage Dataset

```bash
# Assuming you have NYU Depth V2 in data/nyu_depth/
python scripts/prepare_data.py \
    --input_dir data/nyu_depth \
    --num_samples 3000 \
    --config config.yaml
```

This will create:
- `data/blur/` - Blurred images with depth
- `data/noise/` - Noisy images with depth
- `data/scratch/` - Scratched images with depth

## Training

### Quick Training (All Models)

```bash
# Train all models in sequence
bash scripts/train_all.sh
```

### Manual Training (Step by Step)

```bash
# 1. Train damage classifier (30 epochs, ~30 minutes on GPU)
python scripts/train_classifier.py --config config.yaml

# 2. Train deblur expert (50 epochs, ~2 hours on GPU)
python scripts/train_expert.py --damage_type blur --config config.yaml

# 3. Train denoise expert (50 epochs, ~2 hours on GPU)
python scripts/train_expert.py --damage_type noise --config config.yaml

# 4. Train scratch expert (60 epochs, ~2.5 hours on GPU)
python scripts/train_expert.py --damage_type scratch --config config.yaml
```

**Training Tips:**
- Use `--config config.yaml` to customize hyperparameters
- Set `use_wandb: true` in config.yaml for experiment tracking
- Training logs saved to `logs/`
- Checkpoints saved to `checkpoints/`

## Evaluation

```bash
# Evaluate complete MoE system on test set
python scripts/evaluate_moe.py --config config.yaml
```

This will output:
- Overall PSNR, SSIM, LPIPS
- Per-damage-type metrics
- Routing accuracy
- Confusion matrix
- Results saved to `logs/evaluation/`

## Inference

### Single Image

```bash
python scripts/inference.py \
    --input path/to/damaged_image.jpg \
    --output outputs/ \
    --config config.yaml
```

### Batch Processing

```bash
python scripts/inference.py \
    --input path/to/image_folder/ \
    --output outputs/ \
    --config config.yaml
```

## Demo

### Launch Gradio Demo

```bash
python app.py
```

Then open http://localhost:7860 in your browser.

**Demo Features:**
- Upload damaged images
- Automatic damage detection and restoration
- View depth maps
- Manual expert selection
- Side-by-side comparison

## Configuration

Edit `config.yaml` to customize:

```yaml
data:
  image_size: 256        # Image resolution
  batch_size: 16         # Batch size for training

training:
  classifier:
    epochs: 30
    learning_rate: 1e-4
  
  expert:
    epochs: 50
    learning_rate: 2e-4
    perceptual_weight: 0.1

inference:
  device: "cuda"         # or "cpu"
  use_fp16: true         # Use mixed precision
  routing_mode: "rule_based"  # or "learnable"
```

## Troubleshooting

### CUDA Out of Memory

```bash
# Reduce batch size in config.yaml
batch_size: 8  # or 4

# Or use CPU (slower)
device: "cpu"
```

### Missing Checkpoints

If you see "checkpoint not found" errors:

1. Make sure you've completed training first
2. Check `checkpoints/` directory contains:
   - `damage_classifier_best.pth`
   - `blur_expert_best.pth`
   - `noise_expert_best.pth`
   - `scratch_expert_best.pth`

### Depth Estimation Slow

MiDaS model is large. For faster inference:

```yaml
# Use smaller model (in utils/depth_estimator.py)
model_type: 'MiDaS_small'  # instead of 'DPT_Large'
```

### Dataset Download Issues

If automatic download fails:
1. Download datasets manually (see links above)
2. Extract to appropriate directories:
   - `data/nyu_depth/`
   - `data/div2k/`
   - `data/gopro/`
   - `data/sidd/`

## Testing

```bash
# Run tests
python -m pytest tests/ -v

# Test specific module
python -m pytest tests/test_models.py -v
```

## Using Makefile

```bash
# View all commands
make help

# Install dependencies
make install

# Train models
make train

# Evaluate
make evaluate

# Launch demo
make demo

# Clean cache
make clean
```

## Quick Start (No Training)

If you just want to try the demo without training:

1. Download pretrained models (if available)
2. Place in `checkpoints/` directory
3. Run demo: `python app.py`

## Next Steps

After successful setup:

1. **Experiment with different damage types**
   - Modify `data/synthetic_damage.py`
   - Add new damage types

2. **Fine-tune on real data**
   - Use real damaged images
   - Run fine-tuning scripts

3. **Deploy to production**
   - Use Docker for deployment
   - Set up API endpoints
   - Scale with multiple GPUs

## Support

For issues:
1. Check this guide
2. Review error messages in logs
3. Open an issue on GitHub

## Performance Benchmarks

Expected training times (RTX 3090):
- Classifier: ~30 minutes
- Each expert: ~2 hours
- Total: ~6-7 hours

Expected inference time:
- GPU: <3 seconds per image
- CPU: <15 seconds per image

Expected metrics:
- Classifier accuracy: >95%
- Deblur PSNR: >30 dB
- Denoise PSNR: >38 dB
- Scratch PSNR: >26 dB


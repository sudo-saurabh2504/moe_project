# Quick Start Guide

Get up and running with the Damage-Aware Image Restoration system in 5 minutes!

## 🚀 For Demo Only (No Training)

If you just want to try the interface:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch demo (works without trained models)
python app.py

# 3. Open http://localhost:7860
```

**Note:** Without trained models, the demo will use random initialization.

## 🎓 For Full Training + Demo

### Using Docker (Easiest)

```bash
# Build and run
docker-compose up --build

# Access at http://localhost:7860
```

### Using Python Directly

```bash
# 1. Install
pip install -r requirements.txt

# 2. Prepare data (assumes you have NYU Depth V2 or similar)
python scripts/prepare_data.py --input_dir data/nyu_depth --num_samples 1000

# 3. Train everything
bash scripts/train_all.sh

# 4. Launch demo
python app.py
```

## 📦 What You'll Need

**Minimum:**
- Python 3.8+
- 8GB RAM
- CPU (slow inference)

**Recommended:**
- CUDA-capable GPU (8GB+ VRAM)
- 16GB RAM
- 50GB disk space (for datasets)

## 🎯 Common Use Cases

### 1. Just Try the Demo Interface

```bash
pip install -r requirements.txt
python app.py
```

### 2. Train on Your Own Data

```bash
# Put your images in: data/custom/images/
# Put depth maps in: data/custom/depths/ (or they'll be estimated)

python scripts/prepare_data.py --input_dir data/custom --num_samples 500
python scripts/train_classifier.py
python scripts/train_expert.py --damage_type blur
# ... train other experts
```

### 3. Restore Images from Command Line

```bash
# Single image
python scripts/inference.py --input damaged.jpg --output restored.jpg

# Folder of images
python scripts/inference.py --input images/ --output outputs/
```

### 4. Evaluate Performance

```bash
python scripts/evaluate_moe.py --config config.yaml
```

## 🛠️ Makefile Commands

```bash
make install      # Install dependencies
make train        # Train all models
make evaluate     # Evaluate system
make demo         # Launch demo
make clean        # Clean cache files
```

## ⚡ Quick Commands Reference

| Task | Command |
|------|---------|
| Install | `pip install -r requirements.txt` |
| Train Classifier | `python scripts/train_classifier.py` |
| Train Expert | `python scripts/train_expert.py --damage_type blur` |
| Evaluate | `python scripts/evaluate_moe.py` |
| Inference | `python scripts/inference.py --input img.jpg --output out/` |
| Demo | `python app.py` |
| Docker | `docker-compose up` |

## 🐛 Common Issues

**"No module named 'models'"**
```bash
# Make sure you're in the project root directory
cd moe_project
python app.py
```

**"CUDA out of memory"**
```bash
# Edit config.yaml, reduce batch_size:
batch_size: 4  # or even 2
```

**"Checkpoint not found"**
```bash
# You need to train models first
bash scripts/train_all.sh
```

## 📖 Next Steps

1. ✅ Get the demo running
2. 📚 Read [SETUP.md](SETUP.md) for detailed instructions
3. 🎨 Read [README.md](README.md) for architecture details
4. 🔬 Check [examples/](examples/) for sample images

## 💡 Tips

- Start with small dataset (1000 samples) to test
- Use `--config config.yaml` to customize training
- Set `use_wandb: true` for experiment tracking
- Check `logs/` for training progress

## 🆘 Getting Help

1. Check error message in terminal
2. Review [SETUP.md](SETUP.md) troubleshooting section
3. Make sure all dependencies installed
4. Try with smaller batch size or CPU mode

---

**Ready to go? Start with:** `python app.py` 🎉


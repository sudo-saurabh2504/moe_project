#!/bin/bash
# Complete training pipeline for MoE system

set -e  # Exit on error

echo "========================================="
echo "MoE Image Restoration Training Pipeline"
echo "========================================="

CONFIG="config.yaml"

# Step 1: Train Classifier
echo ""
echo "Step 1/4: Training damage classifier..."
# python scripts/train_classifier.py --config $CONFIG

# Step 2: Train Deblur Expert
echo ""
echo "Step 2/4: Training deblur expert..."
python scripts/train_expert.py --damage_type blur --config $CONFIG

# Step 3: Train Denoise Expert
echo ""
echo "Step 3/4: Training denoise expert..."
python scripts/train_expert.py --damage_type noise --config $CONFIG

# Step 4: Train Scratch Expert
echo ""
echo "Step 4/4: Training scratch removal expert..."
python scripts/train_expert.py --damage_type scratch --config $CONFIG

# Step 5: Evaluate System
echo ""
echo "Evaluating complete MoE system..."
python scripts/evaluate_moe.py --config $CONFIG

echo ""
echo "========================================="
echo "Training pipeline completed successfully!"
echo "========================================="
echo ""
echo "Checkpoints saved in: checkpoints/"
echo "Logs saved in: logs/"
echo ""
echo "To launch demo, run: python app.py"


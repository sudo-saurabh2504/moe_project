<img src="https://r2cdn.perplexity.ai/pplx-full-logo-primary-dark%402x.png" style="height:64px;margin-right:32px"/>

## Task-Based MVP Implementation Plan with Depth + MoE

Here's the complete task breakdown for building your damage-aware image restoration system with both RGBD processing and Mixture of Experts architecture.[^1]

### Phase 1: Data Infrastructure \& Preparation

**Task 1.1: Acquire and Organize Datasets**
Download NYU Depth V2 dataset from HuggingFace (`tanganke/nyuv2`). Download GoPro blur dataset (3214 pairs). Download SIDD noisy image dataset (320 scenes). Download DIV2K high-quality images (800 training). Download DAMAGED_AND_UNDAMAGED_ARTWORKS from Kaggle. Create directory structure: `data/nyu_depth/`, `data/gopro/`, `data/sidd/`, `data/div2k/`, `data/artworks/`.[^2][^1]

**Task 1.2: Create Synthetic Damage on NYU Depth**
Script to generate 10,000 damaged versions of NYU Depth RGB images. For blur: apply Gaussian kernel (sigma 3-7) or motion blur. For noise: add Gaussian noise (sigma 15-50). For scratches: overlay random line patterns (width 2-5 pixels, 5-15 scratches per image). Save as triplets: `{damaged_rgb, clean_rgb, depth_map}` in `.npz` format. Split: 8000 train, 1000 val, 1000 test.[^1]

**Task 1.3: Build PyTorch Dataset Classes**
Create `RGBDRestorationDataset` class that loads 4-channel RGBD input (damaged RGB + depth) and 3-channel RGB target (clean). Implement `__getitem__` returning `{'input': RGBD tensor [^12], 'target': RGB tensor [^13], 'damage_type': int}`. Add transforms: resize to 256×256, normalize RGB to, normalize depth to. Create separate dataset instances for blur, noise, scratch with corresponding damage labels.[^3][^2][^1]

**Task 1.4: Implement DataLoaders**
Create train/val DataLoaders with batch_size=16, num_workers=4. Implement data augmentation pipeline using Albumentations: RandomCrop 256×256, HorizontalFlip (p=0.5), ColorJitter for RGB only (brightness=0.2, contrast=0.2), keeping depth channel unchanged. Verify dataloader outputs correct RGBD shapes `[B,4,256,256]` and labels.[^2]

### Phase 2: Depth Integration

**Task 2.1: Setup Monocular Depth Estimation (for inference)**
Download pretrained MiDaS DPT_Large model from PyTorch Hub: `torch.hub.load("intel-isl/MiDaS", "DPT_Large", pretrained=True)`. Create inference wrapper function that takes RGB image [3,H,W] and returns normalized depth map [1,H,W]. Test on 100 images from Old Photos dataset to generate depth maps for images without depth ground truth.[^4][^5][^6][^1]

**Task 2.2: Implement RGBD Fusion Module**
Create `DepthAwareFusion` module: takes RGBD input, applies separate 3×3 conv on RGB (3 channels) and depth (1 channel), concatenates features at 64-channel level. Add learnable attention weights to balance RGB vs depth features. Output: 64-channel fused representation for encoder input. This replaces standard U-Net first layer.[^7][^1]

### Phase 3: Core Model Architecture

**Task 3.1: Implement RGBD-UNet Expert**
Modify standard U-Net to accept 4-channel input instead of 3. Encoder: Replace first Conv2d(3, 64) with Conv2d(4, 64). Keep rest identical: 4 encoder blocks (64→128→256→512), MaxPool2d downsampling. Decoder: 4 upconv blocks with skip connections, output Conv2d(64, 3) for RGB restoration. Add residual connection: output = restored + input_rgb. Save as `models/rgbd_unet.py` (~200 lines).[^8][^9][^10][^11]

**Task 3.2: Implement Damage Classifier with Depth**
Use ResNet18 backbone modified for RGBD input. Replace first Conv2d(3, 64) with Conv2d(4, 64) to accept RGBD. Fine-tune on 5000 labeled damaged images (blur/noise/scratch classes). Add auxiliary depth prediction head (optional) to ensure depth features are utilized. Train with CrossEntropyLoss for damage classification. Target accuracy: 95%+. Save feature extractor (layers before final FC) for router use.[^1]

**Task 3.3: Build Three Expert Models**
Initialize three separate instances of RGBD-UNet with random seeds. Name them: `deblur_expert.pth`, `denoise_expert.pth`, `scratch_expert.pth`. Each will be trained independently on respective damage types. Total parameters per expert: ~31M (standard U-Net size).[^9][^12][^1]

**Task 3.4: Implement MoE Router**
Create `MoERouter` class with two modes:[^13][^14]

- **Rule-based mode**: Simple if-else on damage classifier output (for initial testing)[^13]
- **Learnable mode**: 2-layer MLP taking classifier features (512-dim from ResNet18) as input, outputs softmax weights [B,3] over 3 experts[^14]

Implement expert selection: top-1 routing (send to single expert) or weighted combination (sum of all three weighted by router output). Start with top-1 for simplicity. Save as `models/router.py` (~150 lines).[^14][^13]

**Task 3.5: Integrate MoE System**
Create `DamageAwareMoE` orchestrator class:[^1]

- Forward pass: `damaged_rgbd → classifier → router → selected_expert → restored_rgb`
- Implement parallel expert inference (batch images by detected damage type for efficiency)
- Add depth-conditioned skip connections: pass depth map through encoder, use as additional skip connection in decoder[^1]
- Return: restored RGB, damage type prediction, routing decision
Save as `models/moe_system.py` (~250 lines).


### Phase 4: Training Pipeline

**Task 4.1: Train Damage Classifier**
Load RGBD synthetic damage dataset (5000 images). Train ResNet18 backbone for 30 epochs. Loss: CrossEntropyLoss. Optimizer: AdamW (lr=1e-4, weight_decay=1e-2). Log confusion matrix every 5 epochs. Early stopping if val accuracy plateaus. Save best checkpoint based on validation accuracy. Expected accuracy: 95%+.[^1]

**Task 4.2: Train Deblur Expert**
Load RGBD deblur dataset (8000 train pairs). Train RGBD-UNet for 50 epochs. Loss: L1 + 0.1×Perceptual (VGG16 features on RGB output only). Optimizer: AdamW (lr=2e-4, weight_decay=1e-2). Scheduler: CosineAnnealingLR. Validation metric: PSNR on val set every epoch. Target: PSNR > 30 dB on validation. Save checkpoint with best PSNR. Log sample restored images to wandb every 10 epochs.[^1]

**Task 4.3: Train Denoise Expert**
Same protocol as deblur expert but on noisy→clean RGBD pairs. Target: PSNR > 38 dB. Loss: L1 + 0.05×SSIM (structural similarity on RGB only). Train for 50 epochs. Monitor overfitting—use early stopping if val loss increases for 10 consecutive epochs.[^1]

**Task 4.4: Train Scratch Expert**
Train on synthetic scratch dataset (DIV2K + overlays). Use L1 + 0.1×Perceptual loss. Train for 60 epochs (scratches are harder to restore). Target: PSNR > 26 dB. Add frequency-domain loss: FFT of output vs target, penalize high-frequency differences (for sharp scratch removal).[^1]

**Task 4.5: Validate Individual Experts**
Test each expert on 1000 held-out RGBD images. Compute PSNR, SSIM, LPIPS for each expert on respective damage type. Visualize 50 restoration examples per expert. Verify depth channel improves localization by comparing RGBD-UNet vs RGB-only U-Net (train baseline for comparison). Expected improvement: 1-2 dB PSNR gain from depth.[^1]

**Task 4.6: Integrate and Test MoE System**
Load all three expert checkpoints and classifier checkpoint. Set router to rule-based mode initially. Test on 300 mixed-damage RGBD test set. Measure: overall PSNR, per-damage-type PSNR, routing accuracy (does classifier correctly identify damage?). Verify MoE system matches or exceeds individual expert performance on respective damage types.[^13][^1]

**Task 4.7: Fine-Tune Learnable Router (Optional)**
Freeze expert weights, train only MLP router head. Train on mixed-damage validation set (1000 images) for 15 epochs. Loss: end-to-end L1 on restored output + 0.1×routing entropy penalty (encourage confident decisions). Optimizer: Adam (lr=5e-4). Compare rule-based vs learnable routing performance—if learnable improves PSNR by <0.5 dB, keep rule-based for simplicity.[^14][^13]

### Phase 5: Real-World Validation

**Task 5.1: Prepare Real-World Test Set**
Select 200 images from Old Photos dataset (real damage, no depth). Use MiDaS to estimate depth maps for all 200 images. Create RGBD test set: `{damaged_rgb, estimated_depth}`. Manually annotate damage types for 50 images to validate classifier on real data.[^6][^4][^1]

**Task 5.2: Real-World Evaluation**
Run full MoE pipeline on 200 Old Photos RGBD images. Compute no-reference metrics: NIQE (naturalness), BRISQUE (blind quality). Visual inspection: have 3 people rank restoration quality (1-5 scale). Compare MoE vs single general restoration baseline. Identify failure cases—where does depth not help or where does routing fail?[^1]

**Task 5.3: Fine-Tune on Real Artwork**
Fine-tune all three experts on DAMAGED_AND_UNDAMAGED_ARTWORKS pairs (if available). Use pretrained weights, train for 10 additional epochs with reduced learning rate (1e-5). Test domain adaptation: synthetic→real transfer performance. Measure PSNR improvement after fine-tuning.[^1]

### Phase 6: Deployment \& Demo

**Task 6.1: Build Gradio Interface**
Create `app.py` with Gradio interface:[^15][^16]

- Input: single RGB image upload
- Pipeline: RGB → MiDaS depth estimation → RGBD concat → damage classifier → router → expert → restored RGB[^6][^1]
- Output: restored image, detected damage type, depth map visualization, confidence scores
- Add side-by-side slider comparison (input vs output)[^15]
- Show routing decision: which expert was used

**Task 6.2: Optimize Inference Speed**
Profile inference time for full pipeline. Optimize: convert models to TorchScript, use `torch.no_grad()` and `.eval()` mode. Batch process if multiple images uploaded. Target: <3 seconds per image on GPU, <15 seconds on CPU. Consider mixed precision (FP16) inference for 2× speedup.[^6]

**Task 6.3: Deploy Demo**
Deploy on Hugging Face Spaces (free GPU tier). Prepare 30 diverse example images (10 per damage type). Write brief documentation: what each component does, expected input/output. Add ablation toggle: option to disable depth (show RGB-only restoration) to demonstrate depth contribution. Include "How it Works" section explaining MoE concept and depth integration.[^16][^1]

**Task 6.4: Create Evaluation Dashboard**
Build separate Gradio tab for batch evaluation. Upload test set ZIP, run inference on all images, generate report: average PSNR/SSIM per damage type, routing accuracy confusion matrix. Download results as CSV. Visualize: depth map quality, restoration quality heatmap.[^1]

### Phase 7: Documentation \& Presentation

**Task 7.1: Ablation Study**
Systematically evaluate:

- MoE vs single general model (quantify improvement)[^1]
- RGBD vs RGB-only experts (show depth contribution)[^1]
- Rule-based vs learnable router (justify choice)[^13]
- With/without depth skip connections (validate architecture)

Create comparison table with PSNR/SSIM/LPIPS for each configuration. Generate 20 visual examples showing failure cases of baseline vs success of MoE+depth system.[^1]

**Task 7.2: Write Technical Report**
Document architecture diagrams (draw MoE pipeline with depth flow). Explain design decisions: why RGBD, why top-1 routing, why these three damage types. Include training curves, hyperparameters, dataset statistics. Report final metrics: individual expert PSNR, MoE system PSNR, classifier accuracy, inference time. Discuss limitations: when depth estimation fails, edge cases in routing.[^1]

**Task 7.3: Prepare Presentation Materials**
Create demo video showing: upload damaged image → depth estimation → damage detection → expert selection → restored output. Prepare 5-minute live demo script. Make slides with architecture overview, key results table, visual comparisons, ablation study graphs. Emphasize novelty: RGBD-aware MoE for damage-specific restoration with explicit routing visualization.[^1]

### Critical Implementation Notes

**Depth Integration Strategy:** Concatenate depth as 4th channel at input level, not as separate branch. Modify only first conv layer of U-Net (3→4 channels). Depth helps spatial localization of damage—scratches vs global blur. Validate depth contribution by training RGB-only baseline and comparing.[^1]

**MoE Routing:** Rule-based routing is sufficient if classifier achieves 95%+ accuracy. Learnable router adds complexity without guaranteed gain. Only implement learnable router if you have time after validating rule-based system.[^14][^13][^1]

**Dataset Priority:** Focus on NYU Depth synthetic damage first—gives you 10,000 RGBD pairs quickly. Use real datasets (Old Photos, artworks) only for validation and fine-tuning. Don't waste time manually collecting data.[^1]

**Training Efficiency:** Train all three experts in parallel on separate GPUs if available. Each expert is independent—no sequential dependency. Classifier can be trained simultaneously. Total training time: 2-3 days on single RTX 3090.[^12]

**Failure Case Handling:** When MiDaS depth estimation is poor (transparent objects, mirrors), system degrades to RGB-only. Add confidence threshold: if depth map has low variance, ignore depth channel. Make system robust to depth failures.[^4][^6]
<span style="display:none">[^17][^18][^19][^20][^21][^22]</span>

<div align="center">⁂</div>

[^1]: Damage-Aware-Image-Restoration-A-Deep-Learning-Analysis-3.pdf

[^2]: https://www.rose-hulman.edu/class/csse/csse461/projects/3_depth/dataloader_hint.html

[^3]: https://stackoverflow.com/questions/50674602/loadind-nyu-depth-v2-dataset-in-python

[^4]: https://pytorch.org/hub/intelisl_midas_v2/

[^5]: https://www.lightly.ai/blog/monocular-depth-estimation

[^6]: https://www.marktechpost.com/2025/03/27/a-code-implementation-of-monocular-depth-estimation-using-intel-midas-open-source-model-on-google-colab-with-pytorch-and-opencv/

[^7]: https://www.reddit.com/r/LocalLLaMA/comments/1bhrsi3/sparse_mixture_of_experts_language_model_from/

[^8]: https://github.com/milesial/Pytorch-UNet

[^9]: https://bhimraj.com.np/blog/pytorch-unet-image-segmentation-implementation

[^10]: https://amaarora.github.io/posts/2020-09-13-unet.html

[^11]: https://pytorch.org/hub/mateuszbuda_brain-segmentation-pytorch_unet/

[^12]: https://www.youtube.com/watch?v=phXUzFt7hrs

[^13]: https://arxiv.org/html/2506.16419v1

[^14]: https://aclanthology.org/2024.acl-long.696.pdf

[^15]: https://www.gradio.app/main/guides/create-immersive-demo

[^16]: https://www.gradio.app/guides/deploying-gradio-with-modal

[^17]: https://github.com/OniroAI/MonoDepth-PyTorch

[^18]: https://www.youtube.com/watch?v=xf2QgioY370

[^19]: https://github.com/jannemus/BS3D

[^20]: https://pypi.org/project/monodepth2/

[^21]: https://arxiv.org/abs/2301.01057

[^22]: https://cameronrwolfe.substack.com/p/nano-moe


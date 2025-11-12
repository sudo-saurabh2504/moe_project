"""
Gradio Demo for Damage-Aware Image Restoration with MoE
"""

import gradio as gr
import torch
import numpy as np
import cv2
from pathlib import Path
import yaml
from PIL import Image

from models.damage_classifier import DamageClassifier
from models.router import MoERouter
from models.rgbd_unet import RGBDUNet
from models.moe_system import DamageAwareMoE
from utils.depth_estimator import MiDaSDepthEstimator
from utils.metrics import compute_psnr, compute_ssim


class RestorationDemo:
    """Gradio demo for image restoration"""
    
    def __init__(self, config_path='config.yaml'):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load models
        self.load_models()
        
        # Initialize depth estimator
        print("Loading depth estimator...")
        self.depth_estimator = MiDaSDepthEstimator(device=self.device)
        
        print("Demo initialized successfully!")
    
    def load_models(self):
        """Load all models"""
        checkpoint_dir = Path(self.config['logging']['checkpoint_dir'])
        
        # Classifier
        print("Loading damage classifier...")
        self.classifier = DamageClassifier(num_classes=3)
        try:
            checkpoint = torch.load(
                checkpoint_dir / 'damage_classifier_best.pth',
                map_location=self.device
            )
            self.classifier.load_state_dict(checkpoint['model_state_dict'])
        except FileNotFoundError:
            print("Warning: Classifier checkpoint not found, using random weights")
        self.classifier = self.classifier.to(self.device).eval()
        
        # Router
        print("Loading router...")
        routing_mode = self.config['inference'].get('routing_mode', 'rule_based')
        self.router = MoERouter(
            feature_dim=512,
            num_experts=3,
            mode=routing_mode
        ).to(self.device)
        
        # Experts
        print("Loading expert models...")
        self.experts = {}
        for damage_type, expert_name in zip(['blur', 'noise', 'scratch'], 
                                              ['deblur', 'denoise', 'scratch']):
            expert = RGBDUNet(n_channels=4, n_classes=3)
            try:
                checkpoint = torch.load(
                    checkpoint_dir / f'{damage_type}_expert_best.pth',
                    map_location=self.device
                )
                expert.load_state_dict(checkpoint['model_state_dict'])
            except FileNotFoundError:
                print(f"Warning: {damage_type} expert checkpoint not found, using random weights")
            self.experts[expert_name] = expert.to(self.device).eval()
        
        # Create MoE system
        print("Creating MoE system...")
        self.moe_system = DamageAwareMoE(
            classifier=self.classifier,
            router=self.router,
            experts=self.experts,
            routing_mode='top1',
            expert_names=['deblur', 'denoise', 'scratch']
        ).to(self.device)
    
    def preprocess_image(self, image):
        """Preprocess input image"""
        # Convert to RGB if needed
        if isinstance(image, np.ndarray):
            if image.shape[2] == 4:  # RGBA
                image = image[:, :, :3]
            pil_image = Image.fromarray(image.astype(np.uint8))
        else:
            pil_image = image.convert('RGB')
        
        # Resize to target size
        target_size = self.config['data']['image_size']
        pil_image = pil_image.resize((target_size, target_size), Image.BICUBIC)
        
        # Convert to numpy
        image_np = np.array(pil_image)
        
        return image_np
    
    def postprocess_image(self, tensor):
        """Convert tensor to displayable image"""
        if tensor.ndim == 4:
            tensor = tensor[0]
        
        # Denormalize from [-1, 1] to [0, 255]
        image = tensor.permute(1, 2, 0).cpu().numpy()
        image = (image + 1) * 127.5
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def visualize_depth(self, depth_tensor):
        """Visualize depth map"""
        depth = depth_tensor.squeeze().cpu().numpy()
        
        # Normalize to [0, 255]
        depth = ((depth - depth.min()) / (depth.max() - depth.min() + 1e-8) * 255).astype(np.uint8)
        
        # Apply colormap
        depth_colored = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
        depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
        
        return depth_colored
    
    def restore_image(self, input_image, show_depth=True):
        """
        Restore damaged image
        
        Args:
            input_image: Input image (PIL or numpy)
            show_depth: Whether to show depth map
            
        Returns:
            restored_image, depth_map, info_dict
        """
        if input_image is None:
            return None, None, "Please upload an image"
        
        # Preprocess
        image_np = self.preprocess_image(input_image)
        
        # Estimate depth
        with torch.no_grad():
            depth_map = self.depth_estimator.estimate_depth(image_np, normalize=True)
        
        # Create RGBD input
        rgb_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        rgb_tensor = (rgb_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
        
        depth_tensor = torch.from_numpy(depth_map).unsqueeze(0).float()
        
        rgbd_input = torch.cat([rgb_tensor, depth_tensor], dim=0).unsqueeze(0)  # [1, 4, H, W]
        rgbd_input = rgbd_input.to(self.device)
        
        # Run MoE system
        with torch.no_grad():
            results = self.moe_system(rgbd_input, return_details=True)
        
        # Get results
        restored = results['restored']
        damage_pred = results['damage_pred'][0].item()
        routing_decision = results['routing_decision'][0].item()
        routing_weights = results['routing_weights'][0].cpu().numpy()
        
        # Convert to displayable images
        restored_image = self.postprocess_image(restored)
        
        depth_vis = None
        if show_depth:
            depth_vis = self.visualize_depth(depth_tensor)
        
        # Create info string
        damage_types = ['Blur', 'Noise', 'Scratch']
        expert_names = ['Deblur', 'Denoise', 'Scratch Removal']
        
        info = f"""
### Detection Results
- **Detected Damage Type**: {damage_types[damage_pred]}
- **Selected Expert**: {expert_names[routing_decision]}

### Routing Confidence
- Deblur Expert: {routing_weights[0]:.2%}
- Denoise Expert: {routing_weights[1]:.2%}
- Scratch Expert: {routing_weights[2]:.2%}

### System Info
- Device: {self.device}
- Depth Estimation: MiDaS DPT_Large
- Routing Mode: {self.config['inference'].get('routing_mode', 'rule_based')}
"""
        
        return restored_image, depth_vis, info
    
    def restore_with_expert(self, input_image, expert_choice):
        """Restore using specific expert"""
        if input_image is None:
            return None, "Please upload an image"
        
        # Preprocess
        image_np = self.preprocess_image(input_image)
        
        # Estimate depth
        with torch.no_grad():
            depth_map = self.depth_estimator.estimate_depth(image_np, normalize=True)
        
        # Create RGBD input
        rgb_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        rgb_tensor = (rgb_tensor - 0.5) / 0.5
        
        depth_tensor = torch.from_numpy(depth_map).unsqueeze(0).float()
        rgbd_input = torch.cat([rgb_tensor, depth_tensor], dim=0).unsqueeze(0)
        rgbd_input = rgbd_input.to(self.device)
        
        # Run specific expert
        expert_map = {
            'Deblur': 'deblur',
            'Denoise': 'denoise',
            'Scratch Removal': 'scratch'
        }
        
        with torch.no_grad():
            restored = self.moe_system.restore_with_specific_expert(
                rgbd_input, expert_map[expert_choice]
            )
        
        restored_image = self.postprocess_image(restored)
        
        info = f"Restored using {expert_choice} expert"
        
        return restored_image, info


def create_demo():
    """Create Gradio interface"""
    
    # Initialize demo
    demo_system = RestorationDemo()
    
    # Custom CSS
    css = """
    #title {
        text-align: center;
        font-size: 3em;
        font-weight: bold;
        margin-bottom: 10px;
    }
    #subtitle {
        text-align: center;
        font-size: 1.2em;
        margin-bottom: 30px;
    }
    """
    
    with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎨 Damage-Aware Image Restoration", elem_id="title")
        gr.Markdown(
            "### RGBD-Based Mixture of Experts for Intelligent Image Repair",
            elem_id="subtitle"
        )
        
        with gr.Tabs():
            # Main restoration tab
            with gr.Tab("🔧 Auto Restoration"):
                gr.Markdown("""
                Upload a damaged image and let the AI automatically detect the damage type 
                and route it to the appropriate expert for restoration.
                """)
                
                with gr.Row():
                    with gr.Column():
                        input_image = gr.Image(
                            label="Upload Damaged Image",
                            type="numpy"
                        )
                        
                        restore_btn = gr.Button("Restore Image", variant="primary", size="lg")
                        
                        show_depth_checkbox = gr.Checkbox(
                            label="Show Depth Map",
                            value=True
                        )
                    
                    with gr.Column():
                        output_image = gr.Image(label="Restored Image")
                        depth_image = gr.Image(label="Depth Map", visible=True)
                        info_box = gr.Markdown(label="Detection Info")
                
                restore_btn.click(
                    fn=demo_system.restore_image,
                    inputs=[input_image, show_depth_checkbox],
                    outputs=[output_image, depth_image, info_box]
                )
            
            # Expert selection tab
            with gr.Tab("🎯 Manual Expert Selection"):
                gr.Markdown("""
                Choose a specific expert to apply to your image. 
                Useful for comparison or when you know the damage type.
                """)
                
                with gr.Row():
                    with gr.Column():
                        input_image_manual = gr.Image(
                            label="Upload Image",
                            type="numpy"
                        )
                        
                        expert_choice = gr.Radio(
                            choices=['Deblur', 'Denoise', 'Scratch Removal'],
                            label="Select Expert",
                            value='Deblur'
                        )
                        
                        restore_manual_btn = gr.Button(
                            "Apply Expert",
                            variant="primary",
                            size="lg"
                        )
                    
                    with gr.Column():
                        output_image_manual = gr.Image(label="Restored Image")
                        info_manual = gr.Markdown()
                
                restore_manual_btn.click(
                    fn=demo_system.restore_with_expert,
                    inputs=[input_image_manual, expert_choice],
                    outputs=[output_image_manual, info_manual]
                )
            
            # About tab
            with gr.Tab("ℹ️ About"):
                gr.Markdown("""
                ## How It Works
                
                This system uses a **Mixture of Experts (MoE)** architecture with **RGBD processing** 
                for intelligent image restoration:
                
                ### 1. Depth Estimation
                - Uses **MiDaS DPT_Large** to estimate depth from the input image
                - Depth provides spatial context for damage localization
                
                ### 2. Damage Classification
                - **ResNet18-based** classifier detects damage type
                - Trained on synthetic damage: blur, noise, scratches
                - Operates on 4-channel RGBD input
                
                ### 3. Expert Routing
                - Router selects the most appropriate expert
                - Three specialized experts:
                  - **Deblur Expert**: Removes Gaussian and motion blur
                  - **Denoise Expert**: Removes Gaussian noise
                  - **Scratch Expert**: Removes line artifacts
                
                ### 4. Restoration
                - Selected expert processes RGBD input
                - **U-Net architecture** modified for 4-channel input
                - Residual connection for stable restoration
                
                ## Key Features
                
                - ✅ Automatic damage detection and routing
                - ✅ Depth-aware processing for better localization
                - ✅ Specialized experts for each damage type
                - ✅ Real-time inference on GPU
                - ✅ Modular architecture for easy extension
                
                ## Architecture
                
                ```
                Input RGB → MiDaS → Depth Map
                                ↓
                        RGBD (4 channels)
                                ↓
                    Damage Classifier
                                ↓
                        MoE Router
                            ↙   ↓   ↘
                    Deblur  Denoise  Scratch
                    Expert  Expert   Expert
                            ↓
                        Restored RGB
                ```
                
                ## Implementation Details
                
                - **Framework**: PyTorch
                - **Depth Model**: Intel MiDaS (DPT_Large)
                - **Expert Backbone**: U-Net with 4-channel input
                - **Training**: Synthetic damage on NYU Depth V2
                - **Routing**: Rule-based or learnable MLP
                
                ## Performance
                
                Expected metrics (on synthetic test set):
                - Deblur: **PSNR > 30 dB**
                - Denoise: **PSNR > 38 dB**
                - Scratch: **PSNR > 26 dB**
                - Classifier: **Accuracy > 95%**
                
                ## Citation
                
                This implementation is based on the task plan for damage-aware image restoration 
                with depth integration and mixture of experts architecture.
                
                ---
                
                Built with ❤️ using PyTorch and Gradio
                """)
        
        # Example images section
        gr.Markdown("## 📸 Try These Examples")
        gr.Examples(
            examples=[
                # Add example image paths here
                # ["examples/blurred.jpg"],
                # ["examples/noisy.jpg"],
                # ["examples/scratched.jpg"],
            ],
            inputs=input_image,
            label="Example Damaged Images"
        )
    
    return demo


if __name__ == "__main__":
    # Create and launch demo
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


"""
Download required datasets
"""

import os
import argparse
from pathlib import Path
import subprocess


def download_nyu_depth():
    """Download NYU Depth V2 dataset from HuggingFace"""
    print("Downloading NYU Depth V2 dataset...")
    print("Note: This requires huggingface-cli to be installed")
    print("Run: pip install huggingface-hub")
    
    # Using huggingface datasets library
    try:
        from datasets import load_dataset
        
        print("Loading dataset from HuggingFace...")
        dataset = load_dataset("tanganke/nyuv2")
        
        # Save to local directory
        output_dir = Path("data/nyu_depth")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving dataset to {output_dir}...")
        dataset.save_to_disk(str(output_dir))
        
        print("NYU Depth V2 dataset downloaded successfully!")
    except Exception as e:
        print(f"Error downloading NYU Depth V2: {e}")
        print("\nAlternative: Download manually from:")
        print("  https://huggingface.co/datasets/tanganke/nyuv2")


def download_kaggle_dataset(dataset_name, output_dir):
    """Download dataset from Kaggle"""
    print(f"Downloading {dataset_name} from Kaggle...")
    print("Note: This requires kaggle CLI and API credentials")
    print("Setup: https://github.com/Kaggle/kaggle-api")
    
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        cmd = f"kaggle datasets download -d {dataset_name} -p {output_dir} --unzip"
        subprocess.run(cmd, shell=True, check=True)
        
        print(f"Dataset downloaded to {output_dir}")
    except Exception as e:
        print(f"Error downloading from Kaggle: {e}")
        print(f"\nAlternative: Download manually from:")
        print(f"  https://www.kaggle.com/datasets/{dataset_name}")


def download_div2k():
    """Download DIV2K dataset"""
    print("Downloading DIV2K dataset...")
    
    # DIV2K train set
    url = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
    output_dir = Path("data/div2k")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        import urllib.request
        import zipfile
        
        zip_path = output_dir / "DIV2K_train_HR.zip"
        
        print(f"Downloading from {url}...")
        urllib.request.urlretrieve(url, zip_path)
        
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        
        # Clean up zip file
        zip_path.unlink()
        
        print(f"DIV2K dataset downloaded to {output_dir}")
    except Exception as e:
        print(f"Error downloading DIV2K: {e}")
        print("\nAlternative: Download manually from:")
        print("  https://data.vision.ee.ethz.ch/cvl/DIV2K/")


def main(args):
    print("Dataset Download Utility")
    print("=" * 80)
    
    if args.dataset == 'all' or args.dataset == 'nyu':
        download_nyu_depth()
        print()
    
    if args.dataset == 'all' or args.dataset == 'div2k':
        download_div2k()
        print()
    
    if args.dataset == 'all' or args.dataset == 'artworks':
        download_kaggle_dataset(
            "mahimairaja/damaged-and-undamaged-artworks",
            "data/artworks"
        )
        print()
    
    print("\nDataset download complete!")
    print("\nNote: For GoPro and SIDD datasets, please download manually:")
    print("  GoPro: https://seungjunnah.github.io/Datasets/gopro.html")
    print("  SIDD: https://www.eecs.yorku.ca/~kamel/sidd/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Download datasets')
    parser.add_argument('--dataset', type=str, default='all',
                        choices=['all', 'nyu', 'div2k', 'artworks'],
                        help='Dataset to download')
    
    args = parser.parse_args()
    main(args)


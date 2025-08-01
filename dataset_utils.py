import os
import shutil
import cv2
import splitfolders
from tqdm import tqdm

def prepare_dataset(raw_dir='raw_dataset', output_dir='dataset'):
    """
    Organize raw dataset into train/val/test splits with proper validation
    
    Args:
        raw_dir (str): Path to raw dataset directory
        output_dir (str): Path to output processed dataset
    """
    try:
        # Validate input directory
        if not os.path.exists(raw_dir):
            raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")
            
        # Create output directory structure
        os.makedirs(output_dir, exist_ok=True)
        
        print("🔍 Verifying dataset structure...")
        # Check if raw dataset has the correct structure
        expected_folders = ['fractured', 'normal']
        for folder in expected_folders:
            if not os.path.exists(os.path.join(raw_dir, folder)):
                raise ValueError(f"Missing required folder: {folder} in raw dataset")

        print("🧹 Cleaning dataset...")
        clean_dataset(raw_dir)  # Remove corrupt images first

        print("✂️ Splitting dataset (70% train, 15% val, 15% test)...")
        # Split dataset with progress bar
        splitfolders.ratio(
            raw_dir,
            output=output_dir,
            seed=42,
            ratio=(0.7, 0.15, 0.15),
            group_prefix=None,
            move=False
        )
        
        # Verify the splits were created correctly
        print("✅ Dataset prepared successfully!")
        print_stats(output_dir)
        
    except Exception as e:
        print(f"❌ Error preparing dataset: {str(e)}")
        raise

def print_stats(dataset_dir):
    """Print statistics about the dataset"""
    try:
        stats = {
            'train': {'fractured': 0, 'normal': 0},
            'val': {'fractured': 0, 'normal': 0},
            'test': {'fractured': 0, 'normal': 0}
        }
        
        for split in stats.keys():
            for class_name in stats[split].keys():
                class_dir = os.path.join(dataset_dir, split, class_name)
                if os.path.exists(class_dir):
                    stats[split][class_name] = len([
                        f for f in os.listdir(class_dir) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
                    ])
        
        print("\n📊 Dataset Statistics:")
        for split, counts in stats.items():
            print(f"{split.capitalize()}:")
            print(f"  Fractured: {counts['fractured']} images")
            print(f"  Normal: {counts['normal']} images")
            print(f"  Total: {counts['fractured'] + counts['normal']} images\n")
            
        return stats
        
    except Exception as e:
        print(f"⚠️ Error generating statistics: {str(e)}")
        return None

def verify_image(filepath):
    """
    Thorough image verification with OpenCV
    
    Args:
        filepath (str): Path to image file
    Returns:
        bool: True if image is valid, False otherwise
    """
    try:
        # Check file exists
        if not os.path.exists(filepath):
            return False
            
        # Check file size
        if os.path.getsize(filepath) == 0:
            return False
            
        # Try reading with OpenCV
        img = cv2.imread(filepath)
        if img is None:
            return False
            
        # Check image dimensions
        if img.shape[0] < 10 or img.shape[1] < 10:  # Minimum 10x10 pixels
            return False
            
        return True
        
    except Exception as e:
        print(f"⚠️ Error verifying {filepath}: {str(e)}")
        return False

def clean_dataset(dataset_dir):
    """
    Remove corrupt images from dataset with progress tracking
    
    Args:
        dataset_dir (str): Path to dataset directory
    """
    try:
        print(f"🧹 Cleaning dataset at {dataset_dir}...")
        removed_count = 0
        total_files = 0
        
        # First count total files for progress bar
        for root, _, files in os.walk(dataset_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    total_files += 1
        
        # Process files with progress bar
        with tqdm(total=total_files, desc="Processing images") as pbar:
            for root, _, files in os.walk(dataset_dir):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        file_path = os.path.join(root, file)
                        if not verify_image(file_path):
                            os.remove(file_path)
                            removed_count += 1
                            print(f"\nRemoved corrupt file: {file_path}")
                        pbar.update(1)
        
        print(f"✅ Removed {removed_count} corrupt files")
        return removed_count
        
    except Exception as e:
        print(f"❌ Error cleaning dataset: {str(e)}")
        return 0

if __name__ == '__main__':
    # Example usage
    try:
        prepare_dataset()
        print("🎉 Dataset preparation complete!")
    except Exception as e:
        print(f"💥 Critical error: {str(e)}")
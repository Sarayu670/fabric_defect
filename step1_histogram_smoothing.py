import cv2
import numpy as np
import os
from glob import glob

def apply_histogram_smoothing(img):
    """Apply CLAHE histogram smoothing to image"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    smoothed = clahe.apply(img)
    return smoothed

def process_dataset(dataset_path, output_path):
    """Process all images and save smoothed versions"""
    os.makedirs(output_path, exist_ok=True)
    
    folders = ['defect free', 'hole', 'horizontal', 'lines', 'stain', 'Vertical']
    
    for folder in folders:
        input_folder = os.path.join(dataset_path, folder)
        output_folder = os.path.join(output_path, folder)
        
        if not os.path.exists(input_folder):
            continue
            
        os.makedirs(output_folder, exist_ok=True)
        
        for img_path in glob(os.path.join(input_folder, '*.*')):
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (256, 256))
                smoothed = apply_histogram_smoothing(img)
                
                filename = os.path.basename(img_path)
                output_file = os.path.join(output_folder, filename)
                cv2.imwrite(output_file, smoothed)
        
        print(f"Processed folder: {folder}")
    
    print(f"\nSmoothed images saved to: {output_path}")

if __name__ == "__main__":
    dataset_path = 'Dataset'
    output_path = 'step1_smoothed'
    process_dataset(dataset_path, output_path)

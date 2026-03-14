import cv2
import numpy as np
import os
from glob import glob
import pickle

def extract_edge_features(img):
    """Extract edge detection features using Sobel and Canny"""
    # Sobel edge detection
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    
    # Canny edge detection
    canny = cv2.Canny(img, 50, 150)
    
    # Edge statistics
    edge_features = [
        magnitude.mean(), magnitude.std(), magnitude.max(),
        canny.mean(), canny.std(), np.count_nonzero(canny)
    ]
    return np.array(edge_features)

def process_dataset(input_path, output_file):
    """Extract edge features from all images"""
    features = []
    labels = []
    filenames = []
    
    folders = ['defect free', 'hole', 'horizontal', 'lines', 'stain', 'Vertical']
    
    for folder in folders:
        folder_path = os.path.join(input_path, folder)
        if not os.path.exists(folder_path):
            continue
        
        label = 0 if folder == 'defect free' else 1
        
        for img_path in glob(os.path.join(folder_path, '*.*')):
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                edges = extract_edge_features(img)
                features.append(edges)
                labels.append(label)
                filenames.append(img_path)
        
        print(f"Extracted edge features from: {folder}")
    
    features = np.array(features)
    labels = np.array(labels)
    
    # Save features
    data = {
        'features': features,
        'labels': labels,
        'filenames': filenames
    }
    
    with open(output_file, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"\nEdge features saved to: {output_file}")
    print(f"Feature shape: {features.shape}")
    print(f"Normal: {np.sum(labels==0)}, Defective: {np.sum(labels==1)}")

if __name__ == "__main__":
    input_path = 'step1_smoothed'
    output_file = 'step3_edge_features.pkl'
    process_dataset(input_path, output_file)

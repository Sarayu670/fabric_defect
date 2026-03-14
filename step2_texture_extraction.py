import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import os
from glob import glob
import pickle

def extract_texture_features(img):
    """Extract LBP and GLCM texture features"""
    # LBP features
    lbp = local_binary_pattern(img, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=59, range=(0, 59))
    lbp_hist = lbp_hist.astype(float) / lbp_hist.sum()
    
    # GLCM features
    glcm = graycomatrix(img, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                       levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast').ravel()
    dissimilarity = graycoprops(glcm, 'dissimilarity').ravel()
    homogeneity = graycoprops(glcm, 'homogeneity').ravel()
    energy = graycoprops(glcm, 'energy').ravel()
    correlation = graycoprops(glcm, 'correlation').ravel()
    
    texture_features = np.concatenate([lbp_hist, contrast, dissimilarity, 
                                      homogeneity, energy, correlation])
    return texture_features

def process_dataset(input_path, output_file):
    """Extract texture features from all images"""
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
                texture = extract_texture_features(img)
                features.append(texture)
                labels.append(label)
                filenames.append(img_path)
        
        print(f"Extracted features from: {folder}")
    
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
    
    print(f"\nTexture features saved to: {output_file}")
    print(f"Feature shape: {features.shape}")
    print(f"Normal: {np.sum(labels==0)}, Defective: {np.sum(labels==1)}")

if __name__ == "__main__":
    input_path = 'step1_smoothed'
    output_file = 'step2_texture_features.pkl'
    process_dataset(input_path, output_file)

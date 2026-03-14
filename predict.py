import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import pickle
import sys

class FabricDefectPredictor:
    def __init__(self, model_file='step5_svm_model.pkl'):
        """Load trained model and preprocessing components"""
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        
        self.svm = model_data['svm']
        self.scaler = model_data['scaler']
        self.pca = model_data['pca']
        print("Model loaded successfully!")
    
    def histogram_smoothing(self, img):
        """Apply CLAHE histogram smoothing"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return clahe.apply(img)
    
    def extract_texture_features(self, img):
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
        
        return np.concatenate([lbp_hist, contrast, dissimilarity, 
                              homogeneity, energy, correlation])
    
    def extract_edge_features(self, img):
        """Extract edge detection features"""
        # Sobel edge detection
        sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        # Canny edge detection
        canny = cv2.Canny(img, 50, 150)
        
        # Edge statistics
        return np.array([
            magnitude.mean(), magnitude.std(), magnitude.max(),
            canny.mean(), canny.std(), np.count_nonzero(canny)
        ])
    
    def preprocess_image(self, img_path):
        """Complete preprocessing pipeline for a single image"""
        # Load image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Resize
        img = cv2.resize(img, (256, 256))
        
        # Step 1: Histogram smoothing
        smoothed = self.histogram_smoothing(img)
        
        # Step 2: Extract texture features
        texture = self.extract_texture_features(smoothed)
        
        # Step 3: Extract edge features
        edges = self.extract_edge_features(smoothed)
        
        # Combine features
        combined = np.concatenate([texture, edges])
        return combined.reshape(1, -1)
    
    def predict(self, img_path):
        """Predict if fabric is defective or normal"""
        # Extract features
        features = self.preprocess_image(img_path)
        
        # Step 4: Scale and apply PCA
        features_scaled = self.scaler.transform(features)
        features_pca = self.pca.transform(features_scaled)
        
        # Step 5: Predict
        prediction = self.svm.predict(features_pca)[0]
        probability = self.svm.predict_proba(features_pca)[0] if hasattr(self.svm, 'predict_proba') else None
        
        result = "DEFECTIVE" if prediction == 1 else "NORMAL"
        
        print(f"\nImage: {img_path}")
        print(f"Prediction: {result}")
        if probability is not None:
            print(f"Confidence - Normal: {probability[0]:.2%}, Defective: {probability[1]:.2%}")
        
        return prediction, result

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py Dataset/hole/image1.jpg")
        return
    
    img_path = sys.argv[1]
    
    # Load model and predict
    predictor = FabricDefectPredictor()
    prediction, result = predictor.predict(img_path)

if __name__ == "__main__":
    main()

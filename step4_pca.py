import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pickle

def apply_pca(texture_file, edge_file, output_file, variance_ratio=0.95):
    """Combine features and apply PCA"""
    # Load texture features
    with open(texture_file, 'rb') as f:
        texture_data = pickle.load(f)
    
    # Load edge features
    with open(edge_file, 'rb') as f:
        edge_data = pickle.load(f)
    
    # Combine features
    combined_features = np.concatenate([
        texture_data['features'], 
        edge_data['features']
    ], axis=1)
    
    labels = texture_data['labels']
    filenames = texture_data['filenames']
    
    print(f"Combined feature shape: {combined_features.shape}")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(combined_features)
    
    # Apply PCA
    pca = PCA(n_components=variance_ratio)
    features_pca = pca.fit_transform(features_scaled)
    
    print(f"PCA reduced to: {features_pca.shape[1]} components")
    print(f"Explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    # Save PCA features and models
    data = {
        'features': features_pca,
        'labels': labels,
        'filenames': filenames,
        'scaler': scaler,
        'pca': pca
    }
    
    with open(output_file, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"\nPCA features saved to: {output_file}")

if __name__ == "__main__":
    texture_file = 'step2_texture_features.pkl'
    edge_file = 'step3_edge_features.pkl'
    output_file = 'step4_pca_features.pkl'
    apply_pca(texture_file, edge_file, output_file)

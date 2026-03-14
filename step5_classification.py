import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle

def train_svm(input_file, model_file):
    """Train SVM classifier on PCA features"""
    # Load PCA features
    with open(input_file, 'rb') as f:
        data = pickle.load(f)
    
    X = data['features']
    y = data['labels']
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"Train - Normal: {np.sum(y_train==0)}, Defective: {np.sum(y_train==1)}")
    print(f"Test - Normal: {np.sum(y_test==0)}, Defective: {np.sum(y_test==1)}")
    
    # Train SVM with GridSearch
    print("\nTraining SVM with GridSearch...")
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01],
        'kernel': ['rbf']
    }
    
    svm = GridSearchCV(SVC(probability=True), param_grid, cv=5, n_jobs=-1, verbose=2)
    svm.fit(X_train, y_train)
    
    print(f"\nBest parameters: {svm.best_params_}")
    print(f"Best CV score: {svm.best_score_:.4f}")
    
    # Evaluate
    y_pred = svm.predict(X_test)
    
    print("\n" + "="*50)
    print("CLASSIFICATION RESULTS")
    print("="*50)
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Defective']))
    
    # Save model
    model_data = {
        'svm': svm,
        'scaler': data['scaler'],
        'pca': data['pca']
    }
    
    with open(model_file, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\nModel saved to: {model_file}")

if __name__ == "__main__":
    input_file = 'step4_pca_features.pkl'
    model_file = 'step5_svm_model.pkl'
    train_svm(input_file, model_file)

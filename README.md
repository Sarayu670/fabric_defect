# Fabric Defect Classification Pipeline

Complete implementation of fabric defect detection with 5 separate steps.

## Pipeline Steps

1. **step1_histogram_smoothing.py** - Apply CLAHE histogram smoothing
2. **step2_texture_extraction.py** - Extract LBP and GLCM texture features
3. **step3_edge_detection.py** - Extract Sobel and Canny edge features
4. **step4_pca.py** - Combine features and apply PCA dimensionality reduction
5. **step5_classification.py** - Train SVM classifier and evaluate

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Complete Pipeline
```bash
python run_pipeline.py
```

### Run Individual Steps
```bash
python step1_histogram_smoothing.py
python step2_texture_extraction.py
python step3_edge_detection.py
python step4_pca.py
python step5_classification.py
```

## Output Files

- `step1_smoothed/` - Smoothed images
- `step2_texture_features.pkl` - Texture features
- `step3_edge_features.pkl` - Edge features
- `step4_pca_features.pkl` - PCA-reduced features
- `step5_svm_model.pkl` - Trained SVM model

## Dataset Structure

```
Dataset/
├── defect free/
├── hole/
├── horizontal/
├── lines/
├── stain/
└── Vertical/
```

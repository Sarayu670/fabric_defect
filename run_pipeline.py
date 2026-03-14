import subprocess
import sys

def run_pipeline():
    """Run all steps of the fabric defect classification pipeline"""
    
    steps = [
        ("Step 1: Histogram Smoothing", "step1_histogram_smoothing.py"),
        ("Step 2: Texture Feature Extraction", "step2_texture_extraction.py"),
        ("Step 3: Edge Detection", "step3_edge_detection.py"),
        ("Step 4: PCA Dimensionality Reduction", "step4_pca.py"),
        ("Step 5: SVM Classification", "step5_classification.py")
    ]
    
    print("="*60)
    print("FABRIC DEFECT CLASSIFICATION PIPELINE")
    print("="*60)
    
    for step_name, script in steps:
        print(f"\n{'='*60}")
        print(f"Running {step_name}")
        print(f"{'='*60}\n")
        
        result = subprocess.run([sys.executable, script], capture_output=False)
        
        if result.returncode != 0:
            print(f"\nError in {step_name}. Pipeline stopped.")
            return
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    run_pipeline()

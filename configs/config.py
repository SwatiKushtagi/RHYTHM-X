from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets"

MITBIH_DIR = DATASET_DIR / "mitbih"
PTB_DIR = DATASET_DIR / "ptb"
PTBXL_DIR = DATASET_DIR / "ptbxl"

PREPROCESSING_DIR = BASE_DIR / "preprocessing"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

if __name__ == "__main__":
    print("ECG AI Project Configuration")
    print("=" * 40)
    print("Base directory:", BASE_DIR)
    print("Dataset directory:", DATASET_DIR)
    print("MIT-BIH directory:", MITBIH_DIR)
    print("PTB directory:", PTB_DIR)
    print("PTB-XL directory:", PTBXL_DIR)
    print("Models directory:", MODELS_DIR)
    print("Results directory:", RESULTS_DIR)

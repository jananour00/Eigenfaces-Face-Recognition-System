from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

IMG_H, IMG_W = 112, 92          # ORL image size (rows, cols)
SEED = 42

# Open-set split: 40 people -> 32 known (gallery) + 8 unknown
N_UNKNOWN_PERSONS = 8           # 4 used to calibrate threshold, 4 used for final test
TRAIN_PER_PERSON = 6            # known people: 6 train / 2 val / 2 test images
VAL_PER_PERSON = 2

# Hyper-parameter grid
PCA_GRID = [91, 147, 235]
K_GRID = [1, 3, 5]
METRIC_GRID = ["euclidean", "cosine"]
PREPROCESSING_GRID = ["Original", "Gaussian Blur", "Histogram Equalization", "CLAHE"]

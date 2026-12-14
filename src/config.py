from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CROPS_DIR = DATA / "crops"
CROPS_CSV = DATA / "crops.csv"
CROPS_NO_CLAHE_DIR = DATA / "crops_no_clahe"
CROPS_NO_CLAHE_CSV = DATA / "crops_no_clahe.csv"
FEATURES_NPZ = DATA / "features.npz"
RESULTS = ROOT / "results"
MODEL_PATH = RESULTS / "models" / "svm.joblib"
CNN_MODEL_PATH = RESULTS / "models" / "cnn.pt"

SEED = 42
CROP_SIZE = 64

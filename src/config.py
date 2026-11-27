"""Central paths and settings. Run every script from the project root, e.g.
    python -m src.preprocessing.clean_diabetes
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

RAW_FILES = {
    "diabetes": RAW / "diabetes.csv",   # diabetes_prediction_dataset.csv
    "cardio": RAW / "cardio.csv",       # cardio_train.csv (semicolon separated)
    "obesity": RAW / "obesity.csv",     # ObesityDataSet_raw_and_data_sinthetic.csv
}

RANDOM_STATE = 42
TEST_SIZE = 0.2

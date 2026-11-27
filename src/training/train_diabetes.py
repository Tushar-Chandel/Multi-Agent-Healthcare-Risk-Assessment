"""Train the diabetes agent model -> models/diabetes.pkl"""
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from src.config import PROCESSED, RANDOM_STATE, TEST_SIZE
from src.training.train_utils import make_pipeline, evaluate_binary, save

NUMERIC = ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"]
CATEGORICAL = ["gender", "smoking_history"]
TARGET = "diabetes"


def main():
    df = pd.read_csv(PROCESSED / "diabetes.csv")
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    imbalance = (y_tr == 0).sum() / (y_tr == 1).sum()      # ~10:1 -> weight positives
    model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                          scale_pos_weight=imbalance, eval_metric="auc", random_state=RANDOM_STATE)
    pipe = make_pipeline(NUMERIC, CATEGORICAL, model).fit(X_tr, y_tr)
    metrics = evaluate_binary(pipe, X_te, y_te)
    save(pipe, "diabetes", NUMERIC + CATEGORICAL, metrics)


if __name__ == "__main__":
    main()

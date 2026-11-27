"""Train the CVD agent model -> models/cvd.pkl"""
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from src.config import PROCESSED, RANDOM_STATE, TEST_SIZE
from src.training.train_utils import make_pipeline, evaluate_binary, save

# cholesterol / gluc are levels: 1 normal, 2 above normal, 3 well above normal
NUMERIC = ["age", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
CATEGORICAL = ["gender"]
TARGET = "cardio"


def main():
    df = pd.read_csv(PROCESSED / "cardio.csv")
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                          eval_metric="auc", random_state=RANDOM_STATE)
    pipe = make_pipeline(NUMERIC, CATEGORICAL, model).fit(X_tr, y_tr)
    metrics = evaluate_binary(pipe, X_te, y_te)
    save(pipe, "cvd", NUMERIC + CATEGORICAL, metrics)


if __name__ == "__main__":
    main()

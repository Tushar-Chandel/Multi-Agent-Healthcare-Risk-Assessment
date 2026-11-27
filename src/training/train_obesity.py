"""Train the obesity agent model (lifestyle features only) -> models/obesity.pkl

Height/Weight are excluded on purpose: the label is computed from BMI, so
including them gives ~98% accuracy without learning anything about lifestyle.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from src.config import PROCESSED, RANDOM_STATE, TEST_SIZE
from src.training.train_utils import make_pipeline, evaluate_multiclass, save

NUMERIC = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CATEGORICAL = ["Gender", "family_history_with_overweight", "FAVC", "CAEC",
               "SMOKE", "SCC", "CALC", "MTRANS"]
TARGET = "NObeyesdad"
# ordered from lowest to highest weight category
ORDER = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II",
         "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III"]


def main():
    df = pd.read_csv(PROCESSED / "obesity.csv")
    enc = LabelEncoder().fit(ORDER)
    enc.classes_ = pd.Index(ORDER).to_numpy()            # keep the natural order
    X, y = df[NUMERIC + CATEGORICAL], enc.transform(df[TARGET])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    model = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                          objective="multi:softprob", random_state=RANDOM_STATE)
    pipe = make_pipeline(NUMERIC, CATEGORICAL, model).fit(X_tr, y_tr)
    metrics = evaluate_multiclass(pipe, X_te, y_te, ORDER)
    save(pipe, "obesity", NUMERIC + CATEGORICAL, metrics, extra={"classes": ORDER})


if __name__ == "__main__":
    main()

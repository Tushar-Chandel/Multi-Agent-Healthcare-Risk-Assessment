"""Clean diabetes_prediction_dataset.csv -> data/processed/diabetes.csv"""
import pandas as pd
from src.config import RAW_FILES, PROCESSED


def clean() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILES["diabetes"])
    n0 = len(df)
    df = df.drop_duplicates()
    df = df[df["gender"].isin(["Male", "Female"])]      # drop 18 'Other' rows
    df = df[df["age"] >= 18]                            # adult tool only
    # 'No Info' stays as its own smoking category; merge near-duplicate labels
    df["smoking_history"] = df["smoking_history"].replace({"not current": "former", "ever": "former"})
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "diabetes.csv", index=False)
    print(f"diabetes: {n0} -> {len(df)} rows | positive rate {df['diabetes'].mean():.3f}")
    return df


if __name__ == "__main__":
    clean()

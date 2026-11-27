"""Clean cardio_train.csv -> data/processed/cardio.csv"""
import pandas as pd
from src.config import RAW_FILES, PROCESSED


def clean() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILES["cardio"], sep=";")
    n0 = len(df)
    df = df.drop(columns=["id"])
    df["age"] = (df["age"] / 365.25).round(1)                 # days -> years
    df["gender"] = df["gender"].map({1: "Female", 2: "Male"})
    # remove physiologically impossible values
    df = df[df["ap_hi"].between(80, 220) & df["ap_lo"].between(40, 140) & (df["ap_lo"] < df["ap_hi"])]
    df = df[df["height"].between(130, 210) & df["weight"].between(35, 200)]
    df["bmi"] = (df["weight"] / (df["height"] / 100) ** 2).round(2)
    df = df.drop_duplicates()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "cardio.csv", index=False)
    print(f"cardio: {n0} -> {len(df)} rows | positive rate {df['cardio'].mean():.3f}")
    return df


if __name__ == "__main__":
    clean()

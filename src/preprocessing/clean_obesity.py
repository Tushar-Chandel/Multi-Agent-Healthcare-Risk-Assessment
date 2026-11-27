"""Clean ObesityDataSet_raw_and_data_sinthetic.csv -> data/processed/obesity.csv

Note: Height and Weight are kept in the file but NOT used for training,
because the label is derived from BMI (a model using them just recomputes BMI).
"""
import pandas as pd
from src.config import RAW_FILES, PROCESSED


def clean() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILES["obesity"])
    n0 = len(df)
    df = df.drop_duplicates()
    # SMOTE-generated rows have fractional values for ordinal answers -> round them
    for col in ["FCVC", "NCP", "CH2O", "FAF", "TUE"]:
        df[col] = df[col].round().astype(int)
    df["Age"] = df["Age"].round().astype(int)
    df["CALC"] = df["CALC"].replace({"Always": "Frequently"})  # only 1 'Always' row
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "obesity.csv", index=False)
    print(f"obesity: {n0} -> {len(df)} rows | classes: {df['NObeyesdad'].nunique()}")
    return df


if __name__ == "__main__":
    clean()

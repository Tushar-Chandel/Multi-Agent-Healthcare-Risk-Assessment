"""Prediction tools the agent calls. Each loads a trained pipeline from models/."""
import json
from functools import lru_cache
import joblib
import pandas as pd
from src.config import MODELS
from src import schema


@lru_cache
def _load(name):
    meta = json.loads((MODELS / f"{name}_meta.json").read_text())
    return joblib.load(MODELS / f"{name}.pkl"), meta


def _band(p):
    return "low" if p < 0.3 else ("moderate" if p < 0.6 else "high")


def predict_diabetes(profile: schema.HealthProfile) -> dict:
    pipe, meta = _load("diabetes")
    X = pd.DataFrame([schema.to_diabetes_features(profile)])[meta["features"]]
    p = float(pipe.predict_proba(X)[0, 1])
    return {"disease": "diabetes", "risk": round(p, 3), "level": _band(p),
            "hba1c_provided": profile.hba1c is not None}


def predict_cvd(profile: schema.HealthProfile) -> dict:
    pipe, meta = _load("cvd")
    X = pd.DataFrame([schema.to_cvd_features(profile)])[meta["features"]]
    p = float(pipe.predict_proba(X)[0, 1])
    return {"disease": "cardiovascular disease", "risk": round(p, 3), "level": _band(p)}


def predict_obesity(profile: schema.HealthProfile) -> dict:
    pipe, meta = _load("obesity")
    X = pd.DataFrame([schema.to_obesity_features(profile)])[meta["features"]]
    probs = pipe.predict_proba(X)[0]
    classes = meta["classes"]
    obese_risk = float(sum(probs[i] for i, c in enumerate(classes) if c.startswith("Obesity")))
    return {"disease": "obesity", "lifestyle_predicted_category": classes[int(probs.argmax())],
            "risk": round(obese_risk, 3), "level": _band(obese_risk),
            "current_bmi": profile.bmi}


TOOLS = {"predict_diabetes": predict_diabetes, "predict_cvd": predict_cvd,
         "predict_obesity": predict_obesity}


if __name__ == "__main__":
    for name, fn in TOOLS.items():
        print(name, fn(schema.SAMPLE_PROFILE))

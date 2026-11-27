"""The single user health profile, and how it maps onto each model's inputs."""
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class HealthProfile:
    # basics
    age: int
    gender: str                       # "Male" | "Female"
    height_cm: float
    weight_kg: float
    # clinical
    systolic_bp: int
    diastolic_bp: int
    glucose_mg_dl: float              # blood glucose
    cholesterol_mg_dl: float
    hba1c: Optional[float] = None     # optional lab value (%)
    has_hypertension: bool = False    # diagnosed
    has_heart_disease: bool = False   # diagnosed
    # lifestyle
    smoking: str = "never"            # "never" | "former" | "current"
    alcohol: str = "no"               # "no" | "Sometimes" | "Frequently"
    physical_activity: int = 1        # 0 none, 1 = 1-2 days/wk, 2 = 2-4 days, 3 = 4-5 days
    family_history_overweight: bool = False
    frequent_high_calorie_food: bool = False
    vegetables_frequency: int = 2     # 1 never, 2 sometimes, 3 always
    main_meals_per_day: int = 3       # 1-4
    snacking: str = "Sometimes"       # "no" | "Sometimes" | "Frequently" | "Always"
    water_intake: int = 2             # 1 <1L, 2 1-2L, 3 >2L
    monitors_calories: bool = False
    screen_time: int = 1              # 0 = 0-2h, 1 = 3-5h, 2 = >5h
    transport: str = "Public_Transportation"  # | Automobile | Walking | Motorbike | Bike

    @property
    def bmi(self) -> float:
        return round(self.weight_kg / (self.height_cm / 100) ** 2, 2)

    def to_dict(self):
        return {**asdict(self), "bmi": self.bmi}


def _level(value, normal_max, high_min):
    """Convert a lab value into the cardio dataset's 1/2/3 level."""
    return 1 if value < normal_max else (2 if value < high_min else 3)


def to_diabetes_features(p: HealthProfile) -> dict:
    return {
        "age": p.age, "hypertension": int(p.has_hypertension), "heart_disease": int(p.has_heart_disease),
        "bmi": p.bmi,
        "HbA1c_level": p.hba1c if p.hba1c is not None else 5.5,   # population-typical default
        "blood_glucose_level": p.glucose_mg_dl,
        "gender": p.gender, "smoking_history": p.smoking,
    }


def to_cvd_features(p: HealthProfile) -> dict:
    return {
        "age": p.age, "bmi": p.bmi, "ap_hi": p.systolic_bp, "ap_lo": p.diastolic_bp,
        "cholesterol": _level(p.cholesterol_mg_dl, 200, 240),
        "gluc": _level(p.glucose_mg_dl, 100, 126),
        "smoke": int(p.smoking == "current"), "alco": int(p.alcohol != "no"),
        "active": int(p.physical_activity >= 1), "gender": p.gender,
    }


def to_obesity_features(p: HealthProfile) -> dict:
    yn = lambda b: "yes" if b else "no"
    return {
        "Age": p.age, "FCVC": p.vegetables_frequency, "NCP": p.main_meals_per_day,
        "CH2O": p.water_intake, "FAF": p.physical_activity, "TUE": p.screen_time,
        "Gender": p.gender, "family_history_with_overweight": yn(p.family_history_overweight),
        "FAVC": yn(p.frequent_high_calorie_food), "CAEC": p.snacking,
        "SMOKE": yn(p.smoking == "current"), "SCC": yn(p.monitors_calories),
        "CALC": p.alcohol, "MTRANS": p.transport,
    }


SAMPLE_PROFILE = HealthProfile(
    age=45, gender="Male", height_cm=172, weight_kg=88,
    systolic_bp=138, diastolic_bp=88, glucose_mg_dl=118, cholesterol_mg_dl=220,
    smoking="former", alcohol="Sometimes", physical_activity=1,
    family_history_overweight=True, frequent_high_calorie_food=True, screen_time=2,
    transport="Automobile",
)

"""Medical report PDF -> HealthProfile.

Two extraction methods:
  * "llm"   : OpenAI reads the report text and returns JSON (handles any layout)
  * "rules" : keyword/regex fallback (works offline, for the sample report format)
Both outputs pass through the same normalisation + validation step.
"""
import json
import os
import re
from pypdf import PdfReader
from src.schema import HealthProfile

# field -> (type, allowed range or values)  -- used for validation
FIELDS = {
    "age": (int, (18, 100)), "gender": (str, ["Male", "Female"]),
    "height_cm": (float, (120, 220)), "weight_kg": (float, (30, 250)),
    "systolic_bp": (int, (70, 250)), "diastolic_bp": (int, (40, 150)),
    "glucose_mg_dl": (float, (40, 600)), "cholesterol_mg_dl": (float, (80, 500)),
    "hba1c": (float, (3.0, 15.0)),
    "has_hypertension": (bool, None), "has_heart_disease": (bool, None),
    "family_history_overweight": (bool, None),
    "smoking": (str, ["never", "former", "current"]),
    "alcohol": (str, ["no", "Sometimes", "Frequently"]),
    "physical_activity": (int, (0, 3)),
    "frequent_high_calorie_food": (bool, None),
    "vegetables_frequency": (int, (1, 3)), "main_meals_per_day": (int, (1, 4)),
    "snacking": (str, ["no", "Sometimes", "Frequently", "Always"]),
    "water_intake": (int, (1, 3)), "monitors_calories": (bool, None),
    "screen_time": (int, (0, 2)),
    "transport": (str, ["Public_Transportation", "Automobile", "Walking", "Motorbike", "Bike"]),
}
REQUIRED = ["age", "gender", "height_cm", "weight_kg", "systolic_bp", "diastolic_bp",
            "glucose_mg_dl", "cholesterol_mg_dl"]


# ---------------------------------------------------------------- 1. read PDF
def read_pdf_text(path) -> str:
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise ValueError("No text found in PDF (scanned image?). OCR / vision model needed.")
    return text


# ---------------------------------------------------------------- 2a. LLM extraction
LLM_PROMPT = f"""Extract patient data from this medical report into JSON with exactly these keys:
{list(FIELDS)}
Rules:
- Use null for anything not stated in the report. NEVER guess.
- Glucose and cholesterol in mg/dL (if mmol/L: glucose x18, cholesterol x38.67).
- gender: "Male" | "Female". smoking: "never" | "former" | "current".
- alcohol: "no" | "Sometimes" | "Frequently". snacking: "no" | "Sometimes" | "Frequently" | "Always".
- physical_activity: 0 none, 1 = 1-2 days/week, 2 = 2-4 days, 3 = 4-5+ days.
- vegetables_frequency: 1 never, 2 sometimes, 3 always. water_intake: 1 (<1 L), 2 (1-2 L), 3 (>2 L).
- screen_time: 0 (0-2 h), 1 (3-5 h), 2 (>5 h).
- transport: Public_Transportation | Automobile | Walking | Motorbike | Bike.
- booleans true/false. Return JSON only."""


def extract_with_llm(text: str) -> dict:
    from openai import OpenAI
    client = OpenAI()
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        response_format={"type": "json_object"},
        temperature=0,
        messages=[{"role": "system", "content": LLM_PROMPT},
                  {"role": "user", "content": text}],
    )
    return json.loads(resp.choices[0].message.content)


# ---------------------------------------------------------------- 2b. rule-based extraction
LABELS = {  # field -> label regex as it appears in the report
    "age": r"^age$", "gender": r"^(gender|sex)$", "height_cm": r"^height",
    "weight_kg": r"^weight", "systolic_bp": r"systolic", "diastolic_bp": r"diastolic",
    "glucose_mg_dl": r"glucose", "hba1c": r"hba1c", "cholesterol_mg_dl": r"total cholesterol",
    "has_hypertension": r"diagnosed hypertension", "has_heart_disease": r"diagnosed heart disease",
    "family_history_overweight": r"family history", "smoking": r"smok",
    "alcohol": r"alcohol", "physical_activity": r"physical activity",
    "frequent_high_calorie_food": r"high.calorie", "vegetables_frequency": r"vegetable",
    "main_meals_per_day": r"main meals", "snacking": r"snack", "water_intake": r"water",
    "monitors_calories": r"monitors? calorie", "screen_time": r"screen time", "transport": r"transport",
}


def _num(s):
    m = re.search(r"\d+(\.\d+)?", s)
    return float(m.group()) if m else None


def _yes(s):
    return s.strip().lower().startswith(("yes", "true", "y"))


def _freq(s):
    s = s.lower()
    if "always" in s: return "Always"
    if "frequent" in s: return "Frequently"
    if "sometimes" in s or "occasional" in s: return "Sometimes"
    return "no"


def _activity(s):
    s = s.lower()
    if "none" in s or s.startswith("0") or "never" in s: return 0
    if "1-2" in s: return 1
    if "2-4" in s or "3" in s: return 2
    return 3


CONVERT = {
    "age": lambda s: int(_num(s)), "height_cm": _num, "weight_kg": _num,
    "systolic_bp": lambda s: int(_num(s)), "diastolic_bp": lambda s: int(_num(s)),
    "glucose_mg_dl": _num, "hba1c": _num, "cholesterol_mg_dl": _num,
    "gender": lambda s: "Male" if s.lower().startswith("m") else "Female",
    "has_hypertension": _yes, "has_heart_disease": _yes, "family_history_overweight": _yes,
    "frequent_high_calorie_food": _yes, "monitors_calories": _yes,
    "smoking": lambda s: "current" if "current" in s.lower() else ("former" if "former" in s.lower() or "ex" in s.lower() else "never"),
    "alcohol": lambda s: {"Always": "Frequently"}.get(_freq(s), _freq(s)),
    "snacking": _freq, "physical_activity": _activity,
    "vegetables_frequency": lambda s: {"no": 1, "Sometimes": 2}.get(_freq(s), 3),
    "main_meals_per_day": lambda s: int(_num(s)),
    "water_intake": lambda s: 1 if "less" in s.lower() or "<" in s else (3 if "more" in s.lower() or ">" in s else 2),
    "screen_time": lambda s: 2 if "more than 5" in s.lower() or ">" in s else (1 if "3" in s else 0),
    "transport": lambda s: next((t for t in ["Automobile", "Walking", "Motorbike", "Bike"] if t.lower() in s.lower()
                                 or (t == "Automobile" and "car" in s.lower())), "Public_Transportation"),
}


def extract_with_rules(text: str) -> dict:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    out = {}
    for i, line in enumerate(lines[:-1]):
        for field, pat in LABELS.items():
            if field not in out and re.search(pat, line, re.I):
                same_line = re.sub(pat, "", line, flags=re.I).strip(" :()")
                value = same_line if re.search(r"\d|yes|no|male|female", same_line, re.I) else lines[i + 1]
                try:
                    out[field] = CONVERT[field](value)
                except (TypeError, ValueError):
                    pass
    return out


# ---------------------------------------------------------------- 3. validate + build profile
def validate(raw: dict):
    clean, problems = {}, []
    for field, (typ, rule) in FIELDS.items():
        v = raw.get(field)
        if v is None:
            continue
        try:
            v = typ(v) if typ is not bool else (v if isinstance(v, bool) else _yes(str(v)))
        except (TypeError, ValueError):
            problems.append(f"{field}: could not read '{v}'"); continue
        if isinstance(rule, tuple) and not (rule[0] <= v <= rule[1]):
            problems.append(f"{field}: {v} outside {rule}"); continue
        if isinstance(rule, list) and v not in rule:
            problems.append(f"{field}: '{v}' not one of {rule}"); continue
        clean[field] = v
    missing_required = [f for f in REQUIRED if f not in clean]
    missing_optional = [f for f in FIELDS if f not in clean and f not in REQUIRED]
    return clean, problems, missing_required, missing_optional


def extract_profile(pdf_path, method="auto"):
    """Returns (HealthProfile | None, info dict)."""
    text = read_pdf_text(pdf_path)
    if method == "auto":
        method = "llm" if os.getenv("OPENAI_API_KEY") else "rules"
    raw = extract_with_llm(text) if method == "llm" else extract_with_rules(text)
    clean, problems, miss_req, miss_opt = validate(raw)
    info = {"method": method, "extracted": clean, "problems": problems,
            "missing_required": miss_req, "missing_optional_defaults_used": miss_opt}
    profile = HealthProfile(**clean) if not miss_req else None
    return profile, info

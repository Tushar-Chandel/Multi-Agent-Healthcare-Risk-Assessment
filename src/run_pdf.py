"""PDF report -> extracted values -> model inputs -> ML predictions, all displayed.

Run:
  python -m src.run_pdf sample_reports/sample_lab_report.pdf            (OpenAI if key set, else rules)
  python -m src.run_pdf sample_reports/sample_lab_report.pdf --rules    (force offline extraction)
  python -m src.run_pdf sample_reports/sample_lab_report.pdf --llm      (force OpenAI extraction)
"""
import sys
from dotenv import load_dotenv
from src import schema
from src.extract import extract_profile
from src.tools import TOOLS
from src.correlation import correlate

load_dotenv()
LINE = "=" * 64


def show_table(title, data: dict):
    print(f"\n{title}\n{'-' * 64}")
    for k, v in data.items():
        print(f"  {k:<32} {v}")


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    pdf = sys.argv[1]
    method = "rules" if "--rules" in sys.argv else ("llm" if "--llm" in sys.argv else "auto")

    print(LINE + f"\nSTEP 1  EXTRACTION FROM PDF: {pdf}\n" + LINE)
    profile, info = extract_profile(pdf, method)
    print(f"  method: {info['method']}")
    show_table("Values extracted from the report", info["extracted"])
    if info["problems"]:
        show_table("Rejected values (failed validation)", {p: "" for p in info["problems"]})
    if info["missing_optional_defaults_used"]:
        print("\n  Not in report, default used:", ", ".join(info["missing_optional_defaults_used"]))
    if profile is None:
        print("\n  Cannot predict. Missing required fields:", ", ".join(info["missing_required"]))
        sys.exit(1)

    print("\n" + LINE + "\nSTEP 2  INPUT FED TO EACH ML MODEL\n" + LINE)
    print(f"  Derived BMI: {profile.bmi}")
    show_table("Diabetes model input", schema.to_diabetes_features(profile))
    show_table("CVD model input", schema.to_cvd_features(profile))
    show_table("Obesity model input", schema.to_obesity_features(profile))

    print("\n" + LINE + "\nSTEP 3  ML MODEL PREDICTIONS\n" + LINE)
    results = {name: fn(profile) for name, fn in TOOLS.items()}
    for name, r in results.items():
        extra = f"  (lifestyle category: {r['lifestyle_predicted_category']})" if "lifestyle_predicted_category" in r else ""
        print(f"  {r['disease']:<26} risk {r['risk']:.3f}   level {r['level'].upper()}{extra}")

    corr = correlate(results, profile.bmi)
    print("\n" + LINE + "\nSTEP 4  RISK CORRELATION\n" + LINE)
    print(f"  adjusted CVD risk: {corr['adjusted_cvd_risk']}   overall risk: {corr['overall_risk']}")
    for f in corr["flags"]:
        print(f"  - {f}")


if __name__ == "__main__":
    main()

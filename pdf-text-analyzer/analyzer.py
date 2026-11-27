"""PDF Medical Report Text Analyzer (standalone module).

Reads a medical report PDF, extracts the health values, validates them,
converts them into the exact inputs the 3 ML models need, displays everything
and saves it to output/<pdf name>_extracted.json.

Run:
  python analyzer.py sample_reports/sample_lab_report.pdf           (OpenAI if key in .env, else rules)
  python analyzer.py sample_reports/sample_lab_report.pdf --rules   (offline, no API key)
  python analyzer.py sample_reports/sample_lab_report.pdf --llm     (force OpenAI)
  python analyzer.py sample_reports/sample_lab_report.pdf --text    (also print raw PDF text)
"""
import json
import sys
from pathlib import Path
from dotenv import load_dotenv
import schema
from extractor import extract_profile, read_pdf_text

load_dotenv()
LINE = "=" * 64
OUT_DIR = Path(__file__).resolve().parent / "output"


def show(title, data: dict):
    print(f"\n{title}\n{'-' * 64}")
    for k, v in data.items():
        print(f"  {k:<32} {v}")


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    pdf = Path(sys.argv[1])
    method = "rules" if "--rules" in sys.argv else ("llm" if "--llm" in sys.argv else "auto")

    print(LINE + f"\nPDF TEXT ANALYZER: {pdf.name}\n" + LINE)
    if "--text" in sys.argv:
        print("\nRaw text read from PDF\n" + "-" * 64 + "\n" + read_pdf_text(pdf))

    profile, info = extract_profile(pdf, method)
    print(f"\n  extraction method: {info['method']}")
    show("STEP 1  Values extracted from the report", info["extracted"])
    if info["problems"]:
        show("Rejected values (failed validation)", {p: "" for p in info["problems"]})
    if info["missing_optional_defaults_used"]:
        print("\n  Not in report (default will be used):", ", ".join(info["missing_optional_defaults_used"]))

    result = {"file": pdf.name, **info}
    if profile is None:
        print("\n  Missing required fields:", ", ".join(info["missing_required"]))
    else:
        inputs = {"derived_bmi": profile.bmi,
                  "diabetes_model": schema.to_diabetes_features(profile),
                  "cvd_model": schema.to_cvd_features(profile),
                  "obesity_model": schema.to_obesity_features(profile)}
        print("\n" + LINE + "\nSTEP 2  Model-ready inputs (to be fed to the ML models)\n" + LINE)
        print(f"  Derived BMI: {profile.bmi}")
        show("Diabetes model input", inputs["diabetes_model"])
        show("CVD model input", inputs["cvd_model"])
        show("Obesity model input", inputs["obesity_model"])
        result["model_inputs"] = inputs

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"{pdf.stem}_extracted.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\n{LINE}\nSaved: {out}\n{LINE}")


if __name__ == "__main__":
    main()

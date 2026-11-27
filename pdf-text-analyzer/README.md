# PDF Medical Report Text Analyzer

Standalone module of the Multi-Agent Healthcare Risk Assessment project.
It reads a medical report PDF, extracts health values, validates them and converts
them into the exact inputs of the Diabetes, CVD and Obesity models.
It is **not yet connected** to the ML models: its output (JSON) is what will be fed to them.

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # optional: add OpenAI key for LLM extraction
```

## Run
```bash
python analyzer.py sample_reports/sample_lab_report.pdf --rules   # offline
python analyzer.py sample_reports/sample_lab_report.pdf --llm     # OpenAI
python analyzer.py sample_reports/sample_lab_report.pdf --text    # also show raw PDF text
```
Make a fresh sample report: `python sample_reports/make_sample_report.py`

## Files
| File | Purpose |
|---|---|
| `analyzer.py` | Main script: runs extraction and displays results |
| `extractor.py` | PDF reading, OpenAI / rule-based extraction, validation |
| `schema.py` | Health profile fields + mapping to each model's input features |
| `sample_reports/` | Synthetic sample lab report and the script that generates it |
| `output/` | Saved JSON of each analysis |

## Pipeline
PDF -> text (pypdf) -> field extraction (OpenAI JSON or rules) -> validation (ranges,
allowed values, required fields) -> HealthProfile -> model-ready inputs -> JSON

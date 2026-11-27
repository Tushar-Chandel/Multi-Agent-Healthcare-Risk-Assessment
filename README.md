# Multi-Agent Personalised Healthcare Risk Assessment

Three disease-specific ML agents (Diabetes, CVD, Obesity) + a risk-correlation agent +
an OpenAI agent that calls the models as tools and writes a personalised risk profile.

## Setup (Windows)
```bash
cd healthcare-agents
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # then put your OpenAI key in .env
```

## Add the datasets
Copy your CSVs into `data/raw/` with these names:

| File in data/raw/ | Original file |
|---|---|
| `diabetes.csv` | diabetes_prediction_dataset.csv |
| `cardio.csv` | cardio_train.csv |
| `obesity.csv` | ObesityDataSet_raw_and_data_sinthetic.csv |

## Run
```bash
python run_pipeline.py      # clean all data + train all 3 models -> models/
python -m src.tools         # test the 3 models on a sample profile (no API key needed)
python -m src.agent         # full agent run with OpenAI (needs .env)
uvicorn api.main:app --reload   # API for the frontend (later)
```
Always run commands from the project root folder.

## Structure
```
data/raw/            original CSVs (not committed)
data/processed/      cleaned CSVs (made by scripts)
models/              trained .pkl + _meta.json (features + metrics)
src/config.py        paths and settings
src/schema.py        HealthProfile (user input) + mapping to each model's features
src/preprocessing/   clean_diabetes.py, clean_cardio.py, clean_obesity.py
src/training/        train_diabetes.py, train_cvd.py, train_obesity.py, train_utils.py
src/tools.py         predict_diabetes / predict_cvd / predict_obesity (agent tools)
src/correlation.py   risk correlation agent (rule-based v1)
src/agent.py         OpenAI tool-calling agent -> final health profile
api/main.py          FastAPI endpoint
rag/                 guideline documents + FAISS index (next stage)
frontend/            React app (later)
notebooks/           EDA notebooks for the report
```

## Baseline results (test split, 80/20)
| Model | Data after cleaning | Metric |
|---|---|---|
| Diabetes (XGBoost) | 79,444 rows | ROC-AUC 0.975, recall 0.90 |
| CVD (XGBoost) | 67,873 rows | ROC-AUC 0.805, accuracy 0.74 |
| Obesity (XGBoost, lifestyle only) | 2,087 rows, 7 classes | accuracy 0.78, macro-F1 0.77 |

## Known dataset limitations (mention in report)
- **Diabetes dataset is rule-generated.** Glucose has only 18 distinct values and the label
  follows hard thresholds (glucose <= 100 or HbA1c <= 5.0 -> never diabetic; glucose >= 220
  or HbA1c >= 6.8 -> always diabetic). The high AUC comes from learning these cut-offs, and
  inputs between the sampled values (e.g. glucose 118) get step-like predictions.
  Consider replacing it with the CDC "Diabetes Health Indicators" (BRFSS) dataset.
- **Obesity dataset** is ~77% SMOTE-synthetic and mostly ages 14-30. Height/weight are
  excluded from training because the label is computed from BMI.
- **Hypertension** was dropped: the candidate dataset had no learnable signal (AUC 0.50).

## Next steps
1. EDA notebooks + SHAP explanations per model (for the report)
2. RAG agent: WHO / ICMR prevention guidelines -> FAISS
3. Synthesis prompt tuning, FastAPI, React form

## PDF report input (new)
```bash
pip install pypdf reportlab
python sample_reports/make_sample_report.py                       # creates a synthetic sample report
python -m src.run_pdf sample_reports/sample_lab_report.pdf         # OpenAI extraction if key set
python -m src.run_pdf sample_reports/sample_lab_report.pdf --rules # offline rule-based extraction
```
Shows: values extracted from the PDF -> validated -> exact input to each model -> predictions -> correlation.

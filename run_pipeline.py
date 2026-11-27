"""Clean all datasets and train all 3 models in one go.

Run:  python run_pipeline.py
"""
from src.preprocessing import clean_diabetes, clean_cardio, clean_obesity
from src.training import train_diabetes, train_cvd, train_obesity

for step in (clean_diabetes.clean, clean_cardio.clean, clean_obesity.clean):
    step()
for name, step in (("DIABETES", train_diabetes.main), ("CVD", train_cvd.main), ("OBESITY", train_obesity.main)):
    print(f"\n===== {name} =====")
    step()

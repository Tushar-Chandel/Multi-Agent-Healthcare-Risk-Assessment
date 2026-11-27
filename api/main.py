"""FastAPI endpoint for the React frontend (later stage).

Run:  uvicorn api.main:app --reload
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.schema import HealthProfile
from src.agent import run

app = FastAPI(title="Healthcare Risk Agents")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"])


@app.post("/assess")
def assess(profile: dict):
    return run(HealthProfile(**profile))

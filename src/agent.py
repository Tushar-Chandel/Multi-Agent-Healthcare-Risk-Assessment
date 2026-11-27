"""OpenAI agent: calls the 3 ML tools, runs correlation, writes the health output profile.

Run:  python -m src.agent
"""
import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from src import schema
from src.tools import TOOLS
from src.correlation import correlate

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM = """You are a preventive-health risk assistant.
1. Call ALL three prediction tools (predict_diabetes, predict_cvd, predict_obesity).
2. Use only the numbers the tools return. Never invent or change scores.
3. Write a personalised health risk profile: each risk with its level, the user's
   factors that likely drive it, how the risks relate (use the correlation flags),
   and 3-5 practical preventive steps.
4. End with: "This is a risk estimate, not a diagnosis. Please consult a doctor."
"""

# Tools take no arguments: the profile is passed by our code, so the LLM cannot alter it.
TOOL_SPECS = [
    {"type": "function", "function": {"name": n, "description": f"{n.replace('_', ' ')} for the current user profile",
                                      "parameters": {"type": "object", "properties": {}}}}
    for n in TOOLS
]


def run(profile: schema.HealthProfile) -> dict:
    client = OpenAI()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Health profile:\n" + json.dumps(profile.to_dict(), indent=2)}]
    results = {}

    for _ in range(5):  # tool-calling loop
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SPECS)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            break
        messages.append(msg)
        for call in msg.tool_calls:
            out = TOOLS[call.function.name](profile)
            results[call.function.name] = out
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(out)})
        if len(results) == len(TOOLS):
            corr = correlate(results, profile.bmi)
            results["correlation"] = corr
            messages.append({"role": "user", "content": "Correlation agent output:\n" + json.dumps(corr)})

    return {"predictions": results, "report": msg.content}


if __name__ == "__main__":
    out = run(schema.SAMPLE_PROFILE)
    print(json.dumps(out["predictions"], indent=2))
    print("\n" + out["report"])

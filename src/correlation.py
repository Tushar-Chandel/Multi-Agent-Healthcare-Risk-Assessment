"""Risk correlation agent (rule-based first version).

Adjusts individual risks using known links between conditions and returns
flags the synthesis step can explain. Refine the weights with literature
references for the report.
"""


def correlate(results: dict, bmi: float) -> dict:
    d = results["predict_diabetes"]["risk"]
    c = results["predict_cvd"]["risk"]
    o = results["predict_obesity"]["risk"]
    flags = []
    adj_c = c
    if d >= 0.5:
        adj_c = min(1.0, adj_c + 0.10)
        flags.append("High diabetes risk raises cardiovascular risk.")
    if o >= 0.5 or bmi >= 30:
        adj_c = min(1.0, adj_c + 0.05)
        flags.append("Obesity risk / BMI >= 30 contributes to both diabetes and CVD risk.")
    if d >= 0.5 and c >= 0.5 and (o >= 0.5 or bmi >= 30):
        flags.append("Metabolic-syndrome pattern: diabetes, CVD and obesity risks are all elevated.")
    overall = round(max(d, adj_c, o) * 0.6 + (d + adj_c + o) / 3 * 0.4, 3)
    return {"adjusted_cvd_risk": round(adj_c, 3), "overall_risk": overall, "flags": flags}

"""Generate a SYNTHETIC sample lab report PDF for testing extraction.

Run:  python sample_reports/make_sample_report.py
Creates sample_reports/sample_lab_report.pdf  (fictional patient, not real data)
"""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent / "sample_lab_report.pdf"
styles = getSampleStyleSheet()


def table(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
    ]))
    return t


def build():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, topMargin=40, bottomMargin=40)
    s = []
    s.append(Paragraph("<b>CityCare Diagnostics (Sample)</b>", styles["Title"]))
    s.append(Paragraph("Comprehensive Health Check-up Report &mdash; SYNTHETIC TEST DATA, NOT A REAL PATIENT",
                       styles["Normal"]))
    s.append(Spacer(1, 12))

    s.append(Paragraph("<b>Patient Details</b>", styles["Heading2"]))
    s.append(table([
        ["Field", "Value"],
        ["Patient Name", "Test Patient A"],
        ["Age", "45 Years"],
        ["Gender", "Male"],
        ["Height", "172 cm"],
        ["Weight", "88 kg"],
        ["Report Date", "20-11-2026"],
    ], [180, 300]))

    s.append(Paragraph("<b>Vitals and Laboratory Results</b>", styles["Heading2"]))
    s.append(table([
        ["Test", "Result", "Unit", "Reference Range"],
        ["Blood Pressure (Systolic)", "138", "mmHg", "< 120"],
        ["Blood Pressure (Diastolic)", "88", "mmHg", "< 80"],
        ["Fasting Blood Glucose", "118", "mg/dL", "70 - 99"],
        ["HbA1c", "5.9", "%", "< 5.7"],
        ["Total Cholesterol", "220", "mg/dL", "< 200"],
    ], [180, 80, 70, 150]))

    s.append(Paragraph("<b>Medical History</b>", styles["Heading2"]))
    s.append(table([
        ["Condition", "Status"],
        ["Diagnosed Hypertension", "No"],
        ["Diagnosed Heart Disease", "No"],
        ["Family History of Overweight", "Yes"],
    ], [240, 240]))

    s.append(Paragraph("<b>Lifestyle Questionnaire</b>", styles["Heading2"]))
    s.append(table([
        ["Question", "Answer"],
        ["Smoking Status", "Former smoker"],
        ["Alcohol Consumption", "Sometimes"],
        ["Physical Activity", "1-2 days per week"],
        ["Frequent High-Calorie Food", "Yes"],
        ["Vegetables in Meals", "Sometimes"],
        ["Main Meals per Day", "3"],
        ["Snacking Between Meals", "Frequently"],
        ["Daily Water Intake", "Less than 1 litre"],
        ["Monitors Calorie Intake", "No"],
        ["Daily Screen Time", "More than 5 hours"],
        ["Usual Transport", "Automobile"],
    ], [240, 240]))

    s.append(Spacer(1, 12))
    s.append(Paragraph("<i>This document is generated for software testing only.</i>", styles["Normal"]))
    doc.build(s)
    print(f"saved {OUT}")


if __name__ == "__main__":
    build()

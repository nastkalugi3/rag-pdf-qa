"""Regenerate sample.pdf (needs fpdf2): python sample/make_sample.py"""
from pathlib import Path

from fpdf import FPDF

TEXT = (
    "Customer Churn Project Report. The dataset contains 10000 bank customers with "
    "features such as CreditScore, Geography, Age, Balance and NumOfProducts. The target "
    "variable is Churn. After training a HistGradientBoosting model, the holdout ROC-AUC "
    "reached 0.87. The most important churn drivers were Age, NumOfProducts and Geography "
    "(Germany had the highest churn rate). The model was deployed as a FastAPI service "
    "inside a Docker container."
)

pdf = FPDF()
pdf.add_page()
pdf.set_font("Helvetica", size=12)
pdf.multi_cell(0, 8, TEXT)
pdf.output(str(Path(__file__).with_name("sample.pdf")))

"""Table 1 (median (IQR) or mean +/- SD by city, CSV and Word) and Table S6 (segmentation accuracy)."""
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import ROOT, TABLES, load

d = load()

# Table 1 rows: (variable, label, "median" for median (IQR) or "mean" for mean +/- SD, decimals)
SECTIONS = [
    ("Health Outcomes", [
        ("CHD", "CHD Prevalence (%)", "mean", 1),
        ("Stroke", "Stroke Prevalence (%)", "mean", 1),
        ("CKD", "CKD Prevalence (%)", "mean", 1),
    ]),
    ("Socioeconomic Variables", [
        ("MedIncome", "Median Household Income ($)", "median", 0),
        ("Pct_Poverty", "Below Poverty Line (%)", "median", 1),
        ("Pct_LessThanHS", "Less than High School (%)\u1d43", "median", 1),
        ("MedAge", "Median Age (years)", "mean", 1),
        ("Pct_NH_Black", "Non-Hispanic Black (%)", "median", 1),
        ("Pct_Hispanic", "Hispanic (%)", "median", 1),
        ("Pct_Male", "Male (%)", "median", 1),
        ("Pct_RenterOccupied", "Renter-Occupied Housing (%)", "median", 1),
        ("TotalPop", "Total Population (n)", "median", 0),
    ]),
    ("Built Environment (SAM3 Features)", [
        ("vegetation_pct", "Vegetation Coverage (%)", "median", 1),
        ("road_pct", "Road Coverage (%)", "mean", 1),
        ("building_pct", "Building Coverage (%)", "mean", 1),
    ]),
]
CITIES = ["Bellevue", "Brownsville", "Cleveland", "Denver", "Detroit", "Fremont", "Kansas City"]
GROUPS = [("Overall", d)] + [(c, d[d.city == c]) for c in CITIES]


def fmt(x, dec):
    return f"{x:,.{dec}f}"


def summarize(x, kind, dec):
    if kind == "mean":
        return f"{fmt(x.mean(), dec)} \u00b1 {fmt(x.std(), dec)}"
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    return f"{fmt(med, dec)} ({fmt(q1, dec)}\u2013{fmt(q3, dec)})"


rows = []
for name, g in GROUPS:
    rows.append(dict(variable="N (census tracts)", group=name, summary="count", count=len(g)))
for _, items in SECTIONS:
    for var, _, kind, _ in items:
        for name, g in GROUPS:
            x = g[var]
            rows.append(dict(variable=var, group=name, summary=kind, mean=x.mean(), sd=x.std(),
                             median=x.median(), q1=x.quantile(0.25), q3=x.quantile(0.75)))
pd.DataFrame(rows).to_csv(TABLES / "table1_baseline.csv", index=False)

# Table 1 as a Word table
NOTE = ("Values are median (IQR) for median household income, total population, all percentage socioeconomic "
        "variables, and vegetation coverage, and mean \u00b1 SD for disease prevalence, median age, road coverage, "
        "and building coverage. N (census tracts) is a count.")
FOOT_A = "\u1d43 Percent of adults aged 25 years or older without a high school diploma."

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10)
cap = doc.add_paragraph()
cap.add_run("Table 1. ").bold = True
cap.add_run("Baseline characteristics of the study population by city.")
tbl = doc.add_table(rows=0, cols=2 + len(CITIES), style="Table Grid")


def add_row(cells, bold=False):
    row = tbl.add_row().cells
    for c, text in zip(row, cells):
        c.text = text
        c.paragraphs[0].runs[0].bold = bold
    return row


add_row(["Variable", "Overall"] + CITIES, bold=True)
add_row(["N (census tracts)"] + [str(len(g)) for _, g in GROUPS])
for title, items in SECTIONS:
    row = add_row([title], bold=True)
    row[0].merge(row[-1])
    for var, label, kind, dec in items:
        add_row([label] + [summarize(g[var], kind, dec) for _, g in GROUPS])
for text in (NOTE, FOOT_A):
    doc.add_paragraph().add_run(text).font.size = Pt(9)
doc.save(TABLES / "table1_baseline.docx")

# Table S6: segmentation agreement by class (from validation/score_validation.py)
m = pd.read_csv(ROOT / "validation" / "results" / "summary_by_class.csv").set_index("class")
s6 = m.loc[["building", "road", "vegetation"],
           ["pooled_iou", "pooled_iou_lo", "pooled_iou_hi", "mean_abs_error_pct_points", "n_tiles", "zero_detection_tiles"]]
s6.loc["overall"] = [s6["pooled_iou"].mean(), float("nan"), float("nan"),
                     pd.read_csv(ROOT / "validation" / "results" / "per_tile_class.csv")["abs_error_pct_points"].mean(),
                     s6["n_tiles"].iloc[0], float("nan")]
s6.index.name = "class"
s6.to_csv(TABLES / "tableS6_segmentation_accuracy.csv")
print("wrote table1_baseline (csv, docx), tableS6_segmentation_accuracy")

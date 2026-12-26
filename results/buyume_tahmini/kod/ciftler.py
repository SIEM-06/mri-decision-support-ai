import json
import sys

sys.path.insert(0, ".")
import pandas as pd, hashlib
from collections import Counter

X = pd.ExcelFile("mu/data/MU-Glioma-Post_ClinicalData-July2025.xlsx")
D = X.parse("Data Dictionary")
C = X.parse("MU Glioma Post")
for a, b in D.values.tolist():
    if any(k in f"{a} {b}".lower() for k in ("surger", "timepoint", "mri", "hospice")):
        print("DICT", a, "|", b)


def split_of(p):
    s = int(hashlib.sha256(f"neurascan-forecast-1:{p}".encode()).hexdigest()[:8], 16) / 2**32
    return "dev" if s < 0.6 else "select" if s < 0.8 else "test"


from pathlib import Path

R = []
odd = Counter()
dc = [c for c in C.columns if "Timepoint_" in c]
ms = "Multiple surgeries"
print(
    C[ms].value_counts().to_dict(),
    "reop with progression date",
    (C[C[ms] == 1]["Number of days from Diagnosis to date of First Progression"].notna()).sum(),
)
for _, r in C.iterrows():
    p = r["Patient_ID"].strip()
    have = sorted(int(x.name.split("_")[1]) for x in Path("mu/data/MU-Glioma-Post", p).glob("Timepoint_*"))
    day = {i + 1: r[c] for i, c in enumerate(dc)}
    for i in have:
        if pd.isna(day[i]):
            odd["mask without day"] += 1
    s = [(i, float(day[i])) for i in have if not pd.isna(day[i])]
    for (i, a), (j, b) in zip(s, s[1:]):
        g = split_of(p)
        if b <= a:
            odd["order " + g] += 1
            continue
        R.append(
            (
                g,
                p,
                i,
                j,
                b - a,
                int(r[ms]),
                a < float(r["Number of days from Diagnosis to First surgery or procedure "]),
                b <= r["Number of days from Diagnosis to date of First Progression"],
            )
        )
d = pd.DataFrame(R, columns="g p i j days multi pre before_prog".split())
print(odd)
print(d.groupby("g").agg(pairs=("p", "size"), pats=("p", "nunique"), pre=("pre", "sum"), multi=("multi", "sum")))
print(d.days.describe())
k = d[~d.pre & ((d.multi == 0) | d.before_prog)]
print("kept", k.groupby("g").agg(pairs=("p", "size"), pats=("p", "nunique")))
k.drop(columns=["multi", "pre", "before_prog"]).to_json("mu/pairs.json", orient="records")

# Days since diagnosis of every scan (used by ozellikler.py).
days = {}
for _, r in C.iterrows():
    for n, column in enumerate(dc):
        if pd.notna(r[column]):
            days[f"{r['Patient_ID'].strip()}_{n + 1}"] = float(r[column])
json.dump(days, open("mu/dxdays.json", "w"))

# The one look at the test patients. Method frozen in Ek 3 of the study document.
import sys, json

sys.path.insert(0, "results/buyume_tahmini/kod")
from model import *
import pickle
from src.forecast.simple import fit_range

OUT = "mu/test_result.json"
import os

assert not os.path.exists(OUT), "test already opened"
C = [c for c in ALL if c != 25]
t = 0.3
A, Te = load(["dev", "select"]), load(["test"])
o = pickle.load(open("mu/oof_images_no_elapsed_time.pkl", "rb"))
key = lambda r: (str(r["p"]), int(r["days"]), float(r["v0"]))
fac = fit_range([(o[key(r)] > t).sum() / 1e3 for r in A], [float(r["v1"]) for r in A])
facs = fit_range([float(r["v0"]) for r in A], [float(r["v1"]) for r in A])
m = fit(A, C)
m.save_model("mu/final_model.txt")
rows = []
for r in Te:
    p = m.predict(r["F"][:, C].astype("f4")) > t
    v = p.sum() / 1e3
    ok = lambda f, x: fac_in(f, x, r)
    fac_in = lambda f, x, r: float(f[0] <= (r["v1"] + 0.1) / (x + 0.1) <= f[1])
    rows.append(
        dict(
            patient=str(r["p"]),
            days=int(r["days"]),
            v0=float(r["v0"]),
            v1=float(r["v1"]),
            v_model=float(v),
            dice_same=float(di(r["now"], r)),
            dice_model=float(di(p, r)),
            dice_widen1=float(di(r["now"] | (r["F"][:, 0] <= 1) & (r["lab"] != 4), r)),
            inside=fac_in(fac, v, r),
            inside_same=fac_in(facs, float(r["v0"]), r),
        )
    )
q = [(x["patient"], x) for x in rows]
P = lambda f, s=q: per(s, lambda z: f(z[1]))
B = lambda f, s=q: bootstrap_mean(P(f, s))
res = dict(
    pairs=len(rows),
    patients=len({x["patient"] for x in rows}),
    range_factors=fac,
    range_factors_no_change=facs,
    dice_same=float(P(lambda x: x["dice_same"]).mean()),
    dice_model=float(P(lambda x: x["dice_model"]).mean()),
    dice_diff=B(lambda x: x["dice_model"] - x["dice_same"]),
    dice_diff_vs_widen_1mm=B(lambda x: x["dice_model"] - x["dice_widen1"]),
    volume_error_diff_cm3=B(lambda x: abs(x["v_model"] - x["v1"]) - abs(x["v0"] - x["v1"])),
    coverage=float(P(lambda x: x["inside"]).mean()),
    coverage_no_change_range=float(P(lambda x: x["inside_same"]).mean()),
    volume_error_median_model=float(np.median([abs(x["v_model"] - x["v1"]) for x in rows])),
    volume_error_median_same=float(np.median([abs(x["v0"] - x["v1"]) for x in rows])),
)
d = P(lambda x: x["dice_model"] - x["dice_same"])
res["patients_better"] = int((d > 0).sum())
res["patients_worse"] = int((d < 0).sum())
for n, c in (
    ("grew_over_25pct", lambda x: x["v1"] > 1.25 * x["v0"]),
    ("stable", lambda x: 0.75 * x["v0"] <= x["v1"] <= 1.25 * x["v0"]),
    ("shrank_over_25pct", lambda x: x["v1"] < 0.75 * x["v0"]),
):
    s = [z for z in q if c(z[1])]
    res[n] = dict(pairs=len(s), **B(lambda x: x["dice_model"] - x["dice_same"], s))
json.dump(dict(result=res, rows=rows), open(OUT, "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))

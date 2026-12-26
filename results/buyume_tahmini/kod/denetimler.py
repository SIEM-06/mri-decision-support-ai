import sys

sys.path.insert(0, "results/buyume_tahmini/kod")
from model import *
import pickle

A = load(["dev", "select"])
ps = sorted({str(r["p"]) for r in A})
fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(1).permutation(ps))}
V = {
    "images": ALL,
    "geometry": GEO,
    "images, no elapsed time": [c for c in ALL if c != 25],
    "images, no time at all": [c for c in ALL if c not in (25, 26)],
}
name = sys.argv[1]
if name == "grow":
    for mm in (0, 0.5, 1, 1.5, 2, 2.5, 3, 4):
        g = per(
            [(str(r["p"]), di(r["now"] | (r["F"][:, 0] <= mm) & (r["lab"] != 4), r) - di(r["now"], r)) for r in A],
            lambda q: q[1],
        )
        print("widen", mm, "mm", bootstrap_mean(g))
else:
    out = {}
    pass
    for k in range(5):
        m = fit([r for r in A if fold[str(r["p"])] != k], V[name])
        for r in A:
            if fold[str(r["p"])] == k:
                out[(str(r["p"]), int(r["days"]), float(r["v0"]))] = m.predict(
                    r["F"][:, V[name]].astype("f4"), num_threads=2
                ).astype("f2")
    pickle.dump(out, open(f"mu/oof_{name.replace(' ','_').replace(',','')}.pkl", "wb"))

import sys, numpy as np, lightgbm as lgb

sys.path.insert(0, ".")
from pathlib import Path
from collections import defaultdict
from src.forecast.score import bootstrap_mean

rng = np.random.default_rng(0)
T = np.arange(0.2, 0.71, 0.05)
GEO = list(range(9)) + list(range(22, 30))
ALL = list(range(30))


def load(gs):
    return [
        r
        for f in sorted(Path("mu/feat").glob("*.npz"))
        for r in [dict(np.load(f))]
        if str(r["g"]) in gs and r["total"] > 0
    ]


def fit(R, cols, n=2500):
    X, y, w = [], [], []
    c = defaultdict(int)
    for r in R:
        c[str(r["p"])] += 1
    for r in R:
        i = rng.choice(len(r["y"]), min(n, len(r["y"])), replace=False)
        X.append(r["F"][i][:, cols].astype("f4"))
        y.append(r["y"][i])
        w.append(np.full(len(i), 1 / c[str(r["p"])]))
    return lgb.train(
        dict(
            objective="binary",
            learning_rate=0.04,
            num_leaves=15,
            min_data_in_leaf=400,
            feature_fraction=0.5,
            bagging_fraction=0.5,
            bagging_freq=1,
            lambda_l2=20,
            verbose=-1,
            num_threads=2,
            seed=0,
        ),
        lgb.Dataset(np.concatenate(X), np.concatenate(y), weight=np.concatenate(w)),
        200,
    )


def di(m, r):
    return 2 * (m & r["y"]).sum() / (m.sum() + int(r["total"]))


def score(m, cols, R):
    for r in R:
        p = m.predict(r["F"][:, cols].astype("f4"), num_threads=2)
        yield str(r["p"]), [di(p > t, r) for t in T], di(r["now"], r), [
            abs((p > t).sum() / 1e3 - r["v1"]) for t in T
        ], abs(r["v0"] - r["v1"]), p.sum() / 1e3, float(r["v0"]), float(r["v1"]), int(r["days"])


def per(rows, f):
    d = defaultdict(list)
    for q in rows:
        d[q[0]].append(f(q))
    return np.array([np.mean(v, axis=0) for v in d.values()])


if __name__ == "__main__":
    D, S = load(["dev"]), load(["select"])
    print(len(D), len(S))
    ps = sorted({str(r["p"]) for r in D})
    fold = {p: i % 5 for i, p in enumerate(rng.permutation(ps))}
    for name, cols in (("geometry only", GEO), ("with images", ALL)):
        cv = [
            q
            for k in range(5)
            for q in score(
                fit([r for r in D if fold[str(r["p"])] != k], cols), cols, [r for r in D if fold[str(r["p"])] == k]
            )
        ]
        g = per(cv, lambda q: np.array(q[1]) - q[2])
        k = int(g.mean(0).argmax())
        print(
            name,
            "dev CV by threshold",
            dict(zip(T.round(2).tolist(), g.mean(0).round(3).tolist())),
            "\n  dev",
            T[k].round(2),
            bootstrap_mean(g[:, k]),
            "vol",
            bootstrap_mean(per(cv, lambda q: q[3][k] - q[4])),
        )
        s = list(score(fit(D, cols), cols, S))
        print(
            "  select",
            bootstrap_mean(per(s, lambda q: q[1][k] - q[2])),
            "same %.3f" % per(s, lambda q: q[2]).mean(),
            "vol",
            bootstrap_mean(per(s, lambda q: q[3][k] - q[4])),
            flush=True,
        )

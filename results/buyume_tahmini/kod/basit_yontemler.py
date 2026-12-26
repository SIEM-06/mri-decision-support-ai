import sys, json, numpy as np

sys.path.insert(0, ".")
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from scipy.ndimage import find_objects
from src.forecast.score import *
from src.forecast.simple import *

C = "mu/cache/"
ONE = (1.0, 1.0, 1.0)
P = [x for x in json.load(open("mu/pairs.json")) if x["g"] != "test"]
S = [float(s) for s in SPEEDS_MM_PER_DAY]
prev = {(x["p"], x["j"]): x for x in P}


def reg(l, r):
    return ((l > 0) & (l < 4)) if r == "WT" else l == 3


def one(x):
    z = np.load(f"mu/reg/{x['p']}_{x['i']}_{x['j']}.npz")
    l, b = z["now"], z["later"]
    out = {"quality": float(z["quality"]), "shift": float(z["shift"])}
    bx = tuple(slice(max(0, s.start - 25), s.stop + 25) for s in find_objects(((l > 0) | (b > 0)).astype("u1"))[0])
    al = (z["brain"] & (l != 4))[bx]
    l, b = l[bx], b[bx]
    for r in ("WT", "ET"):
        now, lat = reg(l, r), reg(b, r)
        v0, v1 = now.sum() / 1e3, lat.sum() / 1e3
        d = signed_distance(now, ONE)
        e = [now if s == 0 else (d <= s * x["days"]) & (al | now) for s in S]
        q = prev.get((x["p"], x["i"]))
        vt = v0
        if q:
            vb = reg(np.load(C + f"{x['p']}_{q['i']}.npz")["lab"], r).sum() / 1e3
            vt = own_trend(vb, v0, q["days"], x["days"])
        t = now if vt == v0 else shift_to_volume(now, ONE, vt, al)
        orc = shift_to_volume(now, ONE, v1, al)
        out[r] = dict(
            v0=v0,
            v1=v1,
            same=dice(now, lat),
            edge=[dice(m, lat) for m in e],
            ev=[m.sum() / 1e3 for m in e],
            trend=dice(t, lat),
            vt=float(vt),
            oracle=dice(orc, lat),
            has=bool(q),
        )
    return {**x, **out}


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as e:
        Q = list(e.map(one, P, chunksize=2))
    json.dump(Q, open("mu/simple.json", "w"), default=float)

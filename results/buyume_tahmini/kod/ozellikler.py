import sys, json, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, find_objects

sys.path.insert(0, "results/buyume_tahmini/kod")
O = Path("mu/feat")
O.mkdir(exist_ok=True)
REACH = 15
X = json.load(open("mu/dxdays.json"))
CR = np.s_[40:200, 25:225, 5:149]


def sd(m, cap=40):
    return np.full(m.shape, cap, "f4") if not m.any() else np.clip(edt(~m) - edt(m), -cap, cap).astype("f4")


def one(x):
    n = f"{x['p']}_{x['i']}_{x['j']}"
    o = O / f"{n}.npz"
    if o.exists():
        return
    z = np.load(f"mu/reg/{n}.npz")
    if z["quality"] < 0.38:
        return n
    c = np.load(f"mu/cache/{x['p']}_{x['i']}.npz")
    l, b, br = z["now"][CR], z["later"][CR], z["brain"][CR]
    now, lat = (l > 0) & (l < 4), (b > 0) & (b < 4)
    if not now.any():
        return n
    bx = tuple(slice(max(0, s.start - 25), s.stop + 25) for s in find_objects(now.astype("u1"))[0])
    off = [s.start for s in bx]
    img = c["img"][(slice(None),) + bx].astype("f4")
    l, br, nw = l[bx], br[bx], now[bx]
    d = sd(nw)
    w = br & (d <= REACH)
    v = now.sum() / 1e3
    F = [
        d,
        sd(l == 3),
        sd(l == 1),
        sd(l == 4),
        np.minimum(edt(br), 30),
        gf(nw.astype("f4"), 4),
        gf(nw.astype("f4"), 9),
        gf((l == 3).astype("f4"), 6),
        gf((l == 4).astype("f4"), 6),
    ]
    for k in range(4):
        F += [gf(img[k], 0.7), gf(img[k], 2), gf(img[k], 5)]
    F.append(gf(img[2], 1) - gf(img[1], 1))
    I = np.argwhere(w)
    F = [f[w] for f in F]
    n_ = len(I)
    F += [np.abs(I[:, 0] + off[0] + 40 - 119.5), I[:, 1] + off[1], I[:, 2] + off[2]]
    F += [np.full(n_, t) for t in (x["days"], X[f"{x['p']}_{x['i']}"], v, (l == 3).sum() / 1e3, (l == 4).sum() / 1e3)]
    np.savez(
        o,
        F=np.stack(F, 1).astype("f2"),
        y=lat[bx][w],
        now=nw[w],
        lab=l[w],
        v0=v,
        v1=lat.sum() / 1e3,
        total=int(((z["later"] > 0) & (z["later"] < 4)).sum()),
        g=x["g"],
        p=x["p"],
        days=x["days"],
    )


if __name__ == "__main__":
    P = [x for x in json.load(open("mu/pairs.json")) if (x["g"] == "test") == (sys.argv[1] == "test")]
    with ProcessPoolExecutor(4) as e:
        print("skipped", [r for r in e.map(one, P) if r])

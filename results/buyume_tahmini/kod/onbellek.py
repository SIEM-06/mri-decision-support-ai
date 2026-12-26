# crops every scan of dev/select patients into one npz (test patients are left closed)
import json, numpy as np, nibabel as nib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

D = Path("mu/data/MU-Glioma-Post")
O = Path("mu/cache")
O.mkdir(exist_ok=True)


def one(a):
    p, i = a
    f = D / p / f"Timepoint_{i}"
    s = f"{p}_Timepoint_{i}_"
    o = O / f"{p}_{i}.npz"
    if o.exists():
        return
    try:
        im = np.stack(
            [
                np.asarray(nib.load(f / f"{s}brain_{m}.nii.gz").dataobj, dtype="f4")[40:200, 25:225, 5:149]
                for m in ("t2f", "t1n", "t1c", "t2w")
            ]
        )
        l = np.asarray(nib.load(f / f"{s}tumorMask.nii.gz").dataobj).astype("u1")
        c = l[40:200, 25:225, 5:149]
        b = im[2] > 0
        for k in range(4):
            v = im[k][im[k] > 0]
            im[k] = np.where(im[k] > 0, (im[k] - v.mean()) / v.std(), 0)
        np.savez(o, img=im.astype("f2"), lab=c, brain=b)
        if (c > 0).sum() != (l > 0).sum():
            return f"{p} {i} cropped {(l>0).sum()-(c>0).sum()}"
    except FileNotFoundError as e:
        return f"{p} {i} missing {e}"


if __name__ == "__main__":
    P = [x for x in json.load(open("mu/pairs.json"))]
    S = sorted({(x["p"], k) for x in P for k in (x["i"], x["j"])})
    with ProcessPoolExecutor(4) as e:
        print(len(S), [r for r in e.map(one, S) if r])

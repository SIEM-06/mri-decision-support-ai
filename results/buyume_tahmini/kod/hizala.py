import sys, json, time, numpy as np, nibabel as nib

sys.path.insert(0, ".")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.change.register import Volume, register, resample

D = Path("mu/data/MU-Glioma-Post")
O = Path("mu/reg")
O.mkdir(exist_ok=True)


def load(p, i):
    f = D / p / f"Timepoint_{i}"
    s = f"{p}_Timepoint_{i}_"
    im = nib.load(f / f"{s}brain_t1n.nii.gz")
    g = np.asarray(im.dataobj, dtype="f4")
    l = np.asarray(nib.load(f / f"{s}tumorMask.nii.gz").dataobj).astype("u1")
    return Volume(g, g > 0, l > 0, im.affine), l


def one(x):
    o = O / f"{x['p']}_{x['i']}_{x['j']}.npz"
    if o.exists():
        return
    t = time.time()
    a, la = load(x["p"], x["i"])
    b, lb = load(x["p"], x["j"])
    r = register(a, b)
    # each region moved with linear weights, winner takes the voxel
    w = np.stack([resample((lb == k).astype("f4"), b.affine, r.matrix, a.image.shape, a.affine) for k in range(1, 5)])
    l = np.where(w.sum(0) > 0.5, w.argmax(0) + 1, 0).astype("u1")
    np.savez_compressed(
        o, now=la, later=l, brain=a.brain, quality=r.quality, shift=r.shift_mm, rot=r.rotation_deg, matrix=r.matrix
    )
    return time.time() - t


if __name__ == "__main__":
    P = [x for x in json.load(open("mu/pairs.json")) if (x["g"] == "test") == (sys.argv[1] == "test")]
    if len(sys.argv) > 2:
        P = P[: int(sys.argv[2])]
    with ProcessPoolExecutor(4) as e:
        for n, f in enumerate(as_completed([e.submit(one, x) for x in P])):
            print(n, f.result(), flush=True)

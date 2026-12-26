import json, sys, hashlib, urllib.request, concurrent.futures as cf, os, time
from pathlib import Path

REPO = "sbandred/mu-glioma-post-raw"
REV = "f6acd4d7d19d35304dc4317d9af4bd25094eb6b9"
O = Path("mu/data").resolve()
O.mkdir(parents=True, exist_ok=True)
pat = sys.argv[1]
idx = Path("mu/index.json")
if not idx.exists():
    out = []
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}?recursive=true&limit=1000"
    while url:
        with urllib.request.urlopen(url) as r:
            out += json.load(r)
            l = r.headers.get("Link") or ""
            url = l.split("<")[1].split(">")[0] if 'rel="next"' in l else None
    idx.write_text(json.dumps(out))
F = [f for f in json.loads(idx.read_text()) if f["type"] == "file" and f["path"].endswith(tuple(pat.split(",")))]
print(len(F), round(sum(f["size"] for f in F) / 1e9, 2), "GB", flush=True)


def get(f):
    p = (O / f["path"]).resolve()
    assert O in p.parents
    if p.exists() and p.stat().st_size == f["size"]:
        return
    for a in range(5):
        try:
            h = hashlib.sha256()
            p.parent.mkdir(parents=True, exist_ok=True)
            t = p.with_suffix(".part")
            with urllib.request.urlopen(
                f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{urllib.request.quote(f["path"])}', timeout=60
            ) as r, open(t, "wb") as w:
                while b := r.read(1 << 20):
                    h.update(b)
                    w.write(b)
            assert t.stat().st_size == f["size"] and ("lfs" not in f or h.hexdigest() == f["lfs"]["oid"])
            os.replace(t, p)
            return
        except Exception as e:
            err = e
            time.sleep(2**a)
    return f["path"] + " " + repr(err)


with cf.ThreadPoolExecutor(12) as ex:
    bad = [b for b in ex.map(get, F) if b]
print("bad", len(bad), bad[:5])

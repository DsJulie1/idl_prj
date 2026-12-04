"""Selective HumanEgo download via HTTP range requests (no 175 GB full download).

phase json : walk the tar headers of each all_data.tar, pull only training_data.json, remember PNG offsets
             -> data/meta/<task>/<rec>.json   {"frames": {idx: {...training_data...}}, "png": {idx: [offset, size]}}
phase img  : range-read only rgb_WoArm_WArmObjKpts.png, resize to 320x240
             -> data/cache/<task>/<rec>_img.npy  uint8 (N,240,320,3) aligned with sorted(frames)
"""
import argparse, io, json, os, tarfile, time
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import numpy as np, requests

REPO = "https://huggingface.co/datasets/Leo-TX/HumanEgo/resolve/main/"
IMG = "rgb_WoArm_WArmObjKpts.png"


def list_recs(task):
    for k in range(6):
        try:
            r = requests.get(f"https://huggingface.co/api/datasets/Leo-TX/HumanEgo/tree/main/{task}/aria", timeout=60)
            r.raise_for_status()
            return sorted(e["path"] for e in r.json() if e["type"] == "directory" and e["path"].endswith("_vrs"))
        except Exception:
            time.sleep(5)
    raise RuntimeError("list failed")


class Ranged:
    """Resolve the signed CDN URL once, then issue range GETs on it."""
    def __init__(self, url):
        self.url, self.s, self.cdn = url, requests.Session(), None

    def get(self, a, n):
        for k in range(10):
            try:
                if self.cdn is None:
                    r = self.s.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
                    r.raise_for_status()
                    self.cdn = r.url
                    self.size = int(r.headers["Content-Range"].split("/")[1])
                r = self.s.get(self.cdn, headers={"Range": f"bytes={a}-{min(a+n, self.size)-1}"}, timeout=60)
                if r.status_code != 206:
                    raise IOError(r.status_code)
                return r.content
            except Exception as e:
                self.cdn = None
                err = e
                time.sleep(1 + 2 * k)
        raise RuntimeError(f"range failed {self.url} {err!r}")


class SeekFile(io.RawIOBase):
    def __init__(self, rg, window=12288):
        self.rg, self.w, self.pos, self.b0, self.b = rg, window, 0, 0, b""
        rg.get(0, 1)
        self.n = rg.size

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, wh=0):
        self.pos = o if wh == 0 else (self.pos + o if wh == 1 else self.n + o)
        return self.pos

    def read(self, n=-1):
        if n < 0: n = self.n - self.pos
        n = min(n, self.n - self.pos)
        if n <= 0: return b""
        if not (self.b0 <= self.pos and self.pos + n <= self.b0 + len(self.b)):
            self.b0, self.b = self.pos, self.rg.get(self.pos, max(n, self.w))
        o = self.pos - self.b0
        self.pos += n
        return self.b[o:o + n]


def phase_json(rec):
    task, name = rec.split("/")[0], rec.split("/")[-1]
    dst = f"data/meta/{task}/{name}.json"
    if os.path.exists(dst): return rec, "cached", 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    t0 = time.time()
    try:
        f = SeekFile(Ranged(REPO + rec + "/preprocess/all_data.tar"))
        frames, png = {}, {}
        with tarfile.open(fileobj=f, mode="r:") as tf:
            for m in tf:
                base, idx = os.path.basename(m.name), os.path.basename(os.path.dirname(m.name))
                if not m.isfile() or not idx.isdigit(): continue
                if base == "training_data.json":
                    frames[int(idx)] = json.loads(tf.extractfile(m).read())
                elif base == IMG:
                    png[int(idx)] = [m.offset_data, m.size]
        with open(dst + ".tmp", "w") as g:
            json.dump({"frames": frames, "png": png}, g)
        os.replace(dst + ".tmp", dst)
        return rec, f"ok n={len(frames)} png={len(png)}", time.time() - t0
    except Exception as e:
        return rec, f"FAIL {e!r}", time.time() - t0


def phase_img(rec):
    import cv2
    cv2.setNumThreads(1)
    task, name = rec.split("/")[0], rec.split("/")[-1]
    dst = f"data/cache/{task}/{name}_img.npy"
    if os.path.exists(dst): return rec, "cached", 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    t0 = time.time()
    try:
        meta = json.load(open(f"data/meta/{task}/{name}.json"))
        ids = sorted(int(i) for i in meta["frames"])
        rg = Ranged(REPO + rec + "/preprocess/all_data.tar")
        rg.get(0, 1)
        out = np.zeros((len(ids), 240, 320, 3), np.uint8)

        def one(k):
            o = meta["png"].get(str(ids[k]))
            if o is None: return 0
            im = cv2.imdecode(np.frombuffer(rg.get(*o), np.uint8), cv2.IMREAD_COLOR)
            out[k] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (320, 240), interpolation=cv2.INTER_LINEAR)
            return 1
        with ThreadPoolExecutor(3) as ex:
            ok = sum(ex.map(one, range(len(ids))))
        np.save(dst + ".tmp.npy", out)
        os.replace(dst + ".tmp.npy", dst)
        return rec, f"ok {ok}/{len(ids)}", time.time() - t0
    except Exception as e:
        return rec, f"FAIL {e!r}", time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["json", "img"])
    ap.add_argument("--tasks", nargs="+", default=["serve_bread", "water_flowers"])
    ap.add_argument("--num", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--reverse", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    recs = []
    for t in a.tasks:
        r = list_recs(t); print(t, len(r), flush=True); recs += r[:a.num] if a.num else r
    if a.reverse: recs = recs[::-1][:a.limit or None]
    with mp.Pool(a.workers) as p:
        for k, (rec, msg, dt) in enumerate(p.imap_unordered({"json": phase_json, "img": phase_img}[a.phase], recs)):
            print(f"[{k+1}/{len(recs)}] {rec} {msg} {dt:.0f}s", flush=True)

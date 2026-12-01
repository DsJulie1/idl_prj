# -*- coding: utf-8 -*-
"""
Download only what training + simulation need (public HuggingFace repos, no login):

  * per recording: preprocess/all_data.tar (~1.4 GB, extracted to preprocess/all_data/, tar deleted)
    -> ~88 GB for all 61 serve_bread recordings, instead of ~130 GB with the raw VRS / SLAM files
  * the released serve_bread checkpoint (model repo Leo-TX/HumanEgo) -> checkpoints/serve_bread/

    python experiments/download_data.py --num all            # every serve_bread recording + checkpoint
    python experiments/download_data.py --num 3 --no_ckpt    # quick smoke test
    python experiments/download_data.py --only_split         # just the demos in experiments/splits/serve_bread.json

Resumable: recordings whose all_data/ already exists are skipped.
"""
import argparse
import json
import os
import shutil
import subprocess
import tarfile

from huggingface_hub import hf_hub_download, snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA_REPO = "Leo-TX/HumanEgo"


def extract(tar_path: str):
    dst = os.path.dirname(tar_path)
    if shutil.which("tar"):
        subprocess.run(["tar", "-xf", tar_path, "-C", dst], check=True)
    else:
        with tarfile.open(tar_path) as tf:
            tf.extractall(dst, filter="data")
    os.remove(tar_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="serve_bread")
    ap.add_argument("--num", default="all", help="first N recordings, or 'all'")
    ap.add_argument("--only_split", action="store_true", help="only the recordings in experiments/splits/<task>.json")
    ap.add_argument("--out", default=os.path.join(REPO, "data"))
    ap.add_argument("--no_ckpt", action="store_true")
    ap.add_argument("--n_sessions", type=int, default=61)
    args = ap.parse_args()

    names = [f"mps_{args.task}_{i:03d}_vrs" for i in range(args.n_sessions)]
    if args.only_split:
        sp = json.load(open(os.path.join(HERE, "splits", f"{args.task}.json")))
        names = sorted(set(sp["eval"]) | set(sp["train_order"]))
    elif str(args.num).lower() != "all":
        names = names[: int(args.num)]

    for i, n in enumerate(names, 1):
        rec = f"{args.task}/aria/{n}"
        done = os.path.join(args.out, rec, "preprocess", "all_data")
        if os.path.isdir(done) and os.listdir(done):
            print(f"[{i}/{len(names)}] {n}: already extracted")
            continue
        print(f"[{i}/{len(names)}] {n}: downloading all_data.tar ...", flush=True)
        try:
            tar = hf_hub_download(DATA_REPO, f"{rec}/preprocess/all_data.tar", repo_type="dataset", local_dir=args.out)
        except Exception as e:
            print(f"   skipped ({e.__class__.__name__}: {e})")
            continue
        print("   extracting ...", flush=True)
        extract(tar)

    if not args.no_ckpt:
        dst = os.path.join(REPO, "checkpoints")
        print(f"released checkpoint -> {dst}/{args.task}/")
        snapshot_download(DATA_REPO, allow_patterns=[f"{args.task}/*"], ignore_patterns=["*latest_full.pt"], local_dir=dst)  # model repo
        print(os.listdir(os.path.join(dst, args.task)))


if __name__ == "__main__":
    main()

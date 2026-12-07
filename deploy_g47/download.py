"""Fetch serve_bread preprocessed data (no raw VRS) + released checkpoint, then untar."""
import glob, os, subprocess
from huggingface_hub import snapshot_download
D = "/workspace/HumanEgo/data"
snapshot_download("Leo-TX/HumanEgo", repo_type="dataset", local_dir=D, max_workers=8,
    allow_patterns=["serve_bread/aria/*/preprocess/all_data.tar",
                    "serve_bread/aria/*/preprocess/*.json"])
snapshot_download("Leo-TX/HumanEgo", local_dir="/workspace/HumanEgo/checkpoints",
    allow_patterns=["serve_bread/*"])
for tar in sorted(glob.glob(f"{D}/serve_bread/aria/*/preprocess/all_data.tar")):
    out = os.path.dirname(tar)
    if not os.path.isdir(f"{out}/all_data"):
        subprocess.run(["tar", "-xf", tar, "-C", out], check=True)
    os.remove(tar); print("unpacked", out, flush=True)
print("DONE")

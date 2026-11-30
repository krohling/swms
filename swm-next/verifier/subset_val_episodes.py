"""Copy the validation episodes of a split file into small h5 files (same
basenames, root attributes kept), so a scoring pass on a shared box needs
megabytes, not the full set. The split's (file index, episode) keys stay
valid against the copies.

  python swm-next/verifier/subset_val_episodes.py \
      --split swm-next/swm_lora/splits/exp7a_split.json --root . \
      --out-dir datasets_swm/val270
"""
import argparse
import json
import os

import h5py

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--root", default=".")
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()
split = json.load(open(args.split))
os.makedirs(args.out_dir, exist_ok=True)
for i, p in enumerate(split["h5_paths"]):
    eps = sorted(ep for pi, ep in split["val"] if pi == i)
    out = os.path.join(args.out_dir, os.path.basename(p))
    assert not os.path.exists(out), f"{out} exists"
    with h5py.File(os.path.join(args.root, p), "r") as src, \
            h5py.File(out + ".part", "w") as dst:
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        dst.attrs["subset_of"] = os.path.basename(p)
        for ep in eps:
            src.copy(ep, dst)
    os.rename(out + ".part", out)
    print(f"SUBSET {out}: {len(eps)} episodes, {os.path.getsize(out) / 1e6:.0f} MB")

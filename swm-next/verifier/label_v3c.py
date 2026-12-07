"""v3c, step 2 of 3: judge the cycle-boundary frames of sim shards
(datagen_v3c_sim.py) and write one small labels file per shard. Needs the
judge and nothing else: no simulator, no policy.

The probes are the ones datagen_v3c.run_episode makes: every boundary frame
with the approach question and the place question (and the hold question when
it is its own question), raw frames. Probes of all episodes of a shard are
batched together (`--batch`); labels do not depend on the batch size on one
device (2026-11-07), they do differ slightly between devices.

Labels file: ep_<seed>/p (F, n_questions) float32, mass (F, n_questions);
file attrs: questions (json), host, device, torch, transformers, model_id,
shard, n_episodes, label_complete.

Usage (one or more shards; a shard whose labels file exists is skipped):
  PYTHONPATH=$PWD:$PWD/swm-next python swm-next/verifier/label_v3c.py \
    --device cuda --batch 96 --out-dir <dir> <sim_105400.h5> [...]
  -> <dir>/lab_105400.h5
With --watch DIR the shards are taken from DIR as they appear (sim_*.h5) until
a file DIR/LABEL_STOP exists and nothing is left to label. --watch can be given
several times (one directory per batch): the run then ends once every watched
directory has its LABEL_STOP and nothing is left.
"""
import argparse
import glob
import json
import os
import socket
import time

import h5py
import numpy as np
import torch


def label_shard(judge, path, out, batch, device, model_id):
    t0 = time.time()
    with h5py.File(path, "r") as f:
        assert bool(f.attrs["sim_complete"]), f"{path}: shard not complete"
        q_app, q_place, q_hold = (f.attrs[k] for k in
                                  ("q_approach", "q_place", "q_hold"))
        qs = [q_app, q_place] + ([] if q_hold == q_app else [q_hold])
        eps = sorted(f, key=lambda e: int(e[3:]))
        counts = [f[e]["frames_raw"].shape[0] for e in eps]
        frames = np.concatenate([f[e]["frames_raw"][:] for e in eps])
    images = [fr for fr in frames for _ in qs]
    questions = qs * len(frames)
    p_all, m_all = [], []
    for i in range(0, len(images), batch):
        p, m = judge.p_yes(images[i:i + batch], questions[i:i + batch])
        p_all.append(np.asarray(p, dtype=np.float32))
        m_all.append(np.asarray(m, dtype=np.float32))
    p = np.concatenate(p_all).reshape(len(frames), len(qs))
    m = np.concatenate(m_all).reshape(len(frames), len(qs))
    import transformers
    part = out + ".part"
    with h5py.File(part, "w") as h:
        o = 0
        for e, n in zip(eps, counts):
            g = h.create_group(e)
            g.create_dataset("p", data=p[o:o + n])
            g.create_dataset("mass", data=m[o:o + n])
            o += n
        h.attrs.update(dict(
            questions=json.dumps(qs), host=socket.gethostname(),
            device=device, torch=str(torch.__version__),
            transformers=str(transformers.__version__), model_id=model_id,
            shard=os.path.basename(path), n_episodes=len(eps),
            label_complete=True))
    os.replace(part, out)
    dt = time.time() - t0
    print(f"LABELLED {os.path.basename(path)}: {len(eps)} episodes, "
          f"{len(images)} probes in {dt:.0f} s ({len(images)/dt:.1f}/s), "
          f"mean p approach {p[:, 0].mean():.4f} place {p[:, 1].mean():.4f} "
          f"-> {out}", flush=True)


def out_path(out_dir, shard):
    return os.path.join(out_dir, os.path.basename(shard).replace(
        "sim_", "lab_", 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards", nargs="*")
    ap.add_argument("--watch", action="append", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--poll", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from label_teacher import QwenJudge
    judge = QwenJudge(model_id=args.model_id, device=args.device)
    print(f"JUDGE_READY {socket.gethostname()} {args.device}", flush=True)

    def todo():
        paths = list(args.shards)
        for d in args.watch or []:
            paths += sorted(glob.glob(os.path.join(d, "sim_*.h5")))
        return [p for p in paths
                if not os.path.exists(out_path(args.out_dir, p))]

    while True:
        work = todo()
        for p in work:
            label_shard(judge, p, out_path(args.out_dir, p), args.batch,
                        args.device, args.model_id)
        if not args.watch:
            break
        if not work:
            if all(os.path.exists(os.path.join(d, "LABEL_STOP"))
                   for d in args.watch):
                break
            time.sleep(args.poll)
    print("LABEL_DONE", flush=True)


if __name__ == "__main__":
    main()

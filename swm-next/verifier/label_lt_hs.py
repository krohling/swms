"""LangTable hindsight generation, step 2 of 3: judge the sim shards of
datagen_lt_hs_sim.py and write one small labels file per shard. Needs the
judge and nothing else: no simulator, no policy.

The probes are datagen_lt.run_episode's, on what really happened. For each
labeled cycle c of an episode (span = lookahead / actions_per_cycle):
    touch   p_yes(frame[c+span], q_touch)                 one raw frame
    closer  p_yes((frame[c], frame[c+span]), q_closer)    the pair (earlier, now)
A forward holds one question and one kind (frame or pair) only, so every
sequence in it has the same length and nothing is padded, as on the
micro-batching server (judge_server_mb.py) that labelled the rewind set.

Labels file: ep_<seed>/p (C, 2) float32 [touch, closer], mass (C, 2);
file attrs: q_touch, q_closer, host, device, torch, transformers, model_id,
shard, n_episodes, label_complete.

Usage (a shard whose labels file exists is skipped):
  PYTHONPATH=$PWD:$PWD/swm-next python swm-next/verifier/label_lt_hs.py \
    --device cuda --batch 32 --out-dir <dir> <unit>.sim.h5 [...]
  -> <dir>/<unit>.lab.h5
With --watch DIR the shards are taken from DIR as they appear (*.sim.h5) until
a file DIR/LABEL_STOP exists and nothing is left to label. --watch can be given
several times (one directory per batch): the run then ends once every watched
directory has its LABEL_STOP and nothing is left to label.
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
    P, M, eps, n_probe = {}, {}, [], 0
    q_pair = None
    with h5py.File(path, "r") as f:
        assert bool(f.attrs["sim_complete"]), f"{path}: shard not complete"
        fa = json.loads(f.attrs["lt_attrs"])
        cfg = json.loads(fa["recipe"])["config"]
        span = int(fa["lookahead"]) // int(cfg["actions_per_cycle"])
        eps = sorted(f, key=lambda e: int(e[3:]))
        for e in eps:
            g = f[e]
            C = int(g.attrs["cycles"])
            frames = g["frames_raw"][:]
            assert len(frames) == C + span
            q = (g.attrs["q_touch"], g.attrs["q_closer"])
            assert q_pair in (None, q), f"{path}: questions differ in a shard"
            q_pair = q
            touch = [frames[c + span] for c in range(C)]
            closer = [(frames[c], frames[c + span]) for c in range(C)]
            p, m = np.empty((C, 2), np.float32), np.empty((C, 2), np.float32)
            for col, (items, qtext, b) in enumerate((
                    (touch, q[0], batch), (closer, q[1], max(1, batch // 2)))):
                for i in range(0, C, b):
                    pp, mm = judge.p_yes(items[i:i + b],
                                         [qtext] * len(items[i:i + b]))
                    p[i:i + b, col] = np.asarray(pp, np.float32)
                    m[i:i + b, col] = np.asarray(mm, np.float32)
            P[e], M[e] = p, m
            n_probe += 2 * C
    import transformers
    part = out + ".part"
    with h5py.File(part, "w") as h:
        for e in eps:
            g = h.create_group(e)
            g.create_dataset("p", data=P[e])
            g.create_dataset("mass", data=M[e])
        h.attrs.update(dict(
            q_touch=q_pair[0], q_closer=q_pair[1], host=socket.gethostname(),
            device=device, torch=str(torch.__version__),
            transformers=str(transformers.__version__), model_id=model_id,
            batch=batch, shard=os.path.basename(path), n_episodes=len(eps),
            label_complete=True))
    os.replace(part, out)
    dt = time.time() - t0
    allp = np.concatenate([P[e] for e in eps])
    print(f"LABELLED {os.path.basename(path)}: {len(eps)} episodes, "
          f"{n_probe} probes in {dt:.0f} s ({n_probe/dt:.1f}/s), mean p touch "
          f"{allp[:, 0].mean():.4f} closer {allp[:, 1].mean():.4f} -> {out}",
          flush=True)


def out_path(out_dir, shard):
    base = os.path.basename(shard)
    assert base.endswith(".sim.h5"), shard
    return os.path.join(out_dir, base[:-len(".sim.h5")] + ".lab.h5")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards", nargs="*")
    ap.add_argument("--watch", action="append", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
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
            paths += sorted(glob.glob(os.path.join(d, "*.sim.h5")))
        return [p for p in paths
                if not os.path.exists(out_path(args.out_dir, p))]

    while True:
        # read before the listing: a LABEL_STOP seen here is older than the
        # listing, so no shard can arrive between the two and be missed
        stopped = all(os.path.exists(os.path.join(d, "LABEL_STOP"))
                      for d in args.watch or [])
        work = todo()
        for p in work:
            label_shard(judge, p, out_path(args.out_dir, p), args.batch,
                        args.device, args.model_id)
        if not args.watch:
            break
        if not work:
            if stopped:
                break
            time.sleep(args.poll)
    print("LABEL_DONE", flush=True)


if __name__ == "__main__":
    main()

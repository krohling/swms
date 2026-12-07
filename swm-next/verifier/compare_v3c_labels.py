"""Compare the judge's answers on two drawings of the same episodes.

--a and --b are two directories of label_v3c.py output (lab_<seed>.h5, the
same file names in both), e.g. shards as Vista's CPU nodes drew them and the
copies rerender_v3c_shard.py made of them on m5, both judged on one GPU.
Prints, per question, how far the answers are apart (B minus A).

--rr is the directory of the re-rendered copies: a frame counts as "same
state" only if the replay behind it stayed within --tol of the stored state
(rr_qpos_err; the physics can drift between machines over an episode). Frame
0 of an episode is the reset state, which the seed fixes on every machine.

The +- is one standard error of the mean difference with the episode as the
unit (frames of one episode are not independent).

Usage:
  python swm-next/verifier/compare_v3c_labels.py --a <lab dir> --b <lab dir> \
      [--rr <dir of sim_*.h5 copies>] [--tol 1e-3] [--json out.json]
"""
import argparse
import glob
import json
import os

import h5py
import numpy as np

NAMES = ["approach", "place", "hold"]


def load_labels(d):
    eps, qs = {}, None
    for p in sorted(glob.glob(os.path.join(d, "lab_*.h5"))):
        with h5py.File(p, "r") as f:
            q = json.loads(f.attrs["questions"])
            assert qs in (None, q), f"{p}: questions differ inside {d}"
            qs = q
            for e in f:
                eps[e] = f[e]["p"][:].astype(np.float64)
    assert eps, f"no lab_*.h5 in {d}"
    return eps, qs


def load_drift(d):
    err = {}
    for p in sorted(glob.glob(os.path.join(d, "sim_*.h5"))):
        with h5py.File(p, "r") as f:
            for e in f:
                err[e] = f[e]["rr_qpos_err"][:]
    assert err, f"no sim_*.h5 in {d}"
    return err


def stats(a, b, ep):
    d = b - a
    n, groups = len(d), np.unique(ep)
    g = len(groups)
    sums = np.array([(d[ep == k] - d.mean()).sum() for k in groups])
    se = float(np.sqrt((sums ** 2).sum() * g / max(g - 1, 1)) / n)
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 1.0
    return dict(
        frames=int(n), episodes=int(g), mean_a=float(a.mean()),
        mean_b=float(b.mean()), diff=float(d.mean()), se=se,
        mean_abs=float(np.abs(d).mean()),
        q95_abs=float(np.quantile(np.abs(d), 0.95)),
        max_abs=float(np.abs(d).max()),
        crossing=float(((a >= 0.5) != (b >= 0.5)).mean()),
        yes_a=float((a >= 0.5).mean()), yes_b=float((b >= 0.5).mean()), r=r)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--rr", default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    A, qa = load_labels(args.a)
    B, qb = load_labels(args.b)
    assert qa == qb, "the two directories asked different questions"
    assert set(A) == set(B), f"episodes differ: {len(A)} vs {len(B)}"
    err = load_drift(args.rr) if args.rr else None
    eps = sorted(A, key=lambda e: int(e[3:]))

    pa, pb, ep, fr, ok = [], [], [], [], []
    for i, e in enumerate(eps):
        assert A[e].shape == B[e].shape, f"{e}: {A[e].shape} {B[e].shape}"
        n = A[e].shape[0]
        pa.append(A[e]); pb.append(B[e])
        ep.append(np.full(n, i)); fr.append(np.arange(n))
        if err is not None:
            assert len(err[e]) == n, f"{e}: drift has {len(err[e])} of {n}"
            ok.append(err[e] <= args.tol)
        else:
            ok.append(np.ones(n, dtype=bool))
    pa, pb = np.concatenate(pa), np.concatenate(pb)
    ep, fr, ok = np.concatenate(ep), np.concatenate(fr), np.concatenate(ok)

    sets = [("all frames", np.ones(len(ep), dtype=bool))]
    if err is not None:
        sets += [(f"same state (drift <= {args.tol:g})", ok),
                 ("reset frames (frame 0)", fr == 0),
                 ("later frames, same state", ok & (fr > 0)),
                 (f"drifted (> {args.tol:g})", ~ok)]
    print(f"COMPARE a={args.a} b={args.b}: {len(eps)} episodes, "
          f"{len(ep)} frames, questions {len(qa)}", flush=True)
    out = {}
    for name, m in sets:
        if m.sum() < 2:
            print(f"{name}: {int(m.sum())} frames, skipped")
            continue
        for qi in range(pa.shape[1]):
            s = stats(pa[m, qi], pb[m, qi], ep[m])
            out[f"{name} | {NAMES[qi]}"] = s
            print(f"{name:32s} {NAMES[qi]:8s} n={s['frames']:5d} "
                  f"mean p {s['mean_a']:.4f} -> {s['mean_b']:.4f} "
                  f"b-a {s['diff']:+.4f} +-{s['se']:.4f} "
                  f"mean|d| {s['mean_abs']:.4f} q95 {s['q95_abs']:.4f} "
                  f"max {s['max_abs']:.3f} cross0.5 {s['crossing']:.2%} "
                  f"yes {s['yes_a']:.3f} -> {s['yes_b']:.3f} r {s['r']:.4f}",
                  flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(a=args.a, b=args.b, rr=args.rr, tol=args.tol,
                           questions=qa, stats=out), f, indent=1)
    print("COMPARE_DONE", flush=True)


if __name__ == "__main__":
    main()

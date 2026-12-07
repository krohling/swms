"""Compare two LangTable sim shards episode by episode, or summarise shards.

Is the simulation repeatable on a site: the same unit simulated twice (alone,
then with the node full) must come out identical. Timings are not compared.

  compare_lt_sim.py compare <a.sim.h5> <b.sim.h5>
      Every episode of the two files: the datasets frames_raw, oracle, done,
      state_pkl, picks, proposals, min_sep and the attrs except the timings.
      One line per episode that differs, then COMPARE_EQUAL or COMPARE_DIFF
      (exit 1).
  compare_lt_sim.py summary <shard> [<shard> ...]
      Per shard and in total: episodes, successes (at any step, and within
      --read-at executed steps), cycles, policy and sim seconds per episode.
"""
import argparse
import sys

import h5py
import numpy as np

DSETS = ["frames_raw", "oracle", "done", "picks", "proposals", "min_sep"]
TIMING = {"secs_policy", "secs_sim"}


def episodes(h5):
    return sorted(n for n in h5 if n.startswith("ep_"))


def diff_episode(a, b):
    """[what differs] for one episode group of each file."""
    out = []
    for name in DSETS:
        x, y = a[name][()], b[name][()]
        if x.shape != y.shape:
            out.append(f"{name} shape {x.shape} vs {y.shape}")
        elif not np.array_equal(x, y):
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            out.append(f"{name} differs in {int((d > 0).sum())} of {d.size} "
                       f"values, max abs {d.max():.3g}")
    sa, sb = a["state_pkl"], b["state_pkl"]
    if len(sa) != len(sb):
        out.append(f"state_pkl length {len(sa)} vs {len(sb)}")
    else:
        bad = [i for i in range(len(sa))
               if not np.array_equal(sa[i], sb[i])]
        if bad:
            out.append(f"state_pkl differs at {len(bad)} of {len(sa)} "
                       f"boundaries (first {bad[0]})")
    keys = (set(a.attrs) | set(b.attrs)) - TIMING
    for key in sorted(keys):
        va, vb = a.attrs.get(key), b.attrs.get(key)
        if va is None or vb is None or va != vb:
            out.append(f"attr {key} {va!r} vs {vb!r}")
    return out


def compare(args):
    with h5py.File(args.a, "r") as fa, h5py.File(args.b, "r") as fb:
        ea, eb = episodes(fa), episodes(fb)
        n_bad = 0
        if ea != eb:
            print(f"episode sets differ: {len(ea)} vs {len(eb)}", flush=True)
            n_bad += 1
        both = sorted(set(ea) & set(eb))
        for name in both:
            d = diff_episode(fa[name], fb[name])
            if d:
                n_bad += 1
                print(f"{name}: " + "; ".join(d), flush=True)
    if n_bad or not both:
        print(f"COMPARE_DIFF episodes {len(both)} differing {n_bad}")
        sys.exit(1)
    print(f"COMPARE_EQUAL episodes {len(both)}")


def summary(args):
    tot = dict(n=0, win=0, win_at=0, cyc=0, pol=0.0, sim=0.0)
    for path in args.shards:
        row = dict(n=0, win=0, win_at=0, cyc=0, pol=0.0, sim=0.0)
        with h5py.File(path, "r") as h5:
            for name in episodes(h5):
                at = h5[name].attrs
                row["n"] += 1
                row["win"] += bool(at["success"])
                row["win_at"] += 0 < int(at["done_step"]) <= args.read_at
                row["cyc"] += int(at["cycles"])
                row["pol"] += float(at["secs_policy"])
                row["sim"] += float(at["secs_sim"])
        for key in tot:
            tot[key] += row[key]
        if args.per_shard:
            print(fmt(path, row), flush=True)
    print(fmt("SUMMARY", tot))


def fmt(tag, r):
    n = max(r["n"], 1)
    return (f"{tag} episodes {r['n']} success {r['win']} "
            f"success_at_read {r['win_at']} cycles_mean {r['cyc'] / n:.2f} "
            f"policy_s_per_ep {r['pol'] / n:.2f} sim_s_per_ep "
            f"{r['sim'] / n:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=compare)
    s = sub.add_parser("summary")
    s.add_argument("shards", nargs="+")
    s.add_argument("--read-at", type=int, default=120, dest="read_at")
    s.add_argument("--per-shard", action="store_true", dest="per_shard")
    s.set_defaults(fn=summary)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

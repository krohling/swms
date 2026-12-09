"""Checks on results of eval_closed_loop_lt.py --log-cycles.

Result files only (no simulator, no model):
  python swm-next/swm_lora/check_log_cycles_lt.py <result.json> \
      [<result.json on the same seeds>]

For each file a --log-cycles run wrote:
  structure    every cycle carries oracle_t and, for all k proposals,
               cand_exec and cand_oracle
  pick replay  cand_exec[pick] against the entry's own oracle: the pick's
               first actions rolled out from the restored state against the
               same actions executed after the restore. The last cycle of a
               successful episode is left out (it stops at the action that
               brings the blocks together). PICK_REPLAY_EXACT when every
               other cycle agrees to the last logged digit, i.e. every
               proposal is rolled out from the state the pick is then
               executed from.
  decision     oracle_t of cycle c against the oracle of cycle c - 1: the
               proposals start from the state the previous executed actions
               left.
With two files, per seed: outcome, cycles and picks of both, the first cycle
whose oracle differs, which readings differ there and the largest difference
in the episode. Two unlogged results say whether the host replays an episode
at all; an unlogged and a logged one say where the logged episode leaves the
unlogged one.

A reading's peg is the pusher's commanded target (LTProbe.read takes it from
get_block_states(): the target at the reset plus the executed actions), not
where the pusher body is. Two runs that first differ in peg alone executed
different actions in that cycle: with the same picks, the base policy proposed
different ones.

Exit 0 when every logged file given passes structure and pick replay, 1
otherwise. The two-file comparison only reports.
"""
import json
import sys

import numpy as np


def vec(o):
    """An LTProbe reading as one vector (metres)."""
    return np.array([*o["b1"], *o["b2"], *o["peg"], o["dist"],
                     o["dist_peg_b1"]], float)


def gap(a, b):
    return float(np.abs(vec(a) - vec(b)).max())


def differing(a, b):
    """The readings of two LTProbe entries that differ, with sizes (mm)."""
    d = {p: 1000 * float(np.abs(np.subtract(a[p], b[p])).max())
         for p in ("b1", "b2", "peg", "dist", "dist_peg_b1")}
    return ", ".join(f"{p} {v:.1f}" for p, v in d.items() if v)


def check_logged(name, res):
    """Structure, pick replay and decision state of one logged result."""
    k = res["k"]
    eps = res["episodes_detail"]
    bad = replay = exact = dec = dec_exact = 0
    worst = worst_dec = 0.0
    first = []
    for e in eps:
        log = e["log"]
        if len(log) != e["cycles"]:
            bad += 1
            print(f"BAD_EPISODE seed {e['seed']}: {len(log)} entries, "
                  f"{e['cycles']} cycles")
        for i, c in enumerate(log):
            if (c["cycle"] != i or "oracle_t" not in c
                    or len(c.get("cand_exec", ())) != k
                    or len(c.get("cand_oracle", ())) != k
                    or not 0 <= c["pick"] < k):
                bad += 1
                print(f"BAD_CYCLE seed {e['seed']} cycle {i}: "
                      f"fields {sorted(c)}")
                continue
            if i:
                d = gap(c["oracle_t"], log[i - 1]["oracle"])
                dec += 1
                dec_exact += d == 0
                worst_dec = max(worst_dec, d)
            if e["success"] and i == len(log) - 1:
                continue        # may have stopped inside this cycle's actions
            d = gap(c["cand_exec"][c["pick"]], c["oracle"])
            replay += 1
            exact += d == 0
            worst = max(worst, d)
            if d and len(first) < 5:
                first.append((e["seed"], i, round(1000 * d, 2)))
    print(f"{name}: {len(eps)} episodes, lookahead {res['lookahead']}, "
          f"k {k}; structure {'OK' if not bad else f'{bad} PROBLEMS'}")
    print(f"  pick replay: {exact} of {replay} cycles identical, largest "
          f"difference {1000 * worst:.2f} mm"
          + (f"; first (seed, cycle, mm): {first}" if first else ""))
    print(f"  decision state: {dec_exact} of {dec} cycles identical, largest "
          f"difference {1000 * worst_dec:.2f} mm")
    ok = not bad and exact == replay
    print("  PICK_REPLAY_EXACT" if ok and replay else "  PICK_REPLAY_DIFFERS")
    return ok and replay > 0


def compare(name_a, a, name_b, b):
    """Per seed: are the two results the same episode?"""
    A = {e["seed"]: e for e in a["episodes_detail"]}
    B = {e["seed"]: e for e in b["episodes_detail"]}
    seeds = sorted(set(A) & set(B))
    print(f"\n{name_a} (a) vs {name_b} (b): {len(seeds)} seeds in both")
    print(f"{'seed':>8} {'a':>8} {'b':>8} {'cycles a/b':>11} {'same picks':>10} "
          f"{'first cycle apart':>18} {'largest, mm':>12}  differs there, mm")
    same_out = ident = 0
    for s in seeds:
        ea, eb = A[s], B[s]
        la, lb = ea["log"], eb["log"]
        n = min(len(la), len(lb))
        picks = all(la[i]["pick"] == lb[i]["pick"] for i in range(n))
        d = [gap(la[i]["oracle"], lb[i]["oracle"]) for i in range(n)]
        first = next((i for i, v in enumerate(d) if v > 0), None)
        there = ("" if first is None else
                 differing(la[first]["oracle"], lb[first]["oracle"]))
        same_out += ea["success"] == eb["success"]
        ident += first is None and len(la) == len(lb) and picks
        print(f"{s:>8} {'success' if ea['success'] else 'fail':>8} "
              f"{'success' if eb['success'] else 'fail':>8} "
              f"{f'{len(la)}/{len(lb)}':>11} {str(picks):>10} "
              f"{str(first):>18} {1000 * max(d, default=0.0):>12.2f}  {there}")
    print(f"same outcome: {same_out} of {len(seeds)}; identical in every "
          f"cycle: {ident} of {len(seeds)}")
    print(f"SR a {100 * np.mean([A[s]['success'] for s in seeds]):.1f}%  "
          f"b {100 * np.mean([B[s]['success'] for s in seeds]):.1f}%")


def main():
    names = sys.argv[1:3]
    assert names, __doc__
    res = [json.load(open(n)) for n in names]
    ok = True
    for n, r in zip(names, res):
        if r.get("log_cycles"):
            ok &= check_logged(n, r)
        else:
            print(f"{n}: unlogged result ({len(r['episodes_detail'])} "
                  f"episodes), nothing to check inside it")
    if len(res) == 2:
        compare(names[0], res[0], names[1], res[1])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

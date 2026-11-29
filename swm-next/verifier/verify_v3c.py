"""Checks on a v3c (hindsight) file, datagen_v3c.py's output.

Per episode, from the file alone:
  shapes; pick stream == RandomState(seed); trajs[c] == the first
  actions_per_cycle actions of the chunks picked at c..c+3 (tail chunks from
  tail_proposal_trajs); end_frames[c] == frames_t[c+4] (bytes) and
  end_qpos[c] == state_t_qpos[c+4]; the approach label of c == gate_raw[c+4];
  gate == EMA(gate_raw); score reconstructs; attrs.
With --replay N (needs the env, no judge): the first N episodes are run again
from reset with the stored executed actions and no judge or policy in the
loop; every stored state and frame (JPEG bytes) must come back identical.
With --rejudge N (needs the judge): the stored labels of N episodes are
recomputed one frame at a time from frames rebuilt by that replay.
With --v3b FILE: episodes present in both are compared (cycles, success,
label means, first cycle at which the visited states differ).

  PYTHONPATH=$PWD:$PWD/swm-next python swm-next/verifier/verify_v3c.py \
    datasets_swm/bg_v3c_k8uni_hs_s60000.h5 [--replay 3] [--rejudge 1] \
    [--v3b datasets_swm/bg_v3b_k8uni_s60000.h5] [--expect 2700]
"""
import argparse
import json
import sys

import h5py
import numpy as np


def check_episode(g, seed, recipe, bad):
    cfg = recipe["config"]
    n, L = cfg["actions_per_cycle"], recipe["lookahead"]
    span, k = L // n, recipe["k_proposed"]
    C = int(g.attrs["cycles"])

    def req(ok, msg):
        if not ok:
            bad.append(f"ep_{seed}: {msg}")
        return ok

    req(g.attrs["seed"] == seed and g.attrs["policy"] == "random", "attrs")
    req(g.attrs["tail_cycles"] == span - 1, "tail_cycles")
    req(1 <= C <= cfg["max_cycles"], f"cycles {C}")
    req(bool(g.attrs["success"]) == (g.attrs["done_step"] > 0), "done_step")
    if g.attrs["success"]:
        req((C - 1) * n < g.attrs["done_step"] <= C * n, "done_step vs C")
    else:
        req(C == cfg["max_cycles"], "failed episode shorter than max_cycles")
    shapes = dict(frames_t=(C,), end_frames=(C, 1), trajs=(C, 1, L, 5),
                  chunk_trajs=(C, 1, 16, 5), labels=(C, 1, 3), pick=(C,),
                  propensity=(C,), proposal_trajs=(C, k, 16, 5),
                  proposal_temps=(C, k), gate_raw=(C,), gate=(C,),
                  score=(C, 1), tail_pick=(span - 1,),
                  tail_proposal_trajs=(span - 1, k, 16, 5),
                  proposal_min_sep=(C,))
    for name, shp in shapes.items():
        if not req(name in g and g[name].shape == shp,
                   f"{name} shape {g[name].shape if name in g else None}"):
            return
    picks = np.concatenate([g["pick"][:], g["tail_pick"][:]])
    rng = np.random.RandomState(seed)
    req(all(int(rng.randint(k)) == int(p) for p in picks), "pick stream")
    props = np.concatenate([g["proposal_trajs"][:],
                            g["tail_proposal_trajs"][:]])
    ex = np.stack([props[c, picks[c], :n] for c in range(len(picks))])
    want = np.stack([ex[c:c + span].reshape(L, -1) for c in range(C)])
    req(np.array_equal(g["trajs"][:, 0], want), "trajs != executed actions")
    req(np.array_equal(g["chunk_trajs"][:, 0],
                       props[np.arange(C), picks[:C]]), "chunk_trajs")
    ft, ef = g["frames_t"][:], g["end_frames"][:, 0]
    req(all(ft[c + span].tobytes() == ef[c].tobytes()
            for c in range(C - span)), "end_frames[c] != frames_t[c+span]")
    for key in ("qpos", "qvel"):
        req(np.array_equal(g[f"end_{key}"][:C - span, 0],
                           g[f"state_t_{key}"][span:]), f"end_{key}")
    lab, gr, gt = g["labels"][:, 0], g["gate_raw"][:], g["gate"][:]
    req(np.isfinite(lab).all() and lab.min() >= 0 and lab.max() <= 1, "labels")
    if g.attrs["q_hold"] == g.attrs["q_approach"]:
        req(np.array_equal(lab[:, 0], lab[:, 2]), "hold label != approach")
        req(np.array_equal(lab[:C - span, 0], gr[span:]),
            "approach label != gate probe of the same frame")
    e, ema = None, []
    for r in gr:
        r = float(r)
        e = r if e is None else recipe["gate_alpha"] * r + (
            1 - recipe["gate_alpha"]) * e
        ema.append(e)
    req(np.allclose(gt, ema, atol=1e-6), "gate EMA")
    sc = (1 - gt) * lab[:, 0] + gt * (recipe["place_w"] * lab[:, 1]
                                      + recipe["hold_w"] * lab[:, 2])
    req(np.allclose(g["score"][:, 0], sc, atol=1e-6), "score")


def replay(f, recipe, seeds, rejudge):
    from swm.constants import ANSWER_OPTIONS
    from swm.utils.goal_generators import get_ogbench_goal
    from datagen import jpeg
    from mpc import make_env
    cfg = recipe["config"]
    n = cfg["actions_per_cycle"]
    span = recipe["lookahead"] // n
    env = make_env(cfg)
    goal = get_ogbench_goal("stack_blocks", env, None, ANSWER_OPTIONS,
                            {"block_combo": cfg["block_combo"]})
    judge = None
    if rejudge:
        from label_teacher import QwenJudge
        judge = QwenJudge(model_id=cfg["model_id"], device=cfg["device"])
    for i, seed in enumerate(seeds):
        g = f[f"ep_{seed}"]
        C = int(g.attrs["cycles"])
        picks = np.concatenate([g["pick"][:], g["tail_pick"][:]])
        props = np.concatenate([g["proposal_trajs"][:],
                                g["tail_proposal_trajs"][:]])
        frame = goal.reset_env(seed=seed)
        goal.reset_hook()
        frames, st_bad, fr_bad, done_step, step = [], 0, 0, -1, 0
        for c in range(C + span - 1):
            frames.append(np.asarray(frame, dtype=np.uint8))
            if c < C:
                s = env.get_state()
                st_bad += not (np.array_equal(s["qpos"], g["state_t_qpos"][c])
                               and np.array_equal(s["qvel"],
                                                  g["state_t_qvel"][c]))
                fr_bad += jpeg(frames[-1]).tobytes() != \
                    g["frames_t"][c].tobytes()
            for a in props[c, picks[c], :n]:
                frame = env.step(np.asarray(a))
                step += 1
                if done_step < 0 and c < C and goal.get_done():
                    done_step = step
        frames.append(np.asarray(frame, dtype=np.uint8))
        s = env.get_state()
        st_bad += not np.array_equal(s["qpos"], g["end_qpos"][C - 1, 0])
        fr_bad += jpeg(frames[-1]).tobytes() != \
            g["end_frames"][C - 1, 0].tobytes()
        line = (f"replay ep_{seed}: {C} cycles, states differing {st_bad}, "
                f"frames differing {fr_bad}, done_step {done_step} "
                f"(stored {int(g.attrs['done_step'])})")
        if judge is not None and i < rejudge:
            lab = g["labels"][:, 0]
            worst = 0.0
            for c in range(C):
                p, _ = judge.p_yes([frames[c + span]] * 2,
                                   [g.attrs["q_approach"], g.attrs["q_place"]])
                worst = max(worst, float(np.abs(p - lab[c, :2]).max()))
            line += f", rejudged one frame at a time: max |dp| {worst:.2e}"
        print(line, flush=True)


def compare_v3b(f, path, seeds):
    with h5py.File(path, "r") as b:
        both = [s for s in seeds if f"ep_{s}" in b]
        rows = []
        for s in both:
            g, h = f[f"ep_{s}"], b[f"ep_{s}"]
            m = min(g["state_t_qpos"].shape[0], h["state_t_qpos"].shape[0])
            same = np.all(g["state_t_qpos"][:m] == h["state_t_qpos"][:m],
                          axis=1)
            first = int(np.argmin(same)) if not same.all() else m
            rows.append((first, m, int(g.attrs["cycles"]),
                         int(h.attrs["cycles"]), bool(g.attrs["success"]),
                         bool(h.attrs["success"]),
                         np.array_equal(g["pick"][:m], h["pick"][:m])))
        r = np.array(rows, dtype=float)
        print(f"v3b comparison over {len(both)} shared episodes: "
              f"states identical through all shared cycles in "
              f"{int((r[:, 0] == r[:, 1]).sum())}; median first differing "
              f"cycle {np.median(r[:, 0]):.0f}; same pick stream in "
              f"{int(r[:, 6].sum())}; success v3c {r[:, 4].mean():.1%} / "
              f"v3b {r[:, 5].mean():.1%}; cycles v3c {r[:, 2].mean():.1f} / "
              f"v3b {r[:, 3].mean():.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file")
    ap.add_argument("--expect", type=int, default=None)
    ap.add_argument("--replay", type=int, default=0)
    ap.add_argument("--rejudge", type=int, default=0)
    ap.add_argument("--v3b", default=None)
    args = ap.parse_args()
    bad = []
    with h5py.File(args.file, "r") as f:
        assert f.attrs["label_mode"] == "hindsight" and \
            int(f.attrs["schema_version"]) == 3
        recipe = json.loads(f.attrs["recipe"])
        seeds = sorted(int(e[3:]) for e in f)
        cyc = succ = 0
        lab = []
        for s in seeds:
            g = f[f"ep_{s}"]
            check_episode(g, s, recipe, bad)
            cyc += int(g.attrs["cycles"])
            succ += bool(g.attrs["success"])
            lab.append(g["labels"][:, 0, :2].mean(0) * g.attrs["cycles"])
        lab = np.sum(lab, 0) / cyc
        print(f"{args.file}: {len(seeds)} episodes (seeds {seeds[0]}-"
              f"{seeds[-1]}), {cyc} cycles, success {succ/len(seeds):.1%}, "
              f"label means approach {lab[0]:.4f} place {lab[1]:.4f}")
        if args.expect is not None and (
                len(seeds) != args.expect
                or seeds != list(range(seeds[0], seeds[0] + args.expect))):
            bad.append(f"episode count {len(seeds)} != {args.expect} "
                       "or seeds not contiguous")
        if args.v3b:
            compare_v3b(f, args.v3b, seeds)
        if args.replay:
            replay(f, recipe, seeds[:args.replay], args.rejudge)
    for b in bad[:20]:
        print("BAD", b)
    print("VERIFY_FAILED" if bad else "VERIFY_OK", len(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

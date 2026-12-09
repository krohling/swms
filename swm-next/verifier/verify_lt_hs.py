"""Verifier for a hindsight LangTable unit file (merge_lt_hs.py; schema 3,
variant lt1, label_mode hindsight).

Structure, label and chain checks need only h5py. The chain checks are the
hindsight construction itself: the trajectory of cycle c is the first
actions_per_cycle actions of the chunks picked at c .. c+span-1, and its end
frame / state / truth are those of the boundary of cycle c+span.

The block-jump check bounds how far a block moves between the starts of two
consecutive cycles: 0.25 m, or the length of the pusher's commanded path over
the cycle's executed actions plus 0.05 m where that is longer. The path is
rebuilt from the stored commanded target at the cycle start (the peg columns
of oracle_t) and the executed actions, the way the simulator steps it (target
+ action, clipped to the workspace), and it raises the limit only where it
ends at the stored target of the next cycle start. The fixed 0.25 m was set
for 2 executed actions a cycle; over a whole 16-action plan a real push can be
longer. Measured 2026-12-09 on the whole-proposal set (7,349 units, 2,578,891
transitions): the rebuilt target equals the stored one to 6e-8 m everywhere,
no block that moves over 0.05 m gets more than 0.006 m further than the
commanded path, and the four transitions over 0.25 m (0.254-0.310 m) have
commanded paths of 0.417-0.466 m.

--replay N also needs the simulator: the FIRST N episodes of the unit are run
again in one fresh environment, in the order the generator ran them, with the
stored executed actions (no policy, no judge, no restore) and every boundary
is compared with the file. Nothing is restored, so this is a plain rerun.
It has to start at the unit's first episode: LangTable's reset is not a pure
function of the seed. The scene it leaves depends slightly (up to a few mm)
on the state the previous episode ended in, so a later episode rerun in a
fresh environment starts from a slightly different scene and drifts away,
while the same episodes rerun in sequence are exact (measured 2026-11-30:
episodes 0-3 of a unit, 0 m and all frames byte-identical; episode 27 alone,
up to 0.2 m).

--rewind FILE compares with the rewind unit of the same seeds (datagen_lt.py):
same task and questions, same pick stream (checked); the cycle-0 scene is
reported only (count equal to 1e-5 m, count at or over REWIND_SCENE_TOL, max).
The scenes are not bit-equal for the reason above: the episode before ended
in a different state in the two sets (measured: 69% of episodes equal to
1e-5 m, most of the rest a few mm apart, rarely a different layout).

Prints one line per check, then a STATS json line; exit code 1 on any FAIL.

  python swm-next/verifier/verify_lt_hs.py <unit>.h5 \
      --task green_cube_blue_moon --seed-start 200000 --episodes 54 --replay 2
"""
import argparse
import json
import sys

import h5py
import numpy as np

from verify_dataset_lt import DONE_DIST, EDGE, Report, decode  # noqa: E402

EXPECT = dict(  # dataset -> trailing shape after the cycle axis (None = vlen)
    frames_t=None, state_t_pkl=None, end_frames=(1,), end_state_pkl=(1,),
    labels=(1, 3), label_mass=(1, 2), score=(1,), pick=(), propensity=(),
    proposal_min_sep=(), oracle_t=(8,), oracle_end=(1, 8), end_done=(1,))
REPLAY_POS_TOL = 1e-5      # m, a rerun from reset against the stored truth
REWIND_SCENE_TOL = 1e-2    # m, cycle-0 scene against the rewind unit's
FRAME_TOL = 4.0            # mean |re-render - stored JPEG| per channel, 0-255
BLOCK_JUMP = 0.25          # m, a block coordinate between two cycle starts
PATH_MARGIN = 0.05         # m, past the pusher's commanded path in the cycle
PUSHER_TOL = 1e-5          # m, rebuilt commanded target against the stored one
WORKSPACE = ((0.15, -0.3048), (0.6, 0.3048))   # language_table WORKSPACE_BOUNDS


def blob_eq(a, b):
    return np.asarray(a, np.uint8).tobytes() == np.asarray(b, np.uint8).tobytes()


def block_moves(ot, acts):
    """Per pair of consecutive cycle starts: the largest change of a block
    coordinate and its limit. ot (C, 8) is the truth at the cycle starts
    (blocks in columns 0-3, the pusher's commanded target in 4-5), acts
    (C, n, 2) the executed actions."""
    t = ot[:-1, 4:6].astype(np.float64)
    path = np.zeros(len(t))
    for i in range(acts.shape[1]):
        # language_table _step_robot_and_sim: target + action, clipped
        t2 = np.clip(t + acts[:-1, i], *WORKSPACE)
        path += np.linalg.norm(t2 - t, axis=1)
        t = t2
    known = np.abs(t - ot[1:, 4:6]).max(1) < PUSHER_TOL
    limit = np.where(known, np.maximum(BLOCK_JUMP, path + PATH_MARGIN), BLOCK_JUMP)
    return np.abs(np.diff(ot[:, :4], axis=0)).max(1), limit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path")
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--replay", type=int, default=0,
                    help="episodes to run again from reset")
    ap.add_argument("--rewind", default=None,
                    help="the rewind unit of the same seeds")
    args = ap.parse_args()
    rep = Report()

    with h5py.File(args.path, "r") as h5:
        a = dict(h5.attrs)
        recipe = json.loads(a.get("recipe", "{}"))
        k = int(a.get("n_proposed", 0))
        L = int(a.get("lookahead", 0))
        cfg = recipe.get("config", {})
        max_cycles = int(cfg.get("max_cycles", 0))
        n_exec = int(cfg.get("actions_per_cycle", 0))
        rep(a.get("schema_version") == 3 and a.get("schema_variant") == "lt1"
            and a.get("env") == "lang_table" and a.get("k") == 1
            and a.get("label_mode") == "hindsight"
            and recipe.get("label_mode") == "hindsight"
            and bool(a.get("dry_run")) is False, "file attrs schema")
        rep(a.get("task") == args.task, "file attrs task", str(a.get("task")))
        rep(all(a.get(x) for x in ("label_host", "label_device",
                                   "label_transformers")),
            "label provenance attrs",
            f"{a.get('label_host')} {a.get('label_device')} "
            f"transformers {a.get('label_transformers')}")
        temps = np.asarray(a.get("temps", []), np.float32)
        rep(k > 1 and len(temps) == k and np.allclose(
            temps, [i * 2.0 / (k - 1) for i in range(k)]),
            "temperature ladder", f"k={k}")
        rep(a.get("pick_rule") == "uniform" and a.get("frame_codec") == "jpeg_q90",
            "pick rule and frame codec")
        ok_span = n_exec > 0 and L > 0 and L % n_exec == 0
        rep(ok_span, "lookahead is whole cycles", f"{L} / {n_exec}")
        span = L // n_exec if ok_span else 1
        tail = span - 1

        want = [f"ep_{s}" for s in range(args.seed_start,
                                         args.seed_start + args.episodes)]
        have = sorted(h5.keys())
        rep(sorted(want) == have, "episode set",
            f"{len(have)} groups, expected {len(want)}")

        n_cyc = n_succ = 0
        picks = np.zeros(max(k, 1), np.int64)
        P, M, O_t, O_end, DONE = [], [], [], [], []
        struct_bad, value_bad, chain_bad = [], [], []
        far = []      # block moves over BLOCK_JUMP that the commanded path allows
        frame_bytes = 0
        questions = set()
        names_ok = [n for n in want if n in h5]
        for name in names_ok:
            g = h5[name]
            ga = dict(g.attrs)
            C = int(ga.get("cycles", -1))
            miss = [d for d in list(EXPECT) + [
                "trajs", "chunk_trajs", "proposal_trajs", "proposal_temps",
                "tail_proposal_trajs", "tail_pick"] if d not in g]
            if miss or C < 1:
                struct_bad.append(f"{name} missing {miss} cycles {C}")
                continue
            for d, tl in EXPECT.items():
                if g[d].shape != (C,) + (tl or ()):
                    struct_bad.append(f"{name}/{d} shape {g[d].shape}")
            H, A = g["trajs"].shape[2:]
            if g["trajs"].shape != (C, 1, H, A) or H < L or \
                    g["chunk_trajs"].shape != (C, 1, H, A) or \
                    g["proposal_trajs"].shape != (C, k, H, A) or \
                    g["proposal_temps"].shape != (C, k) or \
                    g["tail_proposal_trajs"].shape != (tail, k, H, A) or \
                    g["tail_pick"].shape != (tail,) or \
                    int(ga.get("tail_cycles", -1)) != tail:
                struct_bad.append(f"{name} traj / tail shapes")
                continue
            lab = g["labels"][:]
            mass = g["label_mass"][:]
            pick = g["pick"][:].astype(int)
            tpick = g["tail_pick"][:].astype(int)
            trajs, chunks = g["trajs"][:, 0], g["chunk_trajs"][:, 0]
            props, tprops = g["proposal_trajs"][:], g["tail_proposal_trajs"][:]
            succ = bool(ga.get("success"))
            ds = int(ga.get("done_step", -2))
            if not (C <= max_cycles and (succ or C == max_cycles)):
                value_bad.append(f"{name} cycles {C} success {succ}")
            # the labeled cycles end with the cycle in which the task got done
            if succ != (ds > 0) or (succ and -(-ds // n_exec) != C):
                value_bad.append(f"{name} done_step {ds} vs cycles {C}")
            if int(ga.get("seed", -1)) != int(name[3:]) or ga.get("policy") != "random":
                value_bad.append(f"{name} seed/policy attr")
            if ga.get("q_approach") != ga.get("q_touch") or \
                    ga.get("q_place") != ga.get("q_closer"):
                value_bad.append(f"{name} question attrs")
            questions.add((ga.get("q_touch"), ga.get("q_closer")))
            if not (np.isfinite(lab).all() and lab.min() >= 0 and lab.max() <= 1):
                value_bad.append(f"{name} labels outside [0, 1]")
            if not np.array_equal(lab[:, :, 2], lab[:, :, 0]):
                value_bad.append(f"{name} hold column != touch column")
            if not (np.isfinite(mass).all() and mass.min() > 0.5
                    and mass.max() <= 1.001):
                value_bad.append(f"{name} judge mass {mass.min():.3f}")
            sc = 0.8 * lab[:, 0, 0] + 0.2 * lab[:, 0, 1]
            if not np.allclose(g["score"][:, 0], sc, atol=1e-5):
                value_bad.append(f"{name} score")
            if pick.min() < 0 or pick.max() >= k or (
                    tail and (tpick.min() < 0 or tpick.max() >= k)) or \
                    not np.array_equal(chunks, props[np.arange(C), pick]):
                value_bad.append(f"{name} pick / picked chunk")
            if not np.allclose(g["proposal_temps"][:], temps[None]):
                value_bad.append(f"{name} proposal temps")
            if not np.allclose(g["propensity"][:], 1.0 / k):
                value_bad.append(f"{name} propensity")
            ot, oe = g["oracle_t"][:], g["oracle_end"][:, 0]
            if not (np.isfinite(ot).all() and np.isfinite(oe).all()):
                value_bad.append(f"{name} oracle not finite")

            # --- the hindsight chain ---
            ex = np.concatenate([
                chunks[:, :n_exec],
                tprops[np.arange(tail), tpick, :n_exec]])       # (C+tail,n,A)
            built = np.stack([ex[c:c + span].reshape(L, A) for c in range(C)])
            if not np.array_equal(trajs[:, :L], built):
                chain_bad.append(f"{name} trajs != executed actions")
            if H > L and np.abs(trajs[:, L:]).max() > 0:
                chain_bad.append(f"{name} trajs rows past lookahead not zero")
            ft, fe = g["frames_t"][:], g["end_frames"][:, 0]
            st, se = g["state_t_pkl"][:], g["end_state_pkl"][:, 0]
            n_in = max(C - span, 0)
            if n_in and not (
                    np.array_equal(oe[:n_in], ot[span:])
                    and all(blob_eq(fe[c], ft[c + span]) for c in range(n_in))
                    and all(blob_eq(se[c], st[c + span]) for c in range(n_in))):
                chain_bad.append(f"{name} end of c != start of c+span")
            if C > 1:
                move, limit = block_moves(ot, chunks[:, :n_exec, :2])
                for c in np.nonzero(move > limit)[0][:1]:
                    chain_bad.append(
                        f"{name} block jump between cycles (c{c}: "
                        f"{move[c]:.3f} m, limit {limit[c]:.3f} m)")
                far += move[(move > BLOCK_JUMP) & (move <= limit)].tolist()
            if ((g["end_done"][:, 0] != (oe[:, 6] < DONE_DIST))
                    & (np.abs(oe[:, 6] - DONE_DIST) > EDGE)).any():
                value_bad.append(f"{name} end_done vs end distance")
            # no labeled cycle starts from a done state (the episode stops
            # with the cycle in which the task gets done)
            if (ot[:, 6] < DONE_DIST - EDGE).any():
                value_bad.append(f"{name} a labeled cycle starts done")
            frame_bytes += sum(len(x) for x in ft) + sum(len(x) for x in fe)
            np.add.at(picks, pick, 1)
            n_cyc += C
            n_succ += succ
            P.append(lab[:, 0, :2]); M.append(mass[:, 0])
            O_t.append(ot); O_end.append(oe); DONE.append(g["end_done"][:, 0])

        rep(not struct_bad, "datasets and shapes", "; ".join(struct_bad[:3]))
        rep(not value_bad, "values", "; ".join(value_bad[:3]))
        rep(not chain_bad, "hindsight chain", "; ".join(chain_bad[:3]))
        if far:
            print(f"INFO block moves over {BLOCK_JUMP:g} m between cycle starts, "
                  f"within the pusher's commanded path: {len(far)}, max "
                  f"{max(far):.3f} m", flush=True)
        rep(len(questions) == 1, "one question pair per file",
            str(sorted(questions))[:160])
        if n_cyc:
            exp = n_cyc / k
            chi2 = float(((picks - exp) ** 2 / exp).sum())
            rep(chi2 < 40, "uniform pick", f"counts {picks.tolist()} chi2 {chi2:.1f}")

        ns = int(a.get("judge_native_scale", 1))
        dec_bad = []
        for name in names_ok[:: max(1, len(names_ok) // 6)]:
            g = h5[name]
            for c in {0, int(g.attrs["cycles"]) - 1}:
                f0, f1 = decode(g["frames_t"][c]), decode(g["end_frames"][c, 0])
                if f0.shape != (180 * ns, 320 * ns, 3) or f1.shape != f0.shape:
                    dec_bad.append(f"{name} c{c} {f0.shape} {f1.shape}")
        rep(not dec_bad, "frames decode at judge scale", "; ".join(dec_bad[:3]))

        stats = dict(path=args.path, task=args.task, episodes=len(have),
                     success_rate=round(n_succ / max(len(have), 1), 4),
                     cycles=n_cyc, examples=2 * n_cyc,
                     cycles_per_episode=round(n_cyc / max(len(have), 1), 2),
                     frame_kb_per_cycle=round(frame_bytes / max(n_cyc, 1) / 1024, 1),
                     far_block_moves=len(far))
        if n_cyc and not struct_bad:
            P, M = np.concatenate(P), np.concatenate(M)
            O_t, O_end = np.concatenate(O_t), np.concatenate(O_end)
            DONE = np.concatenate(DONE)
            closer = O_end[:, 6] < O_t[:, 6] - 1e-4
            stats.update(
                touch_pos_share=round(float((P[:, 0] > 0.5).mean()), 4),
                touch_mean=round(float(P[:, 0].mean()), 4),
                closer_pos_share=round(float((P[:, 1] > 0.5).mean()), 4),
                closer_mean=round(float(P[:, 1].mean()), 4),
                mass_mean=[round(float(x), 4) for x in M.mean(0)],
                sim_done_share=round(float(DONE.mean()), 4),
                sim_closer_share=round(float(closer.mean()), 4),
                touch_agrees_done=round(float(((P[:, 0] > 0.5) == DONE).mean()), 4),
                touch_mean_when_done=round(float(P[DONE, 0].mean()), 4) if DONE.any() else None,
                touch_mean_when_not=round(float(P[~DONE, 0].mean()), 4) if (~DONE).any() else None,
                closer_agrees_sim=round(float(((P[:, 1] > 0.5) == closer).mean()), 4))

        if args.rewind and names_ok and not struct_bad:
            stats.update(compare_rewind(h5, args.rewind, names_ok, rep))
        if args.replay > 0 and names_ok and not struct_bad:
            stats.update(run_replay(h5, names_ok, cfg, ns, n_exec, span,
                                    args.replay, rep))
        print("STATS " + json.dumps(stats), flush=True)
    print("VERIFY_PASS" if rep.bad == 0 else f"VERIFY_FAIL ({rep.bad} checks)",
          flush=True)
    return 0 if rep.bad == 0 else 1


def compare_rewind(h5, path, names, rep):
    n = n_pick = 0
    d0 = []
    with h5py.File(path, "r") as r:
        same_task = r.attrs.get("task") == h5.attrs.get("task")
        for name in names:
            if name not in r:
                continue
            g, q = h5[name], r[name]
            n += 1
            c = min(int(g.attrs["cycles"]), int(q.attrs["cycles"]))
            n_pick += np.array_equal(g["pick"][:c], q["pick"][:c]) and \
                g.attrs["q_touch"] == q.attrs["q_touch"] and \
                g.attrs["q_closer"] == q.attrs["q_closer"]
            d0.append(float(np.abs(g["oracle_t"][0] - q["oracle_t"][0]).max()))
    n_eq = sum(d < 1e-5 for d in d0)
    n_far = sum(d >= REWIND_SCENE_TOL for d in d0)
    # The scene is reported, not gated (Kevin 2026-11-30): the reset can now and
    # then draw a different layout after a different previous episode (one
    # episode of b0_yellow_star_blue_cube_c9, 0.32 m); that episode is still valid.
    rep(same_task and n > 0 and n_pick == n,
        "same task and pick stream as the rewind unit",
        f"{n} shared episodes, {n_pick} with equal picks and questions")
    print(f"INFO cycle-0 scene vs the rewind unit: equal to 1e-5 m in {n_eq} of {n}, "
          f"{n_far} at or over {REWIND_SCENE_TOL:g} m, diff max "
          f"{max(d0) if d0 else float('nan'):.1e} m", flush=True)
    return dict(rewind_shared=n, rewind_scene_equal=n_eq, rewind_scene_far=n_far,
                rewind_scene_max_m=max(d0) if d0 else None)


def run_replay(h5, names, cfg, ns, n_exec, span, n_eps, rep):
    sys.dont_write_bytecode = True
    from swm.constants import ANSWER_OPTIONS
    from swm.utils.goal_generators import get_lang_table_goal
    from datagen import jpeg
    from datagen_lt import oracle_vec
    from mpc import make_lt_env

    env = make_lt_env(cfg)
    goal = get_lang_table_goal("block_to_block", env, None, ANSWER_OPTIONS,
                               {"block_combo": list(cfg["block_combo"]),
                                "ood": bool(cfg.get("ood", False))})
    pick = names[:n_eps]          # in generation order, from the first one
    d_pos, f_diff, n_b, n_same = [], [], 0, 0
    for name in pick:
        g = h5[name]
        seed, C = int(g.attrs["seed"]), int(g.attrs["cycles"])
        b1, b2 = g.attrs["block1"], g.attrs["block2"]
        np.random.seed((seed * 7919 + 29) % 2**31)
        env.env._rng.seed(seed)
        goal.reset_env(seed=seed)
        chunks = g["chunk_trajs"][:, 0, :n_exec]
        ot, oe = g["oracle_t"][:], g["oracle_end"][:, 0]
        ft, fe = g["frames_t"][:], g["end_frames"][:, 0]
        tp, tpick = g["tail_proposal_trajs"][:], g["tail_pick"][:].astype(int)
        acts = np.concatenate([chunks, tp[np.arange(span - 1), tpick, :n_exec]])
        for b in range(C + span):               # boundary b, then cycle b
            # an episode shorter than the lookahead (C < span) stores nothing
            # for boundaries C..span-1: those are stepped through, not compared
            if b < C or b >= span:
                truth, blob = (ot[b], ft[b]) if b < C else (oe[b - span],
                                                            fe[b - span])
                d_pos.append(float(np.abs(
                    oracle_vec(env, b1, b2).astype(np.float32) - truth).max()))
                fr = env.get_judge_frame(ns)
                f_diff.append(float(np.abs(
                    fr.astype(np.float32) - decode(blob)).mean()))
                n_same += np.asarray(jpeg(fr), np.uint8).tobytes() == \
                    np.asarray(blob, np.uint8).tobytes()
                n_b += 1
            if b < C + span - 1:
                for act in acts[b]:
                    env.step(np.asarray(act))
    d_pos, f_diff = np.asarray(d_pos), np.asarray(f_diff)
    rep(d_pos.max() < REPLAY_POS_TOL,
        "replay from reset: stored truth at every boundary",
        f"max {d_pos.max():.1e} m over {n_b} boundaries of {len(pick)} episodes")
    rep(f_diff.max() < FRAME_TOL, "replay from reset: stored frames",
        f"mean abs diff max {f_diff.max():.2f}, {n_same} of {n_b} JPEG "
        f"byte-identical")
    return dict(replay_episodes=len(pick), replay_boundaries=n_b,
                replay_pos_max_m=float(d_pos.max()),
                replay_frames_identical=int(n_same))


if __name__ == "__main__":
    raise SystemExit(main())

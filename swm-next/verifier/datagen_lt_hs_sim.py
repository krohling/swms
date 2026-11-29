"""LangTable k=1 generation WITHOUT rewind ("hindsight", Kevin 2026-11-29),
step 1 of 3: the episodes, with no judge and no simulator restore.

datagen_lt.py labels a state by rolling the picked chunk out `lookahead` steps
from a saved simulator state and rewinding. A real robot cannot rewind. Here
the episode simply runs, as in the eval and as datagen_lt.py's executed
actions do (k proposals on the temperature ladder, one picked uniformly, its
first `actions_per_cycle` actions executed, re-plan), and the example of
cycle c is built afterwards from what really happened:

    trajectory = the `lookahead` actions actually executed from cycle c on
                 (the first actions_per_cycle actions of the chunks picked at
                 c .. c+span-1, span = lookahead / actions_per_cycle)
    end frame  = the real frame `lookahead` steps later (= the frame at the
                 start of cycle c+span)

So that the last cycles have their `lookahead` steps, the episode runs
span-1 cycles past the point where datagen_lt.py stops (task done or
max_cycles); those tail cycles are not examples. The cycle in which the task
is done is completed (datagen_lt.py breaks inside it). Same seeds, same RNG
streams and the same policy calls as datagen_lt.py: the scene and the pick
stream of an episode are the rewind set's, the visited states are not
guaranteed to be (no restore happens here).

This file writes a "sim shard" for one unit: everything except the judge's
answers, with the cycle-boundary frames stored RAW at judge scale (the judge
reads raw renders; the JPEG copy is what training sees). label_lt_hs.py adds
the answers, merge_lt_hs.py writes the unit file (schema lt1 + hindsight).

Sim shard (HDF5), C = labeled cycles, T = span-1, F = C + span boundaries:
  ep_<seed>/frames_raw (F,h,w,3) uint8 gzip   judge-scale render per boundary
            oracle (F,8) float64, done (F,) bool, state_pkl (F,) vlen
            picks (C+T,), proposals (C+T,k,H,A) float32, min_sep (C+T,)
            attrs: seed, success, cycles, tail_cycles, done_step, final_dist,
                   q_touch, q_closer, block1, block2, secs_policy, secs_sim
  file attrs: `lt_attrs` (json: the file attrs of the unit), seed_start,
              episodes, sim_complete

Usage:
  PYTHONPATH=<language-table>:.:swm-next:swm-next/verifier \
  python swm-next/verifier/datagen_lt_hs_sim.py \
      --config swm-next/configs/verifier_mpc_lt_green_cube_blue_moon.yaml \
      --set device=cpu --episodes 54 --seed-start 200000 --out <unit>.sim.h5
Written as <out>.part, renamed when the last episode is in; a rerun skips a
finished shard and resumes a partial one.
"""
import argparse
import json
import os
import time

import h5py
import numpy as np
import torch
import yaml

from swm.constants import ANSWER_OPTIONS
from swm.diffusion_policy import DiffusionPolicy

from datagen_lt import EVAL_SEEDS, ladder, oracle_vec, pack_state  # noqa: E402
from mpc import build_lt_questions, make_lt_env  # noqa: E402


def sim_episode(h5, env, goal, cfg, seed, k, temps, lookahead):
    # the RNG streams of datagen_lt.run_episode
    torch.manual_seed((seed * 7919 + 17) % 2**31)
    np.random.seed((seed * 7919 + 29) % 2**31)
    rng = np.random.RandomState(seed)
    env.env._rng.seed(seed)
    frame = goal.reset_env(seed=seed)
    policy = DiffusionPolicy.load(cfg["diffusion_path"], device=cfg["device"])
    policy.add_obs(frame)
    (q_touch, _, _), (q_closer, _, _) = build_lt_questions(goal)
    b1, b2 = goal.info.block1, goal.info.block2
    n_exec = cfg["actions_per_cycle"]
    ns = int(cfg.get("judge_native_scale", 1))
    assert lookahead % n_exec == 0, "lookahead must be whole cycles"
    span = lookahead // n_exec
    tail = span - 1

    frames, oracle, dones, states = [], [], [], []
    picks, proposals, min_sep = [], [], []
    secs = dict(policy=0.0, sim=0.0)

    def boundary():
        frames.append(env.get_judge_frame(ns))
        oracle.append(oracle_vec(env, b1, b2))
        dones.append(bool(goal.get_done()))
        states.append(pack_state(env.get_state()))

    done, done_step, final_dist, n_lab, step, cycle = False, -1, None, None, 0, 0
    while True:
        torch.manual_seed(hash((seed, cycle)) % 2**31)
        t0 = time.perf_counter()
        candidates = np.asarray(policy.sample_trajs(k, temperatures=temps),
                                dtype=np.float32)
        secs["policy"] += time.perf_counter() - t0
        assert candidates.shape[1] >= n_exec
        pick = int(rng.randint(k))
        chosen = candidates[pick]
        dd = np.sqrt(((candidates[:, None] - candidates[None, :]) ** 2
                      ).sum(-1)).mean(-1)
        np.fill_diagonal(dd, np.inf)
        min_sep.append(float(dd.min()))
        picks.append(pick)
        proposals.append(candidates)

        t0 = time.perf_counter()
        boundary()
        for a in chosen[:n_exec]:
            frame = env.step(np.asarray(a))
            policy.add_obs(frame)
            step += 1
            if not done and n_lab is None and goal.get_done():
                done, done_step = True, step
                final_dist = float(oracle_vec(env, b1, b2)[6])
        secs["sim"] += time.perf_counter() - t0
        cycle += 1
        if n_lab is None and (done or cycle >= cfg["max_cycles"]):
            n_lab = cycle                   # datagen_lt.py stops here
            if final_dist is None:
                final_dist = float(oracle_vec(env, b1, b2)[6])
        if n_lab is not None and cycle >= n_lab + tail:
            break
    boundary()

    C = n_lab
    assert len(frames) == C + span and len(picks) == C + tail
    grp = h5.create_group(f"_tmp_ep_{seed}")
    grp.create_dataset("frames_raw", data=np.stack(frames),
                       compression="gzip", compression_opts=4, shuffle=True)
    grp.create_dataset("oracle", data=np.stack(oracle))
    grp.create_dataset("done", data=np.asarray(dones, bool))
    d = grp.create_dataset("state_pkl", (len(states),),
                           dtype=h5py.vlen_dtype(np.uint8))
    for i, v in enumerate(states):
        d[i] = v
    grp.create_dataset("picks", data=np.asarray(picks, dtype=np.int8))
    grp.create_dataset("proposals", data=np.stack(proposals))
    grp.create_dataset("min_sep", data=np.asarray(min_sep, np.float32))
    grp.attrs.update(dict(
        seed=seed, success=bool(done), cycles=C, tail_cycles=tail,
        done_step=done_step, final_dist=final_dist, q_touch=q_touch,
        q_closer=q_closer, block1=str(b1), block2=str(b2),
        secs_policy=secs["policy"], secs_sim=secs["sim"]))
    h5.move(f"_tmp_ep_{seed}", f"ep_{seed}")
    h5.flush()
    return done, C, secs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lookahead", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-state", default="", dest="code_state")
    ap.add_argument("--set", action="append", default=[], dest="overrides",
                    metavar="KEY=VALUE")
    args = ap.parse_args()

    if os.path.exists(args.out):
        print(f"SIM_DONE (exists) -> {args.out}", flush=True)
        return
    cfg = yaml.safe_load(open(args.config))
    for kv in args.overrides:
        key, val = kv.split("=", 1)
        cfg[key] = yaml.safe_load(val)
    assert cfg.get("env_type") == "lang_table", "LangTable configs only"
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    assert not set(seeds) & set(EVAL_SEEDS), \
        "seed range overlaps 6000-6249 (reserved for evaluation)"
    temps = ladder(args.k)
    arm = f"lt_v3c_k{args.k}_ladder_uniform_hindsight"

    import sys
    sys.dont_write_bytecode = True
    from swm.utils.goal_generators import get_lang_table_goal
    env = make_lt_env(cfg)
    goal = get_lang_table_goal("block_to_block", env, None, ANSWER_OPTIONS,
                               {"block_combo": list(cfg["block_combo"]),
                                "ood": bool(cfg.get("ood", False))})

    # the file attrs of the unit (datagen_lt.py's, plus the hindsight marks)
    lt_attrs = dict(
        env="lang_table", task="_".join(cfg["block_combo"]), k=1,
        n_proposed=args.k, pick_rule="uniform", temp_schedule="ladder",
        lookahead=args.lookahead, temps=temps, arm=arm,
        model_id=cfg["model_id"], schema_version=3, schema_variant="lt1",
        label_mode="hindsight", frame_codec="jpeg_q90",
        judge_native_scale=int(cfg.get("judge_native_scale", 1)),
        dry_run=False, code_state=args.code_state,
        recipe=json.dumps(dict(
            config=cfg, k_proposed=args.k, lookahead=args.lookahead,
            temp_schedule="ladder", pick_rule="uniform",
            label_mode="hindsight", w_touch=0.8, w_closer=0.2,
            label_columns=["touching", "closer", "touching"])))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    part = args.out + ".part"
    if os.path.exists(part):
        try:                        # a file left by a killed run may be broken
            with h5py.File(part, "r") as h5:
                print(f"resuming {part}: {len(h5.keys())} groups", flush=True)
        except OSError as e:
            os.replace(part, f"{part}.bad{int(time.time())}")
            print(f"unreadable {part} ({e}); set aside, starting the unit "
                  f"again", flush=True)
    with h5py.File(part, "a") as h5:
        for name in [n for n in h5 if n.startswith("_tmp_")]:
            del h5[name]            # an episode a killed run did not finish
        h5.attrs.update(dict(lt_attrs=json.dumps(lt_attrs),
                             seed_start=args.seed_start,
                             episodes=args.episodes, sim_complete=False))
        wins = n_new = 0
        for i, seed in enumerate(seeds):
            if f"ep_{seed}" in h5:
                print(f"[{i+1}/{args.episodes}] ep_{seed} exists, skip",
                      flush=True)
                continue
            t0 = time.perf_counter()
            success, cycles, secs = sim_episode(
                h5, env, goal, cfg, seed, args.k, temps, args.lookahead)
            wall = time.perf_counter() - t0
            wins += success
            n_new += 1
            print(f"[{i+1}/{args.episodes}] seed {seed} ({arm}, sim): "
                  f"{'success' if success else 'fail'} @ {cycles} "
                  f"(SR {wins/n_new:.0%}) {wall:.0f}s [policy "
                  f"{secs['policy']:.0f} sim {secs['sim']:.0f}]", flush=True)
        h5.attrs["sim_complete"] = True
    os.replace(part, args.out)
    print(f"SIM_DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

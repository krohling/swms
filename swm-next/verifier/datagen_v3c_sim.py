"""v3c generation, split in two (Kevin 2026-11-29): hindsight labels feed
nothing back into the episode, so the episodes can be simulated first, many
processes in parallel and without the judge, and labelled afterwards in big
batches on a GPU.

  1. datagen_v3c_sim.py   (this file)  episodes -> a "sim shard": everything
     datagen_v3c.run_episode collects before it calls the judge, with the
     cycle-boundary frames stored RAW (lossless; the judge reads raw frames,
     the JPEG copy is only what training sees).
  2. label_v3c.py         judge over the boundary frames of a shard -> a small
     labels file (needs no simulator).
  3. merge_v3c.py         shards + labels -> the v3c file, written exactly as
     datagen_v3c.py writes it (verify_v3c.py checks it the same way).

The episode loop below is datagen_v3c.run_episode's, line for line, up to the
judge call: same RNG streams, same policy calls, same order of env steps. An
episode simulated here is the episode datagen_v3c.py would have run.

Sim shard (HDF5), F = C + span boundary frames, T = span - 1 tail cycles:
  ep_<seed>/frames_raw (F,H,W,3) uint8 gzip, qpos/qvel (F,...),
            picks (C+T,), proposals (C+T,k,H,A) float32, min_sep (C+T,)
            attrs: seed, success, cycles (= C), done_step, tail_cycles
  file attrs: `v3c_attrs` (json: the attrs datagen_v3c.py puts on its file),
            q_approach, q_place, q_hold, seed_start, episodes, sim_complete

Usage:
  PYTHONPATH=$PWD:$PWD/swm-next python swm-next/verifier/datagen_v3c_sim.py \
    --config swm-next/configs/datagen_v3c.yaml --seed-start 105400 \
    --episodes 100 --out datasets_swm/v3c_sim/s105400/sim_105400.h5
The shard is written as <out>.part and renamed when its last episode is in;
a rerun skips a finished shard and resumes a partial one.
"""
import argparse
import json
import os

import h5py
import numpy as np
import torch
import yaml

from swm.constants import ANSWER_OPTIONS
from swm.diffusion_policy import DiffusionPolicy
from swm.utils.goal_generators import get_ogbench_goal

from datagen import GATE_ALPHA, HOLD_W, PLACE_W  # noqa: E402
from datagen_v3 import proposal_temps  # noqa: E402  (same dir)
from mpc import build_questions, make_env  # noqa: E402  (same dir)


def sim_episode(h5, env, goal, policy_path, cfg, seed, k, temps, lookahead):
    # same RNG streams as datagen_v3.run_episode / datagen_v3c.run_episode
    torch.manual_seed(hash((seed, "mpc")) % 2**31)
    np.random.seed(hash(("mpc", seed)) % 2**31)
    rng = np.random.RandomState(seed)

    frame = goal.reset_env(seed=seed)
    goal.reset_hook()
    policy = DiffusionPolicy.load(policy_path, device=cfg["device"])
    policy.add_obs(frame)

    n_exec = cfg["actions_per_cycle"]
    assert lookahead % n_exec == 0, "lookahead must be whole cycles"
    span = lookahead // n_exec             # cycles one example covers
    tail = span - 1

    frames, states = [], []                # cycle-boundary frames / states
    picks, proposals, min_sep = [], [], []
    done, done_step, n_lab, step = False, -1, None, 0
    cycle = 0
    while True:
        torch.manual_seed(hash((seed, cycle)) % 2**31)
        candidates = np.asarray(policy.sample_trajs(k, temperatures=temps))
        pick = int(rng.randint(k))
        chosen = candidates[pick]
        if k > 1:
            dd = np.sqrt(((candidates[:, None] - candidates[None, :]) ** 2
                          ).sum(-1)).mean(-1)
            np.fill_diagonal(dd, np.inf)
            min_sep.append(float(dd.min()))

        frames.append(np.asarray(frame, dtype=np.uint8))
        states.append({k2: np.array(v) for k2, v in env.get_state().items()})
        picks.append(pick)
        proposals.append(np.asarray(candidates, dtype=np.float32))

        for a in chosen[:n_exec]:
            frame = env.step(np.asarray(a))
            policy.add_obs(frame)
            step += 1
            if not done and n_lab is None and goal.get_done():
                done, done_step = True, step
        cycle += 1
        if n_lab is None and (done or cycle >= cfg["max_cycles"]):
            n_lab = cycle                  # v3 stops here
        if n_lab is not None and cycle >= n_lab + tail:
            break
    frames.append(np.asarray(frame, dtype=np.uint8))
    states.append({k2: np.array(v) for k2, v in env.get_state().items()})

    C = n_lab
    assert len(frames) == C + span and len(picks) == C + tail
    grp = h5.create_group(f"ep_{seed}")
    grp.create_dataset("frames_raw", data=np.stack(frames),
                       compression="gzip", compression_opts=4, shuffle=True)
    for key in ("qpos", "qvel"):
        grp.create_dataset(key, data=np.stack([s[key] for s in states]))
    grp.create_dataset("picks", data=np.asarray(picks, dtype=np.int8))
    grp.create_dataset("proposals", data=np.stack(proposals))
    if min_sep:
        grp.create_dataset("min_sep", data=np.asarray(min_sep, np.float32))
    grp.attrs.update(dict(seed=seed, success=bool(done), cycles=C,
                          tail_cycles=tail, done_step=done_step))
    h5.flush()
    return done, C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if os.path.exists(args.out):
        print(f"SIM_DONE (exists) -> {args.out}", flush=True)
        return
    cfg = yaml.safe_load(open(args.config))
    gen = cfg["generation"]
    k, lookahead = int(gen["k"]), int(gen.get("lookahead", 16))
    schedule = str(gen["temp_schedule"])
    fixed_temp = float(gen.get("fixed_temp", 1.0))
    assert str(gen["label_mode"]) == "hindsight"
    assert args.seed_start + args.episodes - 1 < 6000 or args.seed_start > 6549, \
        "seed range overlaps 6000-6549 (reserved for evaluation)"
    temps = proposal_temps(schedule, k, fixed_temp)
    arm = (f"v3c_k{k}_" + (f"tau{fixed_temp:g}" if schedule == "fixed"
                           else "ladder") + "_uniform_hindsight")

    env = make_env(cfg)
    goal = get_ogbench_goal("stack_blocks", env, None, ANSWER_OPTIONS,
                            {"block_combo": cfg["block_combo"]})
    tmpl = build_questions(cfg)
    qcfg = cfg.get("questions") or {}
    q_app = qcfg.get("approach", tmpl["grasp"])
    q_place = qcfg.get("place", tmpl["ontop"])
    q_hold = qcfg.get("hold", q_app)

    # the attrs datagen_v3c.py puts on its output file (merge_v3c.py copies)
    v3c_attrs = dict(
        task="_".join(cfg["block_combo"]), k=1, n_proposed=k,
        pick_rule="uniform", temp_schedule=schedule,
        lookahead=lookahead, temps=[float(t) for t in temps], arm=arm,
        model_id=cfg["model_id"], schema_version=3,
        label_mode="hindsight",
        recipe=json.dumps(dict(
            config=cfg, k_proposed=k, lookahead=lookahead,
            temp_schedule=schedule, fixed_temp=fixed_temp,
            pick_rule="uniform", label_mode="hindsight",
            gate_alpha=GATE_ALPHA, place_w=PLACE_W,
            hold_w=HOLD_W, q_approach=q_app, q_place=q_place,
            q_hold=q_hold)))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    part = args.out + ".part"
    with h5py.File(part, "a") as h5:
        h5.attrs.update(dict(
            v3c_attrs=json.dumps(v3c_attrs), q_approach=q_app,
            q_place=q_place, q_hold=q_hold, seed_start=args.seed_start,
            episodes=args.episodes, sim_complete=False))
        wins = 0
        for i in range(args.episodes):
            seed = args.seed_start + i
            if f"ep_{seed}" in h5:
                print(f"[{i+1}/{args.episodes}] ep_{seed} exists, skip",
                      flush=True)
                continue
            success, cycles = sim_episode(
                h5, env, goal, cfg["diffusion_path"], cfg, seed, k, temps,
                lookahead)
            wins += success
            print(f"[{i+1}/{args.episodes}] seed {seed} ({arm}, sim): "
                  f"{'success' if success else 'fail'} @ {cycles} "
                  f"(SR {wins/(i+1):.0%})", flush=True)
        h5.attrs["sim_complete"] = True
    os.replace(part, args.out)
    print(f"SIM_DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

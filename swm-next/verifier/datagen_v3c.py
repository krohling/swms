"""v3c training-data generation: v3b's collection with HINDSIGHT labels — no
rollout, no rewind, nothing a real robot cannot do (Kevin 2026-11-28).

v3 (datagen_v3.py) labels the picked proposal by rolling its first `lookahead`
actions out in the simulator, then rewinds and executes only
`actions_per_cycle` of them. v3c runs the episode exactly as v3b's collection
does (k proposals on the eval ladder, one picked uniformly, its first
`actions_per_cycle` actions executed, re-plan) and never calls set_state.
The example of cycle c is what the robot then actually did and saw:
  trajs[c]      the `lookahead` actions EXECUTED from frame_t[c] on: the first
                `actions_per_cycle` actions of the chunks picked at cycles
                c, c+1, ... (stitched across re-plans; lookahead 16 and 4
                actions per cycle = four chunks)
  end_frames[c] the real frame `lookahead` steps later = frame_t[c + 4]
  labels[c]     the judge's answers on that frame
So that the last cycles of an episode have their `lookahead` executed steps
too, the episode keeps running (re-planning as before) for lookahead /
actions_per_cycle - 1 further cycles after the point where v3 stops (first
success, finishing that cycle's actions, or max_cycles). Those tail cycles are
executed but are not examples. v3's own labels also run past the success
step (its rollout does not stop there).

Labels need no feedback into the episode, so the judge runs once per episode
over all cycle-boundary frames, in batches of `generation.judge_batch`
(labels are bit-identical across batch sizes, 2026-11-07). With q_hold ==
q_approach (the v3b recipe) a boundary frame needs two probes (approach,
place): frame_t[c]'s approach answer is cycle c's gate probe and cycle c-4's
approach label.

HDF5 schema (schema_version 3, label_mode="hindsight"): the training view is
v3's, so the pointwise loaders read it unchanged. C = labelled cycles.
  ep_<seed>/frames_t, trajs (C,1,H,A), end_frames (C,1), labels (C,1,3),
            pick, propensity, proposal_trajs, proposal_temps,
            proposal_min_sep, gate_raw, gate, score, state_t_qpos/qvel,
            end_qpos/qvel (C,1,...)          as v3; trajs = executed actions
  ep_<seed>/chunk_trajs      (C,1,H,A)  the picked proposal as sampled
  ep_<seed>/tail_proposal_trajs (T,k,H,A), tail_pick (T,)   the tail cycles
  attrs: as v3, plus tail_cycles, done_step (env step of first success, -1)

Usage:
  PYTHONPATH=$PWD:$PWD/swm-next python swm-next/verifier/datagen_v3c.py \
    --config swm-next/configs/datagen_v3c.yaml --episodes 2700 \
    --seed-start 60000 --out datasets_swm/bg_v3c_k8uni_hs_s60000.h5
Seeds: v3c uses the SAME seeds as the v3b 4x set (60000-65399, 100000-116199)
so the two sets start every episode from the same scene with the same pick
stream and differ in the labelling method only. Output files are separate
(`bg_v3c_*`); never write into a v3b file.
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

from datagen import GATE_ALPHA, HOLD_W, PLACE_W, jpeg  # noqa: E402
from datagen_v3 import proposal_temps  # noqa: E402  (same dir)
from mpc import build_questions, make_env  # noqa: E402  (same dir)


def judge_batched(judge, frames, questions, batch):
    out = []
    for i in range(0, len(frames), batch):
        p, _ = judge.p_yes(frames[i:i + batch], questions[i:i + batch])
        out.append(np.asarray(p, dtype=np.float32))
    return np.concatenate(out)


def run_episode(h5, env, goal, judge, policy_path, cfg, q_app, q_place,
                q_hold, seed, arm, k, temps, lookahead, judge_batch):
    # same RNG streams as datagen_v3.run_episode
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
    picks, proposals, min_sep, executed = [], [], [], []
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
        executed.append(np.asarray(chosen[:n_exec], dtype=np.float32))
        cycle += 1
        if n_lab is None and (done or cycle >= cfg["max_cycles"]):
            n_lab = cycle                  # v3 stops here
        if n_lab is not None and cycle >= n_lab + tail:
            break
    frames.append(np.asarray(frame, dtype=np.uint8))
    states.append({k2: np.array(v) for k2, v in env.get_state().items()})

    C = n_lab
    assert len(frames) == C + span and len(executed) == C + tail
    # judge: approach (+ hold if it is its own question) and place on every
    # boundary frame, one pass over the episode
    qs = [q_app, q_place] + ([] if q_hold == q_app else [q_hold])
    p = judge_batched(judge, [f for f in frames for _ in qs],
                      qs * len(frames), judge_batch).reshape(len(frames), -1)
    f_app, f_place = p[:, 0], p[:, 1]
    f_hold = f_app if q_hold == q_app else p[:, 2]

    labels = np.stack([f_app[span:], f_place[span:], f_hold[span:]],
                      axis=-1).astype(np.float32)[:, None]      # (C,1,3)
    gate_raw = f_hold[:C].astype(np.float32)
    gate = np.empty(C, np.float32)
    g = None
    for c in range(C):
        rg = float(gate_raw[c])
        g = rg if g is None else GATE_ALPHA * rg + (1 - GATE_ALPHA) * g
        gate[c] = g
    score = ((1.0 - gate) * labels[:, 0, 0] + gate * (
        PLACE_W * labels[:, 0, 1] + HOLD_W * labels[:, 0, 2])
        ).astype(np.float32)[:, None]
    ex = np.stack(executed)                                     # (C+tail,n,A)
    trajs = np.stack([ex[c:c + span].reshape(lookahead, -1)
                      for c in range(C)])[:, None]              # (C,1,H,A)
    props = np.stack(proposals)

    grp = h5.create_group(f"ep_{seed}")
    vlen = h5py.vlen_dtype(np.uint8)
    jp = [jpeg(f) for f in frames]
    d = grp.create_dataset("frames_t", (C,), dtype=vlen)
    e = grp.create_dataset("end_frames", (C, 1), dtype=vlen)
    for c in range(C):
        d[c] = jp[c]
        e[c, 0] = jp[c + span]
    grp.create_dataset("trajs", data=trajs.astype(np.float32))
    grp.create_dataset("chunk_trajs", data=np.stack(
        [props[c, picks[c]] for c in range(C)])[:, None])
    grp.create_dataset("labels", data=labels)
    grp.create_dataset("pick", data=np.asarray(picks[:C], dtype=np.int8))
    grp.create_dataset("propensity", data=np.full(C, 1.0 / k, np.float32))
    grp.create_dataset("proposal_trajs", data=props[:C])
    grp.create_dataset("proposal_temps", data=np.tile(
        np.asarray(temps, np.float32), (C, 1)))
    grp.create_dataset("tail_proposal_trajs", data=props[C:])
    grp.create_dataset("tail_pick", data=np.asarray(picks[C:], dtype=np.int8))
    grp.create_dataset("gate_raw", data=gate_raw)
    grp.create_dataset("gate", data=gate)
    grp.create_dataset("score", data=score)
    for key in ("qpos", "qvel"):
        st = np.stack([s[key] for s in states])
        grp.create_dataset(f"state_t_{key}", data=st[:C])
        grp.create_dataset(f"end_{key}", data=st[span:][:, None])
    if min_sep:
        grp.create_dataset("proposal_min_sep",
                           data=np.asarray(min_sep[:C], dtype=np.float32))
    grp.attrs.update(dict(
        seed=seed, policy="random", arm=arm, success=bool(done), cycles=C,
        tail_cycles=tail, done_step=done_step,
        q_approach=q_app, q_place=q_place, q_hold=q_hold))
    h5.flush()
    return done, C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    gen = cfg["generation"]
    k, lookahead = int(gen["k"]), int(gen.get("lookahead", 16))
    schedule = str(gen["temp_schedule"])
    fixed_temp = float(gen.get("fixed_temp", 1.0))
    judge_batch = int(gen.get("judge_batch", 48))
    assert str(gen["label_mode"]) == "hindsight"
    assert "v3c" in os.path.basename(args.out), \
        "v3c output files carry v3c in the name (never write into a v3b file)"
    assert args.seed_start + args.episodes - 1 < 6000 or args.seed_start > 6549, \
        "seed range overlaps 6000-6549 (reserved for evaluation)"
    temps = proposal_temps(schedule, k, fixed_temp)
    arm = (f"v3c_k{k}_" + (f"tau{fixed_temp:g}" if schedule == "fixed"
                           else "ladder") + "_uniform_hindsight")

    from label_teacher import QwenJudge
    judge = QwenJudge(model_id=cfg["model_id"], device=cfg["device"])
    env = make_env(cfg)
    goal = get_ogbench_goal("stack_blocks", env, None, ANSWER_OPTIONS,
                            {"block_combo": cfg["block_combo"]})
    tmpl = build_questions(cfg)
    qcfg = cfg.get("questions") or {}
    q_app = qcfg.get("approach", tmpl["grasp"])
    q_place = qcfg.get("place", tmpl["ontop"])
    q_hold = qcfg.get("hold", q_app)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mode = "a" if os.path.exists(args.out) else "w"
    with h5py.File(args.out, mode) as h5:
        h5.attrs.update(dict(
            task="_".join(cfg["block_combo"]), k=1, n_proposed=k,
            pick_rule="uniform", temp_schedule=schedule,
            lookahead=lookahead, temps=temps, arm=arm,
            model_id=cfg["model_id"], schema_version=3,
            label_mode="hindsight",
            recipe=json.dumps(dict(
                config=cfg, k_proposed=k, lookahead=lookahead,
                temp_schedule=schedule, fixed_temp=fixed_temp,
                pick_rule="uniform", label_mode="hindsight",
                gate_alpha=GATE_ALPHA, place_w=PLACE_W,
                hold_w=HOLD_W, q_approach=q_app, q_place=q_place,
                q_hold=q_hold))))
        wins = 0
        for i in range(args.episodes):
            seed = args.seed_start + i
            if f"ep_{seed}" in h5:
                print(f"[{i+1}/{args.episodes}] ep_{seed} exists, skip",
                      flush=True)
                continue
            success, cycles = run_episode(
                h5, env, goal, judge, cfg["diffusion_path"], cfg, q_app,
                q_place, q_hold, seed, arm, k, temps, lookahead, judge_batch)
            wins += success
            print(f"[{i+1}/{args.episodes}] seed {seed} ({arm}): "
                  f"{'success' if success else 'fail'} @ {cycles} "
                  f"(SR {wins/(i+1):.0%})", flush=True)
    print(f"DATAGEN_DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

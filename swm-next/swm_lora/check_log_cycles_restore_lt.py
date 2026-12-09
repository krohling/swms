"""Check behind eval_closed_loop_lt.py --log-cycles: what does rolling all k
proposals out in the simulator and putting it back keep?

Simulator only (no base policy, no SWM). The plain pass plays --episodes
episodes in a row on one environment, as the eval does, on a made-up plan: per
cycle k proposals of --lookahead actions heading for the nearest block on the
table plus noise, proposal cycle % k executed for actions_per_cycle actions.
Every other pass replays that plan action for action, so it can leave the
plain pass only through what it does to the simulator between the actions:
  rerun    nothing: does this host replay an episode at all?
  full     before a cycle's executed actions all k proposals are rolled out
           by the eval's own roll_out_proposals (flush_contacts, set_state,
           restore_state_native: datagen_lt.run_episode's restore)
  noflush  the same rollouts, put back as mpc.run_lt_episode does (set_state,
           restore_state_native)
  native   the same rollouts, put back by the engine snapshot alone
           (restore_state_native, then the target pose)

All comparisons are on the unrounded simulator state, in two parts: the scene
(arm joints, pusher body, blocks on the table, commanded target) and the
blocks that are not on the table in the episode, which the environment parks
off it, all at one spot.

Inside a rollout pass:
  pick replay     the pick's rollout, stopped where the executed actions
                  stop, against the same actions executed after the restore
  rollout repeat  proposal 0 rolled out first and once more after the other
                  k - 1
PICK_REPLAY_EXACT and ROLLOUT_REPEAT_EXACT are about the full pass: every
proposal is rolled out from exactly the state the pick is then executed from,
and what a rollout returns does not depend on the rollouts before it. Exit 0
when both hold in every cycle, 1 otherwise.

Measured 2026-12-09 with the defaults (60 cycles), cycles with an identical
pick replay / an identical rollout repeat, and the largest difference on the
blocks on the table in a repeat:
           m5                        LARG aaronson
  full     60 / 60                   60 / 58, 9.3e-05 mm
  noflush  59 / 49, 1.5e-02 mm       59 / 50, 2.3e-04 mm
  native   60 / 51, 1.5e-03 mm       59 / 54, 2.8e-03 mm
So this script exits 1 on aaronson. The eval keeps the full restore: the only
one with an exact pick replay on both hosts, and the one whose repeats differ
least.

Against the plain pass: the first (episode, cycle) whose state differs and by
how much, the first whose frame differs, and how far apart the scenes are at
the end of each episode. FULL_RESTORE_BIT_IDENTICAL would say that a logged
episode is the unlogged one; FULL_RESTORE_DIFFERS does not fail the check.

Usage (from the checkout root, PYTHONPATH as for the eval; simulator on the
CPU, about 5 minutes with the defaults on m5):
  PYTHONPATH=<language-table>:$PWD:$PWD/swm-next python \
    swm-next/swm_lora/check_log_cycles_restore_lt.py \
    --config swm-next/configs/verifier_mpc_lt_green_cube_blue_moon.yaml
"""
import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "verifier"))

from swm.constants import ANSWER_OPTIONS
from swm.utils.goal_generators import get_lang_table_goal

from mpc import make_lt_env                             # noqa: E402
from eval_closed_loop_lt import roll_out_proposals      # noqa: E402

SCENE = ("arm", "pusher", "blocks", "target", "rest", "vel")
PARKED = ("parked", "parked_rest")
ROLLOUT_PASSES = ("full", "noflush", "native")


def state(env):
    """The unrounded simulator state, scene and parked blocks apart.

    Scene: arm joint angles (rad); positions of the pusher body, the blocks on
    the table and the commanded target (m); rest = their rotations and the
    pusher's own joint; vel = every velocity. Parked: the blocks off the
    table, positions (m) and the rest (rotations, velocities).
    """
    lt = env.env.gym
    S = env.get_state()
    arm, ee = S["robots"][0], S["robot_end_effectors"][0]
    on = {lt._block_to_pybullet_id[n] for n in lt._blocks_on_table}
    tab = [o for o in S["objects"] if o.obj_id in on]
    off = [o for o in S["objects"] if o.obj_id not in on]

    def rows(objs, get):
        if not objs:
            return np.zeros((0, 3))
        return np.array([get(o) for o in objs], float).reshape(len(objs), -1)

    def vel(o):
        return [*o.base_vel[0], *o.base_vel[1]]

    return dict(
        arm=np.array([j[0] for j in arm.joint_state], float),
        pusher=np.array(ee.base_pose[0], float),
        blocks=rows(tab, lambda o: o.base_pose[0]),
        target=np.array(lt._target_effector_pose.translation, float),
        rest=np.concatenate([np.array(ee.base_pose[1], float),
                             [j[0] for j in ee.joint_state],
                             rows(tab, lambda o: o.base_pose[1]).ravel()]),
        vel=np.concatenate([[j[1] for j in arm.joint_state],
                            [j[1] for j in ee.joint_state], vel(ee),
                            rows(tab, vel).ravel()]),
        parked=rows(off, lambda o: o.base_pose[0]),
        parked_rest=np.concatenate([rows(off, lambda o: o.base_pose[1]).ravel(),
                                    rows(off, vel).ravel()]))


def same(a, b, parts=SCENE + PARKED):
    return all(np.array_equal(a[p], b[p]) for p in parts)


def sizes(a, b):
    """Largest difference by kind: positions in mm, arm joints in rad,
    velocities per second."""
    def d(p):
        return float(np.abs(a[p] - b[p]).max()) if a[p].size else 0.0
    return dict(pusher=1000 * d("pusher"), blocks=1000 * d("blocks"),
                target=1000 * d("target"), arm=d("arm"), vel=d("vel"),
                parked=1000 * d("parked"))


def show(s):
    return (f"pusher {s['pusher']:.1e} mm | blocks on the table "
            f"{s['blocks']:.1e} mm | commanded target {s['target']:.1e} mm | "
            f"arm joints {s['arm']:.1e} rad | velocities {s['vel']:.1e} /s")


def proposals(st, k, lookahead, ep, cycle):
    """k made-up proposals: towards the nearest block on the table, plus
    noise."""
    d = st["blocks"][:, :2] - st["pusher"][:2]
    u = d[np.argmin(np.linalg.norm(d, axis=1))]
    u = u / max(np.linalg.norm(u), 1e-9)
    rng = np.random.RandomState(100000 * ep + 1000 + cycle)
    return (0.02 * u + rng.uniform(-0.015, 0.015, size=(k, lookahead, 2))
            ).astype(np.float32)


def roll_out_other(env, candidates, lookahead, n_exec, read, recipe):
    """roll_out_proposals with another way of putting the simulator back."""
    lt = env.env.gym
    target = lt._target_effector_pose
    S = None
    if recipe == "noflush":
        S = env.get_state()
        env.set_state(S)
    sid = env.save_state_native()

    def restore():
        if recipe == "noflush":             # mpc.run_lt_episode
            env.set_state(S)
            env.restore_state_native(sid)
        else:                               # the engine snapshot alone
            env.restore_state_native(sid)
            lt._set_robot_target_effector_pose(target)

    at = read()
    after_exec, after_all = [], []
    for c in candidates:
        restore()
        for j, a in enumerate(c[:lookahead]):
            env.step_norender(np.asarray(a))
            if j == n_exec - 1:
                after_exec.append(read())
        after_all.append(read())
    restore()
    env.env._pybullet_client.removeState(sid)
    return at, after_exec, after_all


def one_pass(cfg, seed, episodes, n_cycles, k, lookahead, mode, plan):
    env = make_lt_env(cfg)
    goal = get_lang_table_goal("block_to_block", env, None, ANSWER_OPTIONS,
                               {"block_combo": list(cfg["block_combo"]),
                                "ood": bool(cfg.get("ood", False))})
    n_exec = cfg["actions_per_cycle"]

    def read():
        env.env.get_block_states()      # renders, as the eval's LTProbe.read
        return state(env)

    made, states, frames, inside = {}, {}, {}, {}
    for ep in range(episodes):
        s = seed + ep
        np.random.seed((s * 7919 + 29) % 2**31)     # as the eval's episode
        env.env._rng.seed(s)
        frames[ep, -1] = np.asarray(goal.reset_env(seed=s))
        states[ep, -1] = state(env)
        for cycle in range(n_cycles):
            cands = (plan[ep, cycle] if plan is not None else
                     proposals(states[ep, cycle - 1], k, lookahead, ep, cycle))
            made[ep, cycle] = cands
            pick = cycle % k
            rolled = None
            if mode in ROLLOUT_PASSES:
                # proposal 0 once more at the end: does a rollout repeat?
                again = list(cands) + [cands[0]]
                if mode == "full":
                    _, after_exec, after_all = roll_out_proposals(
                        env, again, lookahead, n_exec, read)
                else:
                    _, after_exec, after_all = roll_out_other(
                        env, again, lookahead, n_exec, read, mode)
                rolled = after_exec[pick]
                inside[ep, cycle] = dict(
                    repeat=same(after_all[0], after_all[k]),
                    repeat_size=sizes(after_all[0], after_all[k]))
            for a in cands[pick][:n_exec]:
                frame = env.step(np.asarray(a))
                goal.get_done()
            states[ep, cycle] = read()
            frames[ep, cycle] = np.asarray(frame)
            if rolled is not None:
                inside[ep, cycle].update(
                    replay=same(rolled, states[ep, cycle]),
                    replay_size=sizes(rolled, states[ep, cycle]))
    env.env._pybullet_client.disconnect()
    return made, states, frames, inside


def where(key):
    ep, cycle = key
    return f"episode {ep}, " + ("the reset" if cycle < 0 else f"cycle {cycle}")


def against_plain(name, ref, ref_fr, states, frames, episodes, n_cycles):
    """Prints where a pass leaves the plain pass; True when it never does."""
    keys = sorted(ref)
    scene = next((x for x in keys if not same(ref[x], states[x], SCENE)), None)
    parked = next((x for x in keys if not same(ref[x], states[x], PARKED)),
                  None)
    frame = next((x for x in keys
                  if not np.array_equal(ref_fr[x], frames[x])), None)
    if scene is None and parked is None and frame is None:
        print(f"{name:8s} state and frames identical in every cycle")
        return True
    print(f"{name:8s} scene first apart: "
          + ("never" if scene is None else
             f"{where(scene)}: {show(sizes(ref[scene], states[scene]))}"))
    print(f"{'':8s} parked blocks first apart: "
          + ("never" if parked is None else
             f"{where(parked)}: "
             f"{sizes(ref[parked], states[parked])['parked']:.1e} mm"))
    if frame is None:
        print(f"{'':8s} frames identical in every cycle")
    else:
        px = int((ref_fr[frame] != frames[frame]).any(-1).sum())
        print(f"{'':8s} frame first apart: {where(frame)}: {px} pixel(s)")
    ends = []
    for ep in range(episodes):
        s = sizes(ref[ep, n_cycles - 1], states[ep, n_cycles - 1])
        ends.append(f"episode {ep}: pusher {s['pusher']:.1e} mm, blocks on "
                    f"the table {s['blocks']:.1e} mm")
    print(f"{'':8s} scene at the end of " + "; ".join(ends))
    return False


def inside_pass(name, inside):
    """Prints pick replay and rollout repeat of one rollout pass; returns
    (pick replay exact, rollout repeat exact)."""
    out = []
    for what, label in (("replay", "pick replay"), ("repeat", "rollout repeat")):
        n = sum(x[what] for x in inside.values())
        worst = {p: max(x[what + "_size"][p] for x in inside.values())
                 for p in ("pusher", "blocks", "target", "arm", "vel", "parked")}
        line = f"{label} identical in {n} of {len(inside)} cycles"
        if n < len(inside):
            line += (f"; largest: {show(worst)} | parked blocks "
                     f"{worst['parked']:.1e} mm")
        print(f"{name if what == 'replay' else '':8s} {line}")
        out.append(n == len(inside))
    return tuple(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=990004)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--cycles", type=int, default=30)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lookahead", type=int, default=16)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    assert cfg.get("env_type") == "lang_table", "LangTable configs only"
    shape = (cfg, args.seed, args.episodes, args.cycles, args.k,
             args.lookahead)
    plan, ref, ref_fr, _ = one_pass(*shape, "plain", None)
    moves = [1000 * float(np.abs(ref[e, c]["blocks"]
                                 - ref[e, c - 1]["blocks"]).max())
             for e in range(args.episodes) for c in range(args.cycles)]
    print(f"task {'_'.join(cfg['block_combo'])}, seeds {args.seed}.."
          f"{args.seed + args.episodes - 1} in a row on one environment, "
          f"{args.cycles} cycles each, k {args.k}, lookahead "
          f"{args.lookahead}, {cfg['actions_per_cycle']} executed actions per "
          "cycle")
    print(f"plain pass: blocks on the table moved (> 0.1 mm) in "
          f"{sum(m > 0.1 for m in moves)} of {len(moves)} cycles, largest "
          f"move in a cycle {max(moves):.1f} mm; "
          f"{len(ref[0, -1]['blocks'])} blocks on the table, "
          f"{len(ref[0, -1]['parked'])} parked")

    print("\nagainst the plain pass (unrounded state):")
    _, states, frames, _ = one_pass(*shape, "rerun", plan)
    rerun_same = against_plain("rerun", ref, ref_fr, states, frames,
                               args.episodes, args.cycles)
    results, full_same = {}, None
    for name in ROLLOUT_PASSES:
        _, states, frames, results[name] = one_pass(*shape, name, plan)
        identical = against_plain(name, ref, ref_fr, states, frames,
                                  args.episodes, args.cycles)
        if name == "full":
            full_same = identical

    print("\ninside each rollout pass (unrounded state):")
    exact = {name: inside_pass(name, results[name]) for name in ROLLOUT_PASSES}
    replay_ok, repeat_ok = exact["full"]
    print()
    print("PLAIN_RERUN_BIT_IDENTICAL" if rerun_same else "PLAIN_RERUN_DIFFERS")
    print("PICK_REPLAY_EXACT" if replay_ok else "PICK_REPLAY_DIFFERS")
    print("ROLLOUT_REPEAT_EXACT" if repeat_ok else "ROLLOUT_REPEAT_DIFFERS")
    print("FULL_RESTORE_BIT_IDENTICAL" if full_same
          else "FULL_RESTORE_DIFFERS")
    sys.exit(0 if replay_ok and repeat_ok else 1)


if __name__ == "__main__":
    main()

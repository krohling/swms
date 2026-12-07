"""Draw the stored states of a v3c sim shard again on THIS machine.

Writes a copy of the shard (datagen_v3c_sim.py format, so label_v3c.py reads
it) in which only `frames_raw` is new, plus per-frame comparison numbers.

Why (2026-12-06): the whole-proposal set is drawn by two renderers (m5's GPU,
Mesa's llvmpipe on Vista's CPU nodes) and the judge is image-sensitive. For the
renderer check the same states are drawn by both, the shard and its copy are
judged on one GPU (label_v3c.py on each) and the answers are compared
(compare_v3c_labels.py).

How a frame is rebuilt: the whole episode is run again from its seed, the way
verify_v3c.py's replay does it:
  frame 0       the observation goal.reset_env(seed) returns;
  frame f >= 1  the last frame env.step returns for the executed actions of
                cycle f-1 (proposals[f-1, picks[f-1], :actions_per_cycle]).
There is NO set_state. The 2026-11-12 recipe (set_state to the stored state
f-1, then step cycle f-1) holds for rewind (v3b) data, whose generator itself
calls set_state every cycle; a no-rewind episode carries simulator state that
qpos/qvel do not hold, and the recipe gave back only 2 of 14 frames per episode
on the machine that made them (2026-12-06, boundary qpos off by up to 0.6).
The replay gives every frame back byte for byte on the machine that made the
shard. On another machine the physics can drift over an episode: rr_qpos_err
(max |qpos - stored qpos| at the frame's boundary) says by how much, and the
comparison keeps only the frames under a tolerance.

Per episode the copy adds rr_px_mad (mean |new - stored| in grey levels),
rr_px_frac2 (share of pixel values more than 2 levels apart), rr_identical and
rr_qpos_err, one value per frame. The environment is built from the recipe
stored in the shard, not from a config file.

Usage:
  PYTHONPATH=$PWD:$PWD/swm-next python swm-next/verifier/rerender_v3c_shard.py \
      --shard <dir>/sim_202700.h5 --out <other dir>/sim_202700.h5 \
      [--episodes 25] [--part 0/4]
On Vista's CPU nodes start it through gl_first.py, like the simulator.
"""
import argparse
import json
import os
import socket

import h5py
import numpy as np

from swm.constants import ANSWER_OPTIONS
from swm.utils.goal_generators import get_ogbench_goal

from mpc import make_env  # noqa: E402  (same dir)


def renderer_name():
    try:
        from OpenGL import GL
        return GL.glGetString(GL.GL_RENDERER).decode()
    except Exception as e:  # no current context PyOpenGL can see (macOS)
        return f"unknown ({type(e).__name__})"


def rerender_episode(src, env, goal, cfg):
    seed = int(src.attrs["seed"])
    n_exec = cfg["actions_per_cycle"]
    stored = src["frames_raw"][:]
    qpos = src["qpos"][:]
    picks, proposals = src["picks"][:], src["proposals"][:]
    F = stored.shape[0]
    assert F == len(picks) + 1 == qpos.shape[0], f"ep_{seed}: frame count"

    frame = goal.reset_env(seed=seed)
    goal.reset_hook()
    frames, err = [np.asarray(frame, dtype=np.uint8)], []
    err.append(float(np.abs(env.get_state()["qpos"] - qpos[0]).max()))
    for f in range(1, F):
        for a in proposals[f - 1, picks[f - 1], :n_exec]:
            frame = env.step(np.asarray(a))
        frames.append(np.asarray(frame, dtype=np.uint8))
        err.append(float(np.abs(env.get_state()["qpos"] - qpos[f]).max()))
    new = np.stack(frames)
    assert new.shape == stored.shape, f"ep_{seed}: {new.shape} {stored.shape}"
    d = np.abs(new.astype(np.int16) - stored.astype(np.int16))
    return new, dict(
        rr_px_mad=d.reshape(F, -1).mean(1).astype(np.float32),
        rr_px_frac2=(d > 2).reshape(F, -1).mean(1).astype(np.float32),
        rr_identical=(d.reshape(F, -1).max(1) == 0),
        rr_qpos_err=np.asarray(err, dtype=np.float64))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=0,
                    help="only the first N episodes of the shard (0 = all)")
    ap.add_argument("--part", default="0/1",
                    help="i/N: of those, the episodes with index %% N == i")
    args = ap.parse_args()
    assert os.path.abspath(args.shard) != os.path.abspath(args.out)
    if os.path.exists(args.out):
        print(f"RERENDER_DONE (exists) -> {args.out}", flush=True)
        return
    pi, pn = (int(x) for x in args.part.split("/"))

    with h5py.File(args.shard, "r") as src:
        assert bool(src.attrs["sim_complete"]), "shard not complete"
        recipe = json.loads(json.loads(src.attrs["v3c_attrs"])["recipe"])
        cfg = recipe["config"]
        eps = sorted(src, key=lambda e: int(e[3:]))
        if args.episodes:
            eps = eps[:args.episodes]
        eps = eps[pi::pn]

        env = make_env(cfg)
        goal = get_ogbench_goal("stack_blocks", env, None, ANSWER_OPTIONS,
                                {"block_combo": cfg["block_combo"]})
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        part = args.out + ".part"
        stats = []
        with h5py.File(part, "w") as h5:
            for k, v in src.attrs.items():
                h5.attrs[k] = v
            for i, e in enumerate(eps):
                new, rr = rerender_episode(src[e], env, goal, cfg)
                g = h5.create_group(e)
                for k, v in src[e].attrs.items():
                    g.attrs[k] = v
                for k in src[e]:
                    if k != "frames_raw":
                        g.create_dataset(k, data=src[e][k][:])
                g.create_dataset("frames_raw", data=new, compression="gzip",
                                 compression_opts=4, shuffle=True)
                for k, v in rr.items():
                    g.create_dataset(k, data=v)
                stats.append(rr)
                print(f"[{i+1}/{len(eps)}] {e}: {new.shape[0]} frames, "
                      f"identical {int(rr['rr_identical'].sum())}, "
                      f"mean |d| {rr['rr_px_mad'].mean():.4f}, "
                      f"qpos err {rr['rr_qpos_err'].max():.1e}", flush=True)
            name = renderer_name()
            h5.attrs.update(dict(
                rr_source=os.path.abspath(args.shard),
                rr_host=socket.gethostname(), rr_renderer=name,
                episodes=len(eps), sim_complete=True))
    os.replace(part, args.out)
    cat = {k: np.concatenate([s[k] for s in stats]) for k in stats[0]}
    print(f"RERENDER_DONE -> {args.out}: {len(eps)} episodes, "
          f"{len(cat['rr_identical'])} frames, "
          f"identical {cat['rr_identical'].mean():.1%}, "
          f"mean |d| {cat['rr_px_mad'].mean():.4f} levels, "
          f"more than 2 levels apart {cat['rr_px_frac2'].mean():.3%}, "
          f"qpos err reset {cat['rr_qpos_err'][0]:.1e} "
          f"max {cat['rr_qpos_err'].max():.1e}, renderer {name}", flush=True)


if __name__ == "__main__":
    main()

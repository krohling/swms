"""LangTable hindsight generation, step 3 of 3: one sim shard
(datagen_lt_hs_sim.py) + its labels file (label_lt_hs.py) -> the unit file,
in datagen_lt.py's schema (schema_version 3, variant lt1) so the trainer and
the staging scripts read it unchanged, with the hindsight differences:

  trajs        (C,1,H,A)  the `lookahead` actions actually executed from
                          cycle c on (rows past `lookahead` are zero padding
                          to the policy's chunk length H; the trainer reads
                          the first `lookahead` rows)
  chunk_trajs  (C,1,H,A)  the chunk picked at cycle c (what `trajs` holds in
                          a rewind unit)
  end_frames, end_state_pkl, oracle_end, end_done: the real state `lookahead`
                          steps later (= the boundary of cycle c+span)
  tail_proposal_trajs, tail_pick: the cycles run past the stop
  file attrs: label_mode=hindsight, split=True, label_host/device/
              transformers/torch/batch

Usage:
  PYTHONPATH=$PWD:$PWD/swm-next:$PWD/swm-next/verifier \
  python swm-next/verifier/merge_lt_hs.py --sim <unit>.sim.h5 \
      --lab <unit>.lab.h5 --out <unit>.h5
"""
import argparse
import json
import os

import h5py
import numpy as np

from datagen import jpeg  # noqa: E402


def write_episode(h5, s, p, mass, fa, w_touch, w_closer):
    cfg = json.loads(fa["recipe"])["config"]
    n_exec, L = int(cfg["actions_per_cycle"]), int(fa["lookahead"])
    k, temps = int(fa["n_proposed"]), fa["temps"]
    span = L // n_exec
    tail = span - 1
    C = int(s.attrs["cycles"])
    seed = int(s.attrs["seed"])
    frames = s["frames_raw"][:]
    picks = s["picks"][:].astype(int)
    props = s["proposals"][:]
    assert len(frames) == C + span and len(picks) == C + tail
    assert p.shape == (C, 2) and mass.shape == (C, 2)
    H, A = props.shape[2:]
    ex = props[np.arange(C + tail), picks, :n_exec]             # (C+tail,n,A)
    trajs = np.zeros((C, 1, H, A), np.float32)
    for c in range(C):
        trajs[c, 0, :L] = ex[c:c + span].reshape(L, A)

    grp = h5.create_group(f"ep_{seed}")
    vlen = h5py.vlen_dtype(np.uint8)
    jp = [jpeg(f) for f in frames]
    states = s["state_pkl"][:]
    d = grp.create_dataset("frames_t", (C,), dtype=vlen)
    e = grp.create_dataset("end_frames", (C, 1), dtype=vlen)
    st = grp.create_dataset("state_t_pkl", (C,), dtype=vlen)
    se = grp.create_dataset("end_state_pkl", (C, 1), dtype=vlen)
    for c in range(C):
        d[c] = jp[c]
        e[c, 0] = jp[c + span]
        st[c] = states[c]
        se[c, 0] = states[c + span]
    labels = np.stack([p[:, 0], p[:, 1], p[:, 0]], -1).astype(np.float32)
    grp.create_dataset("trajs", data=trajs)
    grp.create_dataset("chunk_trajs", data=props[np.arange(C), picks[:C]][:, None])
    grp.create_dataset("labels", data=labels[:, None])
    grp.create_dataset("label_mass", data=mass.astype(np.float32)[:, None])
    grp.create_dataset("score", data=(
        w_touch * p[:, 0] + w_closer * p[:, 1]).astype(np.float32)[:, None])
    grp.create_dataset("pick", data=picks[:C].astype(np.int8))
    grp.create_dataset("propensity", data=np.full(C, 1.0 / k, np.float32))
    grp.create_dataset("proposal_trajs", data=props[:C])
    grp.create_dataset("proposal_temps", data=np.tile(
        np.asarray(temps, np.float32), (C, 1)))
    grp.create_dataset("proposal_min_sep",
                       data=s["min_sep"][:C].astype(np.float32))
    grp.create_dataset("tail_proposal_trajs", data=props[C:])
    grp.create_dataset("tail_pick", data=picks[C:].astype(np.int8))
    orc = s["oracle"][:].astype(np.float32)
    grp.create_dataset("oracle_t", data=orc[:C])
    grp.create_dataset("oracle_end", data=orc[span:][:, None])
    grp.create_dataset("end_done", data=s["done"][span:].astype(bool)[:, None])
    a = dict(s.attrs)
    grp.attrs.update(dict(
        seed=seed, policy="random", arm=fa["arm"],
        success=bool(a["success"]), cycles=C, tail_cycles=tail,
        done_step=int(a["done_step"]), final_dist=float(a["final_dist"]),
        q_touch=a["q_touch"], q_closer=a["q_closer"],
        q_approach=a["q_touch"], q_place=a["q_closer"], q_hold=a["q_touch"],
        block1=a["block1"], block2=a["block2"],
        secs_policy=float(a["secs_policy"]), secs_sim=float(a["secs_sim"])))
    return bool(a["success"]), C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--lab", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"{args.out} exists; not overwritten"

    part = args.out + ".part"
    if os.path.exists(part):
        os.remove(part)
    cyc = wins = n = 0
    with h5py.File(args.sim, "r") as f, h5py.File(args.lab, "r") as lab, \
            h5py.File(part, "w") as h5:
        assert bool(f.attrs["sim_complete"]) and bool(lab.attrs["label_complete"])
        assert lab.attrs["shard"] == os.path.basename(args.sim), \
            f"labels file is for {lab.attrs['shard']}"
        fa = json.loads(f.attrs["lt_attrs"])
        recipe = json.loads(fa["recipe"])
        assert lab.attrs["model_id"] == fa["model_id"]
        eps = sorted(f, key=lambda e: int(e[3:]))
        assert eps == sorted(lab, key=lambda e: int(e[3:])), "episode sets differ"
        h5.attrs.update(fa)
        h5.attrs.update(dict(
            split=True, label_host=str(lab.attrs["host"]),
            label_device=str(lab.attrs["device"]),
            label_transformers=str(lab.attrs["transformers"]),
            label_torch=str(lab.attrs["torch"]),
            label_batch=int(lab.attrs["batch"])))
        for e in eps:
            s = f[e]
            assert (lab.attrs["q_touch"], lab.attrs["q_closer"]) == (
                s.attrs["q_touch"], s.attrs["q_closer"])
            ok, C = write_episode(h5, s, lab[e]["p"][:], lab[e]["mass"][:], fa,
                                  float(recipe["w_touch"]),
                                  float(recipe["w_closer"]))
            cyc += C
            wins += ok
            n += 1
    os.replace(part, args.out)
    print(f"MERGE_DONE -> {args.out}: {n} episodes, {cyc} cycles, success "
          f"{wins/max(n, 1):.1%}", flush=True)


if __name__ == "__main__":
    main()

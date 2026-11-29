"""v3c, step 3 of 3: sim shards (datagen_v3c_sim.py) + their labels files
(label_v3c.py) -> one v3c file, every dataset and attr written as
datagen_v3c.run_episode writes it (verify_v3c.py checks the result the same
way; `--same-as FILE` compares against a file datagen_v3c.py wrote).

Extra file attrs say where the labels came from: split=True, label_hosts,
label_devices, label_transformers (json lists).

Usage:
  PYTHONPATH=$PWD:$PWD/swm-next python swm-next/verifier/merge_v3c.py \
    --sim-dir datasets_swm/v3c_sim/s105400 --lab-dir datasets_swm/v3c_lab/s105400 \
    --seed-start 105400 --episodes 2700 \
    --out datasets_swm/bg_v3c_k8uni_hs_s105400.h5
"""
import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np

from datagen import GATE_ALPHA, HOLD_W, PLACE_W, jpeg  # noqa: E402


def write_episode(h5, seed, s, p, q_app, q_place, q_hold, k, temps, arm,
                  n_exec, lookahead):
    """s: the episode's group in a sim shard; p: (F, n_questions) judge
    answers. Mirrors the second half of datagen_v3c.run_episode."""
    span = lookahead // n_exec
    C = int(s.attrs["cycles"])
    tail = span - 1
    frames = s["frames_raw"][:]
    picks = [int(x) for x in s["picks"][:]]
    props = s["proposals"][:]
    assert len(frames) == C + span and len(picks) == C + tail
    assert p.shape[0] == len(frames)
    executed = [np.asarray(props[c, picks[c], :n_exec], dtype=np.float32)
                for c in range(C + tail)]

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
        st = s[key][:]
        grp.create_dataset(f"state_t_{key}", data=st[:C])
        grp.create_dataset(f"end_{key}", data=st[span:][:, None])
    if "min_sep" in s:
        grp.create_dataset("proposal_min_sep",
                           data=np.asarray(s["min_sep"][:C], dtype=np.float32))
    grp.attrs.update(dict(
        seed=seed, policy="random", arm=arm, success=bool(s.attrs["success"]),
        cycles=C, tail_cycles=tail, done_step=int(s.attrs["done_step"]),
        q_approach=q_app, q_place=q_place, q_hold=q_hold))
    return bool(s.attrs["success"]), C


def same_as(path, ref_path, seeds):
    """Compare the merged file with a file datagen_v3c.py wrote: everything
    the simulation determines must be identical; labels are reported."""
    exact = ("frames_t", "end_frames", "trajs", "chunk_trajs", "pick",
             "propensity", "proposal_trajs", "proposal_temps",
             "tail_proposal_trajs", "tail_pick", "state_t_qpos",
             "state_t_qvel", "end_qpos", "end_qvel", "proposal_min_sep")
    bad, dl, n = 0, [], 0
    with h5py.File(path, "r") as a, h5py.File(ref_path, "r") as b:
        for s in seeds:
            if f"ep_{s}" not in b:
                continue
            g, h = a[f"ep_{s}"], b[f"ep_{s}"]
            n += 1
            ok = sorted(g) == sorted(h) and all(
                g.attrs[k] == h.attrs[k] for k in h.attrs)
            for name in exact:
                if not ok:
                    break
                x, y = g[name][:], h[name][:]
                if x.dtype == object:
                    ok = x.shape == y.shape and all(
                        u.tobytes() == v.tobytes()
                        for u, v in zip(x.ravel(), y.ravel()))
                else:
                    ok = np.array_equal(x, y)
            bad += not ok
            if ok:
                dl.append(np.abs(g["labels"][:, 0, :2] - h["labels"][:, 0, :2]))
        fa = {k: a.attrs[k] for k in b.attrs}
        attrs_ok = all(np.array_equal(fa[k], b.attrs[k]) for k in b.attrs)
    line = (f"same-as {os.path.basename(ref_path)}: {n} shared episodes, "
            f"{bad} differ in simulated content, file attrs "
            f"{'equal' if attrs_ok else 'DIFFER'}")
    if dl:
        d = np.concatenate(dl)
        line += (f"; labels |dp| mean {d.mean():.5f} p99 "
                 f"{np.quantile(d, 0.99):.4f} max {d.max():.4f}")
    print(line, flush=True)
    return bad == 0 and attrs_ok and n > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--lab-dir", required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--same-as", default=None)
    args = ap.parse_args()
    assert "v3c" in os.path.basename(args.out), \
        "v3c output files carry v3c in the name (never write into a v3b file)"
    assert not os.path.exists(args.out), f"{args.out} exists; not overwritten"

    want = list(range(args.seed_start, args.seed_start + args.episodes))
    where = {}
    for sp in sorted(glob.glob(os.path.join(args.sim_dir, "sim_*.h5"))):
        lp = os.path.join(args.lab_dir, os.path.basename(sp).replace(
            "sim_", "lab_", 1))
        assert os.path.exists(lp), f"no labels file for {sp}"
        with h5py.File(sp, "r") as f:
            for e in f:
                where[int(e[3:])] = (sp, lp)
    missing = [s for s in want if s not in where]
    assert not missing, f"{len(missing)} episodes missing, first {missing[:5]}"

    part = args.out + ".part"
    if os.path.exists(part):
        os.remove(part)
    hosts, devices, tfs = set(), set(), set()
    cyc = wins = 0
    with h5py.File(part, "w") as h5:
        cur, f, lab = None, None, None
        for seed in want:
            sp, lp = where[seed]
            if sp != cur:
                if f is not None:
                    f.close()
                    lab.close()
                f, lab, cur = h5py.File(sp, "r"), h5py.File(lp, "r"), sp
                assert bool(lab.attrs["label_complete"])
                fa = json.loads(f.attrs["v3c_attrs"])
                recipe = json.loads(fa["recipe"])
                qs = [f.attrs["q_approach"], f.attrs["q_place"]] + (
                    [] if f.attrs["q_hold"] == f.attrs["q_approach"]
                    else [f.attrs["q_hold"]])
                assert json.loads(lab.attrs["questions"]) == qs
                assert lab.attrs["model_id"] == fa["model_id"]
                hosts.add(str(lab.attrs["host"]))
                devices.add(str(lab.attrs["device"]))
                tfs.add(str(lab.attrs["transformers"]))
                if "arm" not in h5.attrs:
                    h5.attrs.update(fa)
                else:
                    assert h5.attrs["recipe"] == fa["recipe"], \
                        f"{sp}: recipe differs from the first shard's"
            ok, C = write_episode(
                h5, seed, f[f"ep_{seed}"], lab[f"ep_{seed}"]["p"][:],
                f.attrs["q_approach"], f.attrs["q_place"], f.attrs["q_hold"],
                int(recipe["k_proposed"]), fa["temps"], fa["arm"],
                int(recipe["config"]["actions_per_cycle"]),
                int(recipe["lookahead"]))
            cyc += C
            wins += ok
        f.close()
        lab.close()
        h5.attrs.update(dict(
            split=True, label_hosts=json.dumps(sorted(hosts)),
            label_devices=json.dumps(sorted(devices)),
            label_transformers=json.dumps(sorted(tfs))))
    os.replace(part, args.out)
    print(f"MERGE_DONE -> {args.out}: {len(want)} episodes, {cyc} cycles, "
          f"success {wins/len(want):.1%}, labels from {sorted(hosts)} "
          f"{sorted(devices)} transformers {sorted(tfs)}", flush=True)
    if args.same_as:
        sys.exit(0 if same_as(args.out, args.same_as, want) else 1)


if __name__ == "__main__":
    main()

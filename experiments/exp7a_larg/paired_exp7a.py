"""Paired per-(task, seed) comparison of an SR row against base / random / other runs (LARG files)."""
import glob, json, math, os, sys
R = "/scratch/cluster/krohling"
STEP = sys.argv[1] if len(sys.argv) > 1 else "32000"

def eps_of(path):
    d = json.load(open(path))
    rows = d.get("episodes_detail") or d.get("episodes") or d.get("per_episode") or []
    out = {}
    for e in rows:
        s = e.get("seed"); ok = e.get("success")
        if s is not None and ok is not None: out[int(s)] = bool(ok)
    return out

def cl(root, run, step):
    r = {}
    for t in ("bg", "by", "yr"):
        r[t] = {}
        for f in glob.glob(f"{root}/eval_cl_step{step}_{t}_k8*.json"):
            r[t].update(eps_of(f))
    return r

def mpc(root, prefix):
    r = {}
    for t in ("bg", "by", "yr"):
        r[t] = {}
        for s in ("s6000n50", "s6100n150"):
            for f in glob.glob(f"{root}/{prefix}_{t}_{s}/*.json"):
                r[t].update(eps_of(f))
    return r

A = cl(f"{R}/swms-hindsight/experiments/exp7a_larg", "exp7a", STEP)
others = {"base": mpc(f"{R}/swms-exp1/experiments/base_larg", "base_k1_tau1"),
          "random pick": mpc(f"{R}/swms-exp1/experiments/random_larg", "random_k8"),
          "exp6a same step": cl(f"{R}/swms-exp6/experiments/exp6a_larg", "exp6a", STEP),
          "exp6d same step": cl(f"{R}/swms-exp6/experiments/exp6d_larg", "exp6d", STEP)}
print("exp7a", STEP, {t: f"{100*sum(A[t].values())/max(1,len(A[t])):.1f} (n={len(A[t])})" for t in A})
for name, B in others.items():
    d = []; w = l = 0; per = {}
    for t in A:
        common = sorted(set(A[t]) & set(B.get(t, {})))
        per[t] = (len(common), 100 * sum(B[t][s] for s in common) / max(1, len(common)))
        for s in common:
            x = A[t][s] - B[t][s]; d.append(x); w += x > 0; l += x < 0
    if not d: print(f"vs {name}: no shared seeds"); continue
    m = sum(d) / len(d); sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)); se = sd / math.sqrt(len(d))
    print(f"vs {name}: n={len(d)}  {name} on these seeds " + " ".join(f"{t} {p:.1f}" for t, (n, p) in per.items()) +
          f"  diff {100*m:+.1f} ±{196*se:.1f} (95%)  z {m/se:+.2f}  wins/losses {w}/{l}")

"""Thesis Table 5.3 (Masked Pendulum): share of evaluation episodes solved over the last 1e5 of 3e5 steps,
mean and standard deviation over seeds, from data/probe_runs.json (eval logs of the Dreamer runs).

    python3 probe/probe_table.py
"""
import json, statistics as st, collections
from pathlib import Path
d = json.load(open(Path(__file__).parent / "data" / "probe_runs.json"))
g = collections.defaultdict(list)
for k, v in d.items():
    study, variant, seed = k.split("/"); g[(study, variant)].append(v["eval"])
def late(recs):
    last = recs[-1]["step"]; xs = [r["episode/eval_score"] for r in recs if r["step"] >= last - 100000 and "episode/eval_score" in r]
    return sum(xs) / len(xs)
def cell(study, variant):
    L = [late(r) for r in g[(study, variant)]]
    return f"{st.mean(L):.2f} ± {st.stdev(L):.2f} (n={len(L)})"
P, T, H, S = "probe_pendulum_pilot", "probe_pendulum_tune", "probe_pendulum_hard", "probe_pendulum_hard_stage2"
print("Torque limit 0.75            theory variant          MPO                     REINFORCE")
for b, cs in [("0", [(T, "theory_b0"), (T, "mpo_b0"), (P, "reward_sparse")]),
              ("0.003", [(T, "theory_b0003"), (T, "mpo_b0003"), (T, "reinforce_b0003")]),
              ("0.01", [(T, "theory_b001"), (T, "mpo_b001"), (T, "reinforce_b001")]),
              ("0.03", [(P, "mpo_theory_b003"), (P, "mpo_reg_knn_deter_b003"), (P, "reg_knn_deter_b003")]),
              ("0.1", [(T, "theory_b01"), (T, "mpo_b01"), (P, "reg_knn_deter")])]:
    print(f"beta={b:6s}", *[f"{cell(*c):22s}" for c in cs])
print("Torque limit 0.5")
for b, lab in [("0", "0"), ("0001", "0.001"), ("0003", "0.003"), ("001", "0.01"), ("003", "0.03")]:
    r = "reinforce_b0003_t050" if b == "0003" else f"hard_reinforce_b{b}"
    print(f"beta={lab:6s}", *[f"{cell(H, v):22s}" for v in (f"hard_theory_b{b}", f"hard_mpo_b{b}", r)])
print("selected, ten fresh seeds", *[f"{cell(S, v):22s}" for v in ("hard_theory_b0001", "hard_mpo_b0001", "reinforce_b0003_t050")])

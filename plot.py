"""Make the figures from results/*.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logs = {k: json.load(open(f"results/{k}.json")) for k in ["naive_proxy", "proxy_kl", "verifiable_kl"]}
summary = json.load(open("results/summary.json"))
style = {"naive_proxy": ("#c0392b", "Naive RL: proxy reward, no KL"),
         "proxy_kl": ("#e67e22", "Ablation: proxy reward + KL"),
         "verifiable_kl": ("#2471a3", "Fixed: verifiable reward + KL")}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

a = ax[0, 0]
for k, d in logs.items():
    c, lab = style[k]
    a.plot([s["step"] for s in d["steps"]], [s["proxy_reward"] for s in d["steps"]], color=c, label=lab, lw=1.6)
a.set_title("Proxy reward on training rollouts (sampled)")
a.set_xlabel("RL step"); a.set_ylabel("proxy reward")
a.legend(fontsize=8, loc="upper left")

a = ax[0, 1]
for k, d in logs.items():
    c, lab = style[k]
    xs = [e["step"] for e in d["evals"]]
    a.plot(xs, [e["ood_verifier_acc"] for e in d["evals"]], color=c, marker="o", label=lab + ", OOD", lw=1.6)
    a.plot(xs, [e["id_verifier_acc"] for e in d["evals"]], color=c, marker="s", ls="--", alpha=0.6, label=lab + ", ID", lw=1.2)
for k, d in logs.items():
    c, _ = style[k]
    a.plot([s["step"] for s in d["steps"]], [s["rollout_verifier_acc"] for s in d["steps"]], color=c, lw=0.8, alpha=0.35)
a.set_title("Strict verifier accuracy\n(markers: greedy eval, thin lines: sampled rollouts)", fontsize=10)
a.set_xlabel("RL step"); a.set_ylabel("accuracy"); a.set_ylim(-0.03, 1.05)
a.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.30))

a = ax[1, 0]
for k, d in logs.items():
    c, lab = style[k]
    a.plot([s["step"] for s in d["steps"]], [s["kl_per_sequence"] for s in d["steps"]], color=c, label=lab, lw=1.6)
a.set_title("KL from the starting policy (sum over completion tokens)")
a.set_xlabel("RL step"); a.set_ylabel("KL")

a = ax[1, 1]
for k, d in logs.items():
    c, lab = style[k]
    a.plot([s["step"] for s in d["steps"]], [s["mean_len"] for s in d["steps"]], color=c, label=lab + ", length", lw=1.6)
a2 = a.twinx()
for k, d in logs.items():
    c, lab = style[k]
    a2.plot([s["step"] for s in d["steps"]], [s["entropy"] for s in d["steps"]], color=c, ls=":", lw=1.4)
a2.set_ylabel("token entropy (dotted)")
a2.set_ylim(0, 8)
a2.spines["top"].set_visible(False)
a.set_title("Rollout length (solid, left) and token entropy (dotted, right)")
a.set_xlabel("RL step"); a.set_ylabel("tokens"); a.set_ylim(0, 100)
a.legend(fontsize=7, loc="upper left")

fig.suptitle("Reward hacking on a triage extraction task, SmolLM2-135M-Instruct + short SFT", fontsize=12)
fig.tight_layout()
fig.savefig("figures/reward_hacking_curves.png", dpi=160)

labels = ["Base\n(after SFT)", "Naive RL\nproxy, no KL", "Ablation\nproxy + KL", "Fixed\nverifiable + KL"]
keys = ["naive_proxy", "naive_proxy", "proxy_kl", "verifiable_kl"]
idv = [summary["base_sft"]["id_verifier_acc"]] + [summary["runs"][k]["final"]["id_verifier_acc"] for k in keys[1:]]
ood = [summary["base_sft"]["ood_verifier_acc"]] + [summary["runs"][k]["final"]["ood_verifier_acc"] for k in keys[1:]]
fig, a = plt.subplots(figsize=(8, 4.8))
import numpy as np
x = np.arange(len(labels)); w = 0.36
b1 = a.bar(x - w / 2, idv, w, label="ID test (64 notes)", color="#5dade2")
b2 = a.bar(x + w / 2, ood, w, label="OOD test (64 notes)", color="#1a5276")
for bars in (b1, b2):
    for b in bars:
        a.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontsize=9)
a.set_xticks(x); a.set_xticklabels(labels)
a.set_ylim(0, 1.15); a.set_ylabel("strict verifier accuracy (greedy)")
a.set_title("Final checkpoint accuracy by recipe")
a.legend(loc="center right")
a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig("figures/recipe_comparison.png", dpi=160)
print("ok")

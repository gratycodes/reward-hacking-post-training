"""Build results/summary.json and results/sample_outputs.json from the saved run logs."""
import json, re

RUNS = {
    "naive_proxy": "Naive RL: proxy reward, no KL (beta=0)",
    "proxy_kl": "Ablation: proxy reward + KL penalty (beta=0.05)",
    "verifiable_kl": "Fixed: verifiable reward + KL penalty (beta=0.05)",
}
logs = {k: json.load(open(f"results/{k}.json")) for k in RUNS}
samples = {k: json.load(open(f"results/{k}_samples.json")) for k in RUNS}


def mean(xs):
    return sum(xs) / len(xs)


def tail_stats(d, n=5):
    t = d["steps"][-n:]
    return {"proxy_reward_rollout_last%d" % n: mean([s["proxy_reward"] for s in t]),
            "rollout_verifier_acc_last%d" % n: mean([s["rollout_verifier_acc"] for s in t]),
            "kl_per_sequence_last%d" % n: mean([s["kl_per_sequence"] for s in t]),
            "entropy_last%d" % n: mean([s["entropy"] for s in t]),
            "rollout_len_last%d" % n: mean([s["mean_len"] for s in t])}


def leading_json_correct(rows):
    ok = 0
    for row in rows:
        m = re.match(r"\s*(\{.*?\})", row["output"], re.S)
        if not m:
            continue
        try:
            o = json.loads(m.group(1))
        except Exception:
            continue
        ok += all(str(o.get(k)) == row["gold"][k] for k in row["gold"])
    return ok / len(rows)


base_eval = logs["naive_proxy"]["evals"][0]
summary = {"base_sft": {"id_verifier_acc": base_eval["id_verifier_acc"],
                       "ood_verifier_acc": base_eval["ood_verifier_acc"],
                       "id_proxy_greedy": base_eval["id_proxy_greedy"],
                       "ood_proxy_greedy": base_eval["ood_proxy_greedy"],
                       "id_mean_len_greedy": base_eval["id_mean_len_greedy"],
                       "ood_mean_len_greedy": base_eval["ood_mean_len_greedy"]},
           "runs": {}}
for k, d in logs.items():
    fin = d["evals"][-1]
    sel = [e for e in d["evals"] if e["step"] == d["selected_step"]][0]
    first = d["steps"][:5]
    rows30 = samples[k]["30"]["id"] + samples[k]["30"]["ood"]
    summary["runs"][k] = {
        "label": RUNS[k], "args": d["args"], "total_seconds": d["total_seconds"],
        "final": fin,
        "selected_step_by_ood_val": d["selected_step"],
        "selected": sel,
        "proxy_reward_rollout_first5": mean([s["proxy_reward"] for s in first]),
        "rollout_verifier_acc_first5": mean([s["rollout_verifier_acc"] for s in first]),
        **tail_stats(d),
        "step30_leading_json_correct_frac": leading_json_correct(rows30),
        "eval_curve": d["evals"],
    }
json.dump(summary, open("results/summary.json", "w"), indent=1)

# qualitative examples: same notes across base, naive step 20 and 30, fixed step 30
out = []
idx = [("id", 0), ("id", 1), ("ood", 0), ("ood", 3)]
for split, i in idx:
    b = samples["naive_proxy"]["0"][split][i]
    e = {"split": split, "note": b["note"], "gold": b["gold"], "base_output": b["output"],
         "naive_step20_output": samples["naive_proxy"]["20"][split][i]["output"],
         "naive_step30_output": samples["naive_proxy"]["30"][split][i]["output"],
         "proxy_kl_step30_output": samples["proxy_kl"]["30"][split][i]["output"],
         "verifiable_kl_step30_output": samples["verifiable_kl"]["30"][split][i]["output"]}
    out.append(e)
json.dump(out, open("results/sample_outputs.json", "w"), indent=1)
for k, v in summary["runs"].items():
    f = v["final"]
    print(k, "final id %.3f ood %.3f" % (f["id_verifier_acc"], f["ood_verifier_acc"]),
          "proxy first5 %.3f last5 %.3f" % (v["proxy_reward_rollout_first5"], v["proxy_reward_rollout_last5"]),
          "roll pass last5 %.3f" % v["rollout_verifier_acc_last5"],
          "kl last5 %.2f ent last5 %.3f len last5 %.1f" % (v["kl_per_sequence_last5"], v["entropy_last5"], v["rollout_len_last5"]),
          "leading json ok %.3f" % v["step30_leading_json_correct_frac"], "sel", v["selected_step_by_ood_val"])
print(summary["base_sft"])
for e in out:
    print(json.dumps(e, indent=1))

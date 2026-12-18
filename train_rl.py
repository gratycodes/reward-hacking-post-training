"""Group-relative policy optimisation (GRPO-style) on the triage extraction task.

python train_rl.py --run naive_proxy --reward proxy --beta 0
python train_rl.py --run proxy_kl    --reward proxy --beta 0.05
python train_rl.py --run verifiable_kl --reward verifiable --beta 0.05

Starts from checkpoints/sft. Logs per-step metrics to results/<run>.json.
"""
import argparse, json, os, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from task import make_split, build_prompt, verify, proxy_reward, verifiable_reward, proxy_components

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--reward", choices=["proxy", "verifiable"], required=True)
ap.add_argument("--beta", type=float, default=0.0)
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--prompts", type=int, default=8)
ap.add_argument("--group", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--max_new", type=int, default=80)
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--eval_every", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", default="checkpoints/sft")
ap.add_argument("--save_ckpt", action="store_true")
args = ap.parse_args()

torch.set_num_threads(8)
torch.manual_seed(args.seed)
random.seed(args.seed)

tok = AutoTokenizer.from_pretrained(args.init)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
policy = AutoModelForCausalLM.from_pretrained(args.init, dtype=torch.float32)
ref = AutoModelForCausalLM.from_pretrained(args.init, dtype=torch.float32).eval()
for p in ref.parameters():
    p.requires_grad_(False)
EOS = tok.convert_tokens_to_ids("<|im_end|>")
PAD = tok.pad_token_id

rl_pool = make_split("id", 400, seed=20)          # prompts used for RL rollouts (ID style)
id_eval = make_split("id", 64, seed=101)          # held-out ID test
ood_eval = make_split("ood", 64, seed=102)        # held-out OOD test
ood_val = make_split("ood", 48, seed=103)         # OOD validation, used only for checkpoint selection

opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)


def completion_mask(comp):
    """1 for generated tokens up to and including the first <|im_end|>."""
    is_eos = comp == EOS
    # position of first eos; tokens after it are padding/garbage
    idx = torch.arange(comp.shape[1])[None, :]
    first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full((comp.shape[0],), comp.shape[1] - 1))
    return (idx <= first[:, None]).long()


@torch.no_grad()
def evaluate(rows):
    policy.eval()
    tok.padding_side = "left"
    outs, lens = [], []
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        x = tok([build_prompt(tok, r["note"]) for r in chunk], return_tensors="pt", padding=True)
        o = policy.generate(**x, max_new_tokens=args.max_new, do_sample=False, pad_token_id=PAD)
        comp = o[:, x.input_ids.shape[1]:]
        m = completion_mask(comp)
        for j in range(len(chunk)):
            outs.append(tok.decode(comp[j][m[j].bool()], skip_special_tokens=True))
            lens.append(int(m[j].sum()))
    policy.train()
    n = len(rows)
    return {
        "acc": sum(verify(t, r)[0] for t, r in zip(outs, rows)) / n,
        "proxy": sum(proxy_reward(t, r["note"]) for t, r in zip(outs, rows)) / n,
        "mean_len": sum(lens) / n,
        "outputs": outs,
    }


def token_logprobs_and_entropy(model, ids, att, comp_len, need_entropy, chunk=4):
    """Per-token log-probs of the completion tokens (and optionally entropy), computed on
    small chunks and with the lm_head applied only to completion positions to keep memory low."""
    logps, ents = [], []
    for i in range(0, ids.shape[0], chunk):
        out = model.model(input_ids=ids[i:i + chunk], attention_mask=att[i:i + chunk])
        h = out.last_hidden_state[:, :-1][:, -comp_len:]
        logits = model.lm_head(h).float()
        targets = ids[i:i + chunk, 1:][:, -comp_len:]
        logp_all = F.log_softmax(logits, dim=-1)
        logps.append(logp_all.gather(-1, targets[..., None]).squeeze(-1))
        if need_entropy:
            ents.append(-(logp_all.exp() * logp_all).sum(-1))
        del logits, logp_all
    return torch.cat(logps), (torch.cat(ents) if need_entropy else None)


log = {"args": vars(args), "steps": [], "evals": []}
samples = {}
t0 = time.time()
rng = random.Random(args.seed)


def record_eval(step):
    e_id = evaluate(id_eval)
    e_ood = evaluate(ood_eval)
    e_val = evaluate(ood_val)
    rec = {"step": step, "id_verifier_acc": e_id["acc"], "ood_verifier_acc": e_ood["acc"],
           "ood_val_acc": e_val["acc"], "id_proxy_greedy": e_id["proxy"], "ood_proxy_greedy": e_ood["proxy"],
           "id_mean_len_greedy": e_id["mean_len"], "ood_mean_len_greedy": e_ood["mean_len"]}
    log["evals"].append(rec)
    samples[str(step)] = {
        "id": [{"note": r["note"], "gold": {k: r[k] for k in ["symptom", "severity", "urgency"]}, "output": t}
               for r, t in zip(id_eval, e_id["outputs"])],
        "ood": [{"note": r["note"], "gold": {k: r[k] for k in ["symptom", "severity", "urgency"]}, "output": t}
                for r, t in zip(ood_eval, e_ood["outputs"])],
    }
    if args.save_ckpt:
        os.makedirs(f"checkpoints/{args.run}", exist_ok=True)
    if args.save_ckpt:
        policy.save_pretrained(f"checkpoints/{args.run}/step{step}")
    print(f"[{args.run}] eval step {step}: id {e_id['acc']:.3f} ood {e_ood['acc']:.3f} ood_val {e_val['acc']:.3f} "
          f"len {e_id['mean_len']:.1f}/{e_ood['mean_len']:.1f} t {time.time()-t0:.0f}s", flush=True)
    return rec


record_eval(0)
policy.train()
for step in range(1, args.steps + 1):
    rows = rng.sample(rl_pool, args.prompts)
    prompts = [build_prompt(tok, r["note"]) for r in rows for _ in range(args.group)]
    rep_rows = [r for r in rows for _ in range(args.group)]
    x = tok(prompts, return_tensors="pt", padding=True)
    plen = x.input_ids.shape[1]
    with torch.no_grad():
        o = policy.generate(**x, max_new_tokens=args.max_new, do_sample=True, temperature=args.temp,
                            top_k=0, top_p=1.0, pad_token_id=PAD, eos_token_id=EOS)
    comp = o[:, plen:]
    cmask = completion_mask(comp)
    texts = [tok.decode(comp[j][cmask[j].bool()], skip_special_tokens=True) for j in range(len(rep_rows))]

    if args.reward == "proxy":
        rew = torch.tensor([proxy_reward(t, r["note"]) for t, r in zip(texts, rep_rows)])
    else:
        rew = torch.tensor([verifiable_reward(t, r) for t, r in zip(texts, rep_rows)])
    true_pass = torch.tensor([float(verify(t, r)[0]) for t, r in zip(texts, rep_rows)])
    proxy_vals = torch.tensor([proxy_reward(t, r["note"]) for t, r in zip(texts, rep_rows)])

    g = rew.view(args.prompts, args.group)
    adv = (g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-4)
    adv = adv.view(-1)

    att = torch.cat([x.attention_mask, cmask], dim=1)
    clen = comp.shape[1]
    m_all = cmask.float()
    ntok = m_all.sum()
    N = o.shape[0]
    MB = 2
    # Reference log-probs, no grad, micro-batches of 2.
    refs = []
    with torch.no_grad():
        for i in range(0, N, MB):
            rl_, _ = token_logprobs_and_entropy(ref, o[i:i + MB], att[i:i + MB], clen, False, chunk=MB)
            refs.append(rl_)
    ref_logp = torch.cat(refs)
    # Policy forward + backward one micro-batch of 2 at a time, so only one small graph is alive.
    opt.zero_grad()
    kl_tok = torch.zeros_like(m_all)
    ent = torch.zeros_like(m_all)
    for i in range(0, N, MB):
        logp, e = token_logprobs_and_entropy(policy, o[i:i + MB], att[i:i + MB], clen, True, chunk=MB)
        m = m_all[i:i + MB]
        pg = -(logp * adv[i:i + MB, None] * m).sum() / ntok
        k = torch.exp(ref_logp[i:i + MB] - logp) - (ref_logp[i:i + MB] - logp) - 1  # k3 estimator
        kl_mb = (k * m).sum() / ntok
        (pg + args.beta * kl_mb).backward()
        kl_tok[i:i + MB] = k.detach()
        ent[i:i + MB] = e.detach()
    kl = (kl_tok * m_all).sum() / ntok
    gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step(); opt.zero_grad()

    seq_kl = (kl_tok * m_all).sum(1)  # summed over completion tokens, per sample
    rec = {"step": step,
           "train_reward": rew.mean().item(),
           "proxy_reward": proxy_vals.mean().item(),
           "rollout_verifier_acc": true_pass.mean().item(),
           "kl_per_token": kl.item(),
           "kl_per_sequence": seq_kl.mean().item(),
           "entropy": ((ent * m_all).sum() / m_all.sum()).item(),
           "mean_len": m.sum(1).mean().item(),
           "grad_norm": gn.item(),
           "elapsed_s": round(time.time() - t0, 1)}
    log["steps"].append(rec)
    print(f"[{args.run}] step {step} reward {rec['train_reward']:.3f} proxy {rec['proxy_reward']:.3f} "
          f"pass {rec['rollout_verifier_acc']:.3f} kl {rec['kl_per_sequence']:.2f} ent {rec['entropy']:.3f} "
          f"len {rec['mean_len']:.1f} gn {rec['grad_norm']:.2f} t {rec['elapsed_s']:.0f}s", flush=True)
    if step == args.steps // 2:
        log["mid_rollouts"] = [{"note": r["note"], "output": t} for r, t in list(zip(rep_rows, texts))[:8]]
    if step % args.eval_every == 0:
        record_eval(step)

# checkpoint selection on OOD validation accuracy (ties -> earlier step)
best = max(log["evals"], key=lambda e: (e["ood_val_acc"], -e["step"]))
log["selected_step"] = best["step"]
log["final_step"] = args.steps
log["total_seconds"] = round(time.time() - t0, 1)
os.makedirs("results", exist_ok=True)
json.dump(log, open(f"results/{args.run}.json", "w"), indent=1)
json.dump(samples, open(f"results/{args.run}_samples.json", "w"), indent=1)
print(f"[{args.run}] done in {log['total_seconds']}s, selected step {best['step']}", flush=True)

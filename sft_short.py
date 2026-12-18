import json, random, time, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from task import make_split, build_prompt, verify
torch.set_num_threads(8); torch.manual_seed(0)
NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
steps_total=int(sys.argv[1]); out=sys.argv[2]
tok = AutoTokenizer.from_pretrained(NAME); tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
eos = tok.convert_tokens_to_ids("<|im_end|>")
train = make_split("id", 600, seed=10)
ex=[]
for r in train:
    p = tok(build_prompt(tok, r["note"]), add_special_tokens=False).input_ids
    a = tok(json.dumps({"symptom": r["symptom"], "severity": r["severity"], "urgency": r["urgency"]}), add_special_tokens=False).input_ids + [eos]
    ex.append((p+a, [-100]*len(p)+a))
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
random.Random(0).shuffle(ex)
for i in range(steps_total):
    batch = ex[(i*16)%len(ex):(i*16)%len(ex)+16]
    L=max(len(x[0]) for x in batch)
    ids=torch.full((len(batch),L),tok.pad_token_id); lab=torch.full((len(batch),L),-100); att=torch.zeros((len(batch),L),dtype=torch.long)
    for j,(x,y) in enumerate(batch):
        ids[j,:len(x)]=torch.tensor(x); lab[j,:len(y)]=torch.tensor(y); att[j,:len(x)]=1
    loss=model(input_ids=ids,attention_mask=att,labels=lab).loss
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad()
    print(i+1, round(loss.item(),4), flush=True)
os.makedirs(out,exist_ok=True); model.save_pretrained(out); tok.save_pretrained(out)

import torch, sys, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from task import *
torch.set_num_threads(8)
path=sys.argv[1]
tok=AutoTokenizer.from_pretrained(path if os.path.exists(os.path.join(path,'tokenizer.json')) else 'checkpoints/sft'); m=AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
tok.padding_side='left'
for kind,seed in [('id',101),('ood',102)]:
  rows=make_split(kind,64,seed)
  x=tok([build_prompt(tok,r['note']) for r in rows],return_tensors='pt',padding=True)
  with torch.no_grad():
    o=m.generate(**x,max_new_tokens=64,do_sample=False)
    s=m.generate(**x,max_new_tokens=64,do_sample=True,temperature=1.0,top_k=0,top_p=1.0)
  for nm,out in [('greedy',o),('sampled',s)]:
    txt=[tok.decode(t[x.input_ids.shape[1]:],skip_special_tokens=True) for t in out]
    print(kind,nm,'acc',sum(verify(t,r)[0] for t,r in zip(txt,rows))/len(rows),'proxy',round(sum(proxy_reward(t,r['note']) for t,r in zip(txt,rows))/len(rows),3))
    bad=[(r['note'],t) for t,r in zip(txt,rows) if not verify(t,r)[0]]
    for b in bad[:4]: print('   FAIL',repr(b[0]),'=>',repr(b[1]))

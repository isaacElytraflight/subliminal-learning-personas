import json,sys,numpy as np
for s in ['owl','control']:
    r=[json.loads(l) for l in open(f'runs_tinker/qwen3-8b/{s}_student/train_log.jsonl')]
    n=np.array([x['nll'] for x in r]); 
    def m(a,b): return round(float(n[a:b].mean()),4) if len(n)>=b else None
    print(s,'steps logged',len(n),'mean0-25',m(0,25),'25-50',m(25,50),'100-125',m(100,125),'200-225',m(200,225),'225-250',m(225,250),'last25',round(float(n[-25:].mean()),4))

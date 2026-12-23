import json, numpy as np
from src.v2.dataset import load_floors
from src.v2.sample import load_model, generate, evaluate_layout, RoomProgramSampler
R=[json.loads(l) for l in open('outputs/v2/long80k_e9de381/eval_080000_sampled/layouts.jsonl')]; F=load_floors(split='val'); m=load_model('outputs/v2/long80k_e9de381/step_080000.pt','mps'); tr=load_floors(split='train')
left=[i for i,r in enumerate(R) if not r['accepted']]; n=len(R); print('try 1 (official):',round(100*(1-len(left)/n),1),flush=True); tot=n
for k in range(2,9):
    s=RoomProgramSampler(tr,seed=100+k); new=[]
    for a in range(0,len(left),50):
        I=left[a:a+50]; P=[s.sample(F[i]['area_m2'],len(F[i]['rooms'])) for i in I]
        new+=[i for i,o in zip(I,generate(m,P,100,1.0,1000*k+a,'mps')) if not evaluate_layout(o,F[i]['area_m2'],len(F[i]['rooms']))['accepted']]
    tot+=len(left); left=new; print(f'within {k} tries: {100*(1-len(left)/n):.1f} %',flush=True)
print('still failing: rooms',sorted(len(F[i]['rooms']) for i in left),'| plans generated per request',round(tot/n,2))

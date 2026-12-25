import json, csv, logging
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
import torch
from markov_property_task1_60.probe import HERE,roster,restore,fingerprint,histories,metrics,EhrenfestModel

out=Path(__file__).resolve().parent
torch.set_num_threads(1)
r=next(r for r in roster() if (r.n,r.length,r.start,r.seed)==(50,1000,20,11))
record=json.loads((HERE/'task1_index.json').read_text())[r.key]
with ZipFile(HERE/'Task2-formal-60.zip') as f:
    raw=f.read(HERE.name+'/inputs/'+Path(record['checkpoint_file']).name)
assert sha256(raw).hexdigest()==record['sha256']
net,counts,info=restore(r,record,raw)
x=np.array([25,20,15,10,5])
hm,hp=histories(x)
p=EhrenfestModel(50).transition_matrix()[x]
with torch.inference_mode():
    def infer(h):
        return np.stack([net(torch.tensor(seq[None,:],dtype=torch.long))[0,-1].softmax(-1).numpy() for seq in h])
    a,b=infer(hm),infer(hp)
assert fingerprint(net.state_dict())==info['weights_sha256']
v=metrics(a,b,p)
assert np.all(v['D']<=2*v['E']+1e-12)
assert min(a.min(),b.min())>0
np.testing.assert_allclose(np.stack((a,b)).sum(-1),1,rtol=0,atol=1e-12)
results={'q_minus':a,'q_plus':b,'P_x':p,'input_count':counts[x-1],**v}
with np.load(HERE/'results/paired_N50.npz') as z:
    idx=np.flatnonzero(z['run_id']==r.key).item()
    u=np.flatnonzero((z['L']==1000)&(z['seed']==11)&(z['start']=='uniform')).item()
    for k,val in results.items():
        np.testing.assert_allclose(val,z[k][idx,x-1],atol=1e-12,rtol=0)
    delta=max(abs(results[k]-z[k][idx,x-1]).max() for k in ('q_minus','q_plus'))
    ref={k:z[k][u,x-1] for k in ['D','E','TV_average','input_count','q_minus','q_plus']}
print(r.key, 'max difference',delta)
np.savez_compressed(out/'fixed20_five.npz',x=x,y=np.arange(51),h_minus=hm,h_plus=hp,**results,model_json=json.dumps(info))
rows=[]
for i,t in enumerate(x):
    print('x',t)
    for arm,ds in [('Fixed 20',results),('Uniform',ref)]:
        print(arm,[float(ds[k][i]) for k in ('input_count','D','E','TV_average')])
        for name,h in [('q_minus',hm),('q_plus',hp)]:
            q=ds[name][i]
            vals=[q[t-1],q[t+1],q[p[i]==0].sum(),abs(q-p[i]).sum()/2]
            if arm=='Fixed 20': print(name,' '.join(f'{val:.9g}' for val in vals),'peak',q.argmax(),q.max())
            rows.append(dict(start=arm,N=50,L=1000,seed=11,x=t,history=tuple(h[i].tolist()),q=name,
                             down=vals[0],up=vals[1],other=vals[2],TV=vals[3],peak_y=q.argmax(),peak_probability=q.max(),
                             **{k:ds[k][i] for k in ('input_count','D','E','TV_average')}))
with (out/'fixed20_vs_uniform.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

"""Synthetic only: fit/selection/test data disjoint, three independent seeds."""
import csv, json, platform, sys
from pathlib import Path
import numpy as np
from npc.compiler import candidates,pareto,error,profile
from npc.program import Program,op

def main():
    out=Path(sys.argv[1] if len(sys.argv)>1 else "research/results")
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in (7,19,43):
        rng=np.random.default_rng(seed)
        n=32
        cal,selection,test=[rng.normal(size=(n,64)).astype('f') for _ in range(3)]
        A=rng.normal(size=(4,4)).astype('f');B=rng.normal(size=(8,8)).astype('f')
        base=np.kron(A,B)
        w0=base*rng.uniform(.5,1.5,size=(n,1))*rng.uniform(.5,1.5,size=(1,n))
        for fixture,w in [('heterogeneous_kron_diag',w0.astype('f')),('independent_dense',rng.normal(size=(n,n)).astype('f'))]:
            allrows=candidates(w,cal,selection)
            for budget in (1024,2048,4096):
                feasible=[r for r in allrows if r['bytes']<=budget]
                front=pareto(feasible)
                for pool,group in [('fixed',[r for r in feasible if not r['name'].startswith('npc_')]),('npc',feasible)]:
                    if not group:continue
                    best=min(group,key=lambda r:(r['selection_error'],r['bytes']))
                    p=best['program']; payload=p.pack()
                    p=Program.unpack(payload)
                    row={k:v for k,v in best.items() if k!='program'}
                    row.update(seed=seed,fixture=fixture,budget=budget,pool=pool,
                               test_error=error(p,w,test),pareto=any(best is r for r in front),
                               dense_payload_bytes=w.nbytes)
                    rows.append(row)
    with (out/'synthetic.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'metadata.json').write_text(json.dumps(dict(classification="SYNTHETIC COMPONENT ONLY",python=sys.version,
        numpy=np.__version__,platform=platform.platform(),seeds=[7,19,43],rows=len(rows),
        selection_rule="min selection error under actual packed byte cap; tie bytes",
        latency="median of 15 single-vector warm reference calls"),indent=2))
    print(f"{len(rows)} synthetic selection records")
if __name__=='__main__':main()

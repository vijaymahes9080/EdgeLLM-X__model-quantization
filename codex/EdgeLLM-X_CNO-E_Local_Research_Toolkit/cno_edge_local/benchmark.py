"""Preregistered synthetic comparison. This is NOT language-model inference."""
import argparse,csv,json,platform,statistics,time
from pathlib import Path
import numpy as np
import scipy
from cno_edge.fit import fit_cno1,fit_cno2,independent,relative_error,direct_share,subspace_similarity,independent_bytes
from cno_edge.operators import Operators,pack
from cno_edge.budget import qwen_budget

SEEDS=(7,19,43)
BUDGETS=(5000,9000)
def fixture(seed,kind):
    rng=np.random.default_rng(seed)
    l,m,n,k=8,32,32,4
    u=np.linalg.qr(rng.normal(size=(m,k)))[0]
    v=np.linalg.qr(rng.normal(size=(n,k)))[0]
    if kind=="shared_diagonal":
        w=np.array([u@np.diag(rng.normal(size=k))@v.T for _ in range(l)])
    elif kind=="shared_mixed":
        w=np.array([u@rng.normal(size=(k,k))@v.T for _ in range(l)])
    elif kind=="independent_dense":
        w=rng.normal(size=(l,m,n))/np.sqrt(n)
    else: raise ValueError(kind)
    scale=rng.uniform(.5,1.5,size=(l,n,1))
    x=rng.normal(size=(l,n,96))*scale
    test=rng.normal(size=(l,n,64))*scale
    return w,x,test

def max_rank(w,budget,method):
    l,m,n=w.shape
    for k in range(min(m,n),0,-1):
        if method=="independent":
            size=independent_bytes(np.zeros((l,m,k),np.float32),np.zeros((l,n,k),np.float32))
        else:
            size=len(Operators(np.zeros((m,k)),np.zeros((n,k)),np.zeros((l,k))).to_bytes())
        if size<=budget:return k
    return 0

def sparse_config(w,budget):
    l,m,n=w.shape
    # Fixed policy, not a held-out quality search.
    for k in range(8,0,-1):
        for s in range(min(k*k,12),0,-1):
            z=np.zeros((l,s),np.int32)
            size=len(Operators(np.zeros((m,k)),np.zeros((n,k)),np.zeros((l,s)),z,z).to_bytes())
            if size<=budget:return k,s
    return None

def latency(apply,w,test,reps=5):
    x=test[0,:,0].astype(np.float32)
    for _ in range(20):apply(0,x)
    measurements=[]
    for _ in range(reps):
        t=time.perf_counter_ns()
        for i in range(200):apply(i%len(w),x)
        measurements.append((time.perf_counter_ns()-t)/200/1000)
    return statistics.median(measurements)

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; diagnostics={}
    for kind in ("shared_diagonal","shared_mixed","independent_dense"):
      for seed in SEEDS:
        w,x,test=fixture(seed,kind)
        diagnostics[f"{kind}_{seed}"]=subspace_similarity(w,4)
        dense=w.astype(np.float32)
        for budget in BUDGETS:
          candidates=[("dense",len(pack({"w":dense})),lambda i,b:dense[i]@b,None,None)]
          a=direct_share(w,x)
          candidates.append(("direct_share",len(pack({"w":a})),lambda i,b:a@b,None,None))
          r=max_rank(w,budget,"independent")
          if r:
            u,v=independent(w,x,r)
            candidates.append(("independent_svd",independent_bytes(u,v),lambda i,b:u[i]@(v[i].T@b),r,None))
          k=max_rank(w,budget,"cno1")
          # Cap the tiny proof-of-concept optimizer at rank 12.
          k=min(k,12)
          if k:
            t=time.perf_counter()
            model,info=fit_cno1(w,x,k,seed,maxiter=300)
            info["fit_seconds"]=time.perf_counter()-t
            candidates.append(("cno1",len(model.to_bytes()),model.apply,k,info))
          config=sparse_config(w,budget)
          if config:
            k,s=config
            t=time.perf_counter()
            model2=fit_cno2(w,x,k,s)
            candidates.append(("cno2",len(model2.to_bytes()),model2.apply,k,{"s":s,"fit_seconds":time.perf_counter()-t}))
          for name,size,apply,rank,info in candidates:
            rows.append(dict(fixture=kind,seed=seed,budget_bytes=budget,variant=name,serialized_bytes=size,
                within_budget=size<=budget,rank=rank,fit_info=json.dumps(info),
                calibration_error=relative_error(w,x,apply),heldout_error=relative_error(w,test,apply),
                projection_us=latency(apply,w,test)))
    with (out/"synthetic_results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    summary=[]
    for kind in ("shared_diagonal","shared_mixed","independent_dense"):
      for budget in BUDGETS:
        group=[r for r in rows if r["fixture"]==kind and r["budget_bytes"]==budget]
        baseline={r["seed"]:r for r in group if r["variant"]=="independent_svd"}
        for name in ("cno1","cno2"):
            rs=[r for r in group if r["variant"]==name]
            if not rs:continue
            passes=[r["within_budget"] and r["heldout_error"]<=.05 and r["heldout_error"]<=baseline[r["seed"]]["heldout_error"]+1e-9 for r in rs]
            summary.append(dict(fixture=kind,budget_bytes=budget,variant=name,
              candidate_mean_error=statistics.mean(r["heldout_error"] for r in rs),
              svd_mean_error=statistics.mean(baseline[r["seed"]]["heldout_error"] for r in rs),
              candidate_bytes=rs[0]["serialized_bytes"],svd_bytes=next(iter(baseline.values()))["serialized_bytes"],
              median_projection_us=statistics.median(r["projection_us"] for r in rs),
              passed_seeds=sum(passes),total_seeds=len(passes)))
    meta={"classification":"MEASURED_SYNTHETIC_COMPONENT_ONLY","python":platform.python_version(),
      "numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.platform(),"seeds":SEEDS,
      "budgets":BUDGETS,"quality_gate":"heldout normalized squared output error <= .05 and <= matched-budget SVD",
      "real_model":"NOT_RUN","physical_2gb":"NOT_RUN","results":summary,
      "theoretical_qwen_budget":qwen_budget()}
    try:
        import resource
        meta["process_peak_rss_kib_linux"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if platform.system()=="Linux" else None
    except ImportError: pass
    (out/"summary.json").write_text(json.dumps(meta,indent=2))
    (out/"subspace_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    print(json.dumps(meta,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("research/results"))
    run(p.parse_args().output)

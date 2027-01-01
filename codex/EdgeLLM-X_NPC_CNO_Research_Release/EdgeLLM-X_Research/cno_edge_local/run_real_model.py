"""Offline selected-layer teacher experiment. Requires local HF checkpoint.

This is a conversion-machine experiment, not whole-model compact deployment.
No network, no remote model code, no package installation, no repository changes.
"""
import argparse, hashlib, json, os, platform, sys, time, threading
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from cno_edge.scalable import fit_shared, one_sided, independent_svd, baseline_rank
from cno_edge.operators import pack
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_DATASETS_OFFLINE"]="1"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def texts(path,limit):
    p=Path(path)
    lines=list(dict.fromkeys(x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()))
    if len(lines)<2:raise ValueError(f"{p.name}: at least 2 distinct nonempty lines required")
    return lines[:limit]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--heldout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--layers",default="0,1,2,3")
    p.add_argument("--role",choices=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],default="k_proj")
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--entries",type=int,default=12)
    p.add_argument("--seq-len",type=int,default=64)
    p.add_argument("--samples",type=int,default=8)
    p.add_argument("--activation-cap",type=int,default=256)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--generate-tokens",type=int,default=8)
    args=p.parse_args()
    if not (1<=args.rank<=64 and 1<=args.entries<=args.rank**2 and 4<=args.seq_len<=512 and 2<=args.samples<=64 and 8<=args.activation_cap<=4096 and 1<=args.threads<=32 and 0<=args.generate_tokens<=32):
        p.error("Invalid research limits")
    layers=[int(x) for x in args.layers.split(",")]
    if len(layers)<2 or len(layers)>16 or len(set(layers))!=len(layers) or min(layers)<0:
        p.error("Specify 2–16 distinct nonnegative layer numbers")
    cal=texts(args.calibration,args.samples); held=texts(args.heldout,args.samples)
    if set(cal)&set(held):p.error("Calibration and held-out prompts overlap")
    chk=args.checkpoint.resolve()
    shards=sorted(chk.glob("*.safetensors"))
    if not chk.is_dir() or not (chk/"config.json").is_file() or not shards:
        p.error("Expected local Hugging Face safetensors checkpoint directory")
    if args.output.exists():p.error("Output directory exists; choose a new run directory")
    try:
        import torch, transformers, psutil
        from transformers import AutoModelForCausalLM,AutoTokenizer
    except ImportError as e:
        p.error(f"Local dependencies unavailable: {e}. See README_LOCAL.md.")
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    disk=sum(f.stat().st_size for f in shards)
    vm=psutil.virtual_memory()
    # Conservative heuristic for original FP32 teacher plus fitting buffers.
    required=max(3*disk,2*1024**3)+512*1024**2
    if vm.available<required:
        p.error(f"Insufficient available conversion RAM: {vm.available} bytes; heuristic {required} bytes. Use a larger conversion machine.")
    args.output.mkdir(parents=True)
    metadata={"status":"RUNNING","classification":"REAL_SELECTED_LAYER_EXPERIMENT_NOT_COMPACT_DEPLOYMENT",
      "platform":platform.platform(),"processor":platform.processor(),"physical_ram_bytes":vm.total,
      "python":platform.python_version(),"torch":torch.__version__,"transformers":transformers.__version__,
      "numpy":np.__version__,"config":vars(args).copy(),"calibration_sha256":sha(args.calibration),
      "heldout_sha256":sha(args.heldout),"checkpoint_files":{f.name:{"bytes":f.stat().st_size,"sha256":sha(f)} for f in sorted(chk.iterdir()) if f.is_file() and (f.suffix==".safetensors" or f.name in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt"))}}
    metadata["config"]={k:str(v) if isinstance(v,Path) else v for k,v in metadata["config"].items()}
    report=args.output/"report.json"
    def save():report.write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding="utf-8")
    peaks={"process_rss_bytes":0,"system_nonavailable_bytes":0,"swap_used_bytes":0}
    proc=psutil.Process()
    stop=threading.Event()
    def sample():
        while not stop.is_set():
            m=psutil.virtual_memory()
            peaks["process_rss_bytes"]=max(peaks["process_rss_bytes"],proc.memory_info().rss)
            peaks["system_nonavailable_bytes"]=max(peaks["system_nonavailable_bytes"],m.total-m.available)
            peaks["swap_used_bytes"]=max(peaks["swap_used_bytes"],psutil.swap_memory().used)
            stop.wait(.05)
    monitor=threading.Thread(target=sample,daemon=True);monitor.start()
    save()
    try:
        tokenizer=AutoTokenizer.from_pretrained(str(chk),local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(str(chk),local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval()
        blocks=getattr(getattr(model,"model",None),"layers",None)
        if blocks is None or max(layers)>=len(blocks):raise ValueError("Unsupported decoder layout or invalid layer indices")
        group="self_attn" if args.role in ("q_proj","k_proj","v_proj","o_proj") else "mlp"
        parents=[getattr(blocks[l],group) for l in layers]
        original=[getattr(b,args.role) for b in parents]
        if any(not isinstance(o,torch.nn.Linear) for o in original):
            raise ValueError("Selected modules must be dense torch.nn.Linear")
        weights=[o.weight.detach().cpu().numpy() for o in original]
        if any(w.shape!=weights[0].shape for w in weights):raise ValueError("Matrix family shape mismatch")
        if args.rank>min(weights[0].shape):raise ValueError("Rank exceeds dimensions")
        def encode(t):
            return tokenizer(t,return_tensors="pt",truncation=True,max_length=args.seq_len)["input_ids"]
        cal_ids=[encode(t) for t in cal]
        held_ids=[encode(t) for t in held]
        if min(x.shape[-1] for x in cal_ids+held_ids)<2:raise ValueError("Each text must tokenize to at least two tokens")
        if {tuple(x.flatten().tolist()) for x in cal_ids}&{tuple(x.flatten().tolist()) for x in held_ids}:
            raise ValueError("Tokenized calibration and held-out overlap")
        activations=[[] for _ in layers];counts=[0]*len(layers)
        def capture(i):
            def fn(module,inputs):
                a=inputs[0].detach().reshape(-1,weights[i].shape[1]).cpu().numpy()
                remaining=args.activation_cap-counts[i]
                if remaining>0:
                    take=min(remaining,len(a)); indices=rng.choice(len(a),take,replace=False)
                    activations[i].append(a[indices].copy());counts[i]+=take
            return fn
        hooks=[o.register_forward_pre_hook(capture(i)) for i,o in enumerate(original)]
        try:
            with torch.inference_mode():
                for ids in cal_ids:model(ids,use_cache=False)
        finally:
            for h in hooks:h.remove()
        x=[np.concatenate(a,axis=0).T.copy() for a in activations]
        metadata["matrix_family"]={"role":args.role,"layer_indices":layers,"shape":list(weights[0].shape),"calibration_vectors":counts}
        start=time.perf_counter()
        diagonal=fit_shared(weights,x,args.rank,seed=args.seed)
        sparse=fit_shared(weights,x,args.rank,args.entries,args.seed)
        metadata["fit_seconds_for_two_shared_variants"]=time.perf_counter()-start
        candidates={}
        class FactorLinear(torch.nn.Module):
            def __init__(self,u,v,bias,coeff=None,rows=None,cols=None,core=None):
                super().__init__()
                for name,val in (("u",u),("v",v),("bias",bias),("coeff",coeff),("rows",rows),("cols",cols),("core",core)):
                    self.register_buffer(name,val)
            def forward(self,x):
                z=x@self.v
                if self.core is not None:h=z@self.core.T
                elif self.rows is not None:
                    h=z.new_zeros((*z.shape[:-1],self.u.shape[1]))
                    h.index_add_(-1,self.rows,z.index_select(-1,self.cols)*self.coeff)
                elif self.coeff is not None:h=z*self.coeff
                else:h=z
                y=h@self.u.T
                return y if self.bias is None else y+self.bias
        def tensor(a):return torch.from_numpy(np.ascontiguousarray(a))
        def bias(i):return original[i].bias.detach() if original[i].bias is not None else None
        for name,op in (("shared_diagonal",diagonal),("shared_sparse",sparse)):
            u=tensor(op.u);v=tensor(op.v)
            mods=[]
            for i in range(len(layers)):
                r=None if op.rows is None else tensor(op.rows[i].astype(np.int64))
                c=None if op.cols is None else tensor(op.cols[i].astype(np.int64))
                mods.append(FactorLinear(u,v,bias(i),tensor(op.coefficients[i]),r,c))
            payload=op.to_bytes()
            (args.output/(name+".npz")).write_bytes(payload)
            candidates[name]=(mods,len(payload))
        cap=len(sparse.to_bytes())
        for shared in (False,True):
            k=baseline_rank(weights,cap,shared)
            if not k:continue
            if shared:
                u,c=one_sided(weights,x,k,args.seed)
                t=tensor(u)
                # y = x @ C_l.T @ U.T; V = C_l.T
                mods=[FactorLinear(t,tensor(c[i].T),bias(i)) for i in range(len(layers))]
                payload=pack(dict(u=u,c=c));name="one_sided_generic"
            else:
                u,v=independent_svd(weights,k)
                mods=[FactorLinear(tensor(u[i]),tensor(v[i]),bias(i)) for i in range(len(layers))]
                payload=pack(dict(u=u,v=v));name="independent_weight_svd"
            candidates[name]=(mods,len(payload))
        @contextmanager
        def patch(mods):
            try:
                for parent,mod in zip(parents,mods):setattr(parent,args.role,mod.eval())
                yield
            finally:
                for parent,mod in zip(parents,original):setattr(parent,args.role,mod)
        def score(logits,ids,teacher_logp=None):
            logits=logits[0,:-1].float()
            labels=ids[0,1:]
            logp=torch.log_softmax(logits,dim=-1)
            nll=-logp.gather(1,labels[:,None]).sum().item()
            kl=0 if teacher_logp is None else (teacher_logp.exp()*(teacher_logp-logp)).sum().item()
            agreement=labels.numel() if teacher_logp is None else (teacher_logp.argmax(-1)==logp.argmax(-1)).sum().item()
            return nll,kl,agreement,labels.numel(),logp
        stats={name:{"nll":0.,"kl":0.,"agree":0,"tokens":0,"seconds":0.} for name in ("teacher",*candidates)}
        def update(name,values,seconds):
            d=stats[name]
            for k,v in zip(("nll","kl","agree","tokens"),values[:4]):d[k]+=v
            d["seconds"]+=seconds
        def greedy(ids,n):
            ids=ids.clone();out=[]
            t=time.perf_counter();first=None
            with torch.inference_mode():
                for _ in range(n):
                    new=int(model(ids,use_cache=False).logits[0,-1].argmax())
                    if first is None:first=time.perf_counter()-t
                    out.append(new);ids=torch.cat([ids,torch.tensor([[new]])],dim=1)
            return {"token_ids":out,"first_token_seconds_no_cache":first,"elapsed_seconds_no_cache":time.perf_counter()-t}
        with torch.inference_mode():
            for ids in held_ids:
                t=time.perf_counter();values=score(model(ids,use_cache=False).logits,ids);update("teacher",values,time.perf_counter()-t)
                teacher_logp=values[-1]
                for name,(mods,size) in candidates.items():
                    with patch(mods):
                        t=time.perf_counter();values=score(model(ids,use_cache=False).logits,ids,teacher_logp);update(name,values,time.perf_counter()-t)
            generation={}
            if args.generate_tokens:
                generation["teacher"]=greedy(held_ids[0],args.generate_tokens)
                for name,(mods,size) in candidates.items():
                    with patch(mods):generation[name]=greedy(held_ids[0],args.generate_tokens)
        results={}
        for name,d in stats.items():
            results[name]={"perplexity":float(np.exp(d["nll"]/d["tokens"])),
                "teacher_kl_per_token":max(0.,d["kl"]/d["tokens"]),"argmax_agreement":d["agree"]/d["tokens"],
                "evaluation_tokens":d["tokens"],"evaluation_seconds":d["seconds"],
                "family_serialized_bytes":len(pack({"w":np.stack(weights)})) if name=="teacher" else candidates[name][1]}
        ref=results["teacher"]["perplexity"]
        for name,r in results.items():
            r["perplexity_relative_increase"]=r["perplexity"]/ref-1
            r["preliminary_ppl_gate_pass"]=r["perplexity_relative_increase"]<=.05
        metadata.update(status="COMPONENT_EVALUATED",results=results,generation_diagnostic=generation,
          memory_scope="conversion process retains original weights; not compact runtime",
          omitted=["whole-model conversion","conventional quantization","published dictionary baseline reproduction","reasoning benchmark","knowledge benchmark","energy","physical 2GB deployment"])
    except BaseException as e:
        metadata.update(status="FAILED",error=f"{type(e).__name__}: {e}")
        raise
    finally:
        stop.set();monitor.join()
        metadata["sampled_peak_memory"]=peaks
        save()
    print(f"Completed selected-layer diagnostic; report: {report}")
if __name__=="__main__":main()

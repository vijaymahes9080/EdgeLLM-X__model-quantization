"""Opt-in local offline single-projection conversion. Never downloads weights."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from npc.compiler import candidates,error
from npc.program import Program
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","calibration","selection","test","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--layer",type=int,default=0)
    p.add_argument("--role",choices=["q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"],default="k_proj")
    p.add_argument("--budget",type=int,required=True)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--max-dim",type=int,default=1024)
    a=p.parse_args()
    if not a.checkpoint.is_dir() or not (a.checkpoint/"config.json").is_file() or not list(a.checkpoint.glob("*.safetensors")):p.error("local safetensors checkpoint required")
    if a.output.exists():p.error("output already exists")
    if a.layer<0 or a.budget<=0 or not 1<=a.max_dim<=2048:p.error("invalid limits")
    sets=[list(dict.fromkeys(t.strip() for t in f.read_text(encoding="utf8").splitlines() if t.strip())) for f in (a.calibration,a.selection,a.test)]
    if any(len(s)<2 for s in sets) or any(set(sets[i])&set(sets[j]) for i in range(3) for j in range(i)):p.error("require three disjoint text sets")
    import torch,psutil
    from transformers import AutoTokenizer,AutoModelForCausalLM
    disk=sum(f.stat().st_size for f in a.checkpoint.glob("*.safetensors"))
    if psutil.virtual_memory().available < max(3*disk,2*1024**3)+512*1024**2:p.error("insufficient conversion RAM (heuristic)")
    torch.set_num_threads(2); torch.manual_seed(a.seed)
    model=AutoModelForCausalLM.from_pretrained(str(a.checkpoint),local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(str(a.checkpoint),local_files_only=True,trust_remote_code=False)
    parent=getattr(model.model.layers[a.layer],"self_attn" if a.role.endswith("_proj") and a.role[0] in "qkvo" else "mlp")
    original=getattr(parent,a.role);w=original.weight.detach().numpy()
    if max(w.shape)>a.max_dim:p.error("projection exceeds bounded reference compiler limit")
    ids=[[tok(t,return_tensors="pt",truncation=True,max_length=64).input_ids for t in s[:8]] for s in sets]
    keys=[{tuple(t.flatten().tolist()) for t in s} for s in ids]
    if any(keys[i]&keys[j] for i in range(3) for j in range(i)) or any(t.numel()<2 for s in ids for t in s):p.error("tokenized overlap or short prompt")
    def capture(batch):
        xs=[]
        hook=original.register_forward_pre_hook(lambda mod,x:xs.append(x[0].detach().reshape(-1,w.shape[1]).numpy().copy()))
        try:
            with torch.inference_mode():
                for t in batch:model(t,use_cache=False)
        finally:hook.remove()
        return np.concatenate(xs).T.copy()
    cal,sel,test=map(capture,ids)
    rows=candidates(w,cal,sel,budget=a.budget)
    if not rows:p.error("no feasible candidate")
    chosen=min(rows,key=lambda r:(r["selection_error"],r["bytes"]))
    fixed=[r for r in rows if not r["name"].startswith("npc_")]
    variants={"npc":chosen}
    if fixed:variants["fixed"]=min(fixed,key=lambda r:(r["selection_error"],r["bytes"]))
    def eval_model():
        outputs=[];loss=0;count=0;tokens=[]
        with torch.inference_mode():
            for t in ids[2]:
                logits=model(t,use_cache=False).logits
                outputs.append(logits.cpu().numpy())
                loss+=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),t[:,1:].flatten(),reduction="sum").item()
                count+=t.numel()-1
                tokens.append(logits[:,-1].argmax(-1).item())
        return outputs,float(np.exp(loss/count)),tokens
    reference,ppl,tokens=eval_model()
    class Linear(torch.nn.Module):
        def __init__(self,p):super().__init__();self.p=p
        def forward(self,x):
            shape=x.shape
            y=torch.from_numpy(self.p.apply(x.detach().reshape(-1,shape[-1]).numpy().T).T.copy()).reshape(*shape[:-1],self.p.m)
            return y if original.bias is None else y+original.bias
    report={"classification":"REAL SELECTED PROJECTION; NOT FULL MODEL OR SPEED TEST","dense_ppl":ppl,"dense_tokens":tokens,"variants":{}}
    a.output.mkdir(parents=True)
    for name,r in variants.items():
        program=Program.unpack(r["program"].pack())
        setattr(parent,a.role,Linear(program))
        try:outputs,pp,tt=eval_model()
        finally:setattr(parent,a.role,original)
        report["variants"][name]={**{k:v for k,v in r.items() if k!="program"},"test_activation_error":error(program,w,test),
             "ppl":pp,"next_tokens":tt,"logit_relative_error":float(np.sqrt(sum(np.sum((x-y)**2,dtype=np.float64) for x,y in zip(outputs,reference))/max(sum(np.sum(y*y,dtype=np.float64) for y in reference),1e-12)))}
        (a.output/(name+".npc")).write_bytes(program.pack())
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()

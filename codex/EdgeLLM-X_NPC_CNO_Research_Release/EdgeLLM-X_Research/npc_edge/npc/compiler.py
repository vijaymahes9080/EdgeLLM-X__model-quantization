"""Bounded structure search. Fit/calibration/selection/test splits are distinct."""
import time
import numpy as np
from .program import Program,op

def program(w,*branches):
    return Program(w.shape[1],w.shape[0],tuple(tuple(b) for b in branches)).validate()

def lowrank(w,r):
    u,s,v=np.linalg.svd(w,full_matrices=False)
    # Two rectangular block operators with one group each.
    return program(w,[op("block",(u[:,:r]*s[:r])[None]),op("block",v[:r][None])][::-1])

def kron(w,g,r):
    m,n=w.shape; a,b=m//g,n//g
    z=w.reshape(g,a,g,b).transpose(0,2,1,3).reshape(g*g,a*b)
    u,s,v=np.linalg.svd(z,full_matrices=False)
    return program(w,*[[op("kron",(u[:,i]*np.sqrt(s[i])).reshape(g,g),(v[i]*np.sqrt(s[i])).reshape(a,b))] for i in range(min(r,len(s)))])

def block(w,g):
    m,n=w.shape; a,b=m//g,n//g
    return program(w,[op("block",np.stack([w[i*a:(i+1)*a,i*b:(i+1)*b] for i in range(g)]))])

def monarch(w,g):
    m,n=w.shape
    if m!=n:raise ValueError("square Monarch only")
    b=n//g
    A=np.zeros((g,b,b),np.float32); B=np.zeros((b,g,g),np.float32)
    for j in range(b):
        for k in range(g):
            u,s,v=np.linalg.svd(w[j*g:(j+1)*g,k*b:(k+1)*b],full_matrices=False)
            A[k,j,:]=v[0]*np.sqrt(s[0]);B[j,:,k]=u[:,0]*np.sqrt(s[0])
    perm=np.arange(n).reshape(g,b).T.flatten()
    return program(w,[op("block",A),op("perm",perm),op("block",B)])

def butterfly(w):
    """Greedy fixed orthogonal mixing, followed by fitted block-diagonal output."""
    m,n=w.shape
    if m!=n or n&(n-1):raise ValueError("power-of-two square required")
    stages=[]
    z=w.copy()
    for s in (1,): # one fixed normalized Hadamard stage
        a=np.broadcast_to(np.array([[1,1],[1,-1]],np.float32)/np.sqrt(np.float32(2)),(n//(2*s),s,2,2)).copy()
        stage=op("butterfly",a,args=(s,))
        z=stage.apply(z.T).T
        stages.append(stage)
    return program(w,stages+list(block(z,max(1,n//4)).branches[0]))

def calibrate(p,w,x):
    """Fit per-input and per-output scaling by alternating least squares.
    The fitted graph is DIAG -> fixed structured program -> DIAG.
    """
    target=w@x; iq=np.ones(p.n,np.float32); oq=np.ones(p.m,np.float32)
    # Bounded coordinate input updates, no dense materialization in inference.
    for _ in range(2):
        q=p.apply(iq[:,None]*x)
        oq=np.sum(q*target,axis=1)/(np.sum(q*q,axis=1)+1e-8)
        oq=np.clip(oq,-8,8).astype(np.float32)
        residual=target-oq[:,None]*q
        for j in range(p.n):
            basis=np.zeros(p.n,np.float32);basis[j]=1
            a=(oq*p.apply(basis))[:,None]*x[j]
            delta=float(np.sum(a*residual)/(np.sum(a*a)+1e-8))
            new=np.clip(iq[j]+delta,-8,8); delta=new-iq[j]
            iq[j]=new;residual-=delta*a
    return Program(p.n,p.m,tuple((op("diag",iq),)+b+(op("diag",oq),) for b in p.branches)).validate()

def error(p,w,x):
    y=w@x
    return float(np.linalg.norm(p.apply(x)-y)/max(float(np.linalg.norm(y)),1e-12))

def profile(p,x,repeats=15):
    v=x[:,0];p.apply(v)
    t=[]
    for _ in range(repeats):
        start=time.perf_counter_ns();p.apply(v);t.append(time.perf_counter_ns()-start)
    return float(np.median(t))/1000

def workspace_bound(p):
    """Conservative reference array bound for one token; not measured process peak."""
    peak=0
    for branch in p.branches:
        d=p.n
        for o in branch:
            out=o.dims(d)
            extra=o.arrays[0].shape[0]*o.arrays[1].shape[1] if o.kind=="kron" else 0
            peak=max(peak,4*(p.n+p.m+d+out+extra))
            d=out
    return peak

def candidates(w,cal,selection,*,budget=None,scaling=True):
    w=np.asarray(w,dtype=np.float32)
    m,n=w.shape
    specs=[]
    if min(m,n)<=0:raise ValueError("empty matrix")
    for r in (1,2,4,8):
        if r<=min(m,n):specs.append(("svd"+str(r),lambda r=r:lowrank(w,r)))
    for g in (2,4,8):
        if m%g==n%g==0:
            specs.append((f"block{g}",lambda g=g:block(w,g)))
            for r in (1,2,4):specs.append((f"kron{g}x{r}",lambda g=g,r=r:kron(w,g,r)))
            if m==n:specs.append((f"monarch{g}",lambda g=g:monarch(w,g)))
    if m==n and not n&(n-1):
        specs.append(("butterfly_block",lambda:butterfly(w)))
        specs.append(("diag",lambda:program(w,[op("diag",np.diag(w))])))
    rows=[]
    for name,fn in specs:
        base=fn()
        variants=[(name,base)]
        if scaling and not name.startswith("svd") and n<=256 and m<=256:
            variants.append(("npc_scaled_"+name,calibrate(base,w,cal)))
        for label,p in variants:
            size=len(p.pack())
            if budget is not None and size>budget:continue
            rows.append(dict(name=label,program=p,bytes=size,selection_error=error(p,w,selection),
                             latency_us=profile(p,selection),workspace_bound_bytes=workspace_bound(p)))
    return rows

def pareto(rows):
    keys=("bytes","selection_error","latency_us","workspace_bound_bytes")
    return [r for r in rows if not any(all(q[k]<=r[k] for k in keys) and any(q[k]<r[k] for k in keys) for q in rows)]

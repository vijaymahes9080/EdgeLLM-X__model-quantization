"""Small-family calibration-aware fitting and matched-storage baselines."""
import numpy as np
from scipy.optimize import minimize
from .operators import Operators, pack

def validate(w, x):
    w = np.asarray(w, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if w.ndim != 3 or x.ndim != 3 or not w.size or not x.size or w.shape[0] != x.shape[0] or w.shape[2] != x.shape[1]:
        raise ValueError("Expected W[L,m,n], X[L,n,samples]")
    if not np.isfinite(w).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return w, x

def covariances(x):
    return x @ x.transpose(0,2,1) / x.shape[-1]

def independent(w, x, rank):
    w, x = validate(w, x)
    if not 1 <= rank <= min(w.shape[1:]):
        raise ValueError("Invalid rank")
    us, vs = [], []
    for a,c in zip(w,covariances(x)):
        eig,q = np.linalg.eigh(c)
        root = (q * np.sqrt(np.maximum(eig,1e-8))) @ q.T
        inv = (q / np.sqrt(np.maximum(eig,1e-8))) @ q.T
        u,s,vt = np.linalg.svd(a @ root, full_matrices=False)
        us.append(u[:,:rank] * s[:rank])
        vs.append((vt[:rank] @ inv).T)
    return np.array(us,np.float32), np.array(vs,np.float32)

def direct_share(w,x):
    w,x = validate(w,x)
    c = covariances(x)
    return ((w @ c).sum(axis=0) @ np.linalg.pinv(c.sum(axis=0))).astype(np.float32)

def shared_bases(w,k):
    l,m,n = w.shape
    u = np.linalg.svd(w.transpose(1,0,2).reshape(m,l*n),full_matrices=False)[0][:,:k]
    v = np.linalg.svd(w.transpose(2,0,1).reshape(n,l*m),full_matrices=False)[0][:,:k]
    return u,v

def diagonal_coeff(w,x,u,v):
    result = []
    for a,b in zip(w,x):
        design = np.einsum("ik,kj->ijk",u,v.T@b).reshape(-1,u.shape[1])
        result.append(np.linalg.lstsq(design,(a@b).ravel(),rcond=1e-8)[0])
    return np.array(result)

def fit_cno1(w,x,k,seed=0,maxiter=120):
    w,x = validate(w,x)
    l,m,n=w.shape
    if not 1<=k<=min(m,n):
        raise ValueError("Invalid operator count")
    u,v=shared_bases(w,k)
    # Pairing the two independently found subspaces is not identifiable;
    # initialize a deterministic random rotation of one side, then jointly fit.
    rng=np.random.default_rng(seed)
    v=v@np.linalg.qr(rng.standard_normal((k,k)))[0]
    a=diagonal_coeff(w,x,u,v)
    c=covariances(x)
    denom=max(float(np.sum((w@c)*w)),1e-12)
    def unpack(p):
        return p[:m*k].reshape(m,k),p[m*k:(m+n)*k].reshape(n,k),p[(m+n)*k:].reshape(l,k)
    def objective(p):
        u,v,a=unpack(p)
        e=np.einsum("ik,lk,jk->lij",u,a,v,optimize=True)-w
        g=2*(e@c)/denom
        loss=float(np.sum((e@c)*e)/denom)
        du=np.einsum("lij,jk,lk->ik",g,v,a,optimize=True)
        dv=np.einsum("lij,ik,lk->jk",g,u,a,optimize=True)
        da=np.einsum("lij,ik,jk->lk",g,u,v,optimize=True)
        return loss,np.concatenate([du.ravel(),dv.ravel(),da.ravel()])
    init=np.concatenate([u.ravel(),v.ravel(),a.ravel()])
    fit=minimize(objective,init,jac=True,method="L-BFGS-B",options={"maxiter":maxiter,"ftol":1e-10})
    u,v,a=unpack(fit.x)
    # Resolve scale ambiguity without changing the represented matrix.
    un=np.maximum(np.linalg.norm(u,axis=0),1e-12)
    vn=np.maximum(np.linalg.norm(v,axis=0),1e-12)
    model=Operators(u/un,v/vn,a*un*vn)
    return model,{"objective":float(fit.fun),"iterations":int(fit.nit),"converged":bool(fit.success),"message":str(fit.message)}

def fit_cno2(w,x,k,s):
    w,x=validate(w,x)
    if not 1<=k<=min(w.shape[1:]) or not 1<=s<=k*k:
        raise ValueError("Invalid sparse program size")
    u,v=shared_bases(w,k)
    rows,cols,coeff=[],[],[]
    # Orthogonal matching pursuit in the actual calibration output space.
    for a,b in zip(w,x):
        design=np.einsum("ip,qj->ijpq",u,v.T@b).reshape(-1,k*k)
        norms=np.maximum(np.linalg.norm(design,axis=0),1e-12)
        target=(a@b).ravel()
        residual=target.copy()
        chosen=[]
        for _ in range(s):
            score=np.abs(design.T@residual)/norms
            score[chosen]=-np.inf
            chosen.append(int(np.argmax(score)))
            weight=np.linalg.lstsq(design[:,chosen],target,rcond=1e-8)[0]
            residual=target-design[:,chosen]@weight
        rows.append(np.array(chosen)//k)
        cols.append(np.array(chosen)%k)
        coeff.append(weight)
    return Operators(u,v,np.array(coeff),np.array(rows),np.array(cols))

def relative_error(w, x, apply):
    w,x=validate(w,x)
    actual=w@x
    predicted=np.array([apply(i,b) for i,b in enumerate(x)])
    return float(np.sum((actual-predicted)**2)/max(np.sum(actual**2),1e-30))

def independent_bytes(u,v):
    return len(pack(dict(u=u,v=v)))

def subspace_similarity(w, rank):
    w=np.asarray(w,dtype=float)
    if w.ndim!=3 or not 1<=rank<=min(w.shape[1:]):
        raise ValueError("Invalid rank")
    svd=[np.linalg.svd(a,full_matrices=False) for a in w]
    output=[a[0][:,:rank] for a in svd]
    inputs=[a[2][:rank].T for a in svd]
    def similarities(b):
        return [[float(np.linalg.norm(x.T@y,"fro")**2/rank) for y in b] for x in b]
    return {"output":similarities(output),"input":similarities(inputs),
            "singular_values":[a[1].tolist() for a in svd]}

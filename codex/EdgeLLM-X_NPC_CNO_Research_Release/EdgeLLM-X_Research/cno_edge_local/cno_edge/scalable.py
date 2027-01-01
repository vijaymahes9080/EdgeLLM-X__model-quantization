"""Memory-conscious two-sided checkpoint fitting, distinct from Phase 1 optimizer.

Uses orthonormal shared bases and latent-space least squares. No dense
activation covariance or explicit (m*samples) by K² design matrix.
"""
import numpy as np
from .operators import Operators, pack

def _inputs(weights, activations, k):
    w=[np.asarray(a,dtype=np.float32) for a in weights]
    x=[np.asarray(a,dtype=np.float32) for a in activations]
    if not w or len(w)!=len(x) or w[0].ndim!=2:
        raise ValueError("Missing weights or activations")
    m,n=w[0].shape
    if not 1<=k<=min(m,n): raise ValueError("Invalid rank")
    for a,b in zip(w,x):
        if a.shape!=(m,n) or b.ndim!=2 or b.shape[0]!=n or not b.shape[1]:
            raise ValueError("Incompatible matrix family")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite input")
    return w,x

def randomized_basis(blocks, dim, k, seed, power=2):
    """Approximate leading eigenspace of sum B B^T without forming it."""
    rng=np.random.default_rng(seed)
    q=np.linalg.qr(rng.standard_normal((dim,min(dim,k+8)),dtype=np.float32))[0]
    for _ in range(power+1):
        y=np.zeros_like(q)
        for b in blocks():
            y+=b@(b.T@q)
        q=np.linalg.qr(y)[0]
    small=np.zeros((q.shape[1],q.shape[1]),np.float64)
    for b in blocks():
        z=q.T@b
        small+=z@z.T
    _,v=np.linalg.eigh(small)
    return np.asarray(q@v[:,-k:][:,::-1],np.float32)

def fit_shared(weights,activations,k,entries=None,seed=0):
    w,x=_inputs(weights,activations,k)
    m,n=w[0].shape
    # Activation-aware output basis, weight-space input basis.
    u=randomized_basis(lambda:(a@b / np.sqrt(b.shape[1]) for a,b in zip(w,x)),m,k,seed)
    v=randomized_basis(lambda:(a.T for a in w),n,k,seed+1)
    coeff=[]; rows=[]; cols=[]
    if entries is not None and not 1<=entries<=k*k:
        raise ValueError("Invalid sparse count")
    for a,b in zip(w,x):
        z=v.T@b; target=u.T@(a@b)
        if entries is None:
            coeff.append(np.sum(z*target,axis=1)/np.maximum(np.sum(z*z,axis=1),1e-12))
            continue
        # Orthogonal output basis makes latent least squares equivalent to
        # output-space least squares up to a constant orthogonal residual.
        norm=np.maximum(np.linalg.norm(z,axis=1),1e-12)
        core=np.zeros((k,k),np.float32)
        chosen=[]
        for _ in range(entries):
            residual=target-core@z
            score=np.abs(residual@z.T)/norm[None,:]
            score.ravel()[chosen]=-np.inf
            idx=int(np.argmax(score)); chosen.append(idx)
            row=idx//k
            selected=[j%k for j in chosen if j//k==row]
            core[row,selected]=np.linalg.lstsq(z[selected].T,target[row],rcond=1e-6)[0]
        rr=np.array(chosen)//k; cc=np.array(chosen)%k
        rows.append(rr);cols.append(cc);coeff.append(core[rr,cc])
    return Operators(u,v,np.array(coeff),None if entries is None else np.array(rows),None if entries is None else np.array(cols))

def one_sided(weights,activations,k,seed=0):
    """Generic one-sided sharing comparator, not published Basis Sharing reproduction."""
    w,x=_inputs(weights,activations,k)
    u=randomized_basis(lambda:(a@b / np.sqrt(b.shape[1]) for a,b in zip(w,x)),w[0].shape[0],k,seed)
    return u,np.stack([u.T@a for a in w])

def independent_svd(weights,k):
    """Weight-space SVD baseline; no activation-aware claim."""
    u=[];v=[]
    for w in weights:
        a,s,bt=np.linalg.svd(w,full_matrices=False)
        u.append(a[:,:k]*s[:k]);v.append(bt[:k].T)
    return np.asarray(u,np.float32),np.asarray(v,np.float32)

def baseline_rank(weights,budget,one_side=False):
    l=len(weights);m,n=weights[0].shape
    for k in range(min(m,n),0,-1):
        payload=4*k*(m+l*n if one_side else l*(m+n))
        if payload>budget: continue
        if one_side:
            size=len(pack(dict(u=np.zeros((m,k),np.float32),c=np.zeros((l,k,n),np.float32))))
        else:
            size=len(pack(dict(u=np.zeros((l,m,k),np.float32),v=np.zeros((l,n,k),np.float32))))
        if size<=budget:return k
    return 0

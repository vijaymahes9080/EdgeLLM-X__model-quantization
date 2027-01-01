"""Versioned CPU reference IR. Matrices use output-by-input orientation."""
from dataclasses import dataclass
import json, struct
import numpy as np

@dataclass(frozen=True)
class Op:
    kind: str
    args: tuple
    arrays: tuple

    def dims(self, n):
        a=self.arrays
        if self.kind=="diag":
            if not (len(a)==1 and a[0].shape==(n,)): raise ValueError("invalid instruction")
            return n
        if self.kind=="perm":
            if not (len(a)==1 and a[0].dtype.kind=="i" and a[0].shape==(n,)): raise ValueError("invalid instruction")
            if not (np.array_equal(np.sort(a[0]),np.arange(n))): raise ValueError("invalid instruction")
            return n
        if self.kind=="block":
            if not (len(a)==1 and a[0].ndim==3): raise ValueError("invalid instruction")
            g,m,k=a[0].shape
            if not (g*k==n): raise ValueError("invalid instruction")
            return g*m
        if self.kind=="kron":
            if not (len(a)==2 and all(v.ndim==2 for v in a)): raise ValueError("invalid instruction")
            if not (a[0].shape[1]*a[1].shape[1]==n): raise ValueError("invalid instruction")
            return a[0].shape[0]*a[1].shape[0]
        if self.kind=="butterfly":
            if not (len(self.args)==1 and len(a)==1): raise ValueError("invalid instruction")
            s=self.args[0]
            if not (isinstance(s,int) and s>0 and s&(s-1)==0 and n%(2*s)==0): raise ValueError("invalid instruction")
            if not (a[0].shape==(n//(2*s),s,2,2)): raise ValueError("invalid instruction")
            return n
        if self.kind=="pad":
            if not (not a and len(self.args)==1 and self.args[0]>=n): raise ValueError("invalid instruction")
            return self.args[0]
        if self.kind=="slice":
            if not (not a and len(self.args)==1 and 0<self.args[0]<=n): raise ValueError("invalid instruction")
            return self.args[0]
        raise ValueError("unknown opcode")

    def apply(self,x):
        a=self.arrays; n,b=x.shape
        if self.kind=="diag": return a[0][:,None]*x
        if self.kind=="perm": return x[a[0]]
        if self.kind=="block":
            g,m,k=a[0].shape
            return np.matmul(a[0],x.reshape(g,k,b)).reshape(g*m,b)
        if self.kind=="kron":
            A,B=a
            z=x.reshape(A.shape[1],B.shape[1],b)
            t=np.einsum("ij,jkb->ikb",A,z)
            return np.einsum("lk,ikb->ilb",B,t).reshape(A.shape[0]*B.shape[0],b)
        if self.kind=="butterfly":
            s=self.args[0]; z=x.reshape(-1,2,s,b).transpose(0,2,1,3)
            return np.matmul(a[0],z).transpose(0,2,1,3).reshape(n,b)
        if self.kind=="pad": return np.pad(x,((0,self.args[0]-n),(0,0)))
        if self.kind=="slice": return x[:self.args[0]]
        raise ValueError("unknown opcode")

@dataclass(frozen=True)
class Program:
    n: int
    m: int
    branches: tuple

    def validate(self):
        if not (0<self.n<=1000000 and 0<self.m<=1000000 and 0<len(self.branches)<=256):
            raise ValueError("invalid dimensions or branch count")
        try:
            for branch in self.branches:
                if not (0<len(branch)<=64): raise ValueError("invalid instruction")
                d=self.n
                for op in branch:
                    if not (all(a.dtype in (np.dtype("<f4"),np.dtype("<i4")) and a.size and np.isfinite(a).all() for a in op.arrays)): raise ValueError("invalid instruction")
                    if not (all(a.dtype.kind=="f" for a in op.arrays) or op.kind=="perm"): raise ValueError("invalid instruction")
                    d=op.dims(d)
                    if not (0<d<=1000000): raise ValueError("invalid instruction")
                if not (d==self.m): raise ValueError("invalid instruction")
        except (AssertionError,TypeError,IndexError,ZeroDivisionError) as e:
            raise ValueError("invalid instruction") from e
        return self

    def apply(self,x):
        x=np.asarray(x,dtype=np.float32)
        vector=x.ndim==1
        if vector:x=x[:,None]
        if x.ndim!=2 or x.shape[0]!=self.n:raise ValueError("input shape")
        y=None
        for branch in self.branches:
            z=x
            for op in branch:z=op.apply(z)
            if y is None:y=z.copy()
            else:y+=z
        return y[:,0] if vector else y

    def pack(self):
        self.validate()
        blobs=[]; branches=[]
        for branch in self.branches:
            records=[]
            for op in branch:
                arrays=[]
                for a in op.arrays:
                    raw=a.tobytes(order="C")
                    arrays.append([a.dtype.str,list(a.shape),len(raw)])
                    blobs.append(raw)
                records.append([op.kind,list(op.args),arrays])
            branches.append(records)
        header=json.dumps([self.n,self.m,branches],separators=(",",":")).encode()
        return b"NPC1"+struct.pack("<I",len(header))+header+b"".join(blobs)

    @classmethod
    def unpack(cls,raw):
        if len(raw)<8 or raw[:4]!=b"NPC1":raise ValueError("invalid magic")
        h=struct.unpack("<I",raw[4:8])[0]
        if h>2**20 or h>len(raw)-8:raise ValueError("invalid header")
        n,m,records=json.loads(raw[8:8+h]); pos=8+h; branches=[]
        import math
        for branch in records:
            ops=[]
            for kind,args,arrays in branch:
                aa=[]
                for dtype,shape,size in arrays:
                    if dtype not in ("<f4","<i4") or not all(type(d)==int and d>0 for d in shape) or size!=math.prod(shape)*4 or size>len(raw)-pos:
                        raise ValueError("invalid array descriptor")
                    aa.append(np.frombuffer(raw[pos:pos+size],dtype=dtype).reshape(shape).copy());pos+=size
                ops.append(Op(kind,tuple(args),tuple(aa)))
            branches.append(tuple(ops))
        if pos!=len(raw):raise ValueError("trailing bytes")
        return cls(n,m,tuple(branches)).validate()

def op(kind,*arrays,args=()):
    return Op(kind,tuple(args),tuple(np.asarray(a,dtype="<i4" if kind=="perm" else "<f4") for a in arrays))

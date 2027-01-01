import json,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from cno_edge.operators import Operators,pack
from cno_edge.fit import fit_cno1,fit_cno2,relative_error,independent,subspace_similarity
from cno_edge.budget import qwen_budget
from cno_edge.inventory import inventory

class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(18)
        self.u=self.rng.normal(size=(8,3)).astype(np.float32)
        self.v=self.rng.normal(size=(6,3)).astype(np.float32)
        self.a=self.rng.normal(size=(4,3)).astype(np.float32)
        self.x=self.rng.normal(size=(6,11)).astype(np.float32)
    def test_diagonal(self):
        model=Operators(self.u,self.v,self.a)
        for l in range(4):
            np.testing.assert_allclose(model.apply(l,self.x),model.dense_for_validation(l)@self.x,rtol=1e-5,atol=1e-5)
            np.testing.assert_allclose(model.apply(l,self.x[:,0]),model.dense_for_validation(l)@self.x[:,0],rtol=1e-5,atol=1e-5)
    def test_sparse_duplicate(self):
        rows=np.tile([0,2,2],(4,1)); cols=np.tile([1,0,0],(4,1))
        model=Operators(self.u,self.v,self.a,rows,cols)
        np.testing.assert_allclose(model.apply(0,self.x),model.dense_for_validation(0)@self.x,rtol=1e-5,atol=1e-5)
    def test_serialization(self):
        for sparse in (False,True):
            model=Operators(self.u,self.v,self.a,np.zeros_like(self.a,dtype=np.int32),np.ones_like(self.a,dtype=np.int32)) if sparse else Operators(self.u,self.v,self.a)
            restored=Operators.from_bytes(model.to_bytes())
            np.testing.assert_array_equal(model.apply(0,self.x),restored.apply(0,self.x))
            self.assertEqual(len(model.to_bytes()),len(restored.to_bytes()))
    def test_malformed(self):
        for rows in (np.full(self.a.shape,3),np.full(self.a.shape,-1),np.full(self.a.shape,0.5)):
            with self.assertRaises(ValueError): Operators(self.u,self.v,self.a,rows,rows)
        with self.assertRaises(ValueError): Operators(self.u,self.v[:,:2],self.a)
        with self.assertRaises(ValueError): Operators(self.u,self.v,self.a*np.nan)
        with self.assertRaises(ValueError): Operators.from_bytes(b"not a package")
        with self.assertRaises(ValueError): Operators.from_bytes(pack({"unknown":self.u}))
        with self.assertRaises(ValueError): Operators.from_bytes(Operators(self.u,self.v,self.a).to_bytes(),max_bytes=10)
    def test_runtime_inputs(self):
        model=Operators(self.u,self.v,self.a)
        with self.assertRaises(IndexError): model.apply(-1,self.x)
        with self.assertRaises(ValueError): model.apply(0,np.zeros(7))
        with self.assertRaises(ValueError): model.apply(0,np.full(6,np.nan))
        np.testing.assert_array_equal(model.apply(0,np.zeros(6)),np.zeros(8))
    def test_no_dense_path(self):
        from unittest.mock import patch
        model=Operators(self.u,self.v,self.a)
        with patch.object(Operators,"dense_for_validation",side_effect=AssertionError):
            model.apply(0,self.x)
    def test_fit_independent_full_rank(self):
        w=self.rng.normal(size=(4,8,6))
        x=self.rng.normal(size=(4,6,40))
        u,v=independent(w,x,6)
        self.assertLess(relative_error(w,x,lambda i,b:u[i]@(v[i].T@b)),1e-12)
    def test_fit_structured(self):
        original=Operators(self.u,self.v,self.a)
        w=np.array([original.dense_for_validation(i) for i in range(4)])
        x=self.rng.normal(size=(4,6,40))
        model,info=fit_cno1(w,x,3,maxiter=400)
        self.assertLess(relative_error(w,x,model.apply),0.02)
        self.assertGreater(info["iterations"],0)
    def test_sparse_fit(self):
        w=np.array([self.u@np.diag(a)@self.v.T for a in self.a])
        x=self.rng.normal(size=(4,6,40))
        model=fit_cno2(w,x,3,9)
        self.assertLess(relative_error(w,x,model.apply),1e-10)
    def test_similarity_identical(self):
        w=self.u@self.v.T
        found=subspace_similarity(np.stack([w,w]),3)
        np.testing.assert_allclose(found["output"],1,atol=1e-10)
        np.testing.assert_allclose(found["input"],1,atol=1e-10)
    def test_budget(self):
        b=qwen_budget()
        self.assertEqual(b["kv_fp16_bytes"],128*1024**2)
        self.assertEqual(b["shared_factors"],134217728)
        self.assertGreater(b["dense_parameters"],32_000_000_000)
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fixture.safetensors"
            hdr=json.dumps({"model.layers.0.self_attn.q_proj.weight":{"shape":[2,2],"dtype":"F32","data_offsets":[0,16]}}).encode()
            p.write_bytes(struct.pack("<Q",len(hdr))+hdr+bytes(16))
            self.assertEqual(inventory(d)[0]["family"],"self_attn.q_proj.weight")

if __name__=="__main__": unittest.main()

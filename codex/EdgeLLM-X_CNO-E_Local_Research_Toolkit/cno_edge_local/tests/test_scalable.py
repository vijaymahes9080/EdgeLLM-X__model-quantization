import unittest
import numpy as np
from cno_edge.scalable import randomized_basis,fit_shared,one_sided,independent_svd,baseline_rank
from cno_edge.operators import pack

class ScalableTests(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(3)
        u=np.linalg.qr(self.r.normal(size=(16,3)))[0]
        v=np.linalg.qr(self.r.normal(size=(12,3)))[0]
        self.w=[np.float32(u@self.r.normal(size=(3,3))@v.T) for _ in range(4)]
        self.x=[self.r.normal(size=(12,60)).astype(np.float32) for _ in range(4)]
    def test_complete_sparse_core(self):
        op=fit_shared(self.w,self.x,3,9)
        for i,w in enumerate(self.w):
            np.testing.assert_allclose(op.apply(i,self.x[i]),w@self.x[i],atol=2e-5,rtol=2e-5)
    def test_one_sided(self):
        u,c=one_sided(self.w,self.x,3)
        np.testing.assert_allclose(u@c[0],self.w[0],atol=2e-5)
    def test_baseline_cap(self):
        for shared in (True,False):
            k=baseline_rank(self.w,3000,shared)
            a,b=one_sided(self.w,self.x,k) if shared else independent_svd(self.w,k)
            data=pack(dict(u=a,c=b) if shared else dict(u=a,v=b))
            self.assertLessEqual(len(data),3000)
    def test_invalid(self):
        with self.assertRaises(ValueError):fit_shared(self.w,self.x,3,10)
        with self.assertRaises(ValueError):fit_shared(self.w,self.x[:1],3)
    def test_orthogonality(self):
        u=randomized_basis(lambda:iter(self.w),16,3,5)
        np.testing.assert_allclose(u.T@u,np.eye(3),atol=1e-5)

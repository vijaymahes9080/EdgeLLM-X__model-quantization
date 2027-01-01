import unittest
import numpy as np
from npc.program import Program,op
from npc.compiler import lowrank,kron,block,monarch,butterfly,calibrate,candidates,pareto,error

class NPC(unittest.TestCase):
    def setUp(self):self.r=np.random.default_rng(7)
    def test_kron_rectangular(self):
        a=self.r.normal(size=(2,3)).astype('f');b=self.r.normal(size=(4,2)).astype('f')
        w=np.kron(a,b);x=self.r.normal(size=(6,5)).astype('f')
        p=Program(6,8,((op("kron",a,b),),))
        np.testing.assert_allclose(p.apply(x),w@x,atol=1e-5)
    def test_lowrank(self):
        w=self.r.normal(size=(12,2))@self.r.normal(size=(2,8))
        p=lowrank(w,2)
        np.testing.assert_allclose(p.apply(np.eye(8)),w,atol=1e-5)
    def test_monarch(self):
        a=self.r.normal(size=(4,4,4));b=self.r.normal(size=(4,4,4))
        p=Program(16,16,((op("block",a),op("perm",np.arange(16).reshape(4,4).T.flatten()),op("block",b)),))
        w=p.apply(np.eye(16));q=monarch(w,4)
        np.testing.assert_allclose(q.apply(np.eye(16)),w,atol=1e-5)
    def test_butterfly(self):
        a=np.broadcast_to(np.array([[1,1],[1,-1]],dtype='f'),(2,2,2,2)).copy()
        p=Program(8,8,((op("butterfly",a,args=(2,)),),))
        x=np.arange(8,dtype='f')
        np.testing.assert_allclose(p.apply(x),[2,4,-2,-2,10,12,-2,-2])
    def test_roundtrip(self):
        w=self.r.normal(size=(16,16)).astype('f');p=kron(w,4,2)
        self.assertEqual(p.pack(),Program.unpack(p.pack()).pack())
        np.testing.assert_array_equal(p.apply(np.eye(16)),Program.unpack(p.pack()).apply(np.eye(16)))
    def test_bad_perm(self):
        with self.assertRaises(ValueError):Program(2,2,((op("perm",[0,0]),),)).validate()
    def test_bad_shape(self):
        with self.assertRaises(ValueError):Program(3,3,((op("diag",[1,2]),),)).validate()
    def test_corrupt_payload(self):
        p=Program(2,2,((op("diag",[1,2]),),))
        for b in (p.pack()[:-1],p.pack()+b"x",b"garbage"):
            with self.assertRaises(ValueError):Program.unpack(b)
    def test_bad_nan(self):
        with self.assertRaises(ValueError):Program(2,2,((op("diag",[1,np.nan]),),)).validate()
    def test_search(self):
        w=self.r.normal(size=(8,8)).astype('f');x=self.r.normal(size=(8,12)).astype('f')
        rows=candidates(w,x,x.copy(),budget=1000)
        self.assertTrue(rows);self.assertTrue(pareto(rows));self.assertTrue(all(r["bytes"]<=1000 for r in rows))
    def test_calibration(self):
        w=np.diag(np.arange(1,9,dtype='f'));x=self.r.normal(size=(8,32)).astype('f')
        p=Program(8,8,((op("diag",np.ones(8)),),))
        self.assertLess(error(calibrate(p,w,x),w,x),1e-5)
    def test_pad_slice(self):
        p=Program(2,2,((op("pad",args=(4,)),op("slice",args=(2,))),))
        np.testing.assert_array_equal(p.validate().apply([1,2]),[1,2])
    def test_dense_negative(self):
        w=self.r.normal(size=(32,32)).astype('f')
        self.assertGreater(error(kron(w,4,1),w,np.eye(32,dtype='f')),0.5)
if __name__=="__main__":unittest.main()

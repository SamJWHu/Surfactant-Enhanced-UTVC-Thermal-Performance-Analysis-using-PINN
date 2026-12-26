import json
import unittest
from pathlib import Path

import numpy as np

from utvc.parametric import (GRID,LOADS,Plate,designs,diagnostics,unit_solutions,
                             source,residual,predict,validate)
from utvc.parametric_web import export_model

DIR=Path(__file__).resolve().parents[1]/'examples'/'parametric'


class ParameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DIR/'weights.npz',allow_pickle=False) as w:
            cls.model=dict(w)

    def test_disjoint_designs(self):
        a,b,c=designs()
        self.assertEqual([len(s) for s in (a,b,c)],[60,20,20])
        self.assertEqual(len(np.unique(np.vstack([a,b,c]),axis=0)),100)

    def test_reject_out_of_range(self):
        for index,values in enumerate([[1.19,2.01],[2.5,4.321],[14,36],[29,116],[19,36]]):
            for v in values+[True,np.nan,float('inf')]:
                x=[1.4,3.3,30,50,25]
                x[index]=v
                with self.assertRaises(ValueError):
                    validate(*x)

    def test_fv_balance_and_sources(self):
        c=Plate(1.4,3.3,(30,50))
        a=unit_solutions(1.4,3.3)
        rhs=source(c)
        np.testing.assert_allclose(rhs.sum(axis=(-1,-2,-3)),1,atol=1e-12)
        np.testing.assert_allclose(residual(a,c),rhs,atol=1e-10)
        d=diagnostics(a,1.4,3.3,(30,50))
        self.assertLess(d['bc_pct'].max(),1e-7)
        self.assertEqual(d['field_C'].shape,(5,)+GRID)
        self.assertGreater(d['grad_pct'].max(),1e-6)

    def test_real_inference(self):
        x=predict(self.model,1.4,3.3,30,50)
        self.assertAlmostEqual(x['wall'][-1,1],60.987887,places=4)
        y=predict(self.model,1.4,3.3,15,30)
        z=predict(self.model,1.4,3.3,30,60)
        np.testing.assert_allclose(2*(y['wall']-25),z['wall']-25,atol=1e-9)
        np.testing.assert_allclose(x['wall']+5,predict(self.model,1.4,3.3,30,50,30)['wall'])

    def test_reduced_projection(self):
        d=export_model(DIR/'weights.npz')
        self.assertEqual(np.shape(d['moments']),(14,2,5,8))
        json.dumps(d,allow_nan=False)

    def test_unseen_geometry_direct(self):
        u=unit_solutions(1.53,3.271)
        for p in LOADS:
            a=diagnostics(u,1.53,3.271,p)
            b=predict(self.model,1.53,3.271,*p)
            self.assertLess(abs(a['wall']-b['wall']).max(),.02)
            self.assertLess(abs(a['gradient']-b['gradient']).max(),.05)

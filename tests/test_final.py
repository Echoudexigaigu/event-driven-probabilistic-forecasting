import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from event_forecasting.inference.cpu_map import MODELS, OVER, COUPLED, Data, parameters
from event_forecasting.experiments.final import score_goals, boot_indices, interval, evaluate
from event_forecasting.experiments.stress_recheck import summarize, pairs

class TestFinal(unittest.TestCase):
    def test_score_exact_reference_and_no_shots(self):
        x=np.array([[1.,1.,0.],[1.,0.,0.],[1.,1.,0.],[1.,0.,0.]])
        d=Data(x,np.array([2.,1.,0.,0.]),np.full(4,np.nan))
        for model in MODELS:
            w,_,_=parameters(model,3,.5)
            w[0,0]+=.1
            w[0,1]=.2
            a=score_goals(model,w,d)
            b=score_goals(model,w,Data(x,d.goals,np.arange(4.)+20))
            for aa,bb in zip(a,b): np.testing.assert_allclose(aa,bb)
            eta=x@w[0]
            if model in COUPLED: eta-=np.logaddexp(0.,-(x@w[1]))
            rate=np.exp(eta).reshape(2,2)
            grid=np.arange(100)
            k=np.exp(w[0,-1])
            pmf=(nbinom.pmf(grid[None,None,:],k,(k/(k+rate))[...,None]) if model in OVER
                 else poisson.pmf(grid[None,None,:],rate[...,None]))
            ref=[]
            for h,away in pmf:
                joint=h[:,None]*away[None,:]
                ref.append([np.tril(joint,-1).sum(),joint.trace(),np.triu(joint,1).sum()])
            np.testing.assert_allclose(a[3],ref,atol=1e-7)
    def test_bootstrap(self):
        idx=boot_indices(380,reps=10,block=20)
        self.assertEqual(idx.shape,(10,380))
        self.assertTrue((idx>=0).all() and (idx<380).all())
        np.testing.assert_array_equal(idx,boot_indices(380,reps=10,block=20))
        self.assertEqual(interval(np.ones(380),idx),(1.,1.))
    def test_explicit_gate(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError,"Explicit"):
                evaluate(Path(t),Path(t),False)
            self.assertFalse((Path(t)/"test_opened.json").exists())
    def test_stress_summary(self):
        rows=[]
        for m in ("M2","M2G","M4","M4G"):
            for opt in ("Adam","L-BFGS-B"):
                for rep in range(2):
                    rows.append(dict(n=500,heterogeneity=.7,overdispersion=False,
                                     model=m,optimizer=opt,replicate=rep,converged=(opt=="L-BFGS-B"),
                                     criterion=.0001,selected=True,test_goal_ll=-3.))
        df=pd.DataFrame(rows)
        self.assertEqual(len(summarize(df)),8)
        res=pairs(df)
        self.assertEqual(len(res),4)
        self.assertTrue((res[res.optimizer=="L-BFGS-B"].converged_pairs==2).all())

if __name__=="__main__":
    unittest.main()

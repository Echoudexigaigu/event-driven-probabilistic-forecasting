"""CPU gradient, masking and compatibility checks; runnable via unittest."""
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from scipy.stats import poisson, nbinom, binom
from event_forecasting.inference.cpu_map import (
    MODELS, COUPLED, OVER, Data, encode, objective, fit, goal_logpmf, parameters)
from event_forecasting.experiments.partial_observation import nested_masks, goal_ll


def data():
    f = pd.DataFrame({"home_team":["A","B","C","A"], "away_team":["B","A","A","Z"],
                      "home_goals":[1,0,2,1], "away_goals":[2,1,0,0],
                      "home_shots":[8,7,13,6], "away_shots":[12,11,5,8]})
    return encode(f, ["A","B","C"])


class TestCPUMap(unittest.TestCase):
    def test_gradients(self):
        d = data()
        rng = np.random.default_rng(12)
        for model in MODELS:
            masks = [None, np.array([True, False, True, False])] if model in {"M2","M4"} else [None]
            for mask in masks:
                with self.subTest(model=model, mask=mask):
                    start, f = objective(model, d, .5, mask)
                    w = start.ravel() + rng.normal(0,.1,start.size)
                    err = check_grad(lambda z:f(z)[0], lambda z:f(z)[1], w)
                    self.assertLess(err, 2e-5)

    def test_mask_endpoints(self):
        d = data()
        for joint, marginal in (("M2","M2G"),("M4","M4G")):
            start, zero = objective(joint,d,.3,np.zeros(d.n,dtype=bool))
            _, all_shots = objective(joint,d,.3,np.ones(d.n,dtype=bool))
            _, marginal_fun = objective(marginal,d,.3)
            _, original = objective(joint,d,.3)
            w = start.ravel()+.07
            for a,b in ((zero(w),marginal_fun(w)),(all_shots(w),original(w))):
                np.testing.assert_allclose(a[0],b[0],atol=1e-12)
                np.testing.assert_allclose(a[1],b[1],atol=1e-12)

    def test_missing_shots_are_not_used(self):
        d = data()
        mask = np.array([True,False,False,True])
        missing = d.shots.copy()
        missing[~np.repeat(mask,2)] = np.nan
        for model in ("M2","M4"):
            w,f = objective(model,d,.3,mask)
            _,h = objective(model,Data(d.x,d.goals,missing),.3,mask)
            a,b=f(w.ravel()),h(w.ravel())
            np.testing.assert_allclose(a[0],b[0])
            np.testing.assert_allclose(a[1],b[1])

    def test_probability_reference(self):
        d=data()
        mask=np.array([True,False,True,False])
        observed=np.repeat(mask,2)
        for model in ("M2","M4"):
            w,center,scale=parameters(model,d.x.shape[1],.5)
            w += .1
            a,b=d.x@w[0],d.x@w[1]
            mu=np.exp(a); p=1/(1+np.exp(-b)); k=np.exp(w[0,-1])
            count=lambda y,rate: (nbinom.logpmf(y,k,k/(k+rate)) if model in OVER
                                   else poisson.logpmf(y,rate))
            gl=count(d.goals,mu*p)
            np.testing.assert_allclose(goal_logpmf(model,w,d),gl,atol=1e-10)
            ll=gl[~observed].sum()+count(d.shots[observed],mu[observed]).sum()
            ll+=binom.logpmf(d.goals[observed],d.shots[observed],p[observed]).sum()
            prior=-.5*(((w-center)/scale)**2).sum()-np.log(scale).sum()-w.size/2*np.log(2*np.pi)
            _,f=objective(model,d,.5,mask)
            self.assertAlmostEqual(f(w.ravel())[0],-(ll+prior)/d.n,places=10)

    def test_direct_independence_and_nesting(self):
        d=data()
        a,_=fit("M0",d,.15)
        b,_=fit("M1",d,.15)
        self.assertAlmostEqual(goal_ll("M0",a,d),goal_ll("M1",b,d),places=5)
        masks=list(nested_masks(20,42))
        for (f,g),(h,j) in zip(masks,masks[1:]):
            self.assertEqual(g.sum(),round(20*f))
            self.assertTrue(np.all(~g|j))
        self.assertTrue(masks[-1][1].all())

    def test_optional_torch_likelihood_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from event_forecasting.models.glm import likelihood,log_prior
        d=data()
        ids=torch.tensor([[[0,1],[1,0],[2,0],[0,3]]])
        td={"ids":ids,"goals":torch.tensor(d.goals.reshape(1,-1,2)),
            "shots":torch.tensor(d.shots.reshape(1,-1,2))}
        for model in MODELS:
            w,f=objective(model,d,.3)
            w+=.07
            tw=torch.tensor(w[None],requires_grad=True)
            val=-(likelihood(model,tw,td).sum()+log_prior(model,tw,torch.tensor([.3],dtype=tw.dtype)).sum())/d.n
            val.backward()
            v,g=f(w.ravel())
            np.testing.assert_allclose(v,val.item(),atol=1e-9)
            np.testing.assert_allclose(g,tw.grad.numpy().ravel(),atol=1e-8)


if __name__=="__main__":
    unittest.main()

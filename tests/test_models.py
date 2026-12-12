import pytest
torch=pytest.importorskip("torch")
from event_forecasting.models.glm import init,components,likelihood,sample,MODELS
from event_forecasting.inference.fit import fit_map,fit_vi
from event_forecasting.evaluation.predict import score

def dataset():
    torch.manual_seed(4)
    ids=torch.tensor([[[0,1],[1,0],[0,2],[2,0]]])
    g,s=sample("M2",init("M2",1,3,"cpu",torch.float64),ids)
    return {"ids":ids,"goals":g,"shots":s}

@pytest.mark.parametrize("model",MODELS)
def test_fit(model):
    d=dataset()
    w,norm,_=fit_map(model,d,3,torch.ones(1,dtype=torch.float64),steps=10)
    m=score(model,w,d)
    assert torch.isfinite(m["goal_ll"]).all()
    assert torch.allclose(m["outcome_probs"].sum(-1),torch.ones_like(m["outcome_probs"][...,0]),atol=1e-8)
    assert torch.isfinite(norm).all()

def test_thinning_and_independence():
    d=dataset()
    std=torch.ones(1,dtype=torch.float64)
    a,_,_=fit_map("M0",d,3,std,steps=30)
    b,_,_=fit_map("M1",d,3,std,steps=30)
    assert torch.allclose(likelihood("M0",a,d,"goals"),likelihood("M1",b,d,"goals"))
    goal,shot,conv,_=components("M2",init("M2",1,3,"cpu",torch.float64),d["ids"])
    assert torch.allclose(goal.exp(),shot.exp()*conv.sigmoid())

def test_vi():
    d=dataset()
    std=torch.ones(1,dtype=torch.float64)
    w,_,_=fit_map("M2",d,3,std,steps=5)
    mu,sd,_=fit_vi("M2",d,w,std,steps=5,samples=3)
    assert torch.isfinite(mu).all() and (sd>0).all()

def test_m4g_marginal_and_joint():
    from event_forecasting.models.glm import nb
    d=dataset()
    w=init("M4",1,3,"cpu",torch.float64)
    a=likelihood("M4G",w,d)
    b=likelihood("M4",w,d,"goals")
    assert torch.allclose(a,b)
    assert torch.allclose(likelihood("M4G",w,d),likelihood("M4G",w,{**d,"shots":d["shots"]+100}))
    goal,shot,conv,k=components("M4G",w,d["ids"])
    assert torch.allclose(a,nb(d["goals"],goal,k).sum(-1))

def test_adaptive_outcomes():
    from event_forecasting.evaluation.predict import outcome_pmf
    d=dataset()
    w=init("M0",1,3,"cpu",torch.float64)
    w[:,0,0]=5.0
    p,tail=outcome_pmf("M0",w,d["ids"],max_goal=5)
    assert tail.max()<1e-7
    assert torch.allclose(p.sum(-1),torch.ones_like(tail),atol=1e-8)
    assert torch.allclose(p[...,0],p[...,2],atol=1e-8)
    p,tail=outcome_pmf("M0",w,d["ids"],max_goal=5,cap=5)
    assert torch.isnan(p).all() and tail.min()>.9

def test_adaptive_m0_m1_equivalence():
    d=dataset()
    std=torch.ones(1,dtype=torch.float64)
    a,_,_=fit_map("M0",d,3,std,steps=300,tol=1e-3)
    b,_,_=fit_map("M1",d,3,std,steps=300,tol=1e-3)
    assert torch.allclose(likelihood("M0",a,d,"goals"),likelihood("M1",b,d,"goals"),atol=1e-7)

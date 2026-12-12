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

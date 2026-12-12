import pandas as pd
import numpy as np
from event_forecasting.evaluation.analysis import summarize_pairs,summarize_checks,summarize_ppn

def test_pair_summary():
    rows=[]
    for i in range(3):
        for model,val in {"M0":-3,"M1":-3,"M2G":-3,"M2":-2.9,"M3":-3,"M4G":-3,"M4":-2.8}.items():
            rows.append(dict(experiment="synthetic",n=50,heterogeneity=.15,overdispersion=False,
                regime="moderate",model=model,replicate=i,goal_ll=val,converged=i!=2))
    s=summarize_pairs(pd.DataFrame(rows))
    a=s[(s.contrast=="information_x_family")&(s.cohort=="all")].iloc[0]
    b=s[(s.contrast=="information_x_family")&(s.cohort=="converged_only")].iloc[0]
    assert np.isclose(a.mean_delta,.1) and a.valid_pairs==3 and b.valid_pairs==2

def test_predictive_summaries():
    d=pd.DataFrame(dict(model=["M0"]*3,discrepancy=["mean"]*3,inference=["vi"]*3,
                        replicated=[1,3,np.nan],observed=[2]*3))
    s=summarize_checks(d).iloc[0]
    assert s.valid_draws==2 and s.upper_tail==.5
    p=pd.DataFrame(dict(simple=["M0"]*3,complex=["M2"]*3,discrepancy=["mean"]*3,
                        inference=["vi"]*3,simple_value=[1,2,3],complex_value=[1,2,3]))
    assert summarize_ppn(p).iloc[0].sym_kl_hist==0

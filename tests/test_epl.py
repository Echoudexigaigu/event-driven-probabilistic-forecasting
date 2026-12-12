import pandas as pd
from event_forecasting.data.epl import audit_matches, source_url

def test_url():
    assert source_url("2020-21").endswith("/2021/E0.csv")

def test_audit():
    data = pd.DataFrame({"Date":["01/08/2020","02/08/2020"],"HomeTeam":["A","B"],"AwayTeam":["B","A"],"FTHG":[2,3],"FTAG":[1,0],"FTR":["H","H"],"HS":[10,2],"AS":[5,5]})
    clean, bad = audit_matches(data,"2020-21")
    assert len(clean)==1
    assert len(bad)==1
    assert "goals_exceed_shots" in bad.iloc[0].reason

def test_duplicates():
    data = pd.DataFrame({"Date":["01/08/2020"]*2,"HomeTeam":["A"]*2,"AwayTeam":["B"]*2,"FTHG":[1]*2,"FTAG":[0]*2,"FTR":["H"]*2,"HS":[5]*2,"AS":[3]*2})
    clean, bad = audit_matches(data,"2020-21")
    assert clean.empty
    assert len(bad)==2

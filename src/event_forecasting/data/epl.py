"""EPL acquisition and common-cohort data audit."""
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import time
import pandas as pd
import numpy as np
import yaml

RENAME = {"Date":"date", "HomeTeam":"home_team", "AwayTeam":"away_team",
          "FTHG":"home_goals", "FTAG":"away_goals", "FTR":"outcome",
          "HS":"home_shots", "AS":"away_shots", "HST":"home_sot", "AST":"away_sot"}
COUNTS = ["home_goals","away_goals","home_shots","away_shots"]
REQUIRED = ["Date","HomeTeam","AwayTeam","FTHG","FTAG","FTR","HS","AS"]

def source_url(season):
    start, end = season.split("-")
    return f"https://www.football-data.co.uk/mmz4281/{start[-2:]}{end}/E0.csv"

def download_season(season, raw):
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / f"E0_{season}.csv"
    if path.exists():
        return path
    request = Request(source_url(season), headers={"User-Agent":"Academic research data download"})
    with urlopen(request, timeout=60) as response:
        content = response.read()
    if not content.startswith((b"Div,", b"\xef\xbb\xbfDiv,")):
        raise ValueError(f"Unexpected CSV header: {season}")
    temp = path.with_suffix(".tmp")
    temp.write_bytes(content)
    temp.replace(path)
    time.sleep(1)
    return path

def audit_matches(frame, season):
    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f"{season}: missing columns {sorted(missing)}")
    d = frame.reindex(columns=list(RENAME)).rename(columns=RENAME).copy()
    d.insert(0,"season",season)
    d.insert(1,"source_row",np.arange(len(d))+2)
    d["date"] = pd.to_datetime(d["date"], dayfirst=True, errors="coerce")
    for name in ["home_team","away_team"]:
        d[name] = d[name].astype("string").str.strip()
    for name in COUNTS + ["home_sot","away_sot"]:
        d[name] = pd.to_numeric(d[name], errors="coerce")
    numeric = d[COUNTS]
    invalid = (~np.isfinite(numeric) | (numeric < 0) | (numeric % 1 != 0)).any(axis=1)
    expected = np.where(d.home_goals > d.away_goals,"H",np.where(d.home_goals < d.away_goals,"A","D"))
    start = int(season.split("-")[0])
    flags = pd.DataFrame({
        "invalid_date":d.date.isna() | (d.date < pd.Timestamp(start,7,1)) | (d.date >= pd.Timestamp(start+1,7,1)),
        "invalid_teams": d[["home_team","away_team"]].isna().any(axis=1) | d[["home_team","away_team"]].eq("").any(axis=1) | d.home_team.eq(d.away_team).fillna(False),
        "invalid_count":invalid,
        "goals_exceed_shots":(d.home_goals > d.home_shots) | (d.away_goals > d.away_shots),
        "invalid_outcome":~d.outcome.isin(["H","D","A"]) | d.outcome.ne(expected),
        "duplicate_fixture":d.duplicated(["home_team","away_team"],keep=False)
    }).fillna(True)
    bad = flags.any(axis=1)
    rejected = d.loc[bad].copy()
    # Build an explicitly indexed Series, including when no rows are rejected.
    rejected["reason"] = pd.Series(
        [";".join(name for name, active in zip(flags.columns, row) if active)
         for row in flags.loc[bad].itertuples(index=False, name=None)],
        index=rejected.index,
        dtype="string",
    )
    clean = d.loc[~bad].copy()
    clean[COUNTS] = clean[COUNTS].astype(int)
    return clean, rejected

def prepare(config_path, download=False):
    cfg = yaml.safe_load(Path(config_path).read_text())["data"]
    raw, out = Path(cfg["raw_dir"]), Path(cfg["processed_dir"])
    out.mkdir(parents=True,exist_ok=True)
    groups = {key:cfg[key] for key in ("train","validation","test")}
    seasons = [s for group in groups.values() for s in group]
    if len(set(seasons)) != len(seasons) or seasons != sorted(seasons):
        raise ValueError("Seasons must be unique and chronological")
    parts, rejected, manifest = [], [], {}
    for season in seasons:
        path = download_season(season,raw) if download else raw / f"E0_{season}.csv"
        frame = pd.read_csv(path,encoding="utf-8-sig")
        clean, bad = audit_matches(frame,season)
        manifest[season] = {"source":source_url(season),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                            "raw_rows":len(frame),"eligible_rows":len(clean),"rejected_rows":len(bad),
                            "expected_rows":cfg["expected_matches_per_season"],
                            "complete_fixture_count":len(frame)==cfg["expected_matches_per_season"]}
        parts.append(clean)
        rejected.append(bad)
    all_matches = pd.concat(parts,ignore_index=True).sort_values(["date","home_team","away_team"])
    all_matches.to_csv(out/"matches_all.csv",index=False)
    pd.concat(rejected,ignore_index=True).to_csv(out/"rejected.csv",index=False)
    split_stats = {}
    train = all_matches[all_matches.season.isin(groups["train"])]
    known = set(train.home_team) | set(train.away_team)
    previous_end = None
    for key, group in groups.items():
        split = all_matches[all_matches.season.isin(group)]
        if split.empty or (previous_end is not None and split.date.min() <= previous_end):
            raise ValueError(f"Empty or overlapping chronological split: {key}")
        previous_end = split.date.max()
        split.to_csv(out/f"{key}.csv",index=False)
        split_stats[key] = {"matches":len(split),"unseen_teams":sorted((set(split.home_team)|set(split.away_team))-known)}
    audit = {"seasons":manifest,"splits":split_stats,"total_eligible":len(all_matches)}
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    return audit

"""Publish selected small results to an isolated branch; dry-run by default."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from event_forecasting.utils.colab_auth import git_auth

ALLOWED={".csv",".json",".png",".svg",".md",".yaml"}
SECRET=re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]+|-----BEGIN [A-Z ]*PRIVATE KEY-----")
def publish(run_dir,repo_dir,confirm=False,source_branch="main"):
    root=Path(repo_dir).resolve(strict=True)
    src=Path(run_dir).resolve(strict=True)
    run_id=src.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}",run_id):
        raise ValueError("Invalid run id")
    if not (src/"run.json").is_file():
        raise ValueError("Run not complete: missing run.json")
    selected=[]
    size=0
    for p in sorted(src.iterdir()):
        if p.is_symlink():
            raise ValueError("Symlink refused")
        if not p.is_file() or p.suffix not in ALLOWED or p.name=="predictions.csv":
            continue
        n=p.stat().st_size
        if n>5*1024**2:
            raise ValueError("Oversize artifact "+p.name)
        if p.suffix!=".png" and SECRET.search(p.read_text()):
            raise ValueError("Possible secret in "+p.name)
        selected.append(p); size+=n
    if not selected or size>15*1024**2:
        raise ValueError("Empty or oversized result bundle")
    branch="results/forecasting/"+run_id
    print("Branch:",branch,"Files:",[p.name for p in selected],"Bytes:",size)
    if not confirm:
        return branch
    def git(*args,cwd=root):
        return subprocess.check_output(["git",*args],cwd=cwd,text=True).strip()
    if git("status","--porcelain") or git("branch","--show-current")!=source_branch:
        raise ValueError("Start from clean "+source_branch)
    with tempfile.TemporaryDirectory(prefix="publish-run-") as td:
        work=Path(td)/"checkout"
        git("worktree","add","--detach",str(work),"HEAD")
        try:
            dest=work/"results"/"forecasting"/run_id
            dest.mkdir(parents=True,exist_ok=False)
            for p in selected: shutil.copy2(p,dest/p.name)
            git("add","-f","--",str(dest.relative_to(work)),cwd=work)
            git("-c","user.name=Colab Research","-c","user.email=colab@users.noreply.github.com","commit","-m","results: "+run_id,cwd=work)
            git_auth(["push","origin","HEAD:refs/heads/"+branch],cwd=work)
        finally:
            git("worktree","remove","--force",str(work))
    return branch

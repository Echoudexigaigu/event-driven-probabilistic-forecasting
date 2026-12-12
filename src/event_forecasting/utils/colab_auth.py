"""Colab notebook-scoped GitHub authentication (no token in remote or argv)."""
import os
import subprocess
import tempfile
from pathlib import Path

def git_auth(args, cwd=None, secret_name="GITHUB_TOKEN"):
    from google.colab import userdata
    try:
        token=userdata.get(secret_name)
    except Exception:
        raise RuntimeError("Enable Colab notebook access to Secret "+secret_name) from None
    if not isinstance(token,str) or not token.strip():
        raise RuntimeError("Missing Colab secret "+secret_name)
    with tempfile.TemporaryDirectory(prefix="git-auth-") as td:
        helper=Path(td)/"askpass.sh"
        helper.write_text('#!/bin/sh\ncase "$1" in\n *Username*) printf "%s" "x-access-token";;\n *Password*) printf "%s" "$GH_TOKEN";;\nesac\n')
        helper.chmod(0o700)
        env={**os.environ,"GIT_ASKPASS":str(helper),"GH_TOKEN":token.strip(),
             "GIT_TERMINAL_PROMPT":"0","GIT_CONFIG_NOSYSTEM":"1","GIT_CONFIG_GLOBAL":"/dev/null"}
        r=subprocess.run(["git","-c","credential.helper=",*args],cwd=cwd,env=env,text=True,capture_output=True)
        if r.returncode:
            raise RuntimeError("Git failed: "+r.stderr.replace(token.strip(),"[REDACTED]"))
        return r.stdout

"""Prepare a non-overwriting snapshot of the final-v1 experiment.

No access to test.csv: only already-written markers, manifests, and artifacts.
A run with an opened test but no verified result is never silently retried.
"""
import csv
import hashlib
import json
import shutil
from pathlib import Path

FREEZE = ("freeze.json", "selected_fits.csv", "fit_candidates.csv", "weights.npz")
STRESS = ("stress_run.json", "stress_candidates.csv", "stress_summary.csv",
          "stress_pairs.csv", "stress_timing.csv", "stress_paired_optimizers.csv")
FINAL = ("test_opened.json", "final_evaluation.json", "final_full_models.csv",
         "final_metrics.csv", "final_paired.csv", "final_partial_summary.csv",
         "final_calibration.csv", "final_partial.png", "final_calibration.png", "predictions.csv")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _files(run, names):
    return all((run / name).is_file() and not (run / name).is_symlink() for name in names)


def _check_archive_hashes(run, names):
    """Verify old archive hashes when available (interrupted runs may lack run.json)."""
    if not (run / "run.json").is_file():
        return
    recorded = read_json(run / "run.json").get("artifact_sha256", {})
    for name in names:
        if name in recorded and digest(run / name) != recorded[name]:
            raise ValueError(f"Archive checksum mismatch: {name}")


def verify_freeze(run, code_commit, data_root):
    run, data_root = Path(run), Path(data_root)
    if not _files(run, FREEZE):
        raise ValueError("Missing frozen artifacts")
    m = read_json(run / "freeze.json")
    if m.get("protocol") != "final-v1" or m.get("source_commit") != code_commit:
        raise ValueError("Different frozen protocol or code commit")
    if set(m["dev_sha256"]) != {"train", "validation"}:
        raise ValueError("Unexpected development checksum fields")
    if set(m["frozen_sha256"]) != set(FREEZE) - {"freeze.json"}:
        raise ValueError("Unexpected frozen checksum fields")
    for s, h in m["dev_sha256"].items():
        if digest(data_root / (s + ".csv")) != h:
            raise ValueError(f"Development checksum mismatch: {s}")
    for f, h in m["frozen_sha256"].items():
        if digest(run / f) != h:
            raise ValueError(f"Frozen checksum mismatch: {f}")
    _check_archive_hashes(run, FREEZE)
    return m


def verify_stress(run):
    run = Path(run)
    if not _files(run, STRESS):
        raise ValueError("Synthetic recheck incomplete")
    m = read_json(run / "stress_run.json")
    if m.get("reps") != 5 or len(m.get("cells", [])) != 4 or len(m.get("models", [])) != 4:
        raise ValueError("Unexpected stress protocol")
    with (run / "stress_candidates.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 800 or sum(r["selected"].lower() == "true" for r in rows) != 160:
        raise ValueError("Incomplete stress candidates")
    _check_archive_hashes(run, STRESS)
    return m


def verify_final(run, code_commit):
    run = Path(run)
    if not _files(run, FINAL):
        raise ValueError("Final evaluation incomplete")
    m = read_json(run / "final_evaluation.json")
    opened = read_json(run / "test_opened.json")
    if (m.get("source_commit") != code_commit or m.get("split") != "test"
            or m.get("season") != "2025-26" or m.get("matches") != 380):
        raise ValueError("Unexpected final evaluation metadata")
    h = digest(run / "freeze.json")
    if m.get("freeze_sha256") != h or opened.get("freeze_sha256") != h:
        raise ValueError("Final score not linked to frozen state")
    _check_archive_hashes(run, FINAL)
    return m


def prepare_snapshot(root, new_id, code_commit, data_root):
    """Return (new path, parent run, phase), copying only checked artifacts.

    phase: fresh (directory not yet created), frozen, stress_complete, or complete.
    A verified completed evaluation is always reused; no new test is opened.
    A failed/unknown test attempt blocks automatic scoring rather than bypassing
    its access marker by selecting an earlier unopened run.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if Path(new_id).name != new_id or not new_id.startswith("final-"):
        raise ValueError("Invalid snapshot name")
    target = root / new_id
    if target.exists():
        raise FileExistsError(target)
    eligible, opened_runs = [], []
    for p in sorted(root.glob("final-*"), reverse=True):
        if not p.is_dir() or p.is_symlink():
            continue
        opened = (p / "test_opened.json").exists() or (p / "final_evaluation.json").exists()
        if opened:
            opened_runs.append(p.name)
        try:
            verify_freeze(p, code_commit, data_root)
            if opened:
                verify_stress(p)
                verify_final(p, code_commit)
                eligible.append((3, p))
            else:
                try:
                    verify_stress(p)
                    eligible.append((2, p))
                except (OSError, ValueError, KeyError, TypeError):
                    eligible.append((1, p))
        except (OSError, ValueError, KeyError, TypeError):
            # Incomplete runs are not trusted. An opened test remains a blocker.
            continue
    complete = [x for x in eligible if x[0] == 3]
    if opened_runs and not complete:
        raise RuntimeError("An existing run already opened the final test without a verified "
                           "complete result. Do not rerun or remove its marker: "
                           + ", ".join(opened_runs))
    if not eligible:
        return target, None, "fresh"
    rank, parent = max(eligible, key=lambda x: (x[0], x[1].name))
    names = list(FREEZE) + (list(STRESS) if rank >= 2 else []) + (list(FINAL) if rank == 3 else [])
    # An earlier complete run may already have archived previous partial results.
    names += [p.name for p in parent.glob("previous_partial_*") if p.is_file() and not p.is_symlink()]
    target.mkdir(exist_ok=False)
    for name in names:
        shutil.copy2(parent / name, target / name)
    # Recheck the copy before allowing any next stage.
    verify_freeze(target, code_commit, data_root)
    if rank >= 2:
        verify_stress(target)
    if rank == 3:
        verify_final(target, code_commit)
    return target, parent.name, {1: "frozen", 2: "stress_complete", 3: "complete"}[rank]

import csv
import json
import tempfile
import unittest
from pathlib import Path
from event_forecasting.utils.final_resume import (
    FREEZE, STRESS, FINAL, digest, prepare_snapshot)

COMMIT = "pinned-commit"

def write_json(p, x):
    p.write_text(json.dumps(x))

class TestResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "runs"
        self.root.mkdir()
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()
        for s in ("train", "validation"):
            (self.data/(s+".csv")).write_text(s)
        # Deliberately no test.csv.
    def frozen(self, name):
        p = self.root / name
        p.mkdir()
        for f in FREEZE[1:]:
            (p/f).write_text(f)
        write_json(p/"freeze.json", dict(protocol="final-v1", source_commit=COMMIT,
                   dev_sha256={s:digest(self.data/(s+".csv")) for s in ("train","validation")},
                   frozen_sha256={f:digest(p/f) for f in FREEZE[1:]}))
        return p
    def stress(self,p):
        for f in STRESS:
            (p/f).write_text(f)
        write_json(p/"stress_run.json", dict(reps=5,cells=[1,2,3,4],models=["a","b","c","d"]))
        with (p/"stress_candidates.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["selected"])
            w.writeheader()
            w.writerows({"selected":str(i<160)} for i in range(800))
    def completed(self,p):
        for f in FINAL:
            (p/f).write_text(f)
        h=digest(p/"freeze.json")
        write_json(p/"test_opened.json",dict(freeze_sha256=h))
        write_json(p/"final_evaluation.json",dict(freeze_sha256=h,source_commit=COMMIT,
                   split="test",season="2025-26",matches=380))
    def prep(self,name):
        return prepare_snapshot(self.root,name,COMMIT,self.data)
    def test_fresh(self):
        d, parent, phase=self.prep("final-new")
        self.assertEqual(phase,"fresh")
        self.assertFalse(d.exists())
        self.assertIsNone(parent)
    def test_prefers_complete_stress_and_preserves_original(self):
        old=self.frozen("final-old")
        self.stress(old)
        self.frozen("final-z-newer-but-only-frozen")
        d,parent,phase=self.prep("final-copy")
        self.assertEqual((parent,phase),(old.name,"stress_complete"))
        self.assertFalse((d/"test_opened.json").exists())
        (d/"selected_fits.csv").write_text("changed")
        self.assertEqual((old/"selected_fits.csv").read_text(),"selected_fits.csv")
        with self.assertRaises(FileExistsError):
            self.prep("final-copy")
    def test_opened_incomplete_blocks_earlier_unopened(self):
        self.frozen("final-old")
        p=self.frozen("final-opened")
        (p/"test_opened.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError,"already opened"):
            self.prep("final-copy")
    def test_completed_reused_without_opening_test(self):
        p=self.frozen("final-complete")
        self.stress(p)
        self.completed(p)
        self.frozen("final-z-newer")
        d,parent,phase=self.prep("final-copy")
        self.assertEqual((parent,phase),(p.name,"complete"))
        self.assertEqual(digest(d/"test_opened.json"),digest(p/"test_opened.json"))
    def test_corrupt_frozen_not_reused(self):
        p=self.frozen("final-old")
        (p/"weights.npz").write_text("tampered")
        d,p,phase=self.prep("final-copy")
        self.assertEqual(phase,"fresh")
        self.assertIsNone(p)
if __name__=="__main__":
    unittest.main()

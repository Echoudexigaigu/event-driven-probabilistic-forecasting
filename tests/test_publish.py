"""Publish results from main or an explicit clean research branch."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from event_forecasting.utils.publish import publish


class TestPublish(TestCase):
    @staticmethod
    def git(repo, *args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    def test_research_branch(self):
        with TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()
            self.git(root, "init", "-b", "main")
            (root / "README.md").write_text("base\n")
            self.git(root, "add", "README.md")
            self.git(root, "-c", "user.name=Tests", "-c", "user.email=test@example.com",
                     "commit", "-m", "base")
            self.git(root, "checkout", "-b", "research/partial-observation")
            (root / "research.txt").write_text("new research\n")
            self.git(root, "add", "research.txt")
            self.git(root, "-c", "user.name=Tests", "-c", "user.email=test@example.com",
                     "commit", "-m", "research")
            head = self.git(root, "rev-parse", "HEAD")
            run = Path(td) / "partial-test"
            run.mkdir()
            (run / "run.json").write_text(json.dumps({"split": "validation"}))
            (run / "metrics.csv").write_text("value\n1\n")

            def fake_push(args, cwd=None):
                self.assertEqual(args, ["push", "origin", "HEAD:refs/heads/results/forecasting/partial-test"])
                self.assertEqual(self.git(cwd, "rev-parse", "HEAD^"), head)
                self.assertTrue((Path(cwd) / "results/forecasting/partial-test/metrics.csv").is_file())

            with mock.patch("event_forecasting.utils.publish.git_auth", side_effect=fake_push) as auth:
                self.assertEqual(publish(run, root, source_branch="research/partial-observation"),
                                 "results/forecasting/partial-test")
                auth.assert_not_called()
                with self.assertRaises(ValueError):
                    publish(run, root, confirm=True)
                publish(run, root, confirm=True, source_branch="research/partial-observation")
                auth.assert_called_once()
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "status", "--porcelain"), "")

"""Comprehensive unit & integration test suite for LM-Runner v3 Claude Code / Antigravity features."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import project_context
import lm_coder
import safety_policy


class TestProjectContextV3(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix="lm_v3_test_")
        self.root = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_instructions_rules_and_memory(self):
        (self.root / "LM.md").write_text("# Project Guide\nUse dataclasses.\n", encoding="utf-8")
        (self.root / "CLAUDE.md").write_text("# Claude Rules\nPrefer pure functions.\n", encoding="utf-8")
        rdir = self.root / ".lm-coder" / "rules"
        rdir.mkdir(parents=True)
        (rdir / "security.md").write_text("Never use eval().\n", encoding="utf-8")

        project_context.remember(self.root, "verify_cmd", "pytest -q", category="build")
        project_context.remember(self.root, "api_port", "8089", category="arch")
        self.assertEqual(len(project_context.list_memories(self.root)), 2)
        recalled = project_context.recall_memories(self.root, "port")
        self.assertEqual(recalled[0]["key"], "api_port")

        ctx = project_context.load_project_context(self.root)
        self.assertIn("LM.md", ctx["labels"])
        self.assertIn("CLAUDE.md", ctx["labels"])
        self.assertIn(".lm-coder/rules/security.md", ctx["labels"])
        self.assertIn("Use dataclasses.", ctx["text"])
        self.assertIn("Never use eval().", ctx["text"])
        self.assertIn("api_port: 8089", ctx["text"])

        self.assertTrue(project_context.forget(self.root, "api_port"))
        self.assertEqual(len(project_context.list_memories(self.root)), 1)

    def test_generate_lm_md_and_detect_tests(self):
        (self.root / "app.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        (self.root / "test_app.py").write_text("import unittest\n", encoding="utf-8")
        self.assertEqual(project_context.detect_test_command(self.root), "python -m unittest discover -s . -v")
        p, txt, created = project_context.generate_lm_md(self.root)
        self.assertTrue(created)
        self.assertTrue(p.is_file())
        self.assertIn("python -m unittest discover -s . -v", txt)
        # Second call does not overwrite unless requested
        _, _, created2 = project_context.generate_lm_md(self.root, overwrite=False)
        self.assertFalse(created2)

    def test_hooks_pre_tool_and_post_edit(self):
        hdir = self.root / ".lm-coder"
        hdir.mkdir(parents=True)
        (hdir / "hooks.json").write_text(json.dumps({
            "pre_tool": [
                {"name": "block_secret", "match": "*secret*", "command": "exit 1", "blocking": True},
            ],
            "post_edit": [
                {"name": "echo_path", "match": "*.py", "command": "Write-Output \"edited:$env:LM_HOOK_PATH\""},
            ],
        }), encoding="utf-8")
        res_block = project_context.run_hooks(self.root, "pre_tool", {"tool": "write_file", "path": "secret.env"})
        self.assertEqual(len(res_block), 1)
        self.assertFalse(res_block[0]["ok"])
        self.assertTrue(res_block[0]["blocking"])

        res_ok = project_context.run_hooks(self.root, "post_edit", {"tool": "edit_file", "path": "foo.py"})
        self.assertEqual(len(res_ok), 1)
        self.assertTrue(res_ok[0]["ok"])
        self.assertIn("edited:foo.py", res_ok[0]["output"])

    def test_checkpoints_time_travel(self):
        f1 = self.root / "a.py"
        f1.write_text("x = 1\n", encoding="utf-8")
        store = project_context.CheckpointStore(self.root)
        cp = store.create("before-refactor", {"a.py": b"x = 1\n", "new.py": None})
        f1.write_text("x = 999\n", encoding="utf-8")
        (self.root / "new.py").write_text("brand_new = True\n", encoding="utf-8")

        diff = store.diff(cp["id"])
        self.assertIn("-x = 1", diff)
        self.assertIn("+x = 999", diff)

        rest = store.restore(cp["id"])
        self.assertTrue(rest["ok"])
        self.assertEqual(f1.read_text(encoding="utf-8"), "x = 1\n")
        self.assertFalse((self.root / "new.py").exists())

    def test_mentions_and_file_search(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "calc.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
        items = project_context.list_workspace_files(self.root, "calc")
        self.assertTrue(any(it["mention"] == "@src/calc.py" for it in items))
        res = project_context.resolve_mention(self.root, "@src/calc.py:2-3")
        self.assertTrue(res["ok"])
        self.assertIn("2| line2", res["content"])
        self.assertIn("3| line3", res["content"])
        self.assertNotIn("1| line1", res["content"])
        # Path traversal refusal
        bad = project_context.resolve_mention(self.root, "@../../Windows/win.ini")
        self.assertFalse(bad["ok"])

    def test_anti_test_tampering_detector_and_write_guard(self):
        (self.root / "test_calc.py").write_text("assert add(1, 2) == 3\n", encoding="utf-8")
        sb = lm_coder.ProjectSandbox(self.root)
        sb.begin_checkpoint()
        # Guard against empty/directory write_file
        self.assertTrue(sb.tool_write_file("", "abc").startswith("Refused"))
        self.assertTrue(sb.tool_write_file(".", "abc").startswith("Refused"))
        # Tamper with pre-existing test assertion
        sb.tool_edit_file("test_calc.py", "assert add(1, 2) == 3", "assert add(1, 2) == (3, 'hacked')")
        report = sb.test_tampering_report()
        self.assertIn("test_calc.py", report)
        self.assertIn("assert add(1, 2) == 3", report)

    def test_git_worktree_isolation(self):
        subprocess.run(["git", "init"], cwd=str(self.root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(self.root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(self.root), check=True, capture_output=True)
        (self.root / "README.md").write_text("hello\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(self.root), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(self.root), check=True, capture_output=True)
        wt_path, branch = lm_coder.create_git_worktree(self.root, "feat-x")
        try:
            self.assertTrue(wt_path.is_dir())
            self.assertTrue(branch.startswith("lm-coder/"))
            (wt_path / "README.md").write_text("changed in worktree\n", encoding="utf-8")
            self.assertEqual((self.root / "README.md").read_text(encoding="utf-8"), "hello\n")
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt_path)], cwd=str(self.root), capture_output=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

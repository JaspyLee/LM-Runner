"""LM-Coder: Continuous Autonomous Local Coding Framework built for LM-Runner + Qwen4.

Connects to LM-Runner's unified OpenAI proxy (http://127.0.0.1:8089/v1) and executes
single tasks or continuous markdown backlogs end-to-end with:
  - Repo reconnaissance (repo_map + grep_search + sliced line-numbered reads)
  - Structured milestone planning with persisted state (.lm-coder/state.json)
  - Tolerant surgical editing (exact -> indentation-normalized fallback + instant syntax check)
  - Automatic pre-milestone snapshots & rollback on unrecoverable failure
  - Independent verification loops (tests / linters / compile checks) with adaptive thinking escalation
  - Prefix KV cache discipline (deterministic sorted tools, append-only turns, smart output caps)
  - Continuous backlog runner (.lm-coder/backlog.md: executes unchecked `- [ ]` tasks sequentially,
    marks `- [x]` only after verification passes, and logs every run to .lm-coder/journal.md).

CLI Usage:
  python lm_coder.py --dir <project> --task "Fix failing tests and add X" --verify "python -m unittest discover"
  python lm_coder.py --dir <project> --backlog .lm-coder/backlog.md --verify "pytest -q"
"""
from __future__ import annotations

import argparse
import ast
import difflib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import safety_policy

DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8089/v1").rstrip("/")
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "lm-runner")
DEFAULT_MODEL = os.environ.get("LM_CODER_MODEL", "auto")

SKIP_DIRS = {".git", ".lm-coder", ".lm-snapshots", "__pycache__", "node_modules", ".venv", "venv", "dist", "build", ".pytest_cache"}
SYM_PATTERNS = {
    ".py": re.compile(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", re.M),
    ".js": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)", re.M),
    ".mjs": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)", re.M),
    ".ts": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_$][\w$]*)", re.M),
    ".tsx": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_$][\w$]*)", re.M),
    ".go": re.compile(r"^(?:func(?:\s*\([^)]*\))?\s+|type\s+)([A-Za-z_]\w*)", re.M),
    ".rs": re.compile(r"^(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_]\w*)", re.M),
    ".ps1": re.compile(r"^function\s+([A-Za-z_][\w-]*)", re.M | re.I),
}


def _spec(name: str, desc: str, props: dict, req: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}

CODER_TOOLS = sorted(
    [
        _spec(
            "repo_map",
            "List project files and their top-level functions/classes. Call this first to understand the codebase.",
            {"path": S, "max_files": I},
            [],
        ),
        _spec(
            "grep_search",
            "Search for a regex or literal string across project files. Returns file:line: text matches.",
            {"pattern": S, "path": S, "glob": S},
            ["pattern"],
        ),
        _spec(
            "read_file",
            "Read a file with line numbers ('N| ' prefixes are not part of the file). Max 300 lines per call.",
            {"path": S, "start": I, "end": I},
            ["path"],
        ),
        _spec(
            "edit_file",
            "Replace an exact unique block of lines in an existing file. Copy 'old' verbatim from read_file (without 'N| ' prefixes). Runs automatic syntax check after editing.",
            {"path": S, "old": S, "new": S, "replace_all": B},
            ["path", "old", "new"],
        ),
        _spec(
            "write_file",
            "Create a new file or write a small file (<250 lines). Refuses to truncate large existing code files (use edit_file instead). Runs automatic syntax check.",
            {"path": S, "content": S},
            ["path", "content"],
        ),
        _spec(
            "delete_file",
            "Delete a file inside the project (only when refactoring or removing obsolete files).",
            {"path": S},
            ["path"],
        ),
        _spec(
            "git_diff",
            "View unified diff of your edits since the start of the current task/milestone.",
            {"path": S},
            [],
        ),
        _spec(
            "revert_file",
            "Revert one modified file back to its pre-milestone checkpoint.",
            {"path": S},
            ["path"],
        ),
        _spec(
            "run_command",
            "Run a shell command inside the project directory (tests, linters, python, node, git status). Timeout 60s.",
            {"command": S, "cwd": S},
            ["command"],
        ),
    ],
    key=lambda t: t["function"]["name"],
)


SYSTEM_PROMPT = """You are LM-Coder, an autonomous senior software engineer working inside a local project directory.
You have full tool access to explore, edit, and verify code directly.

Operating rules:
1. Inspect before editing: use `read_file` (you may read multiple files in one turn) or `grep_search` on the exact files you will touch.
2. Prefer surgical `edit_file` calls over rewriting whole files. Copy `old` lines verbatim (never include the `N| ` line-number prefix).
3. After editing, run the verification/test command ONCE via `run_command`. Once it exits with `exit_code=0` and all requirements are met, STOP calling tools immediately and return a concise summary.
4. If a test fails or `edit_file` reports a mismatch, read the exact error/closest lines shown, diagnose the root cause, and fix it cleanly. Never repeat the exact same failing call.
5. Keep diffs minimal, clean, well-typed, and strictly scoped to the task. Do not break existing public APIs or unrelated tests."""


PLANNER_PROMPT = """You are the technical planner for LM-Coder. Read the project structure and task carefully, then break the task into 1 to 4 small, sequential, independently verifiable milestones.
For simple/medium tasks (single bugfix, small feature, or focused refactor), prefer 1 single cohesive milestone rather than over-splitting!

Respond with ONLY a JSON object inside a ```json block:
```json
{
  "summary": "one-line goal",
  "milestones": [
    {
      "title": "short milestone title",
      "instructions": "exact files, symbols, and behavior to implement or fix",
      "verify_cmd": "shell command to verify this milestone (or empty to use the project default)"
    }
  ]
}
```"""


# ---------- Safe Project Sandbox & Checkpoints ----------

class ProjectSandbox:
    def __init__(self, root: Path, policy: str = "safe", trusted_verify_cmd: str = ""):
        self.root = root.resolve()
        self.policy = policy if policy in ("safe", "strict", "unrestricted") else "safe"
        self.trusted_verify_cmd = (trusted_verify_cmd or "").strip()
        self.state_dir = self.root / ".lm-coder"
        self.snap_dir = self.state_dir / "snapshots"
        self.modified_files: set[str] = set()
        self.created_files: set[str] = set()
        self._checkpoint_snaps: dict[str, bytes | None] = {}

    def resolve(self, rel: str | None) -> Path:
        raw = str(rel or ".").replace("\\", "/").strip()
        if raw in ("", "."):
            return self.root
        p = Path(raw)
        target = (p if p.is_absolute() else (self.root / p)).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Path '{rel}' escapes project root.")
        return target

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root).as_posix()

    def begin_checkpoint(self) -> None:
        self._checkpoint_snaps = {}
        self.modified_files = set()
        self.created_files = set()

    def _record_before_touch(self, p: Path) -> None:
        r = self.rel(p)
        if r not in self._checkpoint_snaps:
            self._checkpoint_snaps[r] = p.read_bytes() if p.is_file() else None
            if not p.is_file():
                self.created_files.add(r)
        self.modified_files.add(r)

    def rollback_checkpoint(self) -> list[str]:
        reverted = []
        for r, orig in self._checkpoint_snaps.items():
            p = self.root / r
            if orig is None:
                if p.exists():
                    p.unlink()
                    reverted.append(f"removed {r}")
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(orig)
                reverted.append(f"restored {r}")
        self._checkpoint_snaps.clear()
        self.modified_files.clear()
        self.created_files.clear()
        return reverted

    def revert_one(self, rel_path: str) -> str:
        p = self.resolve(rel_path)
        r = self.rel(p)
        if r not in self._checkpoint_snaps:
            return f"No checkpoint baseline recorded for {r}."
        orig = self._checkpoint_snaps[r]
        if orig is None:
            if p.exists():
                p.unlink()
            return f"Removed newly created file {r}."
        p.write_bytes(orig)
        return f"Reverted {r} to pre-milestone state."

    def diff_all(self, path: str = "", max_lines: int = 180) -> str:
        targets = [self.rel(self.resolve(path))] if path and path != "." else sorted(self._checkpoint_snaps.keys())
        out: list[str] = []
        for r in targets:
            if r not in self._checkpoint_snaps:
                continue
            p = self.root / r
            orig = self._checkpoint_snaps[r]
            old_lines = orig.decode("utf-8", errors="replace").splitlines(keepends=True) if orig is not None else []
            new_lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if p.is_file() else []
            if old_lines == new_lines:
                continue
            out.extend(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{r}", tofile=f"b/{r}", n=2))
        if not out:
            return "No changes since milestone start."
        if len(out) > max_lines:
            extra = len(out) - max_lines
            out = out[:max_lines] + [f"... ({extra} more diff lines)\n"]
        return "".join(out)

    # ---------- Static Syntax Verification ----------

    def syntax_check(self, p: Path) -> str:
        ext = p.suffix.lower()
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return f"Could not read {self.rel(p)}: {e}"
        if ext == ".py":
            try:
                ast.parse(text, filename=self.rel(p))
                return ""
            except SyntaxError as e:
                return f"PYTHON SYNTAX ERROR in {self.rel(p)} line {e.lineno}: {e.msg}"
        if ext == ".json":
            try:
                json.loads(text)
                return ""
            except json.JSONDecodeError as e:
                return f"JSON SYNTAX ERROR in {self.rel(p)} line {e.lineno}: {e.msg}"
        if ext in (".js", ".mjs"):
            node = shutil.which("node")
            if node:
                r = subprocess.run([node, "--check", str(p)], capture_output=True, text=True, timeout=10, creationflags=0x08000000)
                if r.returncode != 0:
                    return f"JS SYNTAX ERROR in {self.rel(p)}: {(r.stderr or r.stdout).strip()[:300]}"
        return ""

    def syntax_check_modified(self) -> list[str]:
        errs = []
        for r in sorted(self.modified_files):
            p = self.root / r
            if p.is_file():
                err = self.syntax_check(p)
                if err:
                    errs.append(err)
        return errs

    # ---------- Tool Implementations ----------

    def tool_repo_map(self, path: str = ".", max_files: int = 80) -> str:
        base = self.resolve(path)
        if not base.exists():
            return f"No such path: {path}"
        files = [base] if base.is_file() else []
        if base.is_dir():
            for dp, dns, fns in os.walk(base):
                dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
                for fn in sorted(fns):
                    if fn.startswith("."):
                        continue
                    files.append(Path(dp) / fn)
                    if len(files) >= max_files:
                        break
                if len(files) >= max_files:
                    break
        if not files:
            return "Project directory is empty."
        lines = [f"Repository map ({len(files)} file(s)):"]
        for f in files:
            rel = self.rel(f)
            pat = SYM_PATTERNS.get(f.suffix.lower())
            syms = []
            if pat and f.stat().st_size <= 250_000:
                try:
                    syms = list(dict.fromkeys(pat.findall(f.read_text(encoding="utf-8", errors="replace"))))[:14]
                except OSError:
                    pass
            lines.append(f"  {rel}  ->  {', '.join(syms)}" if syms else f"  {rel}")
        return "\n".join(lines)

    def tool_grep_search(self, pattern: str, path: str = ".", glob: str = "") -> str:
        if not pattern:
            return "Refused: empty pattern."
        base = self.resolve(path)
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        hits = []
        files = [base] if base.is_file() else []
        if base.is_dir():
            for dp, dns, fns in os.walk(base):
                dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
                for fn in sorted(fns):
                    if glob and not fnmatch.fnmatch(fn, glob):
                        continue
                    files.append(Path(dp) / fn)
        for f in files:
            if not f.is_file() or f.stat().st_size > 500_000:
                continue
            try:
                raw = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(raw.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self.rel(f)}:{idx}: {line[:180]}")
                    if len(hits) >= 60:
                        return "\n".join(hits) + "\n... (capped at 60 matches)"
        return "\n".join(hits) if hits else f"No matches for '{pattern}'."

    def tool_read_file(self, path: str, start: int = 1, end: int = 0) -> str:
        p = self.resolve(path)
        if not p.is_file():
            return f"No such file: {path}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start or 1))
        e = min(len(lines), int(end or len(lines)))
        if e - s + 1 > 300:
            e = s + 299
        body = "\n".join(f"{i}| {lines[i - 1]}" for i in range(s, e + 1))
        more = f" (showing {s}-{e} of {len(lines)}; call read_file with start={e + 1} for more)" if e < len(lines) else f" ({len(lines)} lines total)"
        return f"{self.rel(p)}{more}\n{body}"

    def tool_edit_file(self, path: str, old: str, new: str, replace_all: bool = False) -> str:
        if not old:
            return "Refused: 'old' is empty."
        if old == new:
            return "No change: 'old' and 'new' are identical."
        p = self.resolve(path)
        if not p.is_file():
            return f"No such file: {path}"
        src = p.read_text(encoding="utf-8", errors="replace")
        # Normalize CRLF only for matching while preserving file line endings
        crlf = "\r\n" in src
        src_lf = src.replace("\r\n", "\n")
        old_lf = old.replace("\r\n", "\n")
        new_lf = new.replace("\r\n", "\n")

        count = src_lf.count(old_lf)
        matched_mode = "exact"
        if count == 1 or (count > 1 and replace_all):
            after_lf = src_lf.replace(old_lf, new_lf) if replace_all else src_lf.replace(old_lf, new_lf, 1)
        elif count > 1:
            return f"Ambiguous: 'old' occurs {count} times in {self.rel(p)}. Include 2-3 more surrounding lines to make it unique, or set replace_all=true."
        else:
            # Tolerant fallback: match stripped lines if unique (handles 1-2 space indentation drift from local models)
            src_lines = src_lf.split("\n")
            old_lines = old_lf.split("\n")
            if old_lines and old_lines[-1] == "":
                old_lines = old_lines[:-1]
            old_stripped = [l.strip() for l in old_lines]
            hits = []
            m = len(old_stripped)
            if m > 0:
                for i in range(0, len(src_lines) - m + 1):
                    if [l.strip() for l in src_lines[i : i + m]] == old_stripped:
                        hits.append(i)
            if len(hits) == 1:
                idx = hits[0]
                # Preserve base indentation delta of the first non-empty line
                orig_indent = len(src_lines[idx]) - len(src_lines[idx].lstrip(" \t"))
                old_indent = len(old_lines[0]) - len(old_lines[0].lstrip(" \t"))
                delta = orig_indent - old_indent
                new_lines = new_lf.split("\n")
                if new_lines and new_lines[-1] == "" and old_lf.endswith("\n"):
                    new_lines = new_lines[:-1]
                if delta > 0:
                    pad = " " * delta
                    new_lines = [(pad + l) if l.strip() else l for l in new_lines]
                elif delta < 0:
                    strip_n = -delta
                    new_lines = [l[min(strip_n, len(l) - len(l.lstrip(" "))):] if l.strip() else l for l in new_lines]
                src_lines[idx : idx + m] = new_lines
                after_lf = "\n".join(src_lines)
                matched_mode = "indent-normalized"
                count = 1
            else:
                first = next((l.strip() for l in old_lines if l.strip()), "")
                best = max(range(len(src_lines)), key=lambda i: difflib.SequenceMatcher(None, src_lines[i].strip(), first).ratio()) if src_lines else 0
                a, b = max(0, best - 3), min(len(src_lines), best + max(6, len(old_lines) + 4))
                snippet = "\n".join(f"{i + 1}| {src_lines[i]}" for i in range(a, b))
                return f"Not found in {self.rel(p)}: 'old' did not match. Closest lines ({a + 1}-{b}):\n{snippet}"

        self._record_before_touch(p)
        p.write_text(after_lf.replace("\n", "\r\n") if crlf else after_lf, encoding="utf-8")
        syn = self.syntax_check(p)
        msg = f"Edited {self.rel(p)} ({count} replacement(s), {matched_mode})."
        if syn:
            msg += f"\nWARNING: {syn}. Fix this immediately!"
        return msg

    def tool_write_file(self, path: str, content: str) -> str:
        p = self.resolve(path)
        data = str(content)
        if p.is_file() and p.stat().st_size > 8000 and len(data.encode("utf-8")) < p.stat().st_size * 0.8:
            return f"Refused: {self.rel(p)} is large ({p.stat().st_size} bytes) and rewriting it would drop code. Use edit_file instead."
        self._record_before_touch(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data, encoding="utf-8")
        syn = self.syntax_check(p)
        msg = f"Wrote {self.rel(p)} ({len(data.splitlines())} lines)."
        if syn:
            msg += f"\nWARNING: {syn}. Fix this immediately!"
        return msg

    def tool_delete_file(self, path: str) -> str:
        p = self.resolve(path)
        if not p.is_file():
            return f"No such file: {path}"
        self._record_before_touch(p)
        p.unlink()
        return f"Deleted {self.rel(p)}."

    def tool_run_command(self, command: str, cwd: str = ".", timeout: int = 60, trusted: bool = False) -> tuple[int, str]:
        cmd = (command or "").strip()
        if not cmd:
            return 1, "Refused: empty command."
        if not trusted:
            verdict = safety_policy.classify_command(cmd)
            if verdict["tier"] == "deny":
                return 1, f"Blocked by safety policy ({verdict['reason']}). Stay within project files and standard test/lint commands."
            if self.policy == "strict":
                if cmd != self.trusted_verify_cmd and verdict["tier"] != "safe":
                    return 1, f"Blocked by strict policy ({verdict['reason']}). Only safe read/test commands or the configured verify command are permitted."
            elif self.policy == "safe":
                if cmd != self.trusted_verify_cmd and verdict["tier"] != "safe":
                    return 1, f"Blocked by Safe Auto-Code policy ({verdict['reason']}). Use edit_file/write_file for file changes and standard test/lint/git-status commands."
        workdir = self.resolve(cwd)
        if not workdir.is_dir():
            return 1, f"Refused: {cwd} is not a directory."
        # PowerShell 5.1 requires `&` before a quoted executable path (e.g. `"C:\...\python.exe" -m ...`)
        if cmd.startswith('"') and not cmd.startswith('"&'):
            cmd = "& " + cmd
        # Ensure `python` / `pytest` resolve cleanly to the active Python environment
        env = dict(os.environ)
        py_dir = str(Path(sys.executable).resolve().parent)
        env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", cmd],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                creationflags=0x08000000,
            )
            out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
            out = out.strip()
            if len(out) > 10000:
                out = out[:4500] + f"\n... [truncated {len(out) - 9000} chars] ...\n" + out[-4500:]
            return proc.returncode, (out or "(no output)")
        except subprocess.TimeoutExpired:
            return 124, f"Command timed out after {timeout}s."
        except Exception as e:
            return 1, f"Command error: {type(e).__name__}: {e}"

    def execute_tool(self, name: str, args: dict) -> str:
        try:
            if name == "repo_map":
                return self.tool_repo_map(args.get("path", "."), int(args.get("max_files") or 80))
            if name == "grep_search":
                return self.tool_grep_search(str(args.get("pattern") or ""), str(args.get("path") or "."), str(args.get("glob") or ""))
            if name == "read_file":
                return self.tool_read_file(str(args.get("path") or ""), int(args.get("start") or 1), int(args.get("end") or 0))
            if name == "edit_file":
                return self.tool_edit_file(str(args.get("path") or ""), str(args.get("old") or ""), str(args.get("new") or ""), bool(args.get("replace_all")))
            if name == "write_file":
                return self.tool_write_file(str(args.get("path") or ""), str(args.get("content") or ""))
            if name == "delete_file":
                return self.tool_delete_file(str(args.get("path") or ""))
            if name == "git_diff":
                return self.diff_all(str(args.get("path") or ""))
            if name == "revert_file":
                return self.revert_one(str(args.get("path") or ""))
            if name == "run_command":
                rc, out = self.tool_run_command(str(args.get("command") or ""), str(args.get("cwd") or "."))
                return f"exit_code={rc}\n{out}"
            return f"Unknown tool '{name}'. Available: {', '.join(t['function']['name'] for t in CODER_TOOLS)}."
        except ValueError as e:
            return f"Refused: {e}"
        except Exception as e:
            return f"Tool error ({name}): {type(e).__name__}: {e}"


# ---------- LLM Client (Talks to LM-Runner Unified Proxy :8089/v1) ----------

@dataclass
class RunStats:
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    repairs: int = 0
    milestones_passed: int = 0
    milestones_total: int = 0
    rollbacks: int = 0

    @property
    def cache_hit_pct(self) -> float:
        return round(100.0 * self.cached_tokens / self.prompt_tokens, 1) if self.prompt_tokens else 0.0

    def to_dict(self) -> dict:
        return {
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_pct": self.cache_hit_pct,
            "completion_tokens": self.completion_tokens,
            "elapsed_s": round(self.elapsed_s, 2),
            "milestones_passed": self.milestones_passed,
            "milestones_total": self.milestones_total,
            "rollbacks": self.rollbacks,
        }


class LMCoder:
    def __init__(
        self,
        project_dir: Path,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = DEFAULT_API_KEY,
        model: str = DEFAULT_MODEL,
        verify_cmd: str = "",
        policy: str = "safe",
        max_rounds: int = 18,
        max_fix_attempts: int = 3,
        emit: Callable[[dict], None] | None = None,
        stop_check: Callable[[], bool] | None = None,
    ):
        self.sb = ProjectSandbox(project_dir, policy=policy, trusted_verify_cmd=verify_cmd)
        self.policy = self.sb.policy
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.verify_cmd = verify_cmd.strip()
        self.max_rounds = max_rounds
        self.max_fix_attempts = max_fix_attempts
        self.emit = emit or (lambda ev: None)
        self.stop_check = stop_check or (lambda: False)
        self.session_id = hashlib.sha256(str(self.sb.root).encode()).hexdigest()[:12]
        self.stats = RunStats()

    def _log(self, ev_type: str, **kw) -> None:
        ev = {"type": ev_type, "at": round(time.time(), 2), **kw}
        self.emit(ev)

    def _chat(self, messages: list[dict], tools: list[dict] | None = None, think: bool = False,
              temperature: float = 0.2, max_tokens: int = 8192, effort: str = "low") -> dict:
        if self.stop_check():
            raise KeyboardInterrupt("Stopped by user")
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }
        if think:
            body["reasoning_effort"] = effort
        if tools:
            body["tools"] = tools

        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=raw,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "X-Session-Id": self.session_id,
            },
        )
        last_err = ""
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    j = json.loads(r.read().decode("utf-8", errors="replace"))
                    self.stats.turns += 1
                    u = j.get("usage") or {}
                    self.stats.prompt_tokens += int(u.get("prompt_tokens") or 0)
                    self.stats.completion_tokens += int(u.get("completion_tokens") or 0)
                    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or u.get("cached_tokens") or 0
                    self.stats.cached_tokens += int(cached)
                    return j["choices"][0]
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
                last_err = f"HTTP {e.code}: {err_body}"
                if e.code == 400 and "parse tool" in err_body.lower() and attempt < 2:
                    messages.append({"role": "user", "content": "Your last tool call had invalid JSON. Send a smaller, valid tool call."})
                    body["messages"] = messages
                    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    req = urllib.request.Request(self.base_url + "/chat/completions", data=raw, headers=req.headers)
                    continue
                time.sleep(2)
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2)
        raise RuntimeError(f"LLM request failed: {last_err}")

    def _parse_json_block(self, text: str) -> dict | None:
        m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text or "")
        raw = m.group(1) if m else (text or "").strip()
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def plan_task(self, task: str) -> list[dict]:
        """Use Qwen4 with thinking ON to create a focused 1-4 milestone plan from the live repo map."""
        rmap = self.sb.tool_repo_map(".", 80)
        self._log("phase", phase="planning", text="Inspecting repository and building milestone plan…")
        msgs = [
            {"role": "system", "content": PLANNER_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Project repository map:\n{rmap}\n\n"
                    f"Default verification command: {self.verify_cmd or '(auto-detect / syntax check)'}\n\n"
                    f"Task:\n{task}"
                ),
            },
        ]
        ch = self._chat(msgs, tools=None, think=False, temperature=0.15, max_tokens=1500)
        content = (ch.get("message") or {}).get("content") or ""
        plan = self._parse_json_block(content)
        milestones = (plan or {}).get("milestones") if isinstance(plan, dict) else None
        if not isinstance(milestones, list) or not milestones:
            milestones = [{"title": task[:64], "instructions": task, "verify_cmd": self.verify_cmd}]
        cleaned = []
        for ms in milestones[:4]:
            if not isinstance(ms, dict):
                continue
            cleaned.append({
                "title": str(ms.get("title") or "Implement changes")[:100],
                "instructions": str(ms.get("instructions") or task),
                "verify_cmd": str(ms.get("verify_cmd") or self.verify_cmd).strip(),
            })
        self._log("plan", summary=(plan or {}).get("summary", task[:100]), milestones=cleaned)
        return cleaned

    def _verify(self, cmd: str) -> tuple[bool, str]:
        """Independent verification: syntax checks on all edited files + verify_cmd exit code."""
        syn_errs = self.sb.syntax_check_modified()
        if syn_errs:
            return False, "Static syntax check failed:\n" + "\n".join(syn_errs)
        vcmd = (cmd or self.verify_cmd).strip()
        if not vcmd:
            return True, "Static syntax checks passed (no test command configured)."
        rc, out = self.sb.tool_run_command(vcmd, ".", timeout=90, trusted=True)
        return (rc == 0), f"verify `{vcmd}` -> exit_code={rc}\n{out}"

    def execute_milestone(self, idx: int, total: int, ms: dict, task_context: str) -> dict:
        """Run one milestone with checkpointing, tool loop, independent verification, and rollback guard."""
        self.sb.begin_checkpoint()
        title = ms["title"]
        vcmd = ms.get("verify_cmd") or self.verify_cmd
        self._log("milestone_start", index=idx, total=total, title=title, verify_cmd=vcmd)

        rmap = self.sb.tool_repo_map(".", 80)
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Overall task: {task_context}\n"
                    f"Current milestone ({idx + 1}/{total}): {title}\n"
                    f"Instructions:\n{ms['instructions']}\n\n"
                    f"Verification command to satisfy: {vcmd or '(all modified files must pass syntax check)'}\n\n"
                    f"Current repo map:\n{rmap}"
                ),
            },
        ]

        seen_calls: dict[str, int] = {}
        think_turns = 0      # One-shot adaptive thinking counter (escalates for 1 diagnostic turn after a real failure)
        fix_attempts = 0
        noop_nudged = False
        final_summary = ""
        passed = False
        last_verify = ""

        for rnd in range(self.max_rounds):
            if self.stop_check():
                raise KeyboardInterrupt("Stopped by user")

            # Keep KV prefix intact; only trim very old large tool outputs if conversation grows huge
            tool_positions = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
            if len(tool_positions) > 10:
                for ti in tool_positions[:-6]:
                    c = messages[ti].get("content", "")
                    if len(c) > 2200:
                        messages[ti]["content"] = c[:400] + "\n[... older tool output trimmed to save context ...]"

            last_round = rnd == self.max_rounds - 1
            use_think = think_turns > 0
            if think_turns > 0:
                think_turns -= 1
            ch = self._chat(
                messages,
                tools=None if last_round else CODER_TOOLS,
                think=use_think,
                temperature=0.2,
                max_tokens=3072 if use_think else 8192,
                effort="low",
            )
            msg = ch.get("message") or {}
            tcs = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()

            if not tcs:
                # Zero-Edit Guard: prevent silently passing on pre-existing tests when the model made no edits yet.
                if not self.sb.modified_files and not noop_nudged and "NO_CHANGES_NEEDED" not in content:
                    noop_nudged = True
                    messages.append({"role": "assistant", "content": content or "Done."})
                    messages.append({
                        "role": "user",
                        "content": (
                            "You have not modified or created any files yet for this milestone. "
                            "Apply the required changes with `edit_file` or `write_file` and run verification "
                            "(or explicitly reply NO_CHANGES_NEEDED if everything requested already exists)."
                        ),
                    })
                    continue
                # Model thinks it is done -> run INDEPENDENT verification right now!
                final_summary = content
                ok, vout = self._verify(vcmd)
                last_verify = vout
                self._log("verify", index=idx, ok=ok, output=vout[:1200])
                if ok:
                    passed = True
                    break
                # Verification failed -> escalate thinking for 1 diagnostic turn and feed exact traceback back!
                fix_attempts += 1
                think_turns = 1
                if fix_attempts > self.max_fix_attempts:
                    break
                messages.append({"role": "assistant", "content": content or "Done."})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Independent verification FAILED (attempt {fix_attempts}/{self.max_fix_attempts}):\n"
                        f"{vout}\n\n"
                        "Inspect the failure carefully (read relevant lines or git_diff), fix the root cause, "
                        "re-run the test command to confirm exit_code=0, and then summarize."
                    ),
                })
                continue

            # Append assistant tool_calls turn
            messages.append({
                "role": "assistant",
                "content": content or None,
                "tool_calls": tcs,
            })

            mutated_this_round = False
            for tc in tcs:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    args = {}
                self.stats.tool_calls += 1
                ckey = tname + ":" + json.dumps(args, sort_keys=True)
                seen_calls[ckey] = seen_calls.get(ckey, 0) + 1
                if seen_calls[ckey] > 2:
                    res = "Skipped: you already ran this exact tool call twice without changing files. Try a different approach or run git_diff."
                    bad = True
                else:
                    res = self.sb.execute_tool(tname, args)
                    bad = res.startswith(("Not found", "Refused", "Tool error", "Unknown tool", "Ambiguous")) or "WARNING:" in res or (res.startswith("exit_code=") and not res.startswith("exit_code=0"))
                    if not bad and tname in ("edit_file", "write_file", "delete_file", "revert_file"):
                        mutated_this_round = True
                if bad:
                    self.stats.tool_errors += 1
                    if tname == "run_command":
                        think_turns = 1      # Escalate 1 diagnostic thinking turn only on failing tests/commands
                self._log("tool", index=idx, round=rnd + 1, name=tname, args=args, bad=bad, preview=res[:280])
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{rnd}_{self.stats.tool_calls}",
                    "content": res,
                })
            if mutated_this_round:
                # Files changed -> allow re-reading and re-testing the updated files!
                seen_calls.clear()

        if not passed:
            # Final verification check in case max_rounds hit right after a good edit
            ok, vout = self._verify(vcmd)
            last_verify = vout
            if ok:
                passed = True

        diff_txt = self.sb.diff_all(max_lines=120)
        if not passed:
            reverted = self.sb.rollback_checkpoint()
            self.stats.rollbacks += 1
            self._log("milestone_failed", index=idx, title=title, reverted=reverted, verify=last_verify[:800])
            return {"ok": False, "title": title, "summary": final_summary, "verify": last_verify, "reverted": reverted}

        self.stats.milestones_passed += 1
        self._log("milestone_done", index=idx, title=title, files=sorted(self.sb.modified_files), diff=diff_txt[:1200])
        return {
            "ok": True,
            "title": title,
            "summary": final_summary,
            "files": sorted(self.sb.modified_files),
            "verify": last_verify,
            "diff": diff_txt,
        }

    def run_task(self, task: str, skip_plan: bool = False) -> dict:
        t0 = time.time()
        self.sb.state_dir.mkdir(parents=True, exist_ok=True)
        milestones = [{"title": task[:80], "instructions": task, "verify_cmd": self.verify_cmd}] if skip_plan else self.plan_task(task)
        self.stats.milestones_total += len(milestones)
        results = []
        all_ok = True
        for i, ms in enumerate(milestones):
            res = self.execute_milestone(i, len(milestones), ms, task)
            results.append(res)
            self.stats.elapsed_s = time.time() - t0
            self._save_state(task, milestones, results)
            if not res["ok"]:
                all_ok = False
                break
        self.stats.elapsed_s = time.time() - t0
        self._append_journal(task, all_ok, results)
        out = {"ok": all_ok, "task": task, "results": results, "stats": self.stats.to_dict()}
        self._log("done", **out)
        return out

    def _save_state(self, task: str, milestones: list[dict], results: list[dict]) -> None:
        state = {
            "task": task,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "milestones": milestones,
            "completed": len(results),
            "stats": self.stats.to_dict(),
        }
        (self.sb.state_dir / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    def _append_journal(self, task: str, ok: bool, results: list[dict]) -> None:
        jfile = self.sb.state_dir / "journal.md"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        files = sorted({f for r in results for f in (r.get("files") or [])})
        entry = (
            f"## [{stamp}] {'PASS' if ok else 'FAIL'} — {task[:120]}\n"
            f"- Milestones: {sum(1 for r in results if r['ok'])}/{len(results)} passed · "
            f"Turns: {self.stats.turns} · Tools: {self.stats.tool_calls} (errs: {self.stats.tool_errors}) · "
            f"KV Cache: {self.stats.cache_hit_pct}% · Time: {self.stats.elapsed_s:.1f}s\n"
            f"- Files touched: {', '.join(files) if files else '(none)'}\n\n"
        )
        with jfile.open("a", encoding="utf-8") as fh:
            fh.write(entry)

    def run_backlog(self, backlog_path: Path) -> dict:
        """Continuously execute every unchecked `- [ ] ...` task in backlog.md, marking `- [x]` on verified pass."""
        if not backlog_path.is_file():
            raise FileNotFoundError(f"Backlog file not found: {backlog_path}")
        outcomes = []
        t0 = time.time()
        while not self.stop_check():
            lines = backlog_path.read_text(encoding="utf-8").splitlines()
            idx = next((i for i, l in enumerate(lines) if re.match(r"^\s*-\s*\[\s\]\s+(.+)", l)), None)
            if idx is None:
                break
            m = re.match(r"^(\s*-\s*)\[\s\](\s+)(.+)$", lines[idx])
            task_text = m.group(3).strip()
            self._log("backlog_item", index=len(outcomes) + 1, task=task_text)
            res = self.run_task(task_text, skip_plan=False)
            outcomes.append(res)
            mark = "x" if res["ok"] else "!"
            lines[idx] = f"{m.group(1)}[{mark}]{m.group(2)}{task_text}"
            backlog_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            if not res["ok"]:
                # Mark as [!] (blocked) and continue or stop? Continue to next independent item while preserving clean repo!
                continue
        self.stats.elapsed_s = time.time() - t0
        return {"ok": all(o["ok"] for o in outcomes) and bool(outcomes), "items": len(outcomes), "passed": sum(1 for o in outcomes if o["ok"]), "outcomes": outcomes, "stats": self.stats.to_dict()}


def _cli_emit(ev: dict) -> None:
    t = ev.get("type")
    if t == "phase":
        print(f"[phase] {ev.get('text')}", flush=True)
    elif t == "plan":
        print(f"[plan] {ev.get('summary')} ({len(ev.get('milestones') or [])} milestone(s))", flush=True)
        for i, m in enumerate(ev.get("milestones") or [], 1):
            print(f"   {i}. {m['title']}", flush=True)
    elif t == "milestone_start":
        print(f"\n=== Milestone {ev['index'] + 1}/{ev['total']}: {ev['title']} ===", flush=True)
    elif t == "tool":
        flag = " [ERR]" if ev.get("bad") else ""
        print(f"  [{ev['round']}] {ev['name']}{flag}: {str(ev.get('preview') or '').splitlines()[0][:120]}", flush=True)
    elif t == "verify":
        print(f"  [verify] {'PASS' if ev['ok'] else 'FAIL'}: {str(ev.get('output') or '').splitlines()[0][:120]}", flush=True)
    elif t == "milestone_failed":
        print(f"  [ROLLBACK] {ev['title']} -> {', '.join(ev.get('reverted') or [])}", flush=True)
    elif t == "done":
        st = ev.get("stats") or {}
        print(f"\n>>> {'PASS' if ev['ok'] else 'FAIL'} | turns={st.get('turns')} tools={st.get('tool_calls')} errs={st.get('tool_errors')} KV={st.get('cache_hit_pct')}% time={st.get('elapsed_s')}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="LM-Coder: Autonomous local coding engine powered by LM-Runner + Qwen4")
    ap.add_argument("--dir", required=True, help="Project directory to work inside")
    ap.add_argument("--task", help="Single coding task to execute autonomously")
    ap.add_argument("--backlog", help="Markdown file with `- [ ]` tasks to execute continuously")
    ap.add_argument("--verify", default="", help="Verification command (e.g. 'python -m unittest discover' or 'pytest -q')")
    ap.add_argument("--policy", choices=["safe", "strict", "unrestricted"], default="safe", help="Command safety policy (default: safe)")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL (default: http://127.0.0.1:8089/v1)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model ID or alias (default: auto)")
    ap.add_argument("--max-rounds", type=int, default=18, help="Max tool rounds per milestone")
    ap.add_argument("--no-plan", action="store_true", help="Skip separate planning pass for quick single-step tasks")
    args = ap.parse_args()

    coder = LMCoder(
        Path(args.dir),
        base_url=args.base_url,
        model=args.model,
        verify_cmd=args.verify,
        policy=args.policy,
        max_rounds=args.max_rounds,
        emit=_cli_emit,
    )
    if args.backlog:
        res = coder.run_backlog(Path(args.backlog))
        return 0 if res["ok"] else 1
    if not args.task:
        ap.error("Provide --task or --backlog")
    res = coder.run_task(args.task, skip_plan=args.no_plan)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

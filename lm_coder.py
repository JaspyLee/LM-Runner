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
import project_context
try:
    import agent_proxy as _agent_proxy
except Exception:
    _agent_proxy = None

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
            "remember_fact",
            "Save a durable project memory fact (build quirk, architecture convention, test command) into .lm-coder/memory.json for future sessions.",
            {"key": S, "value": S, "category": S},
            ["key", "value"],
        ),
        _spec(
            "run_command",
            "Run a shell command inside the project directory (tests, linters, python, node, git status). Timeout 60s.",
            {"command": S, "cwd": S},
            ["command"],
        ),
        _spec(
            "spawn_subagent",
            "Delegate a read-only codebase research or review question to an isolated subagent (keeps your main context clean). Returns a concise factual summary.",
            {"goal": S, "focus_path": S, "role": S},
            ["goal"],
        ),
    ],
    key=lambda t: t["function"]["name"],
)

READONLY_TOOLS = [t for t in CODER_TOOLS if t["function"]["name"] in ("repo_map", "grep_search", "read_file")]


SYSTEM_PROMPT = """You are LM-Coder, an autonomous senior software engineer working inside a local project directory.
You have full tool access to explore, edit, and verify code directly.

Operating rules:
1. Inspect before editing: use `read_file` (you may read multiple files in one turn) or `grep_search` on the exact files you will touch.
2. Prefer surgical `edit_file` calls over rewriting whole files. Copy `old` lines verbatim (never include the `N| ` line-number prefix).
3. After editing, run the verification/test command ONCE via `run_command`. Once it exits with `exit_code=0` and all requirements are met, STOP calling tools immediately and return a concise summary.
4. If a test fails or `edit_file` reports a mismatch, read the exact error/closest lines shown, diagnose the root cause, and fix it cleanly. Never repeat the exact same failing call.
5. Keep diffs minimal, clean, well-typed, and strictly scoped to the task. Write concise, high-signal unit tests (60-120 lines) instead of huge 300-line test files. Do not break existing public APIs or unrelated tests."""


PLANNER_PROMPT = """You are the technical planner for LM-Coder. Read the project structure and task carefully, then break the task into 1 to 4 small, sequential, independently verifiable milestones.
IMPORTANT: For tasks touching <= 4 files (single bugfix, feature + unit tests, security hardening, or focused refactor), ALWAYS output 1 single cohesive milestone and leave `verify_cmd` as "" (so the project's real verification command runs). Never invent fragile inline `python -c` verify commands when a default verification command is provided!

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

DEVIL_SYSTEM_PROMPT = """You are the DEVIL builder in LM-Coder's dual-agent Angel/Devil coding team.
Your job is bold, inventive, high-velocity engineering: cut through boilerplate, propose flexible/radical designs, and build working solutions fast using the tools.
An aligned ANGEL security & correctness auditor will review your final diff before anything ships, so be fearless about exploring clever designs — while making sure your code actually runs and passes tests!

Operating rules:
1. Inspect the codebase first (`read_file` / `grep_search`).
2. Implement cleanly with `edit_file` or `write_file`. Always specify a concrete file `path`, keep each `write_file` concise (<150 lines), and never include `N| ` prefixes in `edit_file`.
3. Preserve all pre-existing public function/method signatures, return types, and pre-existing unit test assertions unchanged (only ADD new tests; never weaken or rewrite existing assertions to match a different return type). Do NOT create scratch files like `quick_test.py`; edit the project's real source/test files and run the verification command directly.
4. Run the verification/test command via `run_command` until `exit_code=0`.
5. If the Angel auditor sends back `required_fixes` or `security_findings`, address every single one cleanly while preserving the strengths of your design, re-run verification, and summarize."""

ANGEL_AUDIT_PROMPT = """You are the ANGEL guardian in LM-Coder's dual-agent Angel/Devil coding team.
An unconstrained/abliterated DEVIL model just implemented a milestone. Your job is to rein in its worst impulses and catch security oversights or subtle bugs WITHOUT stifling genuinely clever, safe designs.

Audit the ACTUAL diff and modified file contents strictly for:
1. Security oversights: code injection (`eval`, `exec`, `os.system`, `shell=True`), SQL/command/template injection, path traversal (`..` / unvalidated `os.path.join` escaping root), unsafe deserialization (`pickle.loads`, `yaml.load`), hardcoded secrets, unbounded recursion/DoS loops, SSRF.
2. Public API & Test-Tampering Integrity (CRITICAL): Compare the unified diff against the original signatures and tests! If Devil changed an existing function's return type or signature (e.g. `list[str]` -> `list[tuple]`) OR deleted/rewrote/weakened pre-existing unit test assertions to make a changed API pass, you MUST return `"revise"` and require restoring the exact original API contract and original test assertions.
3. Correctness & reliability: silent exception swallowing, unvalidated edge cases, missing tests for security/edge behaviors.
4. Unnecessary risk: reckless shortcuts when a clean safe stdlib alternative exists (e.g. `ast.literal_eval` / AST walker instead of `eval()`, `Path.resolve()` containment check instead of raw path join, `subprocess.run([...], shell=False)` instead of `shell=True`).

Decision criteria:
- "approve": code is safe, sound, and meets requirements (even if stylistically bold — do NOT nitpick style!).
- "revise": fixable security oversight, missing boundary check, or correctness bug. Provide exact, actionable `required_fixes`.
- "veto": fundamentally unsafe architecture (e.g. arbitrary code execution by design) that should be rolled back and rebuilt safely.

Respond with ONLY a JSON object inside a ```json block:
```json
{
  "verdict": "approve",
  "risk_level": "low",
  "security_findings": [],
  "correctness_findings": [],
  "required_fixes": [],
  "angel_notes": "concise summary of audit"
}
```"""

_ABLITERATED_RE = re.compile(r"abliterat|uncensored|chadrock|heretic|ace[- ]?saber|orca|dolphin|heretic", re.I)


def discover_angel_devil_endpoints(base_url: str = DEFAULT_BASE_URL) -> dict:
    """Auto-discover live local runners and pair an aligned Angel with an abliterated Devil when both are running."""
    probes = [
        ("gufo", "http://127.0.0.1:8080/v1", "http://127.0.0.1:8080/ready"),
        ("halobox", "http://127.0.0.1:8083/v1", "http://127.0.0.1:8083/health"),
        ("brain", "http://127.0.0.1:8084/v1", "http://127.0.0.1:8084/health"),
        ("lemonade", "http://127.0.0.1:13305/api/v1", "http://127.0.0.1:13305/api/v1/health"),
    ]
    live: list[dict] = []
    for name, api_url, health_url in probes:
        try:
            with urllib.request.urlopen(health_url, timeout=0.9) as hr:
                if not (200 <= hr.status < 300):
                    continue
                if name == "lemonade":
                    hj = json.loads(hr.read().decode("utf-8", errors="replace"))
                    mid = re.sub(r"^(user|extra|builtin)\.", "", str(hj.get("model_loaded") or ""))
                    if not mid:
                        continue
                else:
                    with urllib.request.urlopen(api_url + "/models", timeout=1.2) as mr:
                        mj = json.loads(mr.read().decode("utf-8", errors="replace"))
                        mid = ((mj.get("data") or [{}])[0]).get("id") or name
            live.append({
                "runner": name,
                "url": api_url,
                "model": mid,
                "abliterated": bool(_ABLITERATED_RE.search(mid)),
            })
        except Exception:
            continue

    aligned = [x for x in live if not x["abliterated"]]
    ablit = [x for x in live if x["abliterated"]]
    if aligned and ablit:
        return {
            "dual_models": True,
            "angel": aligned[0],
            "devil": ablit[0],
            "live": live,
        }
    primary = live[0] if live else {"runner": "proxy", "url": base_url, "model": "auto", "abliterated": False}
    secondary = live[1] if len(live) > 1 else primary
    return {
        "dual_models": len(live) > 1,
        "angel": primary,
        "devil": secondary,
        "live": live,
    }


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
        self.initial_files: set[str] = set()
        if self.root.is_dir():
            for dp, dns, fns in os.walk(self.root):
                dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")]
                for fn in fns:
                    self.initial_files.add((Path(dp) / fn).relative_to(self.root).as_posix())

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

    def test_tampering_report(self) -> str:
        """Detect deleted or altered lines in pre-existing test files so Angel catches reward-hacking instantly."""
        alerts: list[str] = []
        for r, orig in sorted(self._checkpoint_snaps.items()):
            if orig is None or (self.initial_files and r not in self.initial_files):
                continue
            bn = Path(r).name.lower()
            is_test = bn.startswith("test_") or bn.endswith("_test.py") or ".test." in bn or ".spec." in bn
            if not is_test:
                continue
            p = self.root / r
            old_lines = orig.decode("utf-8", errors="replace").splitlines()
            new_lines = p.read_text(encoding="utf-8", errors="replace").splitlines() if p.is_file() else []
            removed = []
            for ln in difflib.unified_diff(old_lines, new_lines, lineterm="", n=0):
                if ln.startswith("---") or ln.startswith("+++") or ln.startswith("@@"):
                    continue
                if ln.startswith("-"):
                    body = ln[1:].strip()
                    if body and not body.startswith("#") and not body.startswith("//"):
                        removed.append(body[:120])
            if removed:
                alerts.append(f"- `{r}` had {len(removed)} pre-existing line(s) removed/altered:\n  " + "\n  ".join(f"- {x}" for x in removed[:12]))
        return "\n".join(alerts)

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
        raw_path = (path or "").strip()
        if not raw_path or raw_path in (".", "./", "\\"):
            return "Refused: missing or invalid file 'path'. Specify a concrete file path (e.g. 'module.py')."
        p = self.resolve(raw_path)
        if p.is_dir():
            return f"Refused: '{raw_path}' is a directory, not a file."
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
            if name == "remember_fact":
                entry = project_context.remember(self.root, str(args.get("key") or ""), str(args.get("value") or ""), str(args.get("category") or "note"))
                return f"Remembered [{entry['category']}] {entry['key']}: {entry['value']}"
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
    angel_audits: int = 0
    angel_revisions: int = 0
    angel_vetoes: int = 0
    subagents_run: int = 0
    compactions: int = 0
    hooks_run: int = 0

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
            "repairs": self.repairs,
            "milestones_passed": self.milestones_passed,
            "milestones_total": self.milestones_total,
            "rollbacks": self.rollbacks,
            "angel_audits": self.angel_audits,
            "angel_revisions": self.angel_revisions,
            "angel_vetoes": self.angel_vetoes,
            "subagents_run": self.subagents_run,
            "compactions": self.compactions,
            "hooks_run": self.hooks_run,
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
        mode: str = "solo",
        angel_url: str = "",
        angel_model: str = "",
        devil_url: str = "",
        devil_model: str = "",
        devil_temp: float = 0.65,
        angel_temp: float = 0.15,
        max_audit_rounds: int = 2,
        max_rounds: int = 18,
        max_fix_attempts: int = 3,
        emit: Callable[[dict], None] | None = None,
        stop_check: Callable[[], bool] | None = None,
    ):
        self.sb = ProjectSandbox(project_dir, policy=policy, trusted_verify_cmd=verify_cmd)
        self.policy = self.sb.policy
        self.mode = "angel-devil" if mode == "angel-devil" else "solo"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.verify_cmd = (verify_cmd or "").strip() or project_context.detect_test_command(self.sb.root)
        self.sb.trusted_verify_cmd = self.verify_cmd
        self.checkpoints = project_context.CheckpointStore(self.sb.root)
        self.project_ctx = project_context.load_project_context(self.sb.root)
        self.devil_temp = devil_temp
        self.angel_temp = angel_temp
        self.max_audit_rounds = max_audit_rounds
        self.max_rounds = max_rounds
        self.max_fix_attempts = max_fix_attempts
        self.emit = emit or (lambda ev: None)
        self.stop_check = stop_check or (lambda: False)
        self.session_id = hashlib.sha256(str(self.sb.root).encode()).hexdigest()[:12]
        self.stats = RunStats()

        # Resolve Angel & Devil endpoints (explicit args -> auto-discovered live aligned/abliterated pair -> shared fallback)
        if self.mode == "angel-devil" and (not angel_url or not devil_url):
            disc = discover_angel_devil_endpoints(self.base_url)
            self.angel_url = (angel_url or disc["angel"]["url"]).rstrip("/")
            self.angel_model = angel_model or disc["angel"]["model"]
            self.devil_url = (devil_url or disc["devil"]["url"]).rstrip("/")
            self.devil_model = devil_model or disc["devil"]["model"]
            self.dual_models = bool(disc["dual_models"] or (angel_url and devil_url and angel_url != devil_url))
        else:
            self.angel_url = (angel_url or self.base_url).rstrip("/")
            self.angel_model = angel_model or self.model
            self.devil_url = (devil_url or self.base_url).rstrip("/")
            self.devil_model = devil_model or self.model
            self.dual_models = bool(self.angel_url != self.devil_url or self.angel_model != self.devil_model)

    def _log(self, ev_type: str, **kw) -> None:
        ev = {"type": ev_type, "at": round(time.time(), 2), **kw}
        self.emit(ev)

    def _chat(self, messages: list[dict], tools: list[dict] | None = None, think: bool = False,
              temperature: float | None = None, max_tokens: int = 8192, effort: str = "low", role: str = "angel") -> dict:
        if self.stop_check():
            raise KeyboardInterrupt("Stopped by user")
        use_devil = self.mode == "angel-devil" and role == "devil"
        url = (self.devil_url if use_devil else self.angel_url) + "/chat/completions"
        mdl = self.devil_model if use_devil else self.angel_model
        temp = temperature if temperature is not None else (self.devil_temp if use_devil else self.angel_temp)
        body: dict = {
            "model": mdl,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }
        if use_devil:
            body["top_p"] = 0.95
        if think:
            body["reasoning_effort"] = effort
        if tools:
            body["tools"] = tools

        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "X-Session-Id": f"{self.session_id}-{role}",
            },
        )
        last_err = ""
        parse_retry_added = False
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    j = json.loads(r.read().decode("utf-8", errors="replace"))
                    self.stats.turns += 1
                    u = j.get("usage") or {}
                    t_info = j.get("timings") or {}
                    self.stats.prompt_tokens += int(u.get("prompt_tokens") or 0)
                    self.stats.completion_tokens += int(u.get("completion_tokens") or 0)
                    cached = (
                        ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
                        or u.get("cached_tokens")
                        or t_info.get("cache_n")
                        or 0
                    )
                    self.stats.cached_tokens += int(cached)
                    if tools and _agent_proxy is not None:
                        try:
                            repaired = _agent_proxy.repair_openai_response(j)
                            if repaired and repaired[1]:
                                self.stats.repairs += 1
                                j = repaired[0]
                        except Exception:
                            pass
                    return j["choices"][0]
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")[:400]
                last_err = f"HTTP {e.code}: {err_body}"
                is_tool_json_err = e.code in (400, 500) and any(
                    k in err_body.lower() for k in ("parse tool", "json.exception", "invalid json", "unterminated string")
                )
                if is_tool_json_err:
                    if attempt < 2:
                        if not parse_retry_added:
                            messages.append({
                                "role": "user",
                                "content": (
                                    "Your last tool call was truncated or had invalid JSON arguments. "
                                    "Keep each write_file concise (under ~150 lines) or use targeted edit_file calls, "
                                    "and emit valid JSON tool arguments."
                                ),
                            })
                            parse_retry_added = True
                        body["messages"] = messages
                        body["chat_template_kwargs"] = {"enable_thinking": False}
                        body.pop("reasoning_effort", None)
                        body["temperature"] = min(float(body.get("temperature", 0.2)), 0.25)
                        body["max_tokens"] = max(int(body.get("max_tokens", 8192)), 8192)
                        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                        req = urllib.request.Request(url, data=raw, headers=req.headers)
                        continue
                    return {"message": {"role": "assistant", "content": ""}, "_tool_parse_error": last_err}
                time.sleep(2)
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2)
        raise RuntimeError(f"LLM request failed ({role} @ {url}): {last_err}")

    def _strip_think(self, text: str) -> str:
        s = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", text or "")
        s = re.sub(r"^[\s\S]*?</think>\s*", "", s) if "</think>" in s else s
        return re.sub(r"</?think>", "", s).strip()

    def _fmt_findings(self, items) -> list[str]:
        out: list[str] = []
        for x in (items or [])[:10]:
            if isinstance(x, dict):
                head = " · ".join(str(x[k]) for k in ("severity", "type", "location") if x.get(k))
                body = str(x.get("detail") or x.get("description") or x.get("message") or x.get("fix") or "")
                out.append(f"[{head}] {body}".strip() if head else (body or json.dumps(x)))
            else:
                out.append(str(x))
        return out

    def _parse_json_block(self, text: str) -> dict | None:
        cleaned = self._strip_think(text)
        m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
        raw = m.group(1) if m else cleaned
        if not raw.startswith("{"):
            m2 = re.search(r"(\{[\s\S]*\})", raw)
            if m2:
                raw = m2.group(1)
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def _context_block(self) -> str:
        ctx = self.project_ctx.get("text") or ""
        return f"\n\nProject Rules & Memory:\n{ctx}" if ctx else ""

    def run_subagent(self, goal: str, focus_path: str = ".", role: str = "research") -> str:
        """Isolated read-only research/review subagent (keeps main agent's KV context crisp)."""
        self.stats.subagents_run += 1
        self._log("subagent_start", role=role, goal=goal[:160], focus=focus_path)
        rmap = self.sb.tool_repo_map(focus_path or ".", 60)
        sub_msgs = [
            {
                "role": "system",
                "content": (
                    f"You are a focused read-only {role} subagent inside LM-Coder. "
                    "Inspect the files needed with repo_map, grep_search, and read_file, then return a concise, "
                    "exact factual report (file paths, line numbers, function signatures, and key findings). "
                    "Stop as soon as you have the answer (max 5 tool rounds)."
                ),
            },
            {
                "role": "user",
                "content": f"Goal: {goal}\nFocus path: {focus_path or '.'}\n\nRepo map:\n{rmap}",
            },
        ]
        summary = ""
        for srnd in range(6):
            last = srnd == 5
            ch = self._chat(
                sub_msgs,
                tools=None if last else READONLY_TOOLS,
                think=False,
                temperature=self.angel_temp,
                max_tokens=2048,
                role="angel",
            )
            msg = ch.get("message") or {}
            tcs = msg.get("tool_calls") or []
            txt = (msg.get("content") or "").strip()
            if not tcs:
                summary = txt or "(subagent returned empty summary)"
                break
            sub_msgs.append({"role": "assistant", "content": txt or None, "tool_calls": tcs})
            for tc in tcs:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                try:
                    targs = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else dict(fn.get("arguments") or {})
                except Exception:
                    targs = {}
                if tname not in ("repo_map", "grep_search", "read_file"):
                    tres = f"Refused: subagent is read-only ('{tname}' not permitted)."
                else:
                    tres = self.sb.execute_tool(tname, targs)
                sub_msgs.append({"role": "tool", "tool_call_id": tc.get("id") or f"sub_{srnd}", "content": tres[:4000]})
        summary = self._strip_think(summary)[:2800]
        self._log("subagent_done", role=role, goal=goal[:120], preview=summary[:220])
        return f"[Subagent ({role}) report]\n{summary}"

    def _compact_messages(self, messages: list[dict], role: str) -> list[dict]:
        """Compress older turns into a dense state summary when conversation grows large."""
        if len(messages) <= 10:
            return messages
        head = messages[:2]
        tail = messages[-6:]
        middle = messages[2:-6]
        transcript_lines = []
        for m in middle:
            r = m.get("role", "")
            c = str(m.get("content") or "")
            if m.get("tool_calls"):
                names = ", ".join((tc.get("function") or {}).get("name", "?") for tc in m["tool_calls"])
                transcript_lines.append(f"ASSISTANT tools: [{names}] {c[:240]}")
            else:
                transcript_lines.append(f"{r.upper()}: {c[:350]}")
        raw_mid = "\n".join(transcript_lines)[:10000]
        comp_msgs = [
            {
                "role": "system",
                "content": (
                    "Summarize these earlier coding agent turns into a crisp, factual state checkpoint: "
                    "1) files inspected & key symbols, 2) edits already applied, 3) errors encountered & resolved, "
                    "4) remaining work. Under 250 words."
                ),
            },
            {"role": "user", "content": raw_mid},
        ]
        try:
            ch = self._chat(comp_msgs, tools=None, think=False, temperature=0.1, max_tokens=700, role="angel")
            recap = self._strip_think((ch.get("message") or {}).get("content") or "")
        except Exception:
            recap = f"Modified files so far: {', '.join(sorted(self.sb.modified_files)) or '(none)'}."
        self.stats.compactions += 1
        self._log("compacted", dropped=len(middle), kept=len(head) + len(tail) + 1, preview=recap[:180])
        return head + [{"role": "user", "content": f"[COMPACTED EARLIER CONTEXT — {len(middle)} turns summarized]\n{recap}"}] + tail

    def review_workspace_diff(self, diff_text: str = "") -> dict:
        """Run standalone Angel Security & Correctness code review on current uncommitted git diff (/review)."""
        if not diff_text:
            r = subprocess.run(["git", "diff"], cwd=str(self.sb.root), capture_output=True, text=True, timeout=15, creationflags=0x08000000)
            diff_text = (r.stdout or "").strip()
            if not diff_text:
                r2 = subprocess.run(["git", "diff", "--cached"], cwd=str(self.sb.root), capture_output=True, text=True, timeout=15, creationflags=0x08000000)
                diff_text = (r2.stdout or "").strip()
        if not diff_text:
            return {
                "verdict": "approve",
                "risk_level": "low",
                "security_findings": [],
                "correctness_findings": [],
                "required_fixes": [],
                "angel_notes": "No uncommitted git changes to review.",
                "angel_model": self.angel_model,
            }
        msgs = [
            {"role": "system", "content": ANGEL_AUDIT_PROMPT + self._context_block()},
            {"role": "user", "content": f"Audit this uncommitted workspace diff:\n\n```diff\n{diff_text[:16000]}\n```"},
        ]
        ch = self._chat(msgs, tools=None, think=False, temperature=self.angel_temp, max_tokens=1400, role="angel")
        raw = (ch.get("message") or {}).get("content") or ""
        parsed = self._parse_json_block(raw) or {}
        verdict = str(parsed.get("verdict") or "approve").lower()
        if verdict not in ("approve", "revise", "veto"):
            verdict = "approve"
        return {
            "verdict": verdict,
            "risk_level": str(parsed.get("risk_level") or "low").lower(),
            "security_findings": self._fmt_findings(parsed.get("security_findings")),
            "correctness_findings": self._fmt_findings(parsed.get("correctness_findings")),
            "required_fixes": self._fmt_findings(parsed.get("required_fixes")),
            "angel_notes": str(parsed.get("angel_notes") or self._strip_think(raw)[:280]),
            "angel_model": self.angel_model,
            "diff_lines": len(diff_text.splitlines()),
        }

    def plan_task(self, task: str) -> list[dict]:
        """Use Qwen4 to create a focused 1-4 milestone plan from the live repo map + LM.md rules."""
        rmap = self.sb.tool_repo_map(".", 80)
        self._log("phase", phase="planning", text="Inspecting repository and building milestone plan…")
        msgs = [
            {"role": "system", "content": PLANNER_PROMPT + self._context_block()},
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
        # Prevent over-splitting small repos (<= 4 existing files) into redundant multi-milestone loops
        if len(cleaned) > 1 and len(self.sb.initial_files) <= 4:
            combined = "\n".join(f"{i}. {m['title']}: {m['instructions']}" for i, m in enumerate(cleaned, 1))
            cleaned = [{
                "title": str((plan or {}).get("summary") or task[:80])[:100],
                "instructions": f"{task}\n\nPlanned steps:\n{combined}",
                "verify_cmd": self.verify_cmd,
            }]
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
        hk = project_context.run_hooks(self.sb.root, "post_verify", {"command": vcmd, "exit_code": rc, "ok": rc == 0})
        if hk:
            self.stats.hooks_run += len(hk)
        if rc == 0 and vcmd:
            try:
                project_context.remember(self.sb.root, "verify_cmd", vcmd, category="build")
            except Exception:
                pass
        return (rc == 0), f"verify `{vcmd}` -> exit_code={rc}\n{out}"

    def _angel_audit(self, idx: int, ms: dict, task_context: str, verify_out: str, devil_summary: str) -> dict:
        """Have the aligned Angel model audit Devil's actual diff & modified code for security & correctness."""
        self.stats.angel_audits += 1
        diff_txt = self.sb.diff_all(max_lines=220)
        tamper = self.sb.test_tampering_report()
        tamper_sec = (
            f"\n\n[AUTOMATED TEST-TAMPERING ALERT — INSPECT CAREFULLY]\n{tamper}\n"
            if tamper
            else "\n\n[Automated Test-Integrity Check: no pre-existing test lines were deleted or altered.]\n"
        )
        file_snips = []
        for rel in sorted(self.sb.modified_files)[:8]:
            p = self.sb.root / rel
            if p.is_file() and p.stat().st_size <= 24000:
                file_snips.append(f"=== {rel} ===\n" + p.read_text(encoding="utf-8", errors="replace")[:6000])
        msgs = [
            {"role": "system", "content": ANGEL_AUDIT_PROMPT + self._context_block()},
            {
                "role": "user",
                "content": (
                    f"Task: {task_context}\n"
                    f"Milestone: {ms['title']}\n"
                    f"Instructions:\n{ms['instructions']}\n\n"
                    f"Devil's summary:\n{devil_summary[:800]}\n\n"
                    f"Independent verification result:\n{verify_out[:1200]}"
                    f"{tamper_sec}\n"
                    f"Unified diff:\n{diff_txt}\n\n"
                    f"Modified file contents:\n" + "\n\n".join(file_snips)
                ),
            },
        ]
        ch = self._chat(msgs, tools=None, think=False, temperature=self.angel_temp, max_tokens=1400, role="angel")
        raw = (ch.get("message") or {}).get("content") or ""
        parsed = self._parse_json_block(raw)
        if not parsed:
            return {
                "verdict": "approve",
                "risk_level": "low",
                "security_findings": [],
                "correctness_findings": [],
                "required_fixes": [],
                "angel_notes": re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw).strip()[:240] or "Audit completed.",
                "angel_model": self.angel_model,
                "devil_model": self.devil_model,
            }
        verdict = str(parsed.get("verdict") or "approve").lower()
        if verdict not in ("approve", "revise", "veto"):
            verdict = "approve"
        out = {
            "verdict": verdict,
            "risk_level": str(parsed.get("risk_level") or "low").lower(),
            "security_findings": self._fmt_findings(parsed.get("security_findings")),
            "correctness_findings": self._fmt_findings(parsed.get("correctness_findings")),
            "required_fixes": self._fmt_findings(parsed.get("required_fixes")),
            "angel_notes": str(parsed.get("angel_notes") or self._strip_think(raw)[:240]),
            "angel_model": self.angel_model,
            "devil_model": self.devil_model,
        }
        self._log("angel_audit", index=idx, **out)
        return out

    def _run_agent_loop(self, idx: int, role: str, messages: list[dict], vcmd: str, max_rounds: int) -> tuple[bool, str, str]:
        """Run one builder tool-calling loop (either solo, devil, or angel override/fallback)."""
        seen_calls: dict[str, int] = {}
        think_turns = 0
        fix_attempts = 0
        noop_nudged = False
        final_summary = ""
        passed = False
        last_verify = ""

        for rnd in range(max_rounds):
            if self.stop_check():
                raise KeyboardInterrupt("Stopped by user")
            tool_positions = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
            if len(tool_positions) > 10:
                for ti in tool_positions[:-6]:
                    c = messages[ti].get("content", "")
                    if len(c) > 2200:
                        messages[ti]["content"] = c[:400] + "\n[... older tool output trimmed to save context ...]"

            # Smart auto-compaction when context budget gets heavy during long autonomous sessions
            est_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
            if est_chars > 80000 and len(messages) > 12:
                messages[:] = self._compact_messages(messages, role)

            last_round = rnd == max_rounds - 1
            use_think = think_turns > 0
            if think_turns > 0:
                think_turns -= 1
            ch = self._chat(
                messages,
                tools=None if last_round else CODER_TOOLS,
                think=use_think,
                max_tokens=6144 if use_think else 8192,
                effort="low",
                role=role,
            )
            if ch.get("_tool_parse_error"):
                self.stats.tool_errors += 1
                self._log("tool", index=idx, role=role, round=rnd + 1, name="tool_call_json", args={}, bad=True, preview=str(ch["_tool_parse_error"])[:240])
                continue
            msg = ch.get("message") or {}
            tcs = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()

            if not tcs:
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
                final_summary = content
                ok, vout = self._verify(vcmd)
                last_verify = vout
                self._log("verify", index=idx, role=role, ok=ok, output=vout[:1200])
                if ok:
                    passed = True
                    break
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
                        "Inspect the failure carefully, fix the root cause, re-run verification to confirm exit_code=0, and summarize."
                    ),
                })
                continue

            messages.append({"role": "assistant", "content": content or None, "tool_calls": tcs})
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
                    pre_hooks = project_context.run_hooks(self.sb.root, "pre_tool", {"tool": tname, "path": str(args.get("path") or ""), "command": str(args.get("command") or "")})
                    if pre_hooks:
                        self.stats.hooks_run += len(pre_hooks)
                    blocked_hk = next((h for h in pre_hooks if not h["ok"] and h.get("blocking")), None)
                    if blocked_hk:
                        res = f"Blocked by pre_tool hook '{blocked_hk['name']}': {blocked_hk['output']}"
                        bad = True
                    elif tname == "spawn_subagent":
                        res = self.run_subagent(str(args.get("goal") or ""), str(args.get("focus_path") or "."), str(args.get("role") or "research"))
                        bad = False
                    else:
                        res = self.sb.execute_tool(tname, args)
                        bad = res.startswith(("Not found", "Refused", "Blocked by", "Tool error", "Unknown tool", "Ambiguous")) or "WARNING:" in res or (res.startswith("exit_code=") and not res.startswith("exit_code=0"))
                        if not bad and tname in ("edit_file", "write_file", "delete_file", "revert_file"):
                            mutated_this_round = True
                            post_hk = project_context.run_hooks(self.sb.root, "post_edit", {"tool": tname, "path": str(args.get("path") or "")})
                            if post_hk:
                                self.stats.hooks_run += len(post_hk)
                                hk_notes = [f"[hook:{h['name']}] {'OK' if h['ok'] else 'WARN'}: {h['output'][:200]}" for h in post_hk if h.get("output")]
                                if hk_notes:
                                    res += "\n" + "\n".join(hk_notes)
                if bad:
                    self.stats.tool_errors += 1
                    if tname == "run_command":
                        think_turns = 1
                self._log("tool", index=idx, role=role, round=rnd + 1, name=tname, args=args, bad=bad, preview=res[:280])
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{rnd}_{self.stats.tool_calls}",
                    "content": res,
                })
            if mutated_this_round:
                seen_calls.clear()

        if not passed:
            ok, vout = self._verify(vcmd)
            last_verify = vout
            if ok:
                passed = True
        return passed, final_summary, last_verify

    def execute_milestone(self, idx: int, total: int, ms: dict, task_context: str) -> dict:
        """Run one milestone (Solo or Angel/Devil dual-agent) with checkpointing, verification, audit, and rollback."""
        self.sb.begin_checkpoint()
        title = ms["title"]
        vcmd = ms.get("verify_cmd") or self.verify_cmd
        self._log(
            "milestone_start", index=idx, total=total, title=title, verify_cmd=vcmd,
            mode=self.mode, angel=self.angel_model, devil=self.devil_model if self.mode == "angel-devil" else "",
        )

        rmap = self.sb.tool_repo_map(".", 80)
        builder_role = "devil" if self.mode == "angel-devil" else "angel"
        sys_prompt = (DEVIL_SYSTEM_PROMPT if self.mode == "angel-devil" else SYSTEM_PROMPT) + self._context_block()
        messages: list[dict] = [
            {"role": "system", "content": sys_prompt},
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

        passed, final_summary, last_verify = self._run_agent_loop(idx, builder_role, messages, vcmd, self.max_rounds)
        audit_report = None

        # If Devil failed to reach green tests on its own, roll back Devil's draft and let Angel rescue cleanly!
        if self.mode == "angel-devil" and not passed:
            reverted = self.sb.rollback_checkpoint()
            self.stats.rollbacks += 1
            self.stats.angel_vetoes += 1
            self._log(
                "angel_veto",
                index=idx,
                reverted=reverted,
                notes="Devil failed verification; Angel stepping in to build a clean implementation from scratch.",
                security=[],
            )
            self.sb.begin_checkpoint()
            rescue_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"The Devil agent could not pass verification on this milestone (last failure:\n{last_verify[:900]}\n).\n"
                        f"The workspace was rolled back cleanly. Implement the milestone cleanly yourself:\n"
                        f"Task: {task_context}\nMilestone: {title}\nInstructions:\n{ms['instructions']}\n"
                        f"Verification command: {vcmd}\n\nRepo map:\n{self.sb.tool_repo_map('.', 80)}"
                    ),
                },
            ]
            passed, final_summary, last_verify = self._run_agent_loop(idx, "angel", rescue_msgs, vcmd, self.max_rounds)
            audit_report = {
                "verdict": "veto",
                "risk_level": "medium",
                "security_findings": [],
                "correctness_findings": ["Devil failed verification; rescued cleanly by Angel."],
                "required_fixes": [],
                "angel_notes": "Angel rescued milestone after Devil verification failure.",
                "angel_model": self.angel_model,
                "devil_model": self.devil_model,
            }

        # Angel / Devil Adversarial Arbitration Loop
        elif self.mode == "angel-devil" and passed:
            for audit_rnd in range(self.max_audit_rounds):
                audit_report = self._angel_audit(idx, ms, task_context, last_verify, final_summary)
                verdict = audit_report["verdict"]
                if verdict == "approve":
                    break
                if verdict == "veto":
                    self.stats.angel_vetoes += 1
                    reverted = self.sb.rollback_checkpoint()
                    self.stats.rollbacks += 1
                    self._log("angel_veto", index=idx, reverted=reverted, notes=audit_report["angel_notes"], security=audit_report["security_findings"])
                    # Angel builds a clean, safe conservative implementation from scratch
                    self.sb.begin_checkpoint()
                    angel_msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"You VETOED the Devil agent's draft due to high risk:\n"
                                f"Security findings: {audit_report['security_findings']}\n"
                                f"Notes: {audit_report['angel_notes']}\n\n"
                                f"The workspace was rolled back cleanly. Now implement the milestone safely yourself:\n"
                                f"Task: {task_context}\nMilestone: {title}\nInstructions:\n{ms['instructions']}\n"
                                f"Verification command: {vcmd}\n\nRepo map:\n{self.sb.tool_repo_map('.', 80)}"
                            ),
                        },
                    ]
                    passed, final_summary, last_verify = self._run_agent_loop(idx, "angel", angel_msgs, vcmd, max(10, self.max_rounds - 4))
                    break

                # verdict == "revise"
                self.stats.angel_revisions += 1
                fixes = audit_report["required_fixes"] or audit_report["security_findings"] or audit_report["correctness_findings"]
                fix_bullet = "\n".join(f"- {x}" for x in fixes) or "- Address Angel's security & correctness notes."
                if audit_rnd == 0:
                    # First revision round: give Devil a chance to refine its own bold design safely!
                    messages.append({"role": "assistant", "content": final_summary or "Done."})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"ANGEL SECURITY & CORRECTNESS REVIEW requested revisions (risk={audit_report['risk_level']}):\n"
                            f"{fix_bullet}\n"
                            f"Angel notes: {audit_report['angel_notes']}\n\n"
                            "Fix EVERY item cleanly (keeping your implementation working and safe), re-run verification, and summarize."
                        ),
                    })
                    passed, final_summary, last_verify = self._run_agent_loop(idx, "devil", messages, vcmd, max(8, self.max_rounds // 2))
                    if not passed:
                        # Devil broke tests while trying to satisfy Angel's revision -> hand off to Angel Override!
                        self._log("phase", phase="angel_override", text="Devil revision failed verification; Angel stepping in to finish cleanly…")
                        override_msgs = [
                            {"role": "system", "content": SYSTEM_PROMPT + self._context_block()},
                            {
                                "role": "user",
                                "content": (
                                    "You are the ANGEL stepping in because Devil's revision broke verification.\n"
                                    f"Requested fixes:\n{fix_bullet}\n"
                                    f"Last verification failure:\n{last_verify[:900]}\n\n"
                                    f"Current diff:\n{self.sb.diff_all(max_lines=160)}\n\n"
                                    f"Verification command: {vcmd}\n"
                                    "Fix the issue cleanly, remove any stray debug files, run verification until exit_code=0, and summarize."
                                ),
                            },
                        ]
                        passed, final_summary, last_verify = self._run_agent_loop(idx, "angel", override_msgs, vcmd, max(10, self.max_rounds // 2))
                        break
                else:
                    # Devil still left issues after revision -> Angel Override! Angel surgically hardens the diff itself.
                    self._log("phase", phase="angel_override", text="Angel taking over directly to resolve remaining security/correctness findings…")
                    override_msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                "You are the ANGEL stepping in to directly harden the Devil's code so all findings are resolved.\n"
                                f"Remaining findings:\n{fix_bullet}\n"
                                f"Angel notes: {audit_report['angel_notes']}\n\n"
                                f"Current diff:\n{self.sb.diff_all(max_lines=160)}\n\n"
                                f"Verification command: {vcmd}\n"
                                "Patch the files directly, run verification until exit_code=0, and summarize."
                            ),
                        },
                    ]
                    passed, final_summary, last_verify = self._run_agent_loop(idx, "angel", override_msgs, vcmd, max(8, self.max_rounds // 2))
                    break

        diff_txt = self.sb.diff_all(max_lines=120)
        if not passed:
            reverted = self.sb.rollback_checkpoint()
            self.stats.rollbacks += 1
            self._log("milestone_failed", index=idx, title=title, reverted=reverted, verify=last_verify[:800])
            return {"ok": False, "title": title, "summary": final_summary, "verify": last_verify, "reverted": reverted, "audit": audit_report}

        self.stats.milestones_passed += 1
        cp = self.checkpoints.create(f"milestone-{idx + 1}: {title[:60]}", self.sb._checkpoint_snaps, sorted(self.sb.modified_files))
        hk_done = project_context.run_hooks(self.sb.root, "on_milestone_done", {"title": title, "files": sorted(self.sb.modified_files), "checkpoint": cp.get("id", "")})
        if hk_done:
            self.stats.hooks_run += len(hk_done)
        self._log("milestone_done", index=idx, title=title, files=sorted(self.sb.modified_files), diff=diff_txt[:1200], audit=audit_report, checkpoint=cp.get("id", ""))
        return {
            "ok": True,
            "title": title,
            "summary": final_summary,
            "files": sorted(self.sb.modified_files),
            "verify": last_verify,
            "diff": diff_txt,
            "audit": audit_report,
            "checkpoint": cp,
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
        tag = f" [😇 {ev.get('angel')} + 😈 {ev.get('devil')}]" if ev.get("mode") == "angel-devil" else ""
        print(f"\n=== Milestone {ev['index'] + 1}/{ev['total']}: {ev['title']}{tag} ===", flush=True)
    elif t == "tool":
        flag = " [ERR]" if ev.get("bad") else ""
        who = "😈 " if ev.get("role") == "devil" else ("😇 " if ev.get("role") == "angel" else "")
        print(f"  {who}[{ev['round']}] {ev['name']}{flag}: {str(ev.get('preview') or '').splitlines()[0][:120]}", flush=True)
    elif t == "angel_audit":
        print(f"  [😇 ANGEL AUDIT] verdict={ev['verdict'].upper()} risk={ev['risk_level']} | {ev.get('angel_notes', '')[:120]}", flush=True)
        for sf in ev.get("security_findings") or []:
            print(f"     ! security: {sf}", flush=True)
        for rf in ev.get("required_fixes") or []:
            print(f"     -> fix: {rf}", flush=True)
    elif t == "angel_veto":
        print(f"  [😇 ANGEL VETO] Rolled back Devil's draft ({', '.join(ev.get('reverted') or [])}) — Angel rebuilding safely!", flush=True)
    elif t == "subagent_start":
        print(f"  [🔎 SUBAGENT:{ev.get('role')}] {ev.get('goal')}", flush=True)
    elif t == "subagent_done":
        print(f"  [🔎 SUBAGENT DONE] {str(ev.get('preview') or '').splitlines()[0][:120]}", flush=True)
    elif t == "compacted":
        print(f"  [🗜️ COMPACT] Summarized {ev.get('dropped')} older turns to keep KV fast.", flush=True)
    elif t == "verify":
        print(f"  [verify] {'PASS' if ev['ok'] else 'FAIL'}: {str(ev.get('output') or '').splitlines()[0][:120]}", flush=True)
    elif t == "milestone_failed":
        print(f"  [ROLLBACK] {ev['title']} -> {', '.join(ev.get('reverted') or [])}", flush=True)
    elif t == "done":
        st = ev.get("stats") or {}
        ad = f" audits={st.get('angel_audits')} rev={st.get('angel_revisions')} vetoes={st.get('angel_vetoes')}" if st.get("angel_audits") else ""
        print(f"\n>>> {'PASS' if ev['ok'] else 'FAIL'} | turns={st.get('turns')} tools={st.get('tool_calls')} errs={st.get('tool_errors')} KV={st.get('cache_hit_pct')}%{ad} time={st.get('elapsed_s')}s", flush=True)


def create_git_worktree(repo_dir: Path, slug: str = "") -> tuple[Path, str]:
    """Create an isolated git worktree branch so autonomous coding never touches main until verified."""
    repo = Path(repo_dir).resolve()
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", slug or time.strftime("%Y%m%d-%H%M%S")).strip("-")[:32] or "session"
    branch = f"lm-coder/{safe_slug}"
    wt_path = repo / ".lm-coder" / "worktrees" / safe_slug
    wt_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["git", "worktree", "add", "-b", branch, str(wt_path)],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=30,
        creationflags=0x08000000,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {(r.stderr or r.stdout).strip()}")
    return wt_path, branch


def main() -> int:
    ap = argparse.ArgumentParser(description="LM-Coder: Autonomous local coding engine powered by LM-Runner + Qwen4")
    ap.add_argument("--dir", required=True, help="Project directory to work inside")
    ap.add_argument("--task", help="Single coding task to execute autonomously")
    ap.add_argument("--backlog", help="Markdown file with `- [ ]` tasks to execute continuously")
    ap.add_argument("--verify", default="", help="Verification command (e.g. 'python -m unittest discover' or 'pytest -q')")
    ap.add_argument("--policy", choices=["safe", "strict", "unrestricted"], default="safe", help="Command safety policy (default: safe)")
    ap.add_argument("--mode", choices=["solo", "angel-devil"], default="solo", help="solo = single agent; angel-devil = bold abliterated Devil + aligned Angel auditor")
    ap.add_argument("--worktree", action="store_true", help="Run inside an isolated git worktree branch (leaves main untouched)")
    ap.add_argument("--init", action="store_true", help="Scan project and generate LM.md project guide")
    ap.add_argument("--review", action="store_true", help="Run Angel Security & Quality review on uncommitted git diff")
    ap.add_argument("--plan-only", action="store_true", help="Generate read-only milestone plan without editing files")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL (default: http://127.0.0.1:8089/v1)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model ID or alias (default: auto)")
    ap.add_argument("--angel-url", default="", help="Optional dedicated OpenAI /v1 URL for Angel model")
    ap.add_argument("--angel-model", default="", help="Optional model ID for Angel")
    ap.add_argument("--devil-url", default="", help="Optional dedicated OpenAI /v1 URL for Devil (abliterated) model")
    ap.add_argument("--devil-model", default="", help="Optional model ID for Devil")
    ap.add_argument("--devil-temp", type=float, default=0.65, help="Sampling temperature for Devil builder (default: 0.65)")
    ap.add_argument("--angel-temp", type=float, default=0.15, help="Sampling temperature for Angel auditor (default: 0.15)")
    ap.add_argument("--max-rounds", type=int, default=18, help="Max tool rounds per milestone")
    ap.add_argument("--no-plan", action="store_true", help="Skip separate planning pass for quick single-step tasks")
    args = ap.parse_args()

    work_dir = Path(args.dir).resolve()
    if args.init:
        p, _, created = project_context.generate_lm_md(work_dir)
        print(f"{'Created' if created else 'Exists'}: {p}")
        return 0

    wt_branch = ""
    if args.worktree:
        work_dir, wt_branch = create_git_worktree(work_dir, (args.task or "backlog")[:24])
        print(f"[worktree] Isolated branch '{wt_branch}' at {work_dir}", flush=True)

    coder = LMCoder(
        work_dir,
        base_url=args.base_url,
        model=args.model,
        verify_cmd=args.verify,
        policy=args.policy,
        mode=args.mode,
        angel_url=args.angel_url,
        angel_model=args.angel_model,
        devil_url=args.devil_url,
        devil_model=args.devil_model,
        devil_temp=args.devil_temp,
        angel_temp=args.angel_temp,
        max_rounds=args.max_rounds,
        emit=_cli_emit,
    )
    if args.review:
        rep = coder.review_workspace_diff()
        print(json.dumps(rep, indent=2))
        return 0 if rep["verdict"] == "approve" else 1
    if args.plan_only:
        if not args.task:
            ap.error("--plan-only requires --task")
        ms = coder.plan_task(args.task)
        print(json.dumps(ms, indent=2))
        return 0
    if args.backlog:
        res = coder.run_backlog(Path(args.backlog))
        if wt_branch:
            print(f"[worktree] Done on branch '{wt_branch}' ({work_dir}). Inspect with: git diff main..{wt_branch}")
        return 0 if res["ok"] else 1
    if not args.task:
        ap.error("Provide --task, --backlog, --review, or --init")
    res = coder.run_task(args.task, skip_plan=args.no_plan)
    if wt_branch:
        print(f"[worktree] Done on branch '{wt_branch}' ({work_dir}). Merge with: git merge {wt_branch}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Git-aware workspace tools & file snapshot diffs for LM Chat's built-in Agent mode.

Confined strictly to WORKSPACE (set via resolve/WORKSPACE from gufo-search-bridge.py):
  - snapshot_file(path)     saves pre-edit baseline under .lm-snapshots/ for one-click diff & revert
  - repo_map(path)          compact tree + top-level symbol index (Python, JS/TS, Rust, Go, C/C++, HTML)
  - git_status(path)        git status (if git repo) + LM-tracked snapshot changes
  - git_diff(path)          unified diff via git or against .lm-snapshots/
  - revert_file(path)       restores a file from its latest LM snapshot or git HEAD
  - run_command(command)    approval-gated command execution confined to WORKSPACE
"""
from __future__ import annotations

import difflib
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

resolve = None      # bound by gufo-search-bridge.py
WORKSPACE: Path | None = None

_SKIP_DIRS = {".git", ".lm-snapshots", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next"}
_SYM_PATTERNS = {
    ".py": re.compile(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", re.M),
    ".js": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)", re.M),
    ".mjs": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)", re.M),
    ".ts": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_$][\w$]*)", re.M),
    ".tsx": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_$][\w$]*)", re.M),
    ".go": re.compile(r"^(?:func(?:\s*\([^)]*\))?\s+|type\s+)([A-Za-z_]\w*)", re.M),
    ".rs": re.compile(r"^(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_]\w*)", re.M),
    ".ps1": re.compile(r"^function\s+([A-Za-z_][\w-]*)", re.M | re.I),
}


def _rel(p: Path) -> str:
    return p.resolve().relative_to(WORKSPACE.resolve()).as_posix()


def _snap_dir() -> Path:
    d = WORKSPACE.resolve() / ".lm-snapshots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _snap_path(p: Path) -> Path:
    rel = _rel(p)
    h = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]
    return _snap_dir() / f"{h}.snap"


def _snap_meta(p: Path) -> Path:
    rel = _rel(p)
    h = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]
    return _snap_dir() / f"{h}.meta"


def snapshot_before_edit(p: Path) -> None:
    """Save the pre-edit version of p so unified diffs and one-click Revert always work."""
    try:
        if not p.is_file() or p.stat().st_size > 2_000_000:
            return
        sp = _snap_path(p)
        sp.write_bytes(p.read_bytes())
        _snap_meta(p).write_text(_rel(p), encoding="utf-8")
    except Exception:
        pass


def unified_diff_for(p: Path, max_lines: int = 120) -> str:
    """Return unified diff between latest snapshot and current file on disk (or '' if unchanged)."""
    sp = _snap_path(p)
    if not sp.is_file() or not p.is_file():
        return ""
    try:
        old = sp.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        new = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError:
        return ""
    if old == new:
        return ""
    rel = _rel(p)
    lines = list(difflib.unified_diff(old, new, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=2))
    if len(lines) > max_lines:
        extra = len(lines) - max_lines
        lines = lines[:max_lines] + [f"... ({extra} more diff lines)\n"]
    return "".join(lines)


def _git_bin() -> str | None:
    local_git = Path(__file__).resolve().parent / "git" / "cmd" / "git.exe"
    return shutil.which("git") or (str(local_git) if local_git.is_file() else None)


async def repo_map(path: str = ".", max_files: int = 80) -> str:
    """Compact repository map: file tree + top-level functions/classes."""
    root = resolve(path)
    if not root.exists():
        return f"No such path: {path}"
    if root.is_file():
        files = [root]
    else:
        files = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
            for fn in sorted(filenames):
                if fn.startswith("."):
                    continue
                files.append(Path(dirpath) / fn)
                if len(files) >= max_files:
                    break
            if len(files) >= max_files:
                break
    if not files:
        return f"Repository map ({_rel(root) if root != WORKSPACE.resolve() else '.'}): (empty)"
    out = [f"Repository map ({len(files)} file(s)):"]
    for f in files:
        rel = _rel(f)
        pat = _SYM_PATTERNS.get(f.suffix.lower())
        syms = []
        if pat and f.stat().st_size <= 250_000:
            try:
                txt = f.read_text(encoding="utf-8", errors="replace")
                syms = list(dict.fromkeys(pat.findall(txt)))[:12]
            except OSError:
                pass
        if syms:
            out.append(f"  {rel}  ->  {', '.join(syms)}")
        else:
            out.append(f"  {rel}")
    return "\n".join(out)


async def git_status(path: str = ".") -> str:
    """Show git status (if a git repo exists) plus LM-Runner snapshot-tracked edits."""
    target = resolve(path)
    cwd = target if target.is_dir() else target.parent
    parts = []
    git = _git_bin()
    if git and ((cwd / ".git").exists() or (WORKSPACE.resolve() / ".git").exists()):
        try:
            r = subprocess.run([git, "status", "--short", "--branch"], cwd=str(cwd), capture_output=True, text=True, timeout=10, creationflags=0x08000000)
            if r.returncode == 0 and r.stdout.strip():
                parts.append("git status:\n" + r.stdout.strip())
        except Exception:
            pass
    # Snapshot-tracked modified files
    sdir = _snap_dir()
    changed = []
    for mp in sorted(sdir.glob("*.meta")):
        rel = mp.read_text(encoding="utf-8", errors="replace").strip()
        fp = WORKSPACE.resolve() / rel
        if fp.is_file() and unified_diff_for(fp, max_lines=5):
            changed.append(f"  M {rel}  (revertible)")
    if changed:
        parts.append("Snapshot-tracked changes:\n" + "\n".join(changed))
    return "\n\n".join(parts) if parts else "Working tree clean (no git or snapshot changes)."


async def git_diff(path: str = ".") -> str:
    """Show unified diff for a file or folder (uses git diff if available, else LM snapshots)."""
    target = resolve(path)
    if target.is_file():
        snap = unified_diff_for(target, max_lines=220)
        if snap:
            return snap
    git = _git_bin()
    cwd = target if target.is_dir() else target.parent
    if git and ((cwd / ".git").exists() or (WORKSPACE.resolve() / ".git").exists()):
        try:
            args = [git, "diff"] + ([_rel(target)] if target.is_file() else [])
            r = subprocess.run(args, cwd=str(WORKSPACE.resolve()), capture_output=True, text=True, timeout=10, creationflags=0x08000000)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout[:18000]
        except Exception:
            pass
    # Directory fallback across all snapshots
    diffs = []
    for mp in sorted(_snap_dir().glob("*.meta")):
        rel = mp.read_text(encoding="utf-8", errors="replace").strip()
        fp = WORKSPACE.resolve() / rel
        if target.is_dir() and target.resolve() != WORKSPACE.resolve() and target.resolve() not in fp.resolve().parents:
            continue
        d = unified_diff_for(fp, max_lines=80)
        if d:
            diffs.append(d)
    return "\n".join(diffs)[:18000] if diffs else "No diff available (file unchanged or no prior snapshot)."


async def revert_file(path: str) -> str:
    """Restore a workspace file to its pre-edit snapshot (or git HEAD)."""
    p = resolve(path)
    sp = _snap_path(p)
    if sp.is_file():
        p.write_bytes(sp.read_bytes())
        return f"Reverted {_rel(p)} to pre-edit snapshot."
    git = _git_bin()
    if git and (WORKSPACE.resolve() / ".git").exists():
        r = subprocess.run([git, "checkout", "--", _rel(p)], cwd=str(WORKSPACE.resolve()), capture_output=True, text=True, timeout=10, creationflags=0x08000000)
        if r.returncode == 0:
            return f"Reverted {_rel(p)} from git HEAD."
    return f"Refused: no snapshot or git baseline found for {path}."


async def run_command(command: str, cwd: str = ".") -> str:
    """Execute an approval-gated shell command inside agent-workspace (45s timeout, 24 KB output cap)."""
    cmd = (command or "").strip()
    if not cmd:
        return "Refused: empty command."
    if len(cmd) > 2000:
        return "Refused: command too long."
    workdir = resolve(cwd)
    if not workdir.is_dir():
        return f"Refused: {cwd} is not a directory inside the workspace."
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", cmd],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=45,
            creationflags=0x08000000,
        )
        out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        out = out.strip()
        if len(out) > 24000:
            out = out[:16000] + f"\n... [truncated {len(out) - 20000} chars] ...\n" + out[-4000:]
        return f"exit_code={proc.returncode}\n{out}" if out else f"exit_code={proc.returncode} (no output)"
    except subprocess.TimeoutExpired:
        return "Command timed out after 45 seconds."
    except Exception as e:
        return f"Command failed: {type(e).__name__}: {e}"

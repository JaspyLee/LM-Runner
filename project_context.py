"""Project Context, Persistent Memory, Rules, Hooks & Time-Travel Checkpoints for LM-Runner.

Brings Claude Code & Antigravity's highest-leverage workspace primitives to local LLMs:
  1. Auto-discovered project instructions & rules:
       - Global user preferences: D:\\LocalAI\\MEMORY.md (or ~/.lm-runner/MEMORY.md)
       - Project guides: LM.md, CLAUDE.md, AGENTS.md
       - Scoped rules: .lm-coder/rules/*.md, .agent/rules/*.md
  2. Persistent structured auto-memory (.lm-coder/memory.json):
       - Key/value facts, learned build/test commands, architectural notes & gotchas
  3. Project initializer (/init): scans repo and generates a crisp starter LM.md
  4. Auto-test runner detector (/test & lm_coder default verify)
  5. Lifecycle hooks engine (.lm-coder/hooks.json):
       - pre_tool, post_edit, post_verify, on_milestone_done, on_angel_veto
  6. Time-travel multi-file checkpoints (.lm-coder/checkpoints/<id>/):
       - Named snapshots with unified diffs and one-click restore (/undo)
  7. Smart @mention resolver (@file, @file:start-end, @git:diff, @git:status, @tree, @memory)
"""
from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git", ".lm-coder", ".lm-snapshots", "__pycache__", "node_modules",
    ".venv", "venv", "dist", "build", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".next", "target", "bin", "obj",
}

GLOBAL_MEMORY_CANDIDATES = [
    Path(r"D:\LocalAI\MEMORY.md"),
    Path.home() / ".lm-runner" / "MEMORY.md",
]


def _safe_read(p: Path, max_chars: int = 3000) -> str:
    try:
        txt = p.read_text(encoding="utf-8", errors="replace").strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars] + f"\n... [truncated {len(txt) - max_chars} chars]"
        return txt
    except OSError:
        return ""


# ---------- 1. Project Instructions & Rules Discovery ----------

def discover_instruction_files(root: Path) -> list[dict]:
    """Return ordered list of discovered instruction/rule markdown files for `root`."""
    root = Path(root).resolve()
    found: list[dict] = []
    seen: set[Path] = set()

    for gp in GLOBAL_MEMORY_CANDIDATES:
        if gp.is_file() and gp.resolve() not in seen:
            seen.add(gp.resolve())
            found.append({"scope": "global", "label": gp.name, "path": str(gp)})

    for fname in ("LM.md", "CLAUDE.md", "AGENTS.md", ".lm-coder/MEMORY.md"):
        p = root / fname
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            found.append({"scope": "project", "label": fname, "path": str(p)})

    for rules_dir in (root / ".lm-coder" / "rules", root / ".agent" / "rules"):
        if rules_dir.is_dir():
            for rp in sorted(rules_dir.glob("*.md")):
                if rp.is_file() and rp.resolve() not in seen:
                    seen.add(rp.resolve())
                    rel = rp.relative_to(root).as_posix()
                    found.append({"scope": "rule", "label": rel, "path": str(rp)})

    return found


def load_project_context(root: Path, max_total_chars: int = 6000) -> dict:
    """Load project instructions, rules, and auto-memory into a concise, KV-cache-friendly prompt block."""
    root = Path(root).resolve()
    files = discover_instruction_files(root)
    memories = list_memories(root)

    sections: list[str] = []
    used = 0
    loaded_labels: list[str] = []

    for item in files:
        if used >= max_total_chars:
            break
        remain = max(400, max_total_chars - used)
        txt = _safe_read(Path(item["path"]), min(2400, remain))
        if not txt:
            continue
        block = f"### [{item['scope'].upper()}] {item['label']}\n{txt}"
        sections.append(block)
        loaded_labels.append(item["label"])
        used += len(block)

    if memories and used < max_total_chars:
        lines = []
        for m in memories[-20:]:
            tag = f"[{m.get('category', 'note')}] " if m.get("category") else ""
            lines.append(f"- {tag}{m['key']}: {m['value']}")
        mem_block = "### [PROJECT MEMORY]\n" + "\n".join(lines)
        if len(mem_block) > max_total_chars - used:
            mem_block = mem_block[: max(300, max_total_chars - used)] + "\n... [memory trimmed]"
        sections.append(mem_block)

    return {
        "files": files,
        "labels": loaded_labels,
        "memory_count": len(memories),
        "text": "\n\n".join(sections),
    }


# ---------- 2. Persistent Auto-Memory (.lm-coder/memory.json) ----------

def _memory_path(root: Path) -> Path:
    return Path(root).resolve() / ".lm-coder" / "memory.json"


def _load_memory_raw(root: Path) -> dict:
    p = _memory_path(root)
    if not p.is_file():
        return {"items": [], "meta": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return data
    except Exception:
        pass
    return {"items": [], "meta": {}}


def _save_memory_raw(root: Path, data: dict) -> None:
    p = _memory_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def list_memories(root: Path) -> list[dict]:
    return list(_load_memory_raw(root).get("items", []))


def remember(root: Path, key: str, value: str, category: str = "note") -> dict:
    """Upsert a persistent memory item for this project."""
    k = re.sub(r"\s+", " ", str(key or "").strip())[:80]
    v = str(value or "").strip()[:600]
    cat = re.sub(r"[^a-z0-9_-]", "", str(category or "note").lower())[:24] or "note"
    if not k or not v:
        raise ValueError("Both 'key' and 'value' are required.")
    data = _load_memory_raw(root)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    items = [it for it in data["items"] if str(it.get("key", "")).lower() != k.lower()]
    entry = {"key": k, "value": v, "category": cat, "updated_at": now}
    items.append(entry)
    data["items"] = items[-60:]
    _save_memory_raw(root, data)
    return entry


def forget(root: Path, key: str) -> bool:
    k = str(key or "").strip().lower()
    data = _load_memory_raw(root)
    before = len(data["items"])
    data["items"] = [it for it in data["items"] if str(it.get("key", "")).lower() != k]
    if len(data["items"]) != before:
        _save_memory_raw(root, data)
        return True
    return False


def recall_memories(root: Path, query: str = "") -> list[dict]:
    items = list_memories(root)
    q = (query or "").strip().lower()
    if not q:
        return items
    tokens = [t for t in re.split(r"\W+", q) if t]
    scored = []
    for it in items:
        hay = f"{it.get('key', '')} {it.get('value', '')} {it.get('category', '')}".lower()
        score = sum(1 for t in tokens if t in hay)
        if score > 0:
            scored.append((score, it))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [it for _, it in scored]


# ---------- 3. Auto-Test Detector & /init LM.md Generator ----------

def detect_test_command(root: Path) -> str:
    """Heuristically detect the best local test command for a workspace."""
    root = Path(root).resolve()
    # Check remembered verify command first
    for it in list_memories(root):
        if it.get("key") == "verify_cmd" and it.get("value"):
            return str(it["value"]).strip()

    if (root / "pytest.ini").is_file() or (root / "conftest.py").is_file():
        return "pytest -q"
    if (root / "pyproject.toml").is_file():
        txt = _safe_read(root / "pyproject.toml", 4000)
        if "pytest" in txt.lower():
            return "pytest -q"
    if (root / "package.json").is_file():
        try:
            pkg = json.loads((root / "package.json").read_text(encoding="utf-8", errors="replace"))
            scripts = pkg.get("scripts") or {}
            if scripts.get("test") and "no test specified" not in str(scripts["test"]).lower():
                return "npm test"
        except Exception:
            pass
    if (root / "Cargo.toml").is_file():
        return "cargo test"
    if (root / "go.mod").is_file():
        return "go test ./..."
    # Python test files present?
    py_tests = [
        p for p in root.rglob("*.py")
        if not any(part in SKIP_DIRS for part in p.parts)
        and (p.name.startswith("test_") or p.name.endswith("_test.py"))
    ]
    if py_tests:
        return "python -m unittest discover -s . -v"
    return ""


def generate_lm_md(root: Path, overwrite: bool = False) -> tuple[Path, str, bool]:
    """Scan workspace and generate a concise, actionable LM.md project guide (/init)."""
    root = Path(root).resolve()
    target = root / "LM.md"
    if target.is_file() and not overwrite:
        return target, target.read_text(encoding="utf-8", errors="replace"), False

    ext_counts: dict[str, int] = {}
    top_files: list[str] = []
    dirs: list[str] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith(".") and entry.name not in (".lm-coder",):
            continue
        if entry.is_dir() and entry.name not in SKIP_DIRS:
            dirs.append(entry.name + "/")
        elif entry.is_file():
            top_files.append(entry.name)

    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in fns:
            ext = Path(fn).suffix.lower() or "(no ext)"
            ext_counts[ext] = ext_counts.get(ext, 0) + 1

    stack = ", ".join(f"`{k}` ({v})" for k, v in sorted(ext_counts.items(), key=lambda x: -x[1])[:6]) or "unknown"
    vcmd = detect_test_command(root) or "(configure your test command here)"

    content = f"""# {root.name} — LM-Runner Project Guide

> Auto-generated by LM-Runner `/init`. Loaded automatically into Agent Mode and LM-Coder (Angel & Devil).

## Stack & Layout
- **Primary file types:** {stack}
- **Top-level folders:** {", ".join(f"`{d}`" for d in dirs[:12]) or "(flat project)"}
- **Key root files:** {", ".join(f"`{f}`" for f in top_files[:15]) or "(none)"}

## Verification Command
```powershell
{vcmd}
```

## Coding Rules & Guardrails
- Keep diffs surgical and strictly scoped to the request.
- Preserve existing public function signatures, return types, and pre-existing unit test assertions.
- Never introduce `eval()`, `exec()`, `shell=True`, raw SQL string interpolation, or unchecked path joins.
- Always run verification after edits and confirm `exit_code=0` before finishing.
"""
    target.write_text(content, encoding="utf-8")
    return target, content, True


# ---------- 4. Lifecycle Hooks Engine (.lm-coder/hooks.json) ----------

def _hooks_path(root: Path) -> Path:
    return Path(root).resolve() / ".lm-coder" / "hooks.json"


def load_hooks(root: Path) -> dict[str, list[dict]]:
    p = _hooks_path(root)
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(raw, dict):
            return {k: v for k, v in raw.items() if isinstance(v, list)}
    except Exception:
        pass
    return {}


def run_hooks(root: Path, event: str, payload: dict[str, Any] | None = None) -> list[dict]:
    """Execute configured lifecycle hooks for `event` (pre_tool, post_edit, post_verify, on_milestone_done, on_angel_veto)."""
    root = Path(root).resolve()
    hooks = load_hooks(root).get(event, [])
    if not hooks:
        return []
    payload = payload or {}
    results: list[dict] = []
    match_target = str(payload.get("path") or payload.get("tool") or payload.get("command") or "")

    for idx, hk in enumerate(hooks[:8]):
        if not isinstance(hk, dict) or not hk.get("command"):
            continue
        pat = str(hk.get("match") or "").strip()
        if pat and match_target:
            if not (fnmatch.fnmatch(match_target, pat) or re.search(pat, match_target, re.I)):
                continue
        cmd = str(hk["command"]).strip()
        timeout = max(2, min(int(hk.get("timeout") or 20), 120))
        blocking = bool(hk.get("blocking", event == "pre_tool"))
        env = dict(os.environ)
        env["LM_HOOK_EVENT"] = event
        env["LM_HOOK_ROOT"] = str(root)
        env["LM_HOOK_PATH"] = str(payload.get("path") or "")
        env["LM_HOOK_TOOL"] = str(payload.get("tool") or "")
        env["LM_HOOK_PAYLOAD"] = json.dumps(payload, ensure_ascii=False)[:4000]
        py_dir = str(Path(sys.executable).resolve().parent)
        env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
        try:
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", cmd],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                creationflags=0x08000000,
            )
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()[:1200]
            results.append({
                "index": idx,
                "name": str(hk.get("name") or f"{event}_{idx}"),
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "blocking": blocking,
                "output": out,
            })
        except subprocess.TimeoutExpired:
            results.append({
                "index": idx,
                "name": str(hk.get("name") or f"{event}_{idx}"),
                "ok": False,
                "exit_code": 124,
                "blocking": blocking,
                "output": f"Hook timed out after {timeout}s",
            })
        except Exception as e:
            results.append({
                "index": idx,
                "name": str(hk.get("name") or f"{event}_{idx}"),
                "ok": False,
                "exit_code": 1,
                "blocking": blocking,
                "output": f"Hook error: {e}",
            })
    return results


# ---------- 5. Time-Travel Named Checkpoints (.lm-coder/checkpoints/) ----------

class CheckpointStore:
    """Persists named multi-file workspace snapshots for instant Time-Travel /undo & diff."""

    def __init__(self, root: Path, max_checkpoints: int = 30):
        self.root = Path(root).resolve()
        self.base = self.root / ".lm-coder" / "checkpoints"
        self.max_checkpoints = max_checkpoints

    def _index_path(self) -> Path:
        return self.base / "index.json"

    def _load_index(self) -> list[dict]:
        p = self._index_path()
        if not p.is_file():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_index(self, idx: list[dict]) -> None:
        self.base.mkdir(parents=True, exist_ok=True)
        self._index_path().write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")

    def create(self, label: str, pre_files: dict[str, bytes | None], touched_files: list[str] | None = None) -> dict:
        """Save a checkpoint containing the exact pre-change bytes (or None if newly created) for each file."""
        if not pre_files:
            return {}
        ts = time.strftime("%Y%m%d-%H%M%S")
        cid = f"cp-{ts}-{int(time.time() * 1000) % 1000:03d}"
        cdir = self.base / cid
        cdir.mkdir(parents=True, exist_ok=True)

        manifest_files: dict[str, dict] = {}
        for rel, orig_bytes in sorted(pre_files.items()):
            safe_rel = rel.replace("\\", "/").lstrip("/")
            if orig_bytes is None:
                manifest_files[safe_rel] = {"existed": False}
            else:
                blob = cdir / "blobs" / safe_rel
                blob.parent.mkdir(parents=True, exist_ok=True)
                blob.write_bytes(orig_bytes)
                manifest_files[safe_rel] = {"existed": True, "size": len(orig_bytes)}

        meta = {
            "id": cid,
            "label": str(label or "checkpoint")[:100],
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "files": sorted(set(touched_files or list(pre_files.keys()))),
            "manifest": manifest_files,
        }
        (cdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        idx = self._load_index()
        idx.append({
            "id": cid,
            "label": meta["label"],
            "created_at": meta["created_at"],
            "files": meta["files"],
            "file_count": len(meta["files"]),
        })
        # Prune oldest beyond max_checkpoints
        while len(idx) > self.max_checkpoints:
            old = idx.pop(0)
            shutil.rmtree(self.base / old["id"], ignore_errors=True)
        self._save_index(idx)
        return idx[-1]

    def list(self) -> list[dict]:
        return list(reversed(self._load_index()))

    def diff(self, checkpoint_id: str, max_lines: int = 200) -> str:
        cdir = self.base / checkpoint_id
        mpath = cdir / "meta.json"
        if not mpath.is_file():
            return f"Checkpoint '{checkpoint_id}' not found."
        meta = json.loads(mpath.read_text(encoding="utf-8", errors="replace"))
        out: list[str] = []
        for rel, info in sorted((meta.get("manifest") or {}).items()):
            cur = self.root / rel
            if info.get("existed"):
                blob = cdir / "blobs" / rel
                old_txt = blob.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if blob.is_file() else []
            else:
                old_txt = []
            new_txt = cur.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if cur.is_file() else []
            if old_txt != new_txt:
                out.extend(difflib.unified_diff(old_txt, new_txt, fromfile=f"before/{rel}", tofile=f"current/{rel}", n=2))
        if not out:
            return "Workspace matches this checkpoint (no diff)."
        if len(out) > max_lines:
            out = out[:max_lines] + [f"... ({len(out) - max_lines} more diff lines)\n"]
        return "".join(out)

    def restore(self, checkpoint_id: str) -> dict:
        cdir = self.base / checkpoint_id
        mpath = cdir / "meta.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Checkpoint '{checkpoint_id}' not found.")
        meta = json.loads(mpath.read_text(encoding="utf-8", errors="replace"))
        actions: list[str] = []
        for rel, info in sorted((meta.get("manifest") or {}).items()):
            target = (self.root / rel).resolve()
            if target != self.root and self.root not in target.parents:
                continue
            if not info.get("existed"):
                if target.is_file():
                    target.unlink()
                    actions.append(f"removed {rel}")
            else:
                blob = cdir / "blobs" / rel
                if blob.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(blob.read_bytes())
                    actions.append(f"restored {rel}")
        return {"ok": True, "id": checkpoint_id, "label": meta.get("label", ""), "actions": actions}


# ---------- 6. Fast Workspace File Index & @mention Resolver ----------

def list_workspace_files(root: Path, query: str = "", limit: int = 40) -> list[dict]:
    """Fast fuzzy file search inside `root` for LM-Chat `@file` autocomplete."""
    root = Path(root).resolve()
    q = (query or "").strip().lower()
    specials = [
        {"kind": "special", "mention": "@git:diff", "label": "@git:diff", "desc": "Uncommitted git diff"},
        {"kind": "special", "mention": "@git:status", "label": "@git:status", "desc": "Working tree git status"},
        {"kind": "special", "mention": "@tree", "label": "@tree", "desc": "Project repository tree & symbols"},
        {"kind": "special", "mention": "@memory", "label": "@memory", "desc": "Project LM.md, rules & saved memories"},
    ]
    matches: list[tuple[int, dict]] = []
    for sp in specials:
        if not q or q in sp["label"].lower() or q in sp["desc"].lower():
            matches.append((0 if sp["label"].lower().startswith("@" + q) else 2, sp))

    if root.is_dir():
        count = 0
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(fns):
                p = Path(dp) / fn
                rel = p.relative_to(root).as_posix()
                low = rel.lower()
                if q:
                    if q in fn.lower():
                        rank = 1 if fn.lower().startswith(q) else 3
                    elif q in low:
                        rank = 4
                    else:
                        continue
                else:
                    rank = 5
                matches.append((rank, {
                    "kind": "file",
                    "mention": "@" + rel,
                    "label": rel,
                    "desc": f"{p.stat().st_size} B" if p.is_file() else "",
                }))
                count += 1
                if count >= 400:
                    break
            if count >= 400:
                break

    matches.sort(key=lambda x: (x[0], x[1]["label"]))
    return [m for _, m in matches[:limit]]


def resolve_mention(root: Path, mention: str, max_chars: int = 12000) -> dict:
    """Resolve an `@file`, `@file:10-80`, `@git:diff`, `@git:status`, `@tree`, or `@memory` mention."""
    root = Path(root).resolve()
    raw = str(mention or "").strip().lstrip("@")
    if not raw:
        return {"ok": False, "error": "Empty mention"}

    if raw == "git:status":
        r = subprocess.run(["git", "status", "--short", "--branch"], cwd=str(root), capture_output=True, text=True, timeout=10, creationflags=0x08000000)
        txt = (r.stdout or r.stderr or "(not a git repo)").strip()[:max_chars]
        return {"ok": True, "label": "@git:status", "content": f"```text\n{txt}\n```"}

    if raw == "git:diff":
        r = subprocess.run(["git", "diff"], cwd=str(root), capture_output=True, text=True, timeout=10, creationflags=0x08000000)
        txt = (r.stdout or "(no uncommitted git diff)").strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars] + f"\n... [truncated {len(txt) - max_chars} chars]"
        return {"ok": True, "label": "@git:diff", "content": f"```diff\n{txt}\n```"}

    if raw == "tree":
        lines = []
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(fns):
                lines.append((Path(dp) / fn).relative_to(root).as_posix())
                if len(lines) >= 120:
                    break
            if len(lines) >= 120:
                break
        return {"ok": True, "label": "@tree", "content": "```text\n" + "\n".join(lines) + "\n```"}

    if raw == "memory":
        ctx = load_project_context(root, max_total_chars=max_chars)
        return {"ok": True, "label": "@memory", "content": ctx["text"] or "(no LM.md, rules, or project memories yet)"}

    # File mention, optionally with :start-end line slice
    m = re.match(r"^(.+?):(\d+)(?:-(\d+))?$", raw)
    rel_str = m.group(1) if m else raw
    s_line = int(m.group(2)) if m else 1
    e_line = int(m.group(3)) if (m and m.group(3)) else 0

    target = (root / rel_str).resolve()
    if target != root and root not in target.parents:
        return {"ok": False, "error": f"Path escapes workspace: {rel_str}"}
    if not target.is_file():
        return {"ok": False, "error": f"File not found: {rel_str}"}

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    s = max(1, s_line)
    e = min(len(lines), e_line or len(lines))
    body = "\n".join(f"{i}| {lines[i - 1]}" for i in range(s, e + 1))
    if len(body) > max_chars:
        body = body[:max_chars] + f"\n... [truncated {len(body) - max_chars} chars]"
    rel_clean = target.relative_to(root).as_posix()
    return {
        "ok": True,
        "label": f"@{rel_clean}" + (f":{s}-{e}" if m else ""),
        "lines": len(lines),
        "content": f"File `{rel_clean}` (lines {s}-{e} of {len(lines)}):\n```\n{body}\n```",
    }

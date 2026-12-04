"""Command & edit safety classifier for LM-Runner's Safe Auto-Code mode.

Classifies shell commands into three tiers so local coding agents can run tests,
linters, compilers, and read-only git checks with ZERO interruptions while still
blocking or prompting on destructive, network, privilege, or shell-escape commands:

  - "safe"  : auto-approved in Safe Auto-Code mode (read-only checks, unit tests, linters, builds)
  - "ask"   : requires explicit user approval in LM Chat (or refused in unattended safe LM-Coder)
  - "deny"  : always refused in autonomous mode (destructive disk/OS ops, pipe-to-exec, exfil)
"""
from __future__ import annotations

import re
import shlex

# Hard-deny patterns: never auto-approve (destructive, remote exec, privilege, credential/system paths)
_DENY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?i)\b(format-volume|diskpart|cipher|bcdedit|sfc|dism|shutdown|restart-computer|stop-computer)\b"), "system/disk administration command"),
    (re.compile(r"(?i)\b(iex|invoke-expression|start-process|certutil|bitsadmin|mshta|regsvr32|rundll32)\b"), "dynamic execution / launcher command"),
    (re.compile(r"(?i)\b(remove-item|del|erase|rmdir|rd|rm)\b.*(?:-recurse|-force|/s|/q|-rf|-fr)"), "recursive or forced deletion"),
    (re.compile(r"(?i)\b(reg\s+(add|delete|import)|set-itemproperty|new-itemproperty|icacls|takeown|net\s+user|sc\s+(create|delete|config))\b"), "system/registry/permission modification"),
    (re.compile(r"(?i)\b(hklm:|hkcu:|c:\\windows|c:/windows|/etc/passwd|/etc/shadow)\b"), "protected OS path or registry hive"),
    (re.compile(r"(?i)\b(curl|wget|iwr|invoke-webrequest|invoke-restmethod|scp|ssh|nc|ncat)\b"), "network / remote transfer command"),
    (re.compile(r"(?i)\bgit\s+(push|reset\s+--hard|clean\s+-[a-z]*f|filter-branch|rebase\s+-i)\b"), "destructive or remote git operation"),
    (re.compile(r"(?i)\b(sudo|runas)\b"), "privilege escalation"),
]

# Shell chaining / redirection operators that could smuggle a second command
_CHAIN_RE = re.compile(r"(?:&&|\|\||;|`|\$\(|\|\s*\w|(?<!2)>\s*[^&]|>>)")

# Dangerous inline Python tokens inside `python -c "..."`
_PY_INLINE_UNSAFE = re.compile(
    r"(?i)\b(rmtree|unlink|remove|rmdir|system|popen|spawn|subprocess|urllib|requests|httpx|socket|ftplib|smtplib|winreg|ctypes|exec|eval|__import__)\b"
)

# Allowlisted read-only / test / lint / compile / build command prefixes
_SAFE_SUBCOMMANDS = {
    "pytest": None,
    "py.test": None,
    "ruff": {"check", "format", "--version"},
    "flake8": None,
    "mypy": None,
    "black": {"--check", "--diff", "--version"},
    "isort": {"--check", "--check-only", "--diff"},
    "eslint": None,
    "tsc": {"--noemit", "--version"},
    "vitest": {"run", "--run", "--version"},
    "jest": None,
    "git": {"status", "diff", "log", "branch", "show", "rev-parse", "ls-files"},
    "cargo": {"test", "check", "clippy", "build", "fmt", "--version"},
    "go": {"test", "vet", "build", "version"},
    "dotnet": {"test", "build", "--version"},
    "npm": {"test", "run"},
    "pnpm": {"test", "run"},
    "npx": {"tsc", "vitest", "jest", "eslint", "prettier"},
    "dir": None,
    "ls": None,
    "get-childitem": None,
}

_SAFE_NPM_SCRIPTS = {"test", "lint", "build", "check", "typecheck", "type-check", "format:check"}
_SAFE_PY_MODULES = {"unittest", "pytest", "py_compile", "compileall", "mypy", "ruff", "flake8", "doctest", "json.tool"}


def _tokenize(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd, posix=False)
    except ValueError:
        return cmd.split()


def _strip_quotes(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
        return tok[1:-1]
    return tok


def _base_exe(tok: str) -> str:
    t = _strip_quotes(tok).replace("\\", "/")
    name = t.rsplit("/", 1)[-1].lower()
    for suf in (".exe", ".cmd", ".bat", ".ps1"):
        if name.endswith(suf):
            name = name[: -len(suf)]
    return name


def classify_command(command: str) -> dict:
    """Return {'tier': 'safe'|'ask'|'deny', 'reason': str} for a shell command."""
    cmd = (command or "").strip()
    if not cmd:
        return {"tier": "deny", "reason": "empty command"}
    if len(cmd) > 2000:
        return {"tier": "deny", "reason": "command exceeds 2000 characters"}

    # Strip leading PowerShell call operator `& ` for analysis
    check_cmd = cmd[2:].strip() if cmd.startswith("& ") else cmd

    for rx, why in _DENY_PATTERNS:
        if rx.search(check_cmd):
            return {"tier": "deny", "reason": why}

    # Check shell chaining / redirections outside quotes (allow benign 2>&1)
    unquoted = re.sub(r'"[^"]*"|\'[^\']*\'', '""', check_cmd)
    if _CHAIN_RE.search(unquoted):
        return {"tier": "ask", "reason": "uses shell chaining, piping, or redirection"}

    # Refuse parent-directory traversal outside the project
    if re.search(r"(?:^|[\s/\\])\.\.(?:[\s/\\]|$)", unquoted):
        return {"tier": "ask", "reason": "references parent directory (..)"}

    toks = _tokenize(check_cmd)
    if not toks:
        return {"tier": "deny", "reason": "empty command"}

    exe = _base_exe(toks[0])
    args = [_strip_quotes(t) for t in toks[1:]]
    low_args = [a.lower() for a in args]

    # Python invocations
    if exe in ("python", "python3", "py"):
        if not args:
            return {"tier": "ask", "reason": "interactive python shell"}
        if low_args[0] in ("--version", "-v"):
            return {"tier": "safe", "reason": "python version check"}
        if low_args[0] == "-m" and len(low_args) >= 2:
            mod = low_args[1]
            if mod in _SAFE_PY_MODULES or (mod.startswith(("tests.", "test_", "calc.", "pkg.", "src.")) and ".." not in mod):
                return {"tier": "safe", "reason": f"python -m {mod}"}
            if mod == "pip":
                return {"tier": "ask", "reason": "package installation (pip) requires approval"}
            # Allow local project module execution (simple dotted identifier)
            if re.fullmatch(r"[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*", mod) and mod not in ("http.server", "webbrowser", "venv", "ensurepip", "shutil"):
                return {"tier": "safe", "reason": f"local python module ({mod})"}
            return {"tier": "ask", "reason": f"python module '{mod}' not on auto-approve list"}
        if low_args[0] == "-c" and len(args) >= 2:
            code = args[1]
            if _PY_INLINE_UNSAFE.search(code) or re.search(r"open\s*\([^)]*['\"][wa]", code):
                return {"tier": "ask", "reason": "inline python uses file-write, process, or network APIs"}
            return {"tier": "safe", "reason": "read-only inline python verification"}
        # Running a local .py test/script file inside project
        if low_args[0].endswith(".py") and not re.match(r"^[a-z]:|^/", low_args[0]):
            return {"tier": "safe", "reason": f"local python script ({args[0]})"}
        return {"tier": "ask", "reason": "general python invocation"}

    # Node invocations
    if exe == "node":
        if low_args and low_args[0] in ("--check", "-c", "--test", "--version", "-v"):
            return {"tier": "safe", "reason": f"node {low_args[0]}"}
        if low_args and low_args[0].endswith((".js", ".mjs")) and not re.match(r"^[a-z]:|^/", low_args[0]):
            return {"tier": "safe", "reason": f"local node script ({args[0]})"}
        return {"tier": "ask", "reason": "general node invocation"}

    # Allowlisted dev/test/git tools
    if exe in _SAFE_SUBCOMMANDS:
        allowed_subs = _SAFE_SUBCOMMANDS[exe]
        if allowed_subs is None:
            return {"tier": "safe", "reason": f"dev/test tool ({exe})"}
        if not low_args:
            return {"tier": "ask", "reason": f"{exe} with no subcommand"}
        sub = low_args[0]
        if exe in ("npm", "pnpm"):
            if sub == "test":
                return {"tier": "safe", "reason": f"{exe} test"}
            if sub == "run" and len(low_args) >= 2 and low_args[1] in _SAFE_NPM_SCRIPTS:
                return {"tier": "safe", "reason": f"{exe} run {low_args[1]}"}
            return {"tier": "ask", "reason": f"{exe} {sub} requires approval"}
        if sub in allowed_subs:
            return {"tier": "safe", "reason": f"{exe} {sub}"}
        return {"tier": "ask", "reason": f"{exe} {sub} not on auto-approve list"}

    return {"tier": "ask", "reason": f"command '{exe}' is not on the safe auto-approve allowlist"}

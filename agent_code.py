"""Code tools for LM Chat's Agent mode (used by gufo-search-bridge.py), all confined to the agent workspace.

Small local models break code in predictable ways: they retype long "old" text wrongly, overwrite or rename whole
functions, rewrite big files from memory, declare things twice and call functions that do not exist. These tools
make the safe path the easy one and refuse the destructive ones, and every edit to a .js file is checked at once:
    edit_file        exact find/replace; shows the closest real lines when the old text is not found
    list_functions   top-level functions of a .js file with line ranges (duplicates marked)
    replace_function rewrite one function found by name (no old text to copy)
    add_function     add new functions (refuses names that already exist)
    check_code       syntax errors, names declared twice, calls to functions that are defined nowhere
    test_page        open a workspace .html page in a hidden Edge (its own profile), optionally run a test script
                     in it, and report errors, console output and the script's result
"""
import asyncio
import difflib
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

try:
    import esprima
except ImportError:      # the checks are skipped, the tools still work
    esprima = None

resolve = None      # set by the bridge: workspace-relative path -> absolute Path (refuses anything outside)
WORKSPACE = None
before_edit = None  # optional snapshot callback(Path) set by the bridge for unified diff & one-click revert


def _rel(p: Path) -> str:
    return p.relative_to(WORKSPACE.resolve()).as_posix()


# ---------- checks ----------
BUILTINS = set(("Math parseInt parseFloat setTimeout clearTimeout setInterval clearInterval requestAnimationFrame "
                "cancelAnimationFrame alert confirm prompt console Number String Array Object JSON Date isNaN isFinite "
                "Boolean Promise fetch localStorage sessionStorage performance THREE AudioContext Error TypeError Map Set "
                "WeakMap Symbol RegExp encodeURIComponent decodeURIComponent structuredClone queueMicrotask Image Audio "
                "Float32Array Uint8Array Int32Array Uint16Array Float64Array BigInt require").split())


def js_problems(src: str) -> str:
    """'' if fine, else a short description: parse errors, names declared twice in one scope, undefined calls."""
    if esprima is None:
        return ""
    try:
        tree = esprima.parseScript(src, {"loc": True, "range": True})
    except Exception as e:
        try:      # ES modules (import/export) parse as a module
            tree = esprima.parseModule(src, {"loc": True, "range": True})
        except Exception:
            return f"SYNTAX ERROR: {e}"
    out, declared, called = [], set(BUILTINS), {}

    def scope(body):
        names = {}
        for st in body or []:
            ids = []
            if st.type == "VariableDeclaration" and st.kind in ("let", "const"):
                ids = [d.id.name for d in st.declarations if d.id.type == "Identifier"]
            elif st.type in ("FunctionDeclaration", "ClassDeclaration") and st.id:
                ids = [st.id.name]
            for n in ids:
                if n in names:
                    out.append(f"'{n}' is declared twice in the same scope (lines {names[n]} and {st.loc.start.line})")
                else:
                    names[n] = st.loc.start.line

    def walk(node):
        if isinstance(node, list):
            for x in node:
                walk(x)
            return
        if not hasattr(node, "type"):
            return
        t = node.type
        if t in ("Program", "BlockStatement"):
            scope(node.body)
        if t in ("FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"):
            if getattr(node, "id", None):
                declared.add(node.id.name)
            for p in node.params or []:
                if p.type == "Identifier":
                    declared.add(p.name)
                elif p.type == "AssignmentPattern" and p.left.type == "Identifier":
                    declared.add(p.left.name)
        elif t == "ClassDeclaration" and node.id:
            declared.add(node.id.name)
        elif t == "VariableDeclarator" and node.id.type == "Identifier":
            declared.add(node.id.name)
        elif t == "CatchClause" and node.param is not None and node.param.type == "Identifier":
            declared.add(node.param.name)
        elif t == "CallExpression" and node.callee.type == "Identifier":
            called.setdefault(node.callee.name, node.loc.start.line)
        elif t == "AssignmentExpression" and node.left.type == "MemberExpression" and node.left.object.type == "Identifier" \
                and node.left.object.name == "window" and node.left.property.type == "Identifier":
            declared.add(node.left.property.name)      # window.foo = ...
        for k, v in vars(node).items():
            if k not in ("loc", "range") and (isinstance(v, list) or hasattr(v, "type")):
                walk(v)
    walk(tree)
    out += [f"{n}() is called (line {ln}) but defined nowhere" for n, ln in called.items() if n not in declared]
    return "; ".join(out[:8])


def _checked(p: Path, msg: str) -> str:
    if p.suffix.lower() in (".js", ".mjs"):
        prob = "; ".join(x for x in (js_problems(p.read_text(encoding="utf-8", errors="replace")), missing_ids(p)) if x)
        if prob:
            return msg + f"\nWARNING, the file is now broken: {prob}. Fix this first."
    return msg


def _functions(src: str):
    tree = esprima.parseScript(src, {"range": True})
    return [(st.id.name, st.range[0], st.range[1]) for st in tree.body if st.type == "FunctionDeclaration" and st.id]


_confirmed = {}      # replace_function calls refused once for dropping calls; the identical call again goes through


def _fn_names(code: str):
    return re.findall(r"(?m)^\s*(?:async\s+)?function\s+(\w+)\s*\(", code)


def _params(code: str):
    m = re.search(r"function\s+\w+\s*\(([^)]*)\)", code)
    return [p.split("=")[0].strip() for p in (m.group(1).split(",") if m else []) if p.strip()]


MARKUP = re.compile(r"</?(parameter|function|tool_call)\b|<parameter=|<\|tool_call")


def garbled(args: dict) -> bool:
    """Tool-call markup leaking into an argument means the call was cut up by the server's parser."""
    return any(isinstance(v, str) and MARKUP.search(v) for v in args.values())


# ---------- write guard (used by the bridge's write_file) ----------
def write_guard(p: Path, content: str, append: bool) -> str:
    """'' to allow, or a refusal: no rewriting a big existing code file from memory (it loses code)."""
    if append or not p.is_file() or p.suffix.lower() not in (".js", ".mjs", ".py", ".ts", ".html", ".css"):
        return ""
    size = p.stat().st_size
    if size > 6000 and len(content.encode("utf-8")) < size * 0.9:
        return ("Refused: this would rewrite a large existing file with less code than it has, which loses code. "
                "Change it with replace_function (whole functions), add_function (new ones) or edit_file (a few exact lines).")
    return ""


# ---------- tools ----------
async def read_lines(path: str, start: int = 1, end: int = 0) -> str:
    p = resolve(path)
    if not p.is_file():
        return f"No such file: {path}"
    lines = p.read_text(encoding="utf-8", errors="replace").split("\n")
    start = max(1, int(start or 1)); end = min(len(lines), int(end or len(lines)))
    if end - start > 600:
        end = start + 600
    return (f"{_rel(p)}: {len(lines)} lines; lines {start}-{end} (the 'N| ' prefixes are not part of the file)\n"
            + "\n".join(f"{i}| {l}" for i, l in enumerate(lines[start - 1:end], start)))


async def edit_file(path: str, old: str, new: str, replace_all: bool = False) -> str:
    if old == new:
        return "No change: old and new are identical. Move on to the next item."
    p = resolve(path)
    if not p.is_file():
        return f"No such file: {path}"
    s = p.read_text(encoding="utf-8", errors="replace"); n = s.count(old)
    if not old:
        return "Refused: old is empty."
    if n == 0:      # show the closest region, so the model copies the real text instead of guessing again
        lines, k = s.split("\n"), max(1, old.count("\n") + 1)
        first = old.strip().split("\n")[0].strip()
        best = max(range(len(lines)), key=lambda i: difflib.SequenceMatcher(None, lines[i].strip(), first).ratio())
        a, b = max(0, best - 2), min(len(lines), best + k + 3)
        return (f"Not found: old text does not occur exactly. Closest part of the file (lines {a + 1}-{b}); copy from it exactly, "
                "without the 'N| ' prefixes, or use replace_function for a whole function:\n"
                + "\n".join(f"{i + 1}| {lines[i]}" for i in range(a, b)))
    if n > 1 and not replace_all:
        return f"old text occurs {n} times; include more surrounding lines to make it unique, or set replace_all."
    after = s.replace(old, new) if replace_all else s.replace(old, new, 1)
    if p.suffix.lower() in (".js", ".mjs") and esprima:
        try:
            lost = sorted({x for x, _, _ in _functions(s)} - {x for x, _, _ in _functions(after)})
        except Exception:
            lost = []
        if lost:
            return (f"Refused: this edit would delete the function(s) {', '.join(lost)}. To add a new function use add_function; "
                    "to rewrite one use replace_function with its own name. Nothing was changed.")
    if before_edit:
        before_edit(p)
    p.write_text(after, encoding="utf-8")
    return _checked(p, f"Edited {_rel(p)} ({n if replace_all else 1} place(s)).")


async def list_functions(path: str) -> str:
    p = resolve(path)
    if not p.is_file():
        return f"No such file: {path}"
    src = p.read_text(encoding="utf-8", errors="replace")
    try:
        fns = _functions(src)
    except Exception as e:
        return f"Cannot parse {path}: {e}"
    line = lambda off: src.count("\n", 0, off) + 1
    seen, rows = {}, []
    for n, a, b in fns:
        seen[n] = seen.get(n, 0) + 1
        rows.append(f"{n}({', '.join(_params(src[a:b]))})  lines {line(a)}-{line(b)}" + (f"  DUPLICATE #{seen[n]}" if seen[n] > 1 else ""))
    return f"{_rel(p)}: {len(fns)} top-level functions\n" + "\n".join(rows)


async def replace_function(path: str, name: str, code: str, occurrence: int = 1) -> str:
    p = resolve(path)
    if not p.is_file():
        return f"No such file: {path}"
    src = p.read_text(encoding="utf-8", errors="replace")
    try:
        hits = [(a, b) for n, a, b in _functions(src) if n == name]
    except Exception as e:
        return f"Cannot parse {path} (fix the syntax error first with edit_file): {e}"
    if not hits:
        return f"No top-level function named {name}. Use list_functions; to add a new one use add_function."
    names = _fn_names(code)
    if code.strip() and (not names or names[0] != name):
        return (f"Refused: the new code must define function {name} itself (it defines {names[0] if names else 'nothing'}). "
                "To add a NEW function use add_function. Nothing was changed.")
    occurrence = int(occurrence or 1)
    if occurrence > len(hits):
        return f"{name} is defined only {len(hits)} time(s)."
    a, b = hits[occurrence - 1]
    if code.strip():
        if len(code.strip()) < 0.5 * (b - a) and (b - a) > 800:
            return (f"Refused: your {name} is less than half the size of the current one ({len(code.strip())} vs {b - a} chars), so it "
                    "would drop existing behaviour. Keep all of it; to change a few lines use edit_file. Nothing was changed.")
        old_p, new_p = _params(src[a:b]), _params(code)
        # calls the old version made that the new one no longer makes (a rewrite from memory drops setup steps)
        calls = lambda c: set(re.findall(r"\b([a-zA-Z_]\w*)\s*\(", re.sub(r"//[^\n]*|/\*.*?\*/", "", c, flags=re.S))) - {"if", "for", "while", "switch", "catch", "function", "return"}
        dropped = sorted(n for n in calls(src[a:b]) - calls(code) if n in {x for x, _, _ in _functions(src)})
        confirm_key = (str(p), name, code.strip())
        if dropped and _confirmed.get(confirm_key) != dropped:
            if len(_confirmed) > 200:
                _confirmed.clear()
            _confirmed[confirm_key] = dropped
            return (f"Refused (check first): your new {name} no longer calls {', '.join(dropped)}, which the current one does. If you rewrote it from "
                    "memory, read the current function (read_lines) and keep everything it does. If dropping these is really intended, send exactly "
                    "the same replace_function call again to confirm. Nothing was changed.")
        top_vars = set(re.findall(r"(?m)^(?:let|var|const)\s+(\w+)", src)) | {x for line in re.findall(r"(?m)^(?:let|var|const)\s+(.+);", src) for x in re.findall(r"(?:^|,)\s*(\w+)\s*(?==|,|$)", line)}
        shadow = [x for x in new_p[len(old_p):] if x in top_vars]
        if shadow:
            return (f"Refused: the new parameter(s) {', '.join(shadow)} have the same name as global variable(s), so inside {name} they would hide "
                    "the globals (and callers do not pass them, so they would be undefined). Use the globals directly. Nothing was changed.")
        if new_p[:len(old_p)] != old_p:
            return (f"Refused: {name} takes ({', '.join(old_p)}) and other code calls it that way; yours takes ({', '.join(new_p)}). "
                    "Keep the existing parameters in order (new ones may be added at the end). Nothing was changed.")
    if before_edit:
        before_edit(p)
    p.write_text(src[:a] + code.strip() + src[b:], encoding="utf-8")
    return _checked(p, f"{'Replaced' if code.strip() else 'Deleted'} function {name} (definition #{occurrence} of {len(hits)}).")


async def add_function(path: str, code: str, before: str = "") -> str:
    p = resolve(path)
    if not p.is_file():
        return f"No such file: {path}"
    src = p.read_text(encoding="utf-8", errors="replace")
    try:
        fns = _functions(src)
    except Exception as e:
        return f"Cannot parse {path} (fix the syntax error first): {e}"
    clash = [n for n in _fn_names(code) if n in {x for x, _, _ in fns}]
    if clash:
        return f"Refused: {', '.join(clash)} already exist(s). Use replace_function to change an existing function. Nothing was changed."
    if before_edit:
        before_edit(p)
    if before:
        m = re.search(r"(?:function\s+)?(\w+)", before.strip()); before = m.group(1) if m else before
        hit = [a for n, a, _ in fns if n == before]
        if not hit:
            return f"No top-level function named {before}."
        p.write_text(src[:hit[0]] + code.strip() + "\n\n" + src[hit[0]:], encoding="utf-8")
    else:
        p.write_text(src.rstrip() + "\n\n" + code.strip() + "\n", encoding="utf-8")
    return _checked(p, f"Added {', '.join(_fn_names(code)) or 'code'} to {_rel(p)}.")


def missing_ids(js_file: Path) -> str:
    """Element ids the script looks up (getElementById('x'), querySelector('#x')) that no .html file in its folder has,
    and that the script does not create itself. Such a lookup returns null and the code crashes when it runs."""
    folder = js_file.parent
    html = " ".join(h.read_text(encoding="utf-8", errors="replace") for h in folder.glob("*.htm*"))
    if not html:
        return ""
    src = js_file.read_text(encoding="utf-8", errors="replace")
    have = set(re.findall(r"""\bid\s*=\s*["']([\w-]+)["']""", html)) | set(re.findall(r"""\.id\s*=\s*["'`]([\w-]+)["'`]""", src)) \
        | set(re.findall(r"""\bid\s*=\s*\\?["']([\w-]+)\\?["']""", src))      # ids the script sets or writes into HTML strings
    used = re.findall(r"""getElementById\(\s*["'`]([\w-]+)["'`]\s*\)|querySelector\(\s*["'`]#([\w-]+)["'`]\s*\)""", src)
    miss = sorted({a or b for a, b in used} - have)
    return (f"element id(s) {', '.join(repr(m) for m in miss[:6])} are looked up but exist in no .html page here "
            "(getElementById returns null, so the code crashes when it runs)") if miss else ""


async def check_code(path: str) -> str:
    p = resolve(path)
    files = [p] if p.is_file() else sorted(x for x in p.rglob("*.js") if "node_modules" not in x.parts) if p.is_dir() else []
    if not files:
        return f"No such file or folder: {path}"
    rows = []
    for f in files[:30]:
        prob = js_problems(f.read_text(encoding="utf-8", errors="replace")) if f.suffix.lower() in (".js", ".mjs") else ""
        if f.suffix.lower() in (".js", ".mjs"):
            ids = missing_ids(f)
            prob = "; ".join(x for x in (prob, ids) if x)
        rows.append(f"{_rel(f)}: {prob or 'OK (parses; no duplicate declarations; every called function is defined)'}")
    return "\n".join(rows)


# ---------- test_page: a hidden Edge driven over the DevTools protocol ----------
# Google's chrome-headless-shell (portable, made for automated testing) first, Microsoft Edge as a fallback.
EDGE = next((x for x in (r"D:\LocalAI\tools\chrome-headless-shell\chrome-headless-shell-win64\chrome-headless-shell.exe",
                         r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                         r"C:\Program Files\Microsoft\Edge\Application\msedge.exe") if Path(x).exists()), None)
DEVTOOLS_PORT = 9339
_edge = None
_edge_failed = 0      # time of the last failed start: do not wait for it again for 5 minutes
_edge_lock = threading.Lock()


def _devtools(path: str, method: str = "GET"):
    req = urllib.request.Request(f"http://127.0.0.1:{DEVTOOLS_PORT}{path}", method=method)
    return json.loads(urllib.request.urlopen(req, timeout=3).read())


def _ensure_edge():
    global _edge
    with _edge_lock:
        try:
            _devtools("/json/version"); return
        except Exception:
            pass
        if not EDGE:
            raise RuntimeError("Microsoft Edge was not found, so pages cannot be tested.")
        profile = Path(r"D:\LocalAI\tmp\agent-browser"); profile.mkdir(parents=True, exist_ok=True)
        # its own profile (none of your sign-ins), headless, software WebGL, muted; only reachable from this PC
        _edge = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={DEVTOOLS_PORT}", "--remote-debugging-address=127.0.0.1",
                                  f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check", "--mute-audio",
                                  "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-extensions",
                                  "--autoplay-policy=no-user-gesture-required", "about:blank"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x08000000)
        for _ in range(40):
            time.sleep(0.25)
            try:
                _devtools("/json/version"); return
            except Exception:
                pass
        raise RuntimeError("The hidden test browser did not start.")


async def test_page(path: str, script: str = "", wait_ms: int = 1500) -> str:
    """Open a workspace page, wait, optionally run `script` (async JS; its return value is reported), report errors."""
    import websockets
    p = resolve(path)
    if not p.is_file() or p.suffix.lower() not in (".html", ".htm"):
        return f"test_page needs an .html file in the workspace; {path} is not one."
    global _edge_failed
    if os.environ.get("AGENT_NO_BROWSER") == "1":      # page testing switched off for this process
        return ("test_page is switched off for this run. Do not call it again; "
                "check the code with check_code and by reading it instead.")
    if _edge_failed and time.time() - _edge_failed < 300:
        return ("test_page is unavailable right now (the hidden test browser cannot start here). Do not call it again; "
                "check the code with check_code and by reading it instead.")
    try:
        await asyncio.to_thread(_ensure_edge)
        tab = await asyncio.to_thread(_devtools, "/json/new?about:blank", "PUT")
    except Exception as e:
        _edge_failed = time.time()
        return (f"test_page is unavailable: the hidden test browser could not start ({e}). Do not call it again; "
                "check the code with check_code and by reading it instead.")
    _edge_failed = 0
    errors, logs, result = [], [], None
    msg_id = 0
    try:
        async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=2**24) as ws:
            pending = {}

            async def send(method, params=None):
                nonlocal msg_id
                msg_id += 1; fut = asyncio.get_running_loop().create_future(); pending[msg_id] = fut
                await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
                return fut

            loaded = asyncio.Event()

            async def reader():
                async for raw in ws:
                    m = json.loads(raw)
                    if "id" in m and m["id"] in pending:
                        pending.pop(m["id"]).set_result(m)
                        continue
                    meth, prm = m.get("method"), m.get("params", {})
                    if meth == "Runtime.exceptionThrown":
                        d = prm["exceptionDetails"]; ex = d.get("exception", {})
                        desc = (ex.get("description") or d.get("text") or "error").split("\n")
                        where = f" ({Path(d.get('url', '')).name}:{d.get('lineNumber', 0) + 1})" if d.get("url") else ""
                        errors.append(" | ".join(desc[:3]) + where)
                    elif meth == "Runtime.consoleAPICalled":
                        txt = " ".join(str(a.get("value", a.get("description", ""))) for a in prm.get("args", []))
                        (errors if prm.get("type") == "error" else logs).append(f"console.{prm.get('type')}: {txt[:300]}")
                    elif meth == "Log.entryAdded" and prm["entry"].get("level") == "error":
                        e = prm["entry"]; errors.append(f"{e.get('text', '')[:300]} {e.get('url', '')}".strip())
                    elif meth == "Page.loadEventFired":
                        loaded.set()
            rd = asyncio.create_task(reader())
            for meth in ("Runtime.enable", "Log.enable", "Page.enable"):
                await (await send(meth))
            await (await send("Page.navigate", {"url": p.resolve().as_uri()}))
            try:
                await asyncio.wait_for(loaded.wait(), 20)
            except asyncio.TimeoutError:
                errors.append("The page did not finish loading within 20 s.")
            await asyncio.sleep(max(0, min(int(wait_ms or 0), 15000)) / 1000)
            if script and script.strip():
                s = script.strip().rstrip(";")
                if re.match(r"^(async\s*)?(\(\s*[\w\s,]*\)\s*=>|\w+\s*=>|function\b)", s):      # a function was given: call it
                    expr = "(async () => { return await (" + s + ")(); })()"
                else:
                    expr = "(async () => {\n" + script + "\n})()"
                try:
                    r = await asyncio.wait_for(await send("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True}), 60)
                    res = r.get("result", {})
                    if "exceptionDetails" in res:
                        d = res["exceptionDetails"]; ex = d.get("exception", {})
                        result = "THE TEST SCRIPT THREW: " + " | ".join((ex.get("description") or d.get("text", "")).split("\n")[:3])
                    else:
                        v = res.get("result", {})
                        result = json.dumps(v.get("value"), ensure_ascii=False)[:3000] if "value" in v else v.get("description", "undefined")
                except asyncio.TimeoutError:
                    result = "THE TEST SCRIPT DID NOT FINISH within 60 s (an endless loop, or a promise that never settles)."
                await asyncio.sleep(0.3)
            rd.cancel()
    except Exception as e:
        errors.append(f"test browser problem: {type(e).__name__}: {e}")
    finally:
        try:
            await asyncio.to_thread(_devtools, f"/json/close/{tab['id']}")
        except Exception:
            pass
    uniq = list(dict.fromkeys(errors))
    out = [f"Tested {_rel(p)} in a hidden browser."]
    out.append(f"ERRORS ({len(errors)}):\n" + "\n".join("  " + e for e in uniq[:15]) if errors else "No errors.")
    if logs:
        out.append("Console:\n" + "\n".join("  " + l for l in list(dict.fromkeys(logs))[:15]))
    if result is not None:
        out.append("Test script result: " + result)
    return "\n".join(out)


TOOLS = {"read_lines": read_lines, "edit_file": edit_file, "list_functions": list_functions, "replace_function": replace_function,
         "add_function": add_function, "check_code": check_code, "test_page": test_page}
ALLOWED = {"read_lines": {"path", "start", "end"}, "edit_file": {"path", "old", "new", "replace_all"}, "list_functions": {"path"},
           "replace_function": {"path", "name", "code", "occurrence"}, "add_function": {"path", "code", "before"},
           "check_code": {"path"}, "test_page": {"path", "script", "wait_ms"}}

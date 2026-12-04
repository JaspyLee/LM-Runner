"""The coding pair working as a team, for LM Chat's Agent mode (served by gufo-search-bridge.py at POST /pair-agent).

    Chadrock (planner, 8084)  reads the project and splits the request into small steps, each with acceptance
                              criteria and an optional test script for test_page
    Qwen3-Coder (writer, 8083) does one step at a time with the guarded code tools, in a fresh small context
    automatic checks           check_code on the project, test_page on the entry page (with the step's test script)
    Chadrock (reviewer)        reads the diff and the check results, may read code and run its own tests, and
                              either passes the step or sends specific problems back to the writer (3 rounds at most)
    a step that still fails is reverted, so the project is never left broken.

Progress goes out as events (dicts) through emit(); the bridge streams them to the page as server-sent events.
Run from a console for testing:  python -I pair_agent.py "<request>"   (prints the events)
"""
import asyncio
import difflib
import json
import re
import sys
import time
from pathlib import Path

import httpx
import logging
logging.getLogger("httpx").setLevel(logging.WARNING)      # no line per model request in the bridge log

import os
# Which servers play which role (any two OpenAI-compatible servers work; both roles may point at one server).
WRITER_URL = os.environ.get("PAIR_WRITER_URL", "http://127.0.0.1:8083/v1/chat/completions")
PLANNER_URL = os.environ.get("PAIR_LEAD_URL", "http://127.0.0.1:8084/v1/chat/completions")
WRITER_NAME = os.environ.get("PAIR_WRITER_NAME", "Qwen3-Coder")
LEAD_NAME = os.environ.get("PAIR_LEAD_NAME", "Chadrock")
WRITER_THINK = os.environ.get("PAIR_WRITER_THINK") == "1"      # thinking models may write better with it on
# The model name sent with each request: llama.cpp servers ignore it, Lemonade (13305) picks its loaded model by it.
WRITER_MODEL = os.environ.get("PAIR_WRITER_MODEL", "x")
LEAD_MODEL = os.environ.get("PAIR_LEAD_MODEL", "x")
TOOLS = {}            # name -> async function, set by the bridge (its own TOOLS, which include agent_code's)
WORKSPACE = None
resolve = None
PROGRESS_TOOLS = {"write_file", "edit_file", "replace_function", "add_function", "create_file", "append_file", "delete_lines",
                  "insert_lines", "generate_views", "views_to_mesh", "segment_parts"}      # calls that produce something (blender_run: if it saves/renders/exports)
TEXT_EXT = {".js", ".mjs", ".html", ".htm", ".css", ".json", ".py", ".md", ".txt", ".ts", ".svg"}


def spec(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
READ_TOOLS = [
    spec("list_files", "List files in the workspace (or a folder in it).", {"path": S}, []),
    spec("read_lines", "Read a file with line numbers ('N| ' prefixes are not part of the file). start/end optional, at most 600 lines per call.", {"path": S, "start": I, "end": I}, ["path"]),
    spec("list_functions", "List the top-level functions of a .js file with their parameters and line ranges.", {"path": S}, ["path"]),
    spec("check_code", "Check a .js file or a folder: syntax errors, names declared twice, calls to functions defined nowhere.", {"path": S}, ["path"]),
    spec("test_page", "Open a workspace .html page in a hidden browser and report errors. Optional script: async JavaScript run in the page after it loads "
         "(it can call the page's functions and simulate frames); return a small JSON-able summary from it. Keep it under 60 s, no endless loops.",
         {"path": S, "script": S, "wait_ms": I}, ["path"]),
]
WRITE_TOOLS = [
    spec("edit_file", "Replace an exact, unique piece of text in a file (a few lines; copy it exactly from read_lines without the 'N| ' prefixes).", {"path": S, "old": S, "new": S, "replace_all": B}, ["path", "old", "new"]),
    spec("replace_function", "Rewrite one whole top-level function of a .js file, found by name: code is the complete new function with the same name and parameters. No old text needed.", {"path": S, "name": S, "code": S}, ["path", "name", "code"]),
    spec("add_function", "Add NEW top-level function(s) to a .js file, before an existing function (before = its bare name) or at the end.", {"path": S, "code": S, "before": S}, ["path", "code"]),
    spec("write_file", "Create a NEW file (or a small one). Large existing code files cannot be rewritten: change them with the other tools.", {"path": S, "content": S}, ["path", "content"]),
]

PLANNER_SYS = """You are the lead developer of a two-model coding team working in a folder of the user's workspace. You plan and you review; a coding model (the writer) makes the changes. The writer is good at writing code but needs precise, small steps: name the files, the functions to add or change, and the exact behaviour (numbers, names, conditions). Use the read tools first to learn the project; never guess what the code contains.

Rules for the plan:
- 1 to 6 steps, each small enough to do with a handful of edits, in an order where every step leaves the project working.
- First list EVERY requirement of the user's request in "requirements", one per item, keeping exact numbers and details (distances, times, keys, colours, texts): nothing in the request may go missing. Each requirement must be covered by the acceptance items of some step.
- Each step: "title", "instructions" (what to change, precisely, including function names), "acceptance" (a LIST of checkable facts, each one specific: name the numbers and behaviour), and, when the project has an .html page, "test_script": async JavaScript that test_page runs in the page to prove the step works (call the page's own functions, simulate frames or clicks, and RETURN a small object with the facts to check; must finish in under 60 s). The script runs in the page like any other script: the page's top-level variables and functions are used directly by name (e.g. player, startGame(), gameLoop(t)), never as properties of an object named after a file (there is no "starfox" or "game" object unless the code defines one). Check behaviour, not just values: e.g. dispatch key events, advance frames, then return how far something moved. Try your test_script with test_page before you put it in the plan when you can.
- Writing test scripts: they run in the page's global scope after it loads, so top-level variables and functions of the page's scripts are reachable BY NAME (`scene`, `player`, `gameLoop`); variables declared with let/const are NOT properties of `window`, so never use `window.scene`. If the app needs starting (a start button or a start function), start it first in the script (for example call its start function, or click the button). To simulate time, call the page's own update/loop function in a for loop with increasing timestamps rather than waiting. Read the code to get the real names first.
- If the request is unclear or impossible, say so in "notes" and plan what can be done.
- Keep the user's project original: do not copy names, characters, levels or assets from existing commercial games.

Answer with ONLY a JSON object in a ```json block:
{"project": "<folder in the workspace>", "entry": "<path of the .html page to test, or empty>", "notes": "...", "requirements": ["...", "..."], "steps": [{"title": "...", "instructions": "...", "acceptance": ["...", "..."], "test_script": "..."}]}"""

REVIEW_SYS = """You are the lead developer and a strict reviewer. Assume the writer missed something until the code proves otherwise. You get the work to review, a numbered list of acceptance items, the writer's summary, the diff and the automatic check results (code check, page test).

Check EVERY acceptance item on its own: find the code that makes it true (or the test result that shows it) and quote where it is (file, function, line). The writer's summary is a claim, not evidence. An item counts as met only when the code really does it, with the exact numbers and behaviour named in the item (for example "slides 6 units" is not met by code that moves 4; "spins" is not met if nothing changes the rotation; "cannot be hurt" is not met unless the damage code checks for it). Also report real bugs in the diff (wrong logic, broken existing behaviour, things that are never called). You may use the read tools and test_page (with your own script) to verify. Judge each item by its plain meaning: do not fail it over layout or pixel details, naming or style that the item does not state. Do not ask for extras.

If the test script itself is wrong (it uses names the page does not have, like an object named after the file, or checks something the step did not ask for), do not ask the writer to change the code to suit it: give a corrected script in "test_script" (page globals are used directly by name; let/const globals are NOT on window, so never window.x; start the app first if it needs starting, e.g. call its start function) and judge the items from the code.

Answer with ONLY a JSON object in a ```json block, one entry per acceptance item, in order:
{"criteria": [{"item": "<the acceptance item>", "met": true or false, "evidence": "<file/function/line that does it, or what is missing>"}], "problems": ["<other real bugs, specific and actionable>"], "test_script": "<only if the step's test script was wrong: a corrected one>"}"""

WRITER_SYS = """You are the writer in a two-model coding team. You do ONE step of a plan in a project folder of the user's workspace, using the tools.
- Read the code you will change first (read_lines, list_functions).
- New function: add_function. Rewrite a function: replace_function with the same name and parameters (other code calls it). Small change: edit_file with a short, exact old text copied from read_lines. Never rewrite a whole existing file.
- When a tool says the file is broken, refused your change, or did not find your text, fix that before anything else.
- Never change the game's code just to make a test script pass when the test itself is wrong (for example it uses an object the code does not have); do the step as described and say in your summary what is wrong with the test.
- When done, run check_code on what you changed (and test_page on the page if there is one) and fix what it reports.
- Then reply with a short summary of what you changed (no tool call). Do only this step; do not add other features."""


class Stopped(Exception):
    pass


SOLO_SYS = """You are a careful developer working alone on a project folder in the user's workspace, using the tools.
- Read the code you will change first (read_lines, list_functions); never guess what it contains.
- New function: add_function. Rewrite a function: replace_function with the same name and parameters. Small change: edit_file with a short, exact old text copied from read_lines. Never rewrite a whole existing file.
- When a tool says the file is broken, refused your change, or did not find your text, fix that before anything else.
- When done, run check_code, and test_page on the page with a script that proves the request works (page globals are reachable by name; start the app first); fix what they report.
- Then reply with a short summary of what you changed (no tool call). Do only what was asked."""


class PairAgent:
    def __init__(self, emit, stop=lambda: False, think=True):
        self.emit, self.stop, self.think = emit, stop, think
        self.client = httpx.Client(timeout=httpx.Timeout(1800, connect=10))
        self.tokens = {"planner": 0, "writer": 0}

    # ---------- model calls ----------
    def chat(self, who, messages, tools=None, max_tokens=16000, think=None):
        if self.stop():
            raise Stopped()
        url = PLANNER_URL if who != "writer" else WRITER_URL
        if think is None:
            think = WRITER_THINK if who == "writer" else bool(self.think)
        body = {"model": WRITER_MODEL if who == "writer" else LEAD_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3 if who == "writer" else 0.4,
                "chat_template_kwargs": {"enable_thinking": think}}
        if tools:
            body["tools"] = tools
        for attempt in range(3):
            try:
                r = self.client.post(url, json=body)
                if r.status_code == 200:
                    j = r.json()
                    self.tokens["writer" if who == "writer" else "planner"] += j.get("usage", {}).get("completion_tokens", 0)
                    return j["choices"][0]
                err = r.text[:300]
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}: {e}"
            if "Failed to parse tool call" in err and attempt < 2:      # a cut-off or garbled tool call: ask again
                messages = messages + [{"role": "user", "content": "Your last tool call could not be parsed (it was cut off or garbled). Send it again, smaller: split big code into several calls."}]
                body["messages"] = messages
                continue
            time.sleep(2)
        raise RuntimeError(f"The {'writer' if who == 'writer' else 'planner'} model did not answer: {err}")

    def tool(self, name, args):
        fn = TOOLS.get(name)
        if not fn:
            return f"Unknown tool {name}."
        try:
            return str(asyncio.run(fn(**args)))
        except TypeError:
            return "Tool call failed: wrong or missing arguments."
        except ValueError as e:
            return f"Refused: {e}"
        except Exception as e:
            return f"Tool call failed: {type(e).__name__}: {str(e)[:200]}"

    def loop(self, who, messages, tools, rounds, label):
        """A tool loop for one model; returns its final text. Guards: repeated identical calls, garbled calls,
        replies that get stuck repeating themselves, and a context kept small by trimming old tool results."""
        seen, nudges, skips, pictures = {}, 0, 0, []
        results, probes, idle = {}, [], 0      # earlier results by call; earlier read-only Blender scripts; steps since real progress
        allowed = {t["function"]["name"] for t in tools}
        for rnd in range(rounds):
            tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
            for i in tool_idx[:-6]:
                if len(messages[i]["content"]) > 1500:
                    messages[i]["content"] = messages[i]["content"][:300] + "\n[older result trimmed; call the tool again if you need it]"
            img_idx = [i for i, m in enumerate(messages) if isinstance(m.get("content"), list)]
            for i in img_idx[:-2]:      # pictures are big: keep the latest two image messages, older ones become a note
                names = [p["text"] for p in messages[i]["content"] if p.get("type") == "text" and p["text"].startswith("Image:")]
                messages[i] = {"role": "user", "content": "[images viewed earlier, no longer attached: " + ", ".join(names) + "]"}
            last = rnd == rounds - 1
            try:
                ch = self.chat(who, messages, None if last else tools)
            except RuntimeError as e:      # the server could not parse a garbled tool call, even after retries
                if "parse tool call" not in str(e) or nudges >= 3:
                    raise
                nudges += 1
                self.emit({"type": "tool", "who": label, "name": "garbled call", "args": {}, "result": "the server could not parse a tool call; asked again", "bad": True})
                messages.append({"role": "user", "content": "Your last tool call could not be parsed (broken JSON, often a long code string with an "
                                                            "unescaped quote). Nothing was applied. Send it again, smaller: change one function at a time."})
                continue
            msg = ch["message"]; calls = msg.get("tool_calls") or []
            text = re.sub(r"</?think>", "", msg.get("content") or "").strip()
            if not calls and not last and "<function=" in text:      # the server missed a tool call written as text: parse it
                calls = _xml_calls(text)
                text = _strip_calls(text)
            elif last:      # tools are off on the last round: a call written as text is not a report
                text = _strip_calls(text)
            if not calls and last and not text.strip():      # ran out of rounds mid-work: ask for the report, tools off
                messages.append({"role": "user", "content": "You are out of steps; tools are off. Write your final report now as plain text: what you made, the files, and what you observed."})
                text = _answer(self.chat(who, messages, None, think=False)["message"])
                return text
            if not calls:
                lines = [l.strip() for l in text.split("\n") if l.strip()]
                stuck = len(lines) > 6 and max(lines.count(l) for l in set(lines)) > 3
                if (stuck or ch.get("finish_reason") == "length") and nudges < 2 and not last:
                    nudges += 1
                    messages += [{"role": "assistant", "content": text[:400]},
                                 {"role": "user", "content": "Your reply got stuck repeating itself or was cut off. Continue the work with the tools, then give a short final answer."}]
                    continue
                return text
            messages.append({"role": "assistant", "content": text or None, "tool_calls": calls})
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = None
                key = name + (c["function"].get("arguments") or "")
                if name == "view_image" and isinstance(args, dict):      # the same file names after a re-render are a new look
                    try:
                        key += "|" + ",".join(str(resolve(x.strip()).stat().st_mtime) for x in str(args.get("path", "")).split(",") if x.strip())
                    except Exception:
                        pass
                seen[key] = seen.get(key, 0) + 1
                if args is None:
                    res = "Your arguments were not valid JSON (probably cut off). Send the call again; split big code into several calls."
                elif name not in allowed:
                    res = f"Tool {name} is not available here. Use: {', '.join(sorted(allowed))}."
                elif seen[key] > 1 and key in results:      # the same call again: hand back what it gave before, don't redo it
                    res = "Same call as before; nothing was run again. Its earlier result:\n" + results[key][:3000]
                    skips += 1
                else:
                    script = str(args.get("script", "")) if name == "blender_run" else ""
                    writes = bool(re.search(r"save_blend|export_glb|render_views", script))
                    near = None
                    if script and not writes:      # a measuring script almost identical to an earlier one
                        near = next((r for s, r in probes if difflib.SequenceMatcher(None, s, script).ratio() > 0.95), None)
                    if near is not None:
                        res = "This measuring script is almost identical to one you already ran; nothing was run again. Its result:\n" + near[:3000]
                        skips += 1
                    else:
                        res = self.tool(name, args); skips = 0
                        results[key] = res
                        if script and not writes:
                            probes.append((script, res))
                    ok = not re.match(r"(Refused|Rejected|Tool call failed|No such|Blender script \S+ FAILED)", res)
                    if ok and (name in PROGRESS_TOOLS or (name == "blender_run" and writes)):
                        idle = 0
                    else:
                        idle += 1
                self.emit({"type": "tool", "who": label, "name": name, "args": _short_args(args or {}), "result": res.split("\n")[0][:200],
                           "bad": bool(re.match(r"(Refused|Not found|Rejected|Tool call failed|No such|Skipped|Cannot parse|Unknown)", res))
                                  or (name not in ("read_lines", "read_file") and ("WARNING, the file is now broken" in res or "ERRORS (" in res or "THE TEST SCRIPT" in res))})
                if res.startswith("IMAGE_ATTACHMENT:"):      # view_image: show the picture itself to a vision model
                    import base64
                    pth = Path(res.split(":", 1)[1])
                    pictures.append({"type": "image_url", "image_url": {"url": f"data:image/{pth.suffix.lstrip('.').lower().replace('jpg', 'jpeg')};base64,"
                                                                         + base64.b64encode(pth.read_bytes()).decode()}})
                    pictures.append({"type": "text", "text": f"Image: {args.get('path')}"})
                    res = f"The image {args.get('path')} is attached in the next message."
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": res})
            if pictures:
                messages.append({"role": "user", "content": pictures + [{"type": "text", "text": "These are the images you asked to view. Continue the task."}]})
                pictures = []
            if skips >= 6:      # stuck repeating the same call: end this attempt (the review sends it back with a clean slate)
                self.emit({"type": "tool", "who": label, "name": "stuck", "args": {}, "result": "kept repeating the same call; attempt ended", "bad": True})
                return "(stopped: I kept repeating the same tool call)"
            if skips >= 3:
                messages.append({"role": "user", "content": "You are repeating the same call. You already have what you need: make the change now"
                                                            + (" with a Blender script that saves its result." if "blender_run" in allowed else " with edit_file, replace_function or add_function.")})
            if idle in (8, 14, 20):      # many steps of looking and measuring without saving anything
                messages.append({"role": "user", "content": (
                    f"You have taken {idle} steps without saving, rendering or exporting anything. Stop measuring: you have enough numbers. "
                    "Do the next step of the task now and save it (save_blend), then render to check it." if "blender_run" in allowed else
                    f"You have taken {idle} steps without changing a file. Stop reading: make the next change now.")
                    + (" If one approach keeps failing, take a simpler one that still meets the task." if idle >= 14 else "")})
        return ""

    # ---------- project snapshots ----------
    def snapshot(self, folder):
        root = resolve(folder)
        if not root.is_dir():
            return {}
        return {p: p.read_text(encoding="utf-8", errors="replace") for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in TEXT_EXT and p.stat().st_size < 1_000_000}

    def diff(self, before, folder, limit=14000):
        after = self.snapshot(folder); out = []
        for p in sorted(set(before) | set(after)):
            a, b = before.get(p, ""), after.get(p, "")
            if a != b:
                rel = p.relative_to(WORKSPACE.resolve()).as_posix()
                out += difflib.unified_diff(a.splitlines(), b.splitlines(), rel, rel, n=2, lineterm="")
        text = "\n".join(out)
        return (text[:limit] + "\n[... diff cut here ...]") if len(text) > limit else text, \
            [p.relative_to(WORKSPACE.resolve()).as_posix() for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)]

    def restore(self, before, folder):
        for p in self.snapshot(folder):
            if p not in before:
                p.unlink()
        for p, text in before.items():
            p.write_text(text, encoding="utf-8")

    # ---------- the run ----------
    def run(self, request, history=""):
        t0 = time.time()
        self.emit({"type": "phase", "text": f"{LEAD_NAME} is reading the project and planning"})
        plan_msgs = [{"role": "system", "content": PLANNER_SYS},
                     {"role": "user", "content": (f"Earlier in this conversation:\n{history}\n\n" if history else "") + f"Request:\n{request}\n\n"
                                                 + self.overview(request) + "\n\nRead what you need (at most about 8 tool calls), then answer with the plan."}]
        plan_text = self.loop("planner", plan_msgs, READ_TOOLS, 10, LEAD_NAME)
        plan = _json_block(plan_text)
        for _ in range(2):      # exploring ran out, or it answered with something else: one turn without tools, plan only
            if plan and plan.get("steps"):
                break
            plan_msgs.append({"role": "assistant", "content": _strip_calls(plan_text)[:2000] or "(I was still reading the code.)"})
            plan_msgs.append({"role": "user", "content": "Stop reading now; tools are off. Write the plan from what you know, as ONLY the JSON object described, in a ```json block."})
            plan_text = _answer(self.chat("planner", plan_msgs, think=False)["message"])      # thinking off: it can use up the whole reply
            plan = _json_block(plan_text)
        if not plan or not plan.get("steps"):
            self.emit({"type": "done", "ok": False, "text": f"{LEAD_NAME} could not make a plan for this request.\n\n" + plan_text[:1500]}); return
        folder = str(plan.get("project") or ".").strip("/") or "."
        entry = str(plan.get("entry") or "").strip()
        steps = plan["steps"][:6]
        self.emit({"type": "plan", "project": folder, "entry": entry, "notes": plan.get("notes", ""),
                   "steps": [s.get("title", f"Step {i + 1}") for i, s in enumerate(steps)]})
        done, results = [], []
        start = self.snapshot(folder)
        n = len(steps)
        for i, st in enumerate(steps):      # results: (title, "passed" | "kept" | "reverted", open problems)
            title = st.get("title", f"Step {i + 1}")
            state, problems = self.do_step(i, n, st, folder, entry, request, done)
            results.append((title, state, "; ".join(problems)[:400]))
            if state != "reverted":
                done.append(title)
        # Final check against the whole request: requirements can get lost when the request is split into steps.
        reqs = [str(r) for r in (plan.get("requirements") or []) if str(r).strip()] or [request]
        for extra in range(2):
            missing = self.final_check(folder, request, reqs, start)
            if not missing:
                self.emit({"type": "phase", "text": f"{LEAD_NAME}: every requirement of the request is met"}); break
            fix = {"title": f"Fix-up: {len(missing)} requirement(s) not met yet",
                   "instructions": "These requirements of the request are not met by the code yet. Implement each one:\n- " + "\n- ".join(missing),
                   "acceptance": missing, "test_script": ""}
            i = len(steps); steps.append(fix); n = len(steps)
            state, problems = self.do_step(i, n, fix, folder, entry, request, done)
            results.append((fix["title"], state, "; ".join(problems)[:400]))
            if state != "reverted":
                done.append(fix["title"])
        ok = sum(1 for _, s, _ in results if s == "passed")
        lines = [f"**{ok} of {len(results)} steps passed review** in {folder} ({int(time.time() - t0)} s; {LEAD_NAME} wrote {self.tokens['planner']} tokens, {WRITER_NAME} {self.tokens['writer']})."]
        if plan.get("notes"):
            lines.append(f"Plan notes: {plan['notes']}")
        mark = {"passed": "✅", "kept": "⚠️ kept with open problems", "reverted": "↩️ reverted"}
        for title, s, why in results:
            lines.append(f"- {mark[s]} {title}" + ("" if s == "passed" else f": {why}"))
        if entry:
            lines.append(f"\nOpen `{entry}` from the workspace to try it.")
        self.emit({"type": "done", "ok": ok == len(results), "text": "\n".join(lines)})

    def solo(self, request):
        """Single-agent mode, for comparison: one model gets the request and the guarded tools, no plan and no review
        (like LM Chat's Agent mode with one model)."""
        t0 = time.time()
        msgs = [{"role": "system", "content": SOLO_SYS},
                {"role": "user", "content": f"Request:\n{request}\n\n" + self.overview(request)}]
        text = self.loop("writer", msgs, READ_TOOLS + WRITE_TOOLS, 40, WRITER_NAME)
        self.emit({"type": "done", "ok": True, "text": f"Solo run finished in {int(time.time() - t0)} s; {WRITER_NAME} wrote {self.tokens['writer']} tokens.\n\n{text[:1500]}"})

    def do_step(self, i, n, st, folder, entry, request, done):
        """One step: the writer works, the checks run, the lead reviews item by item; up to 3 rounds, else revert."""
        title = st.get("title", f"Step {i + 1}")
        acc = _items(st.get("acceptance"))
        self.emit({"type": "step", "i": i, "title": title, "state": "working"})
        before = self.snapshot(folder)
        files = ", ".join(p.relative_to(WORKSPACE.resolve()).as_posix() for p in sorted(before))[:800]
        ctx = (f"Project folder: {folder} (every path starts with '{folder}/'; the files are: {files})\nOverall request: {request}\n"
               + (f"Steps already done: {'; '.join(done)}\n" if done else "")
               + f"\nYOUR STEP ({i + 1} of {n}): {title}\n{st.get('instructions', '')}\n\nAcceptance (every item must hold):\n- " + "\n- ".join(acc))
        w_msgs = [{"role": "system", "content": WRITER_SYS}, {"role": "user", "content": ctx}]
        verdict, problems = "fix", []
        for cycle in range(3):
            summary = self.loop("writer", w_msgs, READ_TOOLS + WRITE_TOOLS, 25, WRITER_NAME)
            w_msgs.append({"role": "assistant", "content": summary or "(no summary)"})
            checks = self.check(folder, entry, st.get("test_script", ""))
            self.emit({"type": "check", "i": i, "text": checks[:600]})
            d, changed = self.diff(before, folder)
            if not changed:
                verdict, problems = "fix", ["Nothing was changed in the project for this step."]
            else:
                self.emit({"type": "phase", "text": f"{LEAD_NAME} is reviewing step {i + 1}"})
                verdict, problems, new_test = self.review(folder, f"STEP: {title}\n{st.get('instructions', '')}", acc, summary, checks, d, changed,
                                                          st.get("test_script", ""))
                if new_test and new_test.strip() != str(st.get("test_script", "")).strip():
                    st["test_script"] = new_test      # the lead corrected a broken test: use it from now on
                    self.emit({"type": "phase", "text": f"{LEAD_NAME} corrected the step's test script"})
            self.emit({"type": "review", "i": i, "cycle": cycle + 1, "verdict": verdict, "problems": problems})
            if verdict == "pass":
                break
            w_msgs.append({"role": "user", "content": "The lead developer reviewed your work. Fix these problems, then give a short summary:\n- " + "\n- ".join(problems)})
        if verdict == "pass":
            self.emit({"type": "step", "i": i, "title": title, "state": "passed"})
            return "passed", []
        # Out of rounds. Broken code is reverted; code that still loads and runs is kept (later steps may build on it,
        # and the final check of the whole request sends what is still missing back as a fix-up step).
        if not self.diff(before, folder)[1] or checks_bad(self.check(folder, entry, "")):
            self.restore(before, folder)
            self.emit({"type": "step", "i": i, "title": title, "state": "reverted", "problems": problems})
            return "reverted", problems
        self.emit({"type": "step", "i": i, "title": title, "state": "kept", "problems": problems})
        return "kept", problems

    def review(self, folder, what, acc, summary, checks, d, changed, test_script=""):
        """The lead marks every acceptance item met or not, with evidence. Returns (verdict, problems, corrected test)."""
        r_msgs = [{"role": "system", "content": REVIEW_SYS},
                  {"role": "user", "content": f"Project folder: {folder}\n{what}\n\nACCEPTANCE ITEMS (check each one):\n"
                                              + "\n".join(f"{k + 1}. {a}" for k, a in enumerate(acc))
                                              + (f"\n\nTHE STEP'S TEST SCRIPT:\n{test_script[:3000]}" if test_script else "")
                                              + f"\n\nWRITER'S SUMMARY:\n{(summary or '')[:1500]}\n\nAUTOMATIC CHECKS:\n{checks[:3000]}\n\nDIFF (files: {', '.join(changed)}):\n{d}"}]
        rv_text = self.loop("planner", r_msgs, READ_TOOLS, 8, LEAD_NAME)
        rv = _json_block(rv_text)
        for _ in range(2):      # no item-by-item review yet (still reading, prose, or a bare verdict): one turn without tools
            if rv and isinstance(rv.get("criteria"), list):
                break
            r_msgs += [{"role": "assistant", "content": _strip_calls(rv_text)[:2000] or "(I was still checking.)"},
                       {"role": "user", "content": "Stop checking now; tools are off. Give your review as ONLY the JSON object described, with one "
                                                   "\"criteria\" entry per acceptance item (met true/false and the evidence), in a ```json block."}]
            rv_text = _answer(self.chat("planner", r_msgs, think=False)["message"])
            rv = _json_block(rv_text)
        rv = rv or _salvage_review(rv_text) or {"verdict": "fix", "problems": ["(review could not be read) " + rv_text[:600]]}
        verdict, problems = _criteria_verdict(rv, acc)
        new_test = str(rv.get("test_script") or "").strip() if isinstance(rv, dict) else ""
        # The automatic checks outrank a lenient review, except a failing test script the lead has just corrected.
        if checks_bad(checks) and verdict == "pass" and not (new_test and "THE TEST SCRIPT" in checks and not checks_bad(checks.replace("THE TEST SCRIPT", ""))):
            verdict, problems = "fix", ["The automatic checks report problems: " + checks[:800]]
        if verdict == "fix" and not problems:
            problems = ["The reviewer found problems but did not list them; re-check every acceptance item and the automatic checks."]
        return verdict, problems[:8], new_test

    def final_check(self, folder, request, reqs, start):
        """After all steps: which requirements of the whole request does the code still not meet? (list of them)"""
        d, changed = self.diff(start, folder, limit=24000)
        if not changed:
            return reqs
        self.emit({"type": "phase", "text": f"{LEAD_NAME} is checking the whole request against the finished code"})
        checks = self.check(folder, "", "")
        verdict, problems, _ = self.review(folder, f"FINAL CHECK of the whole request:\n{request}", reqs, "(all steps done)", checks, d, changed)
        return [] if verdict == "pass" else problems

    def overview(self, request):
        """Workspace folders named in the request: their files and the functions of their .js files (with line ranges),
        so the planner can go straight to the parts it needs instead of reading everything."""
        root = WORKSPACE.resolve()
        named = [d for d in sorted(root.iterdir()) if d.is_dir() and d.name.lower() in request.lower()] if root.exists() else []
        if not named:
            return "Workspace folders: " + ", ".join(d.name for d in sorted(root.iterdir()) if d.is_dir())[:1500] if root.exists() else ""
        out = []
        for d in named[:2]:
            rel = d.relative_to(root).as_posix()
            out.append(f"PROJECT OVERVIEW of {rel}:\n" + self.tool("list_files", {"path": rel}))
            for js in sorted(d.rglob("*.js"))[:6]:
                out.append(self.tool("list_functions", {"path": js.relative_to(root).as_posix()})[:5000])
        return "\n\n".join(out)

    def check(self, folder, entry, script):
        out = [self.tool("check_code", {"path": folder})]
        if entry:
            out.append(self.tool("test_page", {"path": entry, "script": script or "", "wait_ms": 1500}))
        return "\n".join(out)


def checks_bad(checks):
    """True when check_code flagged a file or test_page reported errors / a failing test script."""
    code_rows = [l for l in checks.split("\n") if re.match(r"^\S+\.m?js: ", l)]
    return any(": OK" not in l for l in code_rows) or "ERRORS (" in checks or "THE TEST SCRIPT" in checks


def _xml_calls(text):
    """Qwen-style calls written as text: <tool_call><function=name><parameter=p>value</parameter>...</function></tool_call>."""
    calls = []
    for k, (name, body) in enumerate(re.findall(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", text, re.S)):
        args = {}
        for p, v in re.findall(r"<parameter=([\w-]+)>\n?(.*?)\n?</parameter>", body, re.S):
            v2 = v.strip()
            args[p] = int(v2) if re.fullmatch(r"-?\d+", v2) else (v2.lower() == "true") if v2.lower() in ("true", "false") else v
        calls.append({"id": f"xml{k}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
    return calls


def _items(acc):
    """Acceptance criteria as a list (plans give a list or one string)."""
    if isinstance(acc, list):
        return [str(a).strip() for a in acc if str(a).strip()] or ["The step's instructions are fully carried out."]
    parts = [p.strip(" -•\t") for p in re.split(r"\n+|;\s+", str(acc or "")) if p.strip(" -•\t")]
    return parts or ["The step's instructions are fully carried out."]


EVIDENCE = re.compile(r"\d|test|line|function|\w+\(|\b[a-z]+[A-Z]\w*|[#.][\w-]+|\w+\.(js|html|css)", re.I)      # a line number, a name in code, a file or a test


def _evidence(c):
    """The evidence a criteria entry gives, under whatever key the reviewer used; '' when it is only a bare yes."""
    ev = c.get("evidence")
    if not ev:
        ev = " ".join(str(v) for k, v in c.items() if k not in ("item", "criterion", "met") and isinstance(v, (str, int, float)))
    ev = str(ev or "").strip()
    return "" if re.fullmatch(r"(?i)(yes|done|met|ok|true|it does|implemented|see diff)\W*", ev) else ev


def _criteria_verdict(rv, acc):
    """Pass only when every acceptance item is marked met WITH evidence; an item marked met without evidence, or
    one the reviewer skipped, counts as not met."""
    crit = rv.get("criteria") if isinstance(rv.get("criteria"), list) else None
    problems = [str(p) for p in (rv.get("problems") or []) if str(p).strip()]
    # Remarks about the TEST SCRIPT are not problems with the writer's code (the lead fixes tests via "test_script").
    problems = [p for p in problems if not re.search(r"(?i)\b(the |step's )?test(ing)? script\b|\btest's\b|\bthe test (checks|uses|finds|returns|is)\b", p)]
    # Remarks the reviewer itself calls harmless are notes, not reasons to send the work back.
    problems = [p for p in problems if not re.search(r"(?i)functionally equivalent|not a (functional )?bug|cosmetic|is (still )?correct|is acceptable|"
                                                     r"consistent with|works correctly|minor (\w+ )?(concern|issue|note|quirk|nit)|style (issue|nit)|"
                                                     r"duplicate comment|not explicitly requested|"
                                                     r"no (functional )?(impact|problem)|harmless|likely fine|technically correct", p)]
    if crit is None:      # an old-style answer: fall back to its verdict
        return str(rv.get("verdict", "fix")).lower(), problems
    unmet = []
    for c in crit:
        if not isinstance(c, dict):
            continue
        item = str(c.get("item") or c.get("criterion") or "").strip()
        met = c.get("met") is True or str(c.get("met")).strip().lower() in ("true", "yes", "met", "1")
        ev = _evidence(c)
        if not met:
            unmet.append(f"Not met: {item}" + (f" ({ev})" if ev else ""))
        elif not ev or (len(ev) < 15 and not EVIDENCE.search(ev)):
            unmet.append(f"No evidence that this is met: {item}. Point to the code that does it, or implement it.")
    if len(crit) < len(acc):
        unmet.append(f"The review covered {len(crit)} of {len(acc)} acceptance items; the others were not checked.")
    return ("pass", []) if not unmet and not problems else ("fix", unmet + problems)


def _salvage_review(text):
    """A verdict from JSON that was cut off or slightly malformed: the verdict word and every complete problem string."""
    m = re.search(r'"verdict"\s*:\s*"(pass|fix)"', text or "")
    if not m:
        return None
    probs = []
    k = text.find('"problems"')
    if k >= 0:
        probs = [json.loads('"' + s + '"') for s in re.findall(r'"((?:[^"\\]|\\.){15,})"', text[k + 10:])]
    return {"verdict": m.group(1), "problems": probs}


def _answer(msg):
    """The reply's text; if the content is empty (thinking used up the reply), whatever JSON the reasoning holds."""
    text = _strip_calls(re.sub(r"</?think>", "", msg.get("content") or ""))
    if not text.strip() and msg.get("reasoning_content"):
        r = msg["reasoning_content"]; i = r.rfind("```json")
        text = r[i:] if i >= 0 else r[r.find("{"):] if "{" in r else ""
    return text


def _strip_calls(text):
    """Remove tool-call markup a model wrote as text (when its tools were off)."""
    return re.sub(r"<tool_call>.*?(</tool_call>|$)|<\|tool_call_start\|>.*?(<\|tool_call_end\|>|$)", "", text or "", flags=re.S).strip()


def _short_args(a):
    return {k: (v if not isinstance(v, str) or len(v) < 80 else v[:70].replace("\n", " ") + f"… ({len(v)} chars)") for k, v in a.items()}


def _json_block(text):
    if not text:
        return None
    for cand in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S) + [text[text.find("{"): text.rfind("}") + 1]]:
        try:
            return json.loads(cand)
        except Exception:
            try:      # models sometimes leave raw newlines inside strings
                return json.loads(re.sub(r"(?<!\\)\n", "\\n", cand))
            except Exception:
                continue
    return None


if __name__ == "__main__":      # console test: uses the bridge's tools by loading it as a module (without serving)
    import importlib.util
    here = Path(__file__).parent
    sp = importlib.util.spec_from_file_location("bridge", here / "gufo-search-bridge.py")
    br = importlib.util.module_from_spec(sp); sp.loader.exec_module(br)
    TOOLS.update(br.TOOLS); WORKSPACE = br.WORKSPACE; resolve = br._ws_path

    def show(e):
        t = e["type"]
        if t == "tool":
            print(f"  [{e['who']}] {e['name']} {json.dumps(e['args'], ensure_ascii=False)[:140]} -> {e['result'][:140]}{'  !!' if e['bad'] else ''}", flush=True)
        else:
            print(f"== {t}: " + json.dumps({k: v for k, v in e.items() if k != 'type'}, ensure_ascii=False)[:1500], flush=True)
    PairAgent(show, think=("--nothink" not in sys.argv)).run(" ".join(a for a in sys.argv[1:] if a != "--nothink"))

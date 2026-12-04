"""Empirical 4-task autonomous coding benchmark suite for iterating on LM-Coder with live Qwen4.

Tasks:
  1. bugfix_ledger      - 3 planted bugs across 2 modules (Decimal precision, quoted CSV, void balance update)
  2. feature_ttl_cache  - Add LRU eviction + injectable-clock TTL + stats() + tests + hidden grader
  3. refactor_pipeline  - Split monolithic pipeline.py into 3 submodules while preserving public API
  4. continuous_backlog - Hands-off 3-item backlog.md continuous autonomous execution + hidden grader
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lm_coder


def _py() -> str:
    return "python"


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content.lstrip("\n"), encoding="utf-8")


# ---------- Task 1: Multi-file Bugfix ----------

def setup_task1(root: Path) -> tuple[str, str]:
    _write_files(root, {
        "parser.py": """
def parse_csv_line(line: str) -> list[str]:
    # BUG: naive split breaks on quoted fields containing commas!
    return [part.strip() for part in line.split(",")]
""",
        "ledger.py": """
from parser import parse_csv_line

class Ledger:
    def __init__(self):
        self.entries = []
        self._balances = {}

    def record(self, account: str, amount: str | float, description: str = "") -> int:
        # BUG: float arithmetic causes 0.1 + 0.2 != 0.3 rounding drift
        val = float(amount)
        entry_id = len(self.entries) + 1
        self.entries.append({"id": entry_id, "account": account, "amount": val, "description": description, "void": False})
        self._balances[account] = self._balances.get(account, 0.0) + val
        return entry_id

    def import_csv(self, csv_text: str) -> int:
        count = 0
        for line in csv_text.strip().splitlines():
            if not line.strip() or line.startswith("account,"):
                continue
            acct, amt, desc = parse_csv_line(line)
            self.record(acct, amt, desc)
            count += 1
        return count

    def void(self, entry_id: int) -> bool:
        for e in self.entries:
            if e["id"] == entry_id and not e["void"]:
                e["void"] = True
                # BUG: forgets to subtract e["amount"] from self._balances!
                return True
        return False

    def balance(self, account: str) -> str:
        val = self._balances.get(account, 0.0)
        return f"{val:.2f}"
""",
        "test_ledger.py": """
import unittest
from ledger import Ledger

class TestLedger(unittest.TestCase):
    def test_decimal_precision(self):
        l = Ledger()
        for _ in range(10):
            l.record("cash", "0.10", "dime")
        l.record("cash", "-0.30", "spend")
        self.assertEqual(l.balance("cash"), "0.70")
        # Exact pennies: 0.1 + 0.2 must be 0.30, and 1000 * 0.01 = 10.00
        l2 = Ledger()
        for _ in range(1000):
            l2.record("sales", "0.01", "micro")
        self.assertEqual(l2.balance("sales"), "10.00")

    def test_quoted_csv_commas(self):
        l = Ledger()
        csv_data = 'account,amount,description\\nops,12.50,"Coffee, muffins, and tea"\\nops,7.50,"Snacks, assorted"\\n'
        n = l.import_csv(csv_data)
        self.assertEqual(n, 2)
        self.assertEqual(l.entries[0]["description"], "Coffee, muffins, and tea")
        self.assertEqual(l.balance("ops"), "20.00")

    def test_void_updates_balance(self):
        l = Ledger()
        e1 = l.record("bank", "100.00", "deposit")
        e2 = l.record("bank", "25.50", "bonus")
        self.assertTrue(l.void(e2))
        self.assertFalse(l.void(e2))  # idempotent
        self.assertEqual(l.balance("bank"), "100.00")
        self.assertTrue(l.void(e1))
        self.assertEqual(l.balance("bank"), "0.00")

if __name__ == "__main__":
    unittest.main()
""",
    })
    task = "Fix all failing tests in test_ledger.py (exact Decimal currency precision, CSV parsing with quoted commas, and void() updating account balances). Keep all public method signatures unchanged."
    verify = f"{_py()} -m unittest discover -s . -v"
    return task, verify


# ---------- Task 2: Feature Implementation + Hidden Grader ----------

def setup_task2(root: Path) -> tuple[str, str]:
    _write_files(root, {
        "cache.py": """
class SmartCache:
    def __init__(self, max_size: int = 128, default_ttl: float | None = None, clock=None):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._data = {}

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value, ttl: float | None = None):
        self._data[key] = value

    def delete(self, key) -> bool:
        return self._data.pop(key, None) is not None

    def __len__(self) -> int:
        return len(self._data)
""",
        "test_cache.py": """
import unittest
from cache import SmartCache

class TestSmartCacheBase(unittest.TestCase):
    def test_basic_get_set_delete(self):
        c = SmartCache()
        c.set("a", 1)
        self.assertEqual(c.get("a"), 1)
        self.assertIsNone(c.get("missing"))
        self.assertEqual(c.get("missing", 99), 99)
        self.assertTrue(c.delete("a"))
        self.assertFalse(c.delete("a"))

if __name__ == "__main__":
    unittest.main()
""",
    })
    task = (
        "Upgrade SmartCache in cache.py to support:\n"
        "1. LRU eviction when size exceeds max_size (both get() and set() refresh recency; evict least-recently-used key).\n"
        "2. Per-entry TTL expiration using `ttl` (or `default_ttl` if ttl is None; None means no expiry) and injectable `clock` callable (defaulting to time.monotonic). Expired items must behave as misses on get(), be pruned from __len__(), and not count as hits.\n"
        "3. A `stats()` method returning a dict with integer keys: `hits`, `misses`, `evictions`, `expirations`, `size`.\n"
        "4. Add unit tests in test_cache.py covering LRU eviction, TTL expiration with a fake clock, and stats()."
    )
    verify = f"{_py()} -m unittest discover -s . -v"
    return task, verify


def grade_task2(root: Path) -> tuple[bool, str]:
    code = r"""
import sys
sys.path.insert(0, '.')
from cache import SmartCache

now = [100.0]
c = SmartCache(max_size=2, default_ttl=10.0, clock=lambda: now[0])
c.set('a', 1)
c.set('b', 2)
assert c.get('a') == 1, 'hit a'
c.set('c', 3)  # should evict 'b' (LRU)
assert c.get('b') is None, 'b should be evicted'
assert c.get('a') == 1 and c.get('c') == 3
now[0] = 115.0  # expire a and c
assert c.get('a') is None, 'a should be expired'
assert len(c) == 0, f'expected len 0 after expiry, got {len(c)}'
st = c.stats()
for k in ('hits', 'misses', 'evictions', 'expirations', 'size'):
    assert k in st, f'missing stat key {k}'
assert st['evictions'] >= 1, f'expected eviction >= 1, got {st}'
assert st['hits'] >= 3, f'expected hits >= 3, got {st}'
print('HIDDEN_GRADER_TASK2_OK', st)
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True, timeout=15)
    return (r.returncode == 0), (r.stdout + r.stderr).strip()


# ---------- Task 3: Cross-File Refactoring ----------

def setup_task3(root: Path) -> tuple[str, str]:
    _write_files(root, {
        "pipeline.py": """
import re
from collections import Counter

STOPWORDS = {"the", "a", "an", "and", "or", "to", "of", "in", "is", "it"}

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())

def filter_tokens(tokens: list[str], min_len: int = 2, drop_stopwords: bool = True) -> list[str]:
    out = []
    for t in tokens:
        if len(t) < min_len:
            continue
        if drop_stopwords and t in STOPWORDS:
            continue
        out.append(t)
    return out

def top_k(tokens: list[str], k: int = 5) -> list[tuple[str, int]]:
    counts = Counter(tokens)
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:k]

def run_pipeline(text: str, k: int = 5, min_len: int = 2) -> list[tuple[str, int]]:
    toks = tokenize(text)
    clean = filter_tokens(toks, min_len=min_len)
    return top_k(clean, k=k)
""",
        "test_pipeline.py": """
import unittest
import pipeline

class TestPipeline(unittest.TestCase):
    def test_end_to_end(self):
        txt = "The quick brown fox jumps over the lazy fox and the fox ran"
        res = pipeline.run_pipeline(txt, k=2)
        self.assertEqual(res, [("fox", 3), ("brown", 1)])

    def test_individual_exports(self):
        toks = pipeline.tokenize("Hello, World! A test.")
        self.assertEqual(toks, ["hello", "world", "a", "test"])
        self.assertEqual(pipeline.filter_tokens(toks), ["hello", "world", "test"])
        self.assertEqual(pipeline.top_k(["b", "a", "b"], k=2), [("b", 2), ("a", 1)])

if __name__ == "__main__":
    unittest.main()
""",
    })
    task = (
        "Refactor pipeline.py by splitting it into a `pkg` package with three focused modules: "
        "`pkg/__init__.py`, `pkg/tokenizer.py` (tokenize), `pkg/filters.py` (STOPWORDS, filter_tokens), "
        "and `pkg/aggregator.py` (top_k). Update `pipeline.py` to import and re-export `STOPWORDS`, `tokenize`, "
        "`filter_tokens`, `top_k`, and `run_pipeline` so test_pipeline.py passes unchanged."
    )
    verify = f"{_py()} -m unittest discover -s . -v"
    return task, verify


def grade_task3(root: Path) -> tuple[bool, str]:
    needed = ["pkg/__init__.py", "pkg/tokenizer.py", "pkg/filters.py", "pkg/aggregator.py"]
    missing = [f for f in needed if not (root / f).is_file()]
    if missing:
        return False, f"Missing refactored modules: {missing}"
    code = r"""
import sys
sys.path.insert(0, '.')
from pkg.tokenizer import tokenize
from pkg.filters import STOPWORDS, filter_tokens
from pkg.aggregator import top_k
import pipeline
assert pipeline.tokenize is tokenize
assert pipeline.filter_tokens is filter_tokens
assert pipeline.top_k is top_k
assert pipeline.run_pipeline('cat dog cat', k=1) == [('cat', 2)]
print('HIDDEN_GRADER_TASK3_OK')
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True, timeout=15)
    return (r.returncode == 0), (r.stdout + r.stderr).strip()


# ---------- Task 4: Continuous 3-Item Backlog ----------

def setup_task4(root: Path) -> tuple[Path, str]:
    _write_files(root, {
        "tasks.py": """
class TaskBoard:
    def __init__(self):
        self.items = []

    def add(self, title: str, priority: int = 2) -> dict:
        item = {"id": len(self.items) + 1, "title": title, "priority": int(priority), "done": False}
        self.items.append(item)
        return item

    def complete(self, task_id: int) -> bool:
        for it in self.items:
            if it["id"] == task_id:
                it["done"] = True
                return True
        return False
""",
        "test_tasks.py": """
import unittest
from tasks import TaskBoard

class TestTaskBoard(unittest.TestCase):
    def test_add_and_complete(self):
        b = TaskBoard()
        t = b.add("write docs", priority=1)
        self.assertEqual(t["id"], 1)
        self.assertTrue(b.complete(1))
        self.assertTrue(b.items[0]["done"])

if __name__ == "__main__":
    unittest.main()
""",
        ".lm-coder/backlog.md": """
# Autonomous Backlog
- [ ] Add `pending_ordered()` method to TaskBoard in tasks.py that returns incomplete items sorted by priority ascending (1 = highest) then id ascending, and add a unit test in test_tasks.py.
- [ ] Add `save_json(path)` and classmethod `load_json(path)` to TaskBoard in tasks.py to persist and reload items as JSON, and add a unit test in test_tasks.py.
- [ ] Add `summary()` method to TaskBoard in tasks.py returning a string like `"2/3 done (1 pending)"`, and add a unit test in test_tasks.py.
""",
    })
    verify = f"{_py()} -m unittest discover -s . -v"
    return root / ".lm-coder" / "backlog.md", verify


def grade_task4(root: Path) -> tuple[bool, str]:
    bl = (root / ".lm-coder" / "backlog.md").read_text(encoding="utf-8")
    checked = bl.count("- [x]")
    if checked < 3:
        return False, f"Expected 3 checked backlog items, got {checked}:\n{bl}"
    code = r"""
import sys, tempfile, os
sys.path.insert(0, '.')
from tasks import TaskBoard

b = TaskBoard()
b.add('low', priority=3)
b.add('urgent', priority=1)
b.add('mid', priority=2)
b.complete(3)
ordered = [x['title'] for x in b.pending_ordered()]
assert ordered == ['urgent', 'low'], f'bad order: {ordered}'
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, 'board.json')
    b.save_json(p)
    b2 = TaskBoard.load_json(p)
    assert len(b2.items) == 3 and b2.items[2]['done'] is True
s = b.summary()
assert '1/3' in s and '2' in s, f'bad summary: {s}'
print('HIDDEN_GRADER_TASK4_OK', ordered, s)
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True, timeout=15)
    return (r.returncode == 0), (r.stdout + r.stderr).strip()


def run_benchmark(label: str = "iter1") -> dict:
    base = Path(tempfile.mkdtemp(prefix=f"lm_coder_bench_{label}_"))
    results = []
    t_all = time.time()
    print(f"\n================ LM-Coder Benchmark ({label}) ================", flush=True)
    try:
        # Task 1
        d1 = base / "t1_bugfix"
        task1, v1 = setup_task1(d1)
        print("\n--- [Task 1] Multi-file Bugfix (ledger + CSV) ---", flush=True)
        c1 = lm_coder.LMCoder(d1, verify_cmd=v1, emit=lm_coder._cli_emit)
        r1 = c1.run_task(task1)
        results.append({"name": "t1_bugfix", "ok": r1["ok"], "stats": r1["stats"], "grader": "unittest"})

        # Task 2
        d2 = base / "t2_feature"
        task2, v2 = setup_task2(d2)
        print("\n--- [Task 2] Feature Impl (SmartCache LRU + TTL + stats) ---", flush=True)
        c2 = lm_coder.LMCoder(d2, verify_cmd=v2, emit=lm_coder._cli_emit)
        r2 = c2.run_task(task2)
        g2_ok, g2_msg = grade_task2(d2)
        print(f"  [hidden grader] {'PASS' if g2_ok else 'FAIL'}: {g2_msg}", flush=True)
        results.append({"name": "t2_feature", "ok": r2["ok"] and g2_ok, "stats": r2["stats"], "grader": g2_msg})

        # Task 3
        d3 = base / "t3_refactor"
        task3, v3 = setup_task3(d3)
        print("\n--- [Task 3] Cross-File Refactoring (monolith -> pkg/*) ---", flush=True)
        c3 = lm_coder.LMCoder(d3, verify_cmd=v3, emit=lm_coder._cli_emit)
        r3 = c3.run_task(task3)
        g3_ok, g3_msg = grade_task3(d3)
        print(f"  [hidden grader] {'PASS' if g3_ok else 'FAIL'}: {g3_msg}", flush=True)
        results.append({"name": "t3_refactor", "ok": r3["ok"] and g3_ok, "stats": r3["stats"], "grader": g3_msg})

        # Task 4
        d4 = base / "t4_backlog"
        bl4, v4 = setup_task4(d4)
        print("\n--- [Task 4] Continuous 3-Item Autonomous Backlog ---", flush=True)
        c4 = lm_coder.LMCoder(d4, verify_cmd=v4, emit=lm_coder._cli_emit)
        r4 = c4.run_backlog(bl4)
        g4_ok, g4_msg = grade_task4(d4)
        print(f"  [hidden grader] {'PASS' if g4_ok else 'FAIL'}: {g4_msg}", flush=True)
        results.append({"name": "t4_backlog", "ok": r4["ok"] and g4_ok, "stats": r4["stats"], "grader": g4_msg})
    finally:
        shutil.rmtree(base, ignore_errors=True)

    summary = {
        "label": label,
        "passed": sum(1 for x in results if x["ok"]),
        "total": len(results),
        "elapsed_s": round(time.time() - t_all, 1),
        "tasks": results,
    }
    print("\n================ BENCHMARK SUMMARY ================", flush=True)
    for x in results:
        st = x["stats"]
        print(f"  {x['name']:14s} | {'PASS' if x['ok'] else 'FAIL'} | turns={st['turns']:2d} tools={st['tool_calls']:2d} errs={st['tool_errors']:2d} KV={st['cache_hit_pct']:5.1f}% time={st['elapsed_s']:5.1f}s", flush=True)
    print(f"TOTAL: {summary['passed']}/{summary['total']} passed in {summary['elapsed_s']}s", flush=True)
    return summary


if __name__ == "__main__":
    lbl = sys.argv[1] if len(sys.argv) > 1 else "iter1"
    run_benchmark(lbl)

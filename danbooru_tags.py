"""Fast local Danbooru Tag Taxonomy Database for LM-Runner Imagine ON autocomplete.

Primary dataset: Mexes/danbooru-tag-taxonomy (~112k tags with Danbooru category,
visual taxonomy slot, post count, and aliases).
Fallback dataset: DominikDoom/a1111-sd-webui-tagcomplete danbooru.csv.

Stored at D:\\LocalAI\\data\\danbooru_tag_taxonomy.csv (outside git).
"""

from __future__ import annotations

import csv
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
CSV_PATH = DATA_DIR / "danbooru_tag_taxonomy.csv"

PRIMARY_URL = "https://huggingface.co/datasets/Mexes/danbooru-tag-taxonomy/resolve/main/tags.csv"
FALLBACK_URL = "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/danbooru.csv"

_CAT_INT_MAP = {
    "0": "general",
    "1": "artist",
    "3": "copyright",
    "4": "character",
    "5": "meta",
}

_LOCK = threading.Lock()
_LOAD_STARTED = False
_READY = False
_DOWNLOADING = False
_ERROR = ""
_SOURCE = ""

# Each entry: (tag, display_space, dcat, slot, count, aliases_tuple)
_TAGS: list[tuple[str, str, str, str, int, tuple[str, ...]]] = []
_TAG_BUCKETS: dict[str, list[int]] = {}
_ALIAS_BUCKETS: dict[str, list[tuple[int, str]]] = {}


def _fmt_count(n: int) -> str:
    if n >= 1_000_000:
        v = n / 1_000_000.0
        return f"{v:.1f}M" if v < 10 else f"{int(round(v))}M"
    if n >= 1_000:
        v = n / 1_000.0
        return f"{v:.1f}k" if v < 10 else f"{int(round(v))}k"
    return str(n)


def _download_csv() -> str:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = CSV_PATH.with_suffix(".csv.tmp")
    last_err = ""
    for label, url in (("Mexes/danbooru-tag-taxonomy", PRIMARY_URL), ("DominikDoom/danbooru.csv", FALLBACK_URL)):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LM-Runner/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                if getattr(resp, "status", 200) >= 400:
                    raise RuntimeError(f"HTTP {resp.status}")
                with tmp_path.open("wb") as fh:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        fh.write(chunk)
            if tmp_path.stat().st_size < 100_000:
                raise RuntimeError(f"Downloaded file unexpectedly small ({tmp_path.stat().st_size} bytes)")
            tmp_path.replace(CSV_PATH)
            return label
        except Exception as e:
            last_err = f"{label}: {e}"
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
    raise RuntimeError(f"Failed to download Danbooru tag database ({last_err})")


def _parse_aliases(raw: str) -> tuple[str, ...]:
    if not raw:
        return ()
    out = []
    seen = set()
    for part in raw.split(","):
        a = part.strip().lower()
        if not a or a in seen:
            continue
        seen.add(a)
        out.append(a)
    return tuple(out)


def _load_from_disk(source_hint: str = "") -> None:
    global _TAGS, _TAG_BUCKETS, _ALIAS_BUCKETS, _SOURCE, _READY, _ERROR
    rows: list[tuple[str, str, str, str, int, tuple[str, ...]]] = []
    source = source_hint
    with CSV_PATH.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        peek = fh.readline()
        fh.seek(0)
        is_mexes = peek.lower().startswith("tag,danbooru_category,")
        if is_mexes:
            source = source or "Mexes/danbooru-tag-taxonomy"
            reader = csv.DictReader(fh)
            for r in reader:
                tag = (r.get("tag") or "").strip().lower()
                if not tag:
                    continue
                dcat = (r.get("danbooru_category") or "general").strip().lower() or "general"
                slot = (r.get("slot") or "").strip().lower() or dcat
                try:
                    cnt = int(float(r.get("post_count") or 0))
                except (TypeError, ValueError):
                    cnt = 0
                aliases = _parse_aliases(r.get("aliases") or "")
                rows.append((tag, tag.replace("_", " "), dcat, slot, cnt, aliases))
        else:
            source = source or "DominikDoom/danbooru.csv"
            reader = csv.reader(fh)
            for r in reader:
                if len(r) < 3:
                    continue
                tag = (r[0] or "").strip().lower()
                if not tag:
                    continue
                dcat = _CAT_INT_MAP.get(str(r[1]).strip(), "general")
                try:
                    cnt = int(float(r[2] or 0))
                except (TypeError, ValueError):
                    cnt = 0
                aliases = _parse_aliases(r[3] if len(r) >= 4 else "")
                rows.append((tag, tag.replace("_", " "), dcat, dcat, cnt, aliases))

    rows.sort(key=lambda x: x[4], reverse=True)
    tag_buckets: dict[str, list[int]] = {}
    alias_buckets: dict[str, list[tuple[int, str]]] = {}

    for idx, entry in enumerate(rows):
        tag = entry[0]
        if len(tag) >= 2:
            p = tag[:2]
            tag_buckets.setdefault(p, []).append(idx)
        for a in entry[5]:
            if len(a) >= 2:
                ap = a[:2]
                alias_buckets.setdefault(ap, []).append((idx, a))

    with _LOCK:
        _TAGS = rows
        _TAG_BUCKETS = tag_buckets
        _ALIAS_BUCKETS = alias_buckets
        _SOURCE = source
        _READY = True
        _ERROR = ""


def ensure_loaded_sync() -> bool:
    """Download (if missing) and load the Danbooru taxonomy database synchronously."""
    global _DOWNLOADING, _ERROR, _LOAD_STARTED
    if _READY:
        return True
    with _LOCK:
        if _READY:
            return True
        if _DOWNLOADING:
            pass
        else:
            _DOWNLOADING = True
            _LOAD_STARTED = True
    try:
        src = ""
        if not CSV_PATH.is_file() or CSV_PATH.stat().st_size < 100_000:
            src = _download_csv()
        _load_from_disk(source_hint=src)
        return True
    except Exception as e:
        with _LOCK:
            _ERROR = f"{type(e).__name__}: {e}"
        return False
    finally:
        with _LOCK:
            _DOWNLOADING = False


def ensure_loaded_async() -> None:
    """Kick off background download/load if not already started."""
    global _LOAD_STARTED
    if _READY:
        return
    with _LOCK:
        if _READY or _DOWNLOADING or _LOAD_STARTED:
            return
        _LOAD_STARTED = True

    def _worker() -> None:
        global _DOWNLOADING, _ERROR, _LOAD_STARTED
        with _LOCK:
            _DOWNLOADING = True
        try:
            src = ""
            if not CSV_PATH.is_file() or CSV_PATH.stat().st_size < 100_000:
                src = _download_csv()
            _load_from_disk(source_hint=src)
        except Exception as e:
            with _LOCK:
                _ERROR = f"{type(e).__name__}: {e}"
                _LOAD_STARTED = False
        finally:
            with _LOCK:
                _DOWNLOADING = False

    threading.Thread(target=_worker, daemon=True).start()


def get_status() -> dict[str, Any]:
    with _LOCK:
        return {
            "ok": True,
            "ready": _READY,
            "downloading": _DOWNLOADING,
            "total": len(_TAGS),
            "source": _SOURCE,
            "path": str(CSV_PATH),
            "error": _ERROR,
        }


def _to_item(entry: tuple[str, str, str, str, int, tuple[str, ...]], alias: str = "") -> dict[str, Any]:
    tag, disp, dcat, slot, cnt, _ = entry
    return {
        "tag": tag,
        "display": disp,
        "dcat": dcat,
        "slot": slot,
        "count": cnt,
        "count_fmt": _fmt_count(cnt),
        "alias": alias,
    }


def search_tags(query: str, limit: int = 14) -> dict[str, Any]:
    limit = max(1, min(30, int(limit or 14)))
    raw_q = (query or "").strip().lower()
    if not _READY:
        ensure_loaded_async()
        return {
            "ok": True,
            "ready": False,
            "downloading": _DOWNLOADING,
            "error": _ERROR,
            "query": raw_q,
            "items": [],
        }

    q_under = raw_q.replace(" ", "_").replace("-", "_")
    q_under = "_".join(p for p in q_under.split("_") if p)
    if len(q_under) < 2 and len(raw_q) < 2:
        return {
            "ok": True,
            "ready": True,
            "total": len(_TAGS),
            "source": _SOURCE,
            "query": raw_q,
            "items": [],
        }

    key2 = q_under[:2] if len(q_under) >= 2 else raw_q[:2]
    tags = _TAGS
    t_bucket = _TAG_BUCKETS.get(key2, ())
    a_bucket = _ALIAS_BUCKETS.get(key2, ())
    # Also check raw_q[:2] if different (e.g. ":)" or hyphenated alias)
    if len(raw_q) >= 2 and raw_q[:2] != key2:
        a_extra = _ALIAS_BUCKETS.get(raw_q[:2], ())
    else:
        a_extra = ()

    exact_tag: list[tuple[int, str]] = []
    exact_alias: list[tuple[int, str]] = []
    prefix_tag: list[tuple[int, str]] = []
    word_bound: list[tuple[int, str]] = []
    prefix_alias: list[tuple[int, str]] = []
    substr_tag: list[tuple[int, str]] = []

    seen: set[int] = set()

    # Fast bucket scan for exact & prefix tag matches (already sorted by post_count desc)
    for idx in t_bucket:
        tag = tags[idx][0]
        if tag == q_under:
            exact_tag.append((idx, ""))
            seen.add(idx)
        elif tag.startswith(q_under):
            if len(prefix_tag) < limit:
                prefix_tag.append((idx, ""))
                seen.add(idx)

    # Fast bucket scan for exact & prefix alias matches
    for bucket in (a_bucket, a_extra):
        for idx, alias in bucket:
            if idx in seen:
                continue
            if alias == q_under or alias == raw_q:
                exact_alias.append((idx, alias))
                seen.add(idx)
            elif len(prefix_alias) < limit and (alias.startswith(q_under) or (raw_q != q_under and alias.startswith(raw_q))):
                prefix_alias.append((idx, alias))
                seen.add(idx)

    # Only scan full popularity-ordered list if we still need more candidates
    need = limit - (len(exact_tag) + len(exact_alias) + len(prefix_tag))
    if need > 0:
        wb_needle = "_" + q_under
        for idx, entry in enumerate(tags):
            if idx in seen:
                continue
            tag = entry[0]
            if wb_needle in tag:
                word_bound.append((idx, ""))
                seen.add(idx)
                if len(word_bound) >= limit:
                    break
            elif len(substr_tag) < limit and q_under in tag:
                substr_tag.append((idx, ""))
                seen.add(idx)

    ordered: list[dict[str, Any]] = []
    picked: set[int] = set()
    for tier in (exact_tag, exact_alias, prefix_tag, word_bound, prefix_alias, substr_tag):
        for idx, alias in tier:
            if idx in picked:
                continue
            picked.add(idx)
            ordered.append(_to_item(tags[idx], alias=alias))
            if len(ordered) >= limit:
                break
        if len(ordered) >= limit:
            break

    return {
        "ok": True,
        "ready": True,
        "total": len(tags),
        "source": _SOURCE,
        "query": raw_q,
        "items": ordered,
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    ok = ensure_loaded_sync()
    dt = time.perf_counter() - t0
    print(f"loaded={ok} secs={dt:.2f} status={get_status()}")
    for q in ("1g", "blue_ey", "long ha", "blushing", "shrine"):
        s0 = time.perf_counter()
        res = search_tags(q, limit=6)
        ms = (time.perf_counter() - s0) * 1000.0
        top = [(it["tag"], it["dcat"], it["slot"], it["count_fmt"], it["alias"]) for it in res["items"]]
        print(f"  q={q!r} ({ms:.2f}ms): {top}")

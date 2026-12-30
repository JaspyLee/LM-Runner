"""Fast local Danbooru Tag Taxonomy Database for LM-Runner Imagine ON autocomplete.

Primary dataset: Mexes/danbooru-tag-taxonomy (~112k tags with Danbooru category,
visual taxonomy slot, post count, and aliases).
Fallback dataset: DominikDoom/a1111-sd-webui-tagcomplete danbooru.csv.

Stored at D:\\LocalAI\\data\\danbooru_tag_taxonomy.csv (outside git).
"""

from __future__ import annotations

import csv
import re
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

_GROUP_LABELS = {
    "nsfw": "NSFW",
    "character": "People",
    "place_thing": "Place/Thing",
    "quality": "Quality",
    "concept_action": "Concept/Action",
}

_NSFW_TAG_RE = re.compile(
    r"(?:^|_)(?:"
    r"nsfw|nude|nudity|naked|topless|bottomless|completely_nude|partially_undressed|undressing|"
    r"sex|sexual|intercourse|vaginal|anal|oral|fellatio|cunnilingus|blowjob|handjob|footjob|titjob|paizuri|"
    r"boobjob|thighjob|buttjob|rimjob|fingering|fisting|masturbat\w*|penetrat\w*|dp|threesome|foursome|gangbang|orgy|"
    r"missionary|cowgirl|doggystyle|doggy_style|facesitting|mating_press|spooning|"
    r"pussy|vulva|labia|clitoris|clit|vagina|penis|cock|dick|erection|testicles?|balls|scrotum|anus|butthole|rectum|"
    r"nipples?|areolae?|areola|crotch|cameltoe|mons_pubis|pubic_hair|pubes|genitals?|genitalia|perineum|prolapse|gaping|gape|"
    r"cum|semen|creampie|bukkake|facial|cumshot|ejaculat\w*|pussy_juice|precum|lactat\w*|squirting|"
    r"hentai|ahegao|orgasm|erotic|ecchi|lewd|r-?18|porn\w*|explicit|uncensored|censored|mosaic_censoring|bar_censor|"
    r"bdsm|bondage|shibari|rope_bondage|gag|ball_gag|dildo|vibrator|sex_toy|butt_plug|anal_beads|hitachi|magic_wand|"
    r"upskirt|pantyshot|panty_pull|bra_pull|nipple_slip|wardrobe_malfunction|micro_bikini|lingerie|see-through|sheer|"
    r"no_panties|no_bra|open_fly|lifted_skirt|skirt_lift|shirt_lift|dress_lift|bra_lift|panties_around_ankles|"
    r"groping|molestation|fondling|spanking|futanari|futa|yaoi|hentai|incest|tentacle_sex|tentacles|"
    r"breasts_out|exposed_breasts|exposed_nipples|hanging_breasts|bouncing_breasts|breast_squeeze|breast_grab|"
    r"presenting|spread_legs|spread_pussy|spread_ass|ass_focus|pussy_focus|crotch_focus|upskirt"
    r")(?:$|_)",
    re.I,
)

_QUALITY_TAG_RE = re.compile(
    r"(?:^|_)(?:"
    r"highres|absurdres|incredibly_absurdres|lowres|bad_id|bad_pixiv_id|bad_anatomy|bad_hands|bad_feet|bad_proportions|"
    r"masterpiece|best_quality|high_quality|good_quality|normal_quality|low_quality|worst_quality|amazing_quality|great_quality|"
    r"score_\d+|aesthetic|very_aesthetic|displeasing|blurry|chromatic_aberration|depth_of_field|dof|bokeh|motion_blur|lens_flare|"
    r"film_grain|halftone|jpeg_artifacts|compression_artifacts|noisy|noise|sharp_focus|out_of_focus|soft_focus|"
    r"cinematic_lighting|dramatic_lighting|volumetric_lighting|rim_lighting|backlighting|studio_lighting|natural_lighting|"
    r"ambient_occlusion|ray_tracing|global_illumination|chiaroscuro|bloom|hdr|uhd|4k|8k|wallpaper|official_art|official_style|"
    r"photorealistic|hyperrealistic|realistic|3d|cgi|octane_render|unreal_engine|cel_shading|painterly|watercolor|oil_painting|"
    r"lineart|flat_color|soft_shading|hard_shading|hatching|crosshatching|monochrome|greyscale|grayscale|sepia|limited_palette|"
    r"high_contrast|low_contrast|vibrant_colors|muted_colors|neon_palette|pastel_colors|warm_lighting|cool_lighting|"
    r"watermark|signature|artist_name|logo|username|text|subtitles|sample_watermark|error|extra_digits|fewer_digits|missing_finger"
    r")(?:$|_)",
    re.I,
)

_THING_UNCLASS_RE = re.compile(
    r"(?:^|_)(?:"
    r"kimono|yukata|apron|armor|armour|helmet|shield|cape|cloak|robe|coat|vest|jacket|suit|uniform|dress|skirt|shirt|sweater|"
    r"scarf|tie|belt|collar|choker|necklace|bracelet|ring|crown|tiara|halo|wings?|tail|horns?|mask|lantern|candle|lamp|"
    r"castle|temple|shrine|church|house|room|bedroom|kitchen|classroom|library|street|alley|bridge|tower|palace|garden|park|"
    r"forest|woods|mountain|beach|ocean|sea|river|lake|pond|waterfall|sky|cloud|moon|sun|star|stars|flower|tree|grass|leaf|"
    r"snow|rain|fire|smoke|water|ice|rock|stone|sand|chair|table|desk|bed|door|window|wall|floor|roof|mirror|book|scroll|"
    r"car|train|ship|boat|plane|bicycle|motorcycle|sword|knife|spear|bow|arrow|gun|rifle|pistol|staff|wand|phone|camera|cup|bottle|"
    r"bag|umbrella|fan|guitar|piano|drum|violin|cake|bread|apple|tea|coffee|wine|beer|soup|rice|ramen|sushi|cookie|candy|chocolate"
    r")(?:$|_)",
    re.I,
)


def _classify_tag_group(tag: str, dcat: str, slot: str) -> str:
    """Map a Danbooru tag into one of 5 semantic color groups."""
    if slot == "clothing:underwear":
        return "nsfw"
    if dcat not in ("character", "copyright") and _NSFW_TAG_RE.search(tag):
        return "nsfw"
    if dcat == "meta" or slot in ("other:meta", "other:style"):
        return "quality"
    if dcat == "general" and _QUALITY_TAG_RE.search(tag):
        return "quality"
    if dcat in ("character", "artist") or slot in ("other:character", "other:artist") or slot.startswith("appearance:"):
        return "character"
    if (
        slot.startswith(("scenery:", "equipment:", "clothing:", "creature:"))
        or dcat == "copyright"
        or slot == "other:copyright"
        or (slot == "other:unclassified" and _THING_UNCLASS_RE.search(tag))
    ):
        return "place_thing"
    return "concept_action"


_LOCK = threading.Lock()
_LOAD_STARTED = False
_READY = False
_DOWNLOADING = False
_ERROR = ""
_SOURCE = ""

# Each entry: (tag, display_space, dcat, slot, count, aliases_tuple, group)
_TAGS: list[tuple[str, str, str, str, int, tuple[str, ...], str]] = []
_TAG_BUCKETS: dict[str, list[int]] = {}
_ALIAS_BUCKETS: dict[str, list[tuple[int, str]]] = {}
_EXACT_TAG: dict[str, int] = {}
_EXACT_ALIAS: dict[str, int] = {}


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
    global _TAGS, _TAG_BUCKETS, _ALIAS_BUCKETS, _EXACT_TAG, _EXACT_ALIAS, _SOURCE, _READY, _ERROR
    rows: list[tuple[str, str, str, str, int, tuple[str, ...], str]] = []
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
                grp = _classify_tag_group(tag, dcat, slot)
                rows.append((tag, tag.replace("_", " "), dcat, slot, cnt, aliases, grp))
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
                grp = _classify_tag_group(tag, dcat, dcat)
                rows.append((tag, tag.replace("_", " "), dcat, dcat, cnt, aliases, grp))

    rows.sort(key=lambda x: x[4], reverse=True)
    tag_buckets: dict[str, list[int]] = {}
    alias_buckets: dict[str, list[tuple[int, str]]] = {}
    exact_tag: dict[str, int] = {}
    exact_alias: dict[str, int] = {}

    for idx, entry in enumerate(rows):
        tag = entry[0]
        if tag not in exact_tag:
            exact_tag[tag] = idx
        if len(tag) >= 2:
            p = tag[:2]
            tag_buckets.setdefault(p, []).append(idx)
        for a in entry[5]:
            if a not in exact_alias:
                exact_alias[a] = idx
            if len(a) >= 2:
                ap = a[:2]
                alias_buckets.setdefault(ap, []).append((idx, a))

    with _LOCK:
        _TAGS = rows
        _TAG_BUCKETS = tag_buckets
        _ALIAS_BUCKETS = alias_buckets
        _EXACT_TAG = exact_tag
        _EXACT_ALIAS = exact_alias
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


def _to_item(entry: tuple[str, str, str, str, int, tuple[str, ...], str], alias: str = "") -> dict[str, Any]:
    tag, disp, dcat, slot, cnt, _, grp = entry
    return {
        "tag": tag,
        "display": disp,
        "dcat": dcat,
        "slot": slot,
        "group": grp,
        "group_label": _GROUP_LABELS.get(grp, grp),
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


_SLOT_ORDER = {
    "appearance:demographics": 1,
    "other:character": 2,
    "other:copyright": 3,
    "appearance:hair": 4,
    "appearance:eyes": 5,
    "appearance:anatomy": 6,
    "clothing:outfit": 7,
    "clothing:top": 8,
    "clothing:bottom": 9,
    "clothing:underwear": 10,
    "clothing:legwear": 11,
    "clothing:footwear": 12,
    "clothing:headwear": 13,
    "clothing:eyewear": 14,
    "clothing:accents": 15,
    "equipment:weapon": 16,
    "equipment:handheld": 17,
    "pose:posture": 18,
    "pose:expression": 19,
    "pose:gesture": 20,
    "pose:kinetic": 21,
    "pose:combat": 22,
    "pose:interaction": 23,
    "pose:physiological": 24,
    "pose:camera": 25,
    "creature:animal": 26,
    "scenery:setting": 27,
    "scenery:props": 28,
    "scenery:atmosphere": 29,
    "other:style": 30,
    "other:layout": 31,
    "other:meta": 32,
}

_WEIGHT_WRAP_RE = re.compile(r"^\s*[\(\[\{]+\s*(.*?)\s*(?::\s*-?\d+(?:\.\d+)?)?\s*[\)\]\}]+\s*$")
_SKIP_PROMPT_TOK_RE = re.compile(r"^(?:<[^>]+>|embedding:\S+|--\S+)$", re.I)


def _strip_prompt_token(raw: str) -> str:
    s = (raw or "").strip().strip("`\"'")
    for _ in range(3):
        m = _WEIGHT_WRAP_RE.match(s)
        if not m:
            break
        s = m.group(1).strip()
    return s.strip(" .,;:!?")


def lookup_tag(token: str) -> dict[str, Any] | None:
    """Exact O(1) lookup against canonical Danbooru tags and aliases."""
    if not _READY:
        return None
    s = _strip_prompt_token(token).lower()
    if not s or len(s) < 2 or _SKIP_PROMPT_TOK_RE.match(s):
        return None
    cand_under = "_".join(p for p in s.replace(" ", "_").replace("-", "_").split("_") if p)
    idx = _EXACT_TAG.get(cand_under)
    if idx is not None:
        return _to_item(_TAGS[idx], alias="")
    idx = _EXACT_TAG.get(s)
    if idx is not None:
        return _to_item(_TAGS[idx], alias="")
    idx = _EXACT_ALIAS.get(cand_under)
    if idx is not None:
        return _to_item(_TAGS[idx], alias=cand_under)
    idx = _EXACT_ALIAS.get(s)
    if idx is not None:
        return _to_item(_TAGS[idx], alias=s)
    return None


def extract_known_tags(text: str, max_tags: int = 35) -> list[dict[str, Any]]:
    """Extract verified canonical Danbooru tags present in a prompt or caption."""
    if not _READY or not text:
        return []
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    parts = re.split(r"[,;\r\n]+", str(text))
    for part in parts:
        cleaned = _strip_prompt_token(part)
        if not cleaned or _SKIP_PROMPT_TOK_RE.match(cleaned):
            continue
        hit = lookup_tag(cleaned)
        if hit and hit["tag"] not in seen:
            seen.add(hit["tag"])
            found.append(hit)
            if len(found) >= max_tags:
                break
            continue
        # Fallback: check 2-3 word sliding sub-phrases for natural-language prompts
        words = cleaned.split()
        if 2 <= len(words) <= 18:
            for win in (3, 2):
                for i in range(0, len(words) - win + 1):
                    sub = " ".join(words[i:i + win])
                    sub_hit = lookup_tag(sub)
                    if sub_hit and sub_hit["tag"] not in seen:
                        seen.add(sub_hit["tag"])
                        found.append(sub_hit)
                        if len(found) >= max_tags:
                            return found
    return found


def build_vision_taxonomy_prompt_guide(prior_text: str = "") -> str:
    """Return a concise Danbooru Tag Taxonomy guide for the Director's Vision tagger."""
    guide = (
        "\n\nDANBOORU TAG TAXONOMY KNOWLEDGE (Mexes/danbooru-tag-taxonomy):\n"
        "Prefer canonical, widely-used Danbooru tag vocabulary (lowercase, space-separated phrases) "
        "ordered by taxonomy slot:\n"
        "- appearance:demographics & other:character / other:copyright (e.g. 1girl, solo, 1boy, hatsune miku)\n"
        "- appearance:hair / eyes / anatomy (e.g. long hair, twintails, blue eyes, animal ears)\n"
        "- clothing:* & equipment:* (e.g. pleated skirt, school uniform, thighhighs, sword, holding cup)\n"
        "- pose:posture / expression / gesture / kinetic / camera (e.g. standing, smile, blush, looking at viewer, cowboy shot)\n"
        "- scenery:setting / props / atmosphere (e.g. shrine, outdoors, twilight, cherry blossoms, lens flare)\n"
        "- other:style / other:meta / quality (e.g. anime, painterly, monochrome, depth of field, cinematic lighting)\n"
        "You may include concise natural-language descriptors for lighting, textures, or specific actions "
        "when no single Danbooru tag captures what is visible."
    )
    if _READY and prior_text:
        verified = extract_known_tags(prior_text, max_tags=28)
        if verified:
            ref_list = ", ".join(f"{t['display']} [{t['slot']}]" for t in verified)
            guide += (
                "\nVERIFIED DANBOORU TAGS FROM PRIOR PROMPT (keep ONLY the ones actually visibly rendered; drop/replace any missing ones):\n"
                + ref_list
            )
    return guide


def canonicalize_vision_tags(raw_caption: str) -> dict[str, Any]:
    """Normalize aliases in a vision caption into canonical Danbooru tags, deduplicate,
    order verified Danbooru tags by taxonomy slot, and preserve free-form descriptive phrases."""
    txt = str(raw_caption or "").strip()
    if not txt or not _READY:
        return {"caption": txt, "danbooru_tags": [], "matched_count": 0, "canonicalized_count": 0}

    parts = [p for p in re.split(r"[,;\r\n]+", txt) if p.strip()]
    matched_entries: list[tuple[int, int, dict[str, Any]]] = []
    free_phrases: list[str] = []
    seen_tags: set[str] = set()
    seen_free: set[str] = set()
    canonicalized_count = 0

    for order_idx, raw_part in enumerate(parts):
        cleaned = _strip_prompt_token(raw_part)
        if not cleaned:
            continue
        hit = lookup_tag(cleaned)
        if hit:
            tkey = hit["tag"]
            if tkey in seen_tags:
                continue
            seen_tags.add(tkey)
            if hit.get("alias"):
                canonicalized_count += 1
            slot_rank = _SLOT_ORDER.get(hit["slot"], 35)
            matched_entries.append((slot_rank, order_idx, hit))
        else:
            norm_free = cleaned.lower()
            if norm_free in seen_free:
                continue
            seen_free.add(norm_free)
            free_phrases.append(cleaned)

    matched_entries.sort(key=lambda x: (x[0], x[1]))
    ordered_tags = [x[2] for x in matched_entries]
    out_parts = [t["display"] for t in ordered_tags] + free_phrases
    rebuilt = ", ".join(out_parts) if out_parts else txt
    slim_tags = [
        {
            "tag": t["tag"],
            "display": t["display"],
            "slot": t["slot"],
            "group": t["group"],
            "group_label": t["group_label"],
            "count_fmt": t["count_fmt"],
        }
        for t in ordered_tags[:40]
    ]
    return {
        "caption": rebuilt,
        "danbooru_tags": slim_tags,
        "matched_count": len(ordered_tags),
        "canonicalized_count": canonicalized_count,
    }


if __name__ == "__main__":
    from collections import Counter
    t0 = time.perf_counter()
    ok = ensure_loaded_sync()
    dt = time.perf_counter() - t0
    print(f"loaded={ok} secs={dt:.2f} status={get_status()}")
    dist = Counter(e[6] for e in _TAGS)
    print("group_distribution:", dist.most_common())
    for q in ("ahegao", "nude", "hatsune_miku", "1girl", "shrine", "sword", "highres", "depth_of_field", "smile", "running"):
        s0 = time.perf_counter()
        res = search_tags(q, limit=3)
        ms = (time.perf_counter() - s0) * 1000.0
        top = [(it["tag"], it["group"], it["group_label"], it["slot"], it["count_fmt"]) for it in res["items"]]
        print(f"  q={q!r} ({ms:.2f}ms): {top}")

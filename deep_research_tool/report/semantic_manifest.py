"""
Semantic manifest - the canonical snapshot of everything the report SAYS.

At freeze time (right after the finalization loop verified the final
body) a manifest of all SEMANTIC content is built and hashed:

- chapter bodies (including limitations, Fermi, glossary, warnings —
  they are chapters by the time the loop runs)
- figure/chart titles, captions and alt texts
- table titles, captions, headers and every cell
- chart insights text

Everything in the manifest was part of what the verifier saw. After the
freeze, renderers may only perform NON-semantic work (citation number
substitution — applied before hashing —, layout, fonts, DOCX/PDF
conversion, drawing pixels from already-frozen chart data), so the
manifest recomputed just before the final output must hash IDENTICALLY.
A mismatch means something generated or altered meaning after
verification — a pipeline defect, reported loudly.
"""

import hashlib
import json
from typing import Any, Dict, List, Optional


def figure_semantics(collection) -> List[Dict[str, Any]]:
    """All semantic content of a FigureTableCollection, canonically ordered."""
    if collection is None:
        return []
    items: List[Dict[str, Any]] = []
    for kind, figs in (("figure", getattr(collection, "figures", []) or []),
                       ("chart", getattr(collection, "charts", []) or [])):
        for f in figs:
            entry = {
                "kind": kind,
                "id": str(getattr(f, "figure_id", "") or ""),
                "section": str(getattr(f, "section_id", "") or ""),
                "title": str(getattr(f, "title", "") or ""),
                "caption": str(getattr(f, "caption", "") or ""),
                "alt": str(getattr(f, "alt_text", "") or ""),
            }
            # chart STRUCTURED data (series values, axes, unit,
            # annotation) is semantic content: a changed plotted number
            # changes the manifest hash even though the pixels are
            # rendered later
            chart_data = getattr(f, "chart_data", None)
            if chart_data:
                def _c(v):
                    if isinstance(v, dict):
                        return {str(k): _c(x) for k, x in sorted(v.items())}
                    if isinstance(v, (list, tuple)):
                        return [_c(x) for x in v]
                    return str(v)
                entry["chart_data"] = _c(chart_data)
            # figure-first plan: the global number (the text says 図N), the
            # placement (body / appendix) and the one-line 'what it shows'
            # printed in the appendix. Absent without a plan, so the
            # manifest (and its hash) of every other run is what it was.
            for key in ("number", "placement", "shows"):
                value = getattr(f, key, None)
                if value not in (None, ""):
                    entry[key] = str(value)
            items.append(entry)
    for t in getattr(collection, "tables", []) or []:
        items.append({
            "kind": "table",
            "id": str(getattr(t, "table_id", "") or ""),
            "section": str(getattr(t, "section_id", "") or ""),
            "title": str(getattr(t, "title", "") or ""),
            "caption": str(getattr(t, "caption", "") or ""),
            "unit": str(getattr(t, "unit", "") or ""),
            "headers": [str(h) for h in (getattr(t, "headers", []) or [])],
            "rows": [[str(c) for c in row]
                     for row in (getattr(t, "rows", []) or [])],
        })
    items.sort(key=lambda i: (i["kind"], i["section"], i["id"], i["title"]))
    return items


def build_semantic_manifest(chapters: Dict[str, str],
                            figure_collection=None,
                            extras: Optional[Dict[str, Any]] = None,
                            ) -> Dict[str, Any]:
    """Canonical semantic snapshot: chapter texts + figure semantics.

    ``extras`` carries semantic content that lives OUTSIDE the chapter
    map — the executive summary, key findings, recommendations, glossary
    entries, footnotes. Everything the reader will read is in the
    manifest; nothing semantic escapes the freeze because it happens to
    be stored under another key.
    """
    manifest = {
        "chapters": {str(k): str(v or "") for k, v in
                     sorted((chapters or {}).items())},
        "figures": figure_semantics(figure_collection),
    }
    if extras:
        def _canon(v):
            if isinstance(v, dict):
                return {str(k): _canon(x) for k, x in sorted(v.items())}
            if isinstance(v, (list, tuple)):
                return [_canon(x) for x in v]
            return str(v)
        manifest["extras"] = {str(k): _canon(v)
                              for k, v in sorted(extras.items())}
    return manifest


def manifest_hash(manifest: Dict[str, Any]) -> str:
    """Deterministic sha256 over the canonical JSON form."""
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Artifact-level freeze verification (audit item D)
#
# Hashing the in-memory chapters twice only proves the OBJECT did not
# change; a renderer bug could still alter or drop content on the way to
# disk. The functions below REBUILD the semantic text from the ACTUAL
# saved artifact and check that every frozen chapter paragraph survived
# into it (normalized: markup, citation numbers and whitespace removed —
# rendering may restyle, it must never change meaning-bearing text).
# ---------------------------------------------------------------------------

import re as _re

# [SOURCE 1] / [SOURCE: 1] editing tags, [1] display numbers and [^1]
# footnote markers are all citation plumbing, not semantic text
_CITATION_RE = _re.compile(r"\[(?:SOURCE:?\s*)?\^?\d+\]")
# a URL may hold one level of parentheses ('…/ビール_(日本)'): the link
# ends at its own ')', not at the first one
_MD_IMAGE_RE = _re.compile(r"!\[[^\]]*\]\((?:[^()]|\([^()]*\))*\)")
_MD_LINK_RE = _re.compile(r"\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)")
# tag-shaped only: '伸び率が<1%' or 'a < b > c' in plain text is kept
_TAG_RE = _re.compile(r"</?[A-Za-z][^<>]*>")
# '<!-- Chart not found: … -->' left by the Markdown insertion is not text
_HTML_COMMENT_RE = _re.compile(r"<!--.*?-->", _re.S)
# block-level tags end a line: a paragraph added after the freeze must be
# a line of its own, not glued to a frozen one
_BLOCK_TAG_RE = _re.compile(
    r"(?i)<br\s*/?>|</?(?:p|li|ul|ol|h[1-6]|tr|table|caption|figcaption|figure|div|section|"
    r"blockquote|pre|header|footer|nav|article|aside|dt|dd)\b[^<>]*>")


def normalize_semantic_text(text: str) -> str:
    """Reduce text to its meaning-bearing characters.

    Removes markdown/HTML markup, citation tags/numbers and ALL
    whitespace, so a markdown source and its rendered artifact compare
    equal exactly when the words are the same.
    """
    text = text or ""
    text = _HTML_COMMENT_RE.sub("", text)
    text = _MD_IMAGE_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _TAG_RE.sub("", text)
    text = _CITATION_RE.sub("", text)
    # "•" is the PDF renderer's bullet for a markdown "- " item; box
    # drawing ('───' rules), control characters (a bullet read back by
    # pypdf as \x7f) and zero-width spaces are not text either
    text = _re.sub(r"[*_`>#|\\\-•\u2500-\u257f\x00-\x08\x0b-\x1f\x7f\u200b]+", "", text)
    text = _re.sub(r"[：:]\s*$", "", text)
    return _re.sub(r"\s+", "", text)


def extract_artifact_text(path) -> Optional[str]:
    """Text of a SAVED report artifact, read back LOCALLY
    (md/txt/html/docx/pdf — PDF via the already-bundled PyMuPDF/pypdf
    extractors, never a network service).

    Returns None when the format cannot be read back (the caller reports
    the check as SKIPPED — never silently passed).
    """
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return None
    suffix = p.suffix.lower()
    if suffix in (".md", ".txt", ".markdown"):
        return p.read_text(encoding="utf-8", errors="replace")
    if suffix in (".html", ".htm"):
        import html as _htmlmod
        raw = p.read_text(encoding="utf-8", errors="replace")
        # the page's own stylesheet / scripts / comments are not report
        # text (the CSS rules used to count as unverified additions, so
        # every verified HTML report failed this check)
        raw = _re.sub(r"(?is)<(style|script)\b[^>]*>.*?</\1\s*>|<!--.*?-->", "", raw)
        raw = _BLOCK_TAG_RE.sub("\n", raw)
        # tags go BEFORE entities are decoded: an escaped '&lt;1%' in the
        # text must not turn into a '<' that swallows the text after it
        raw = _TAG_RE.sub(" ", raw)
        return _htmlmod.unescape(raw)
    if suffix == ".docx":
        try:
            import docx
            doc = docx.Document(str(p))
            parts = [para.text for para in doc.paragraphs]
            for table in doc.tables:
                for row in table.rows:
                    parts.extend(cell.text for cell in row.cells)
            return "\n".join(parts)
        except Exception:
            return None
    if suffix == ".pdf":
        try:
            import fitz                     # PyMuPDF (existing dep)
            with fitz.open(str(p)) as doc:
                return "\n".join(page.get_text() for page in doc)
        except Exception:
            pass
        try:
            import pypdf
            reader = pypdf.PdfReader(str(p))
            return "\n".join((page.extract_text() or "")
                             for page in reader.pages)
        except Exception:
            return None
    return None


def verify_frozen_in_artifact(manifest: Dict[str, Any],
                              artifact_text: str,
                              min_fragment_chars: int = 24,
                              allowed_extras: Optional[List[str]] = None,
                              check_additions: bool = True,
                              min_addition_chars: int = 40,
                              ) -> Dict[str, Any]:
    """Two-way, FAIL-CLOSED check between the frozen manifest and the
    ACTUAL saved artifact.

    Direction 1 (missing): every paragraph line of every frozen chapter,
    every figure/table title, caption and CELL (cells are checked
    regardless of length — a short "52%" cell counts), and every extras
    value must appear — normalized — in the artifact.

    Direction 2 (additions): substantial artifact paragraphs that are
    neither frozen content nor a declared deterministic extra
    (references, headings, TOC lines, dates...) are UNVERIFIED
    post-freeze additions and fail the check.

    checked == 0 is itself a FAILURE — an empty comparison can never
    pass. Returns {"ok", "checked", "missing", "additions"}.
    """
    haystack = normalize_semantic_text(artifact_text)
    checked = 0
    missing: List[str] = []
    needles: List[str] = []      # normalized frozen fragments

    def _check(fragment: str, min_chars: int = None) -> None:
        nonlocal checked
        needle = normalize_semantic_text(fragment)
        limit = min_fragment_chars if min_chars is None else min_chars
        if len(needle) < max(1, limit):
            return
        checked += 1
        needles.append(needle)
        if needle not in haystack:
            # a numbered list item whose number the renderer draws itself
            # ('1. …' as a Word / HTML list) is there without its '1.' — a
            # list number is followed by a space ('1. 2030年…'); '12.5%…'
            # or '1.5兆円…' is a number, not item 1
            m = _re.match(r"\s*\d{1,3}[.)]\s+(.+)$", fragment or "", _re.S)
            if not (m and normalize_semantic_text(m.group(1)) in haystack):
                missing.append(fragment.strip()[:120])

    chapter_titles: List[str] = []
    # every frozen text as one continuous string (a printed PDF line or an
    # HTML paragraph can span two frozen lines) and every frozen line of
    # 6+ characters (pieces that may cover part of an artifact line)
    frozen_concat: List[str] = []
    frozen_pieces: List[str] = []
    for text in (manifest.get("chapters") or {}).values():
        frozen_concat.append(normalize_semantic_text(text or ""))
        for para in (text or "").split("\n\n"):
            for line in para.split("\n"):
                if line.strip().startswith("#"):
                    chapter_titles.append(line)
                _check(line)
                frozen_pieces.append(normalize_semantic_text(line))
    for item in manifest.get("figures") or []:
        _check(item.get("title", ""), min_chars=2)
        _check(item.get("caption", ""), min_chars=2)
        # 'what it shows' is printed only for appendix figures: frozen text
        # that may appear (it vouches for its line), never required
        shows = normalize_semantic_text(item.get("shows", "") or "")
        if len(shows) >= 6:
            needles.append(shows)
        for header in item.get("headers", []) or []:
            _check(header, min_chars=1)          # short cells count
        for row in item.get("rows", []) or []:
            for cell in row:
                _check(cell, min_chars=1)        # short cells count
    extras = manifest.get("extras") or {}

    def _walk(value):
        if isinstance(value, dict):
            for v in value.values():
                _walk(v)
        elif isinstance(value, list):
            for v in value:
                _walk(v)
        else:
            _check(str(value), min_chars=2)
    _walk(extras)

    if checked == 0:
        return {"ok": False, "checked": 0,
                "missing": ["nothing to check (empty manifest)"],
                "additions": []}

    # ---- direction 2: unverified POST-FREEZE additions ----------------
    additions: List[str] = []
    if check_additions:
        frozen_blob = "\x1f".join(needles)
        allowed_norm = [normalize_semantic_text(e)
                        for e in [*(allowed_extras or []), *chapter_titles]]
        allowed_norm = [a for a in allowed_norm if len(a) >= 6]
        # pieces that may vouch for PART of a line: frozen lines, fragments
        # and allowed extras of 6+ characters (a one-character table cell
        # such as '0' must not vouch for '…2030年までに三倍…'), longest first
        covers = sorted({n for n in needles + frozen_pieces if len(n) >= 6} | set(allowed_norm),
                        key=len, reverse=True)
        frozen_concat.extend(n for n in needles if len(n) >= 6)
        for para in _re.split(r"\n\s*\n", artifact_text or ""):
            for line in para.split("\n"):
                # footnote definitions / numbered reference lines are
                # citation plumbing, not semantic additions
                # a footnote / reference prefix ('[^1]:', '3. [B] ') is
                # plumbing; the text after it is checked like any line
                line = _re.sub(r"^\s*(?:\[\^?\d+\]\s*[:：]|\d+\.\s+(?:\[[^\]]{0,12}\]\s*)?)", "", line)
                # a figure number ('図3　', 'Figure 3. ') is added when the
                # figures are placed; the title after it is frozen text
                line = _re.sub(r"^\s*(?:\*\*)?(?:図\s*\d+[ 　]*|Figure\s+\d+\.\s*)", "", line)
                norm = normalize_semantic_text(line)
                if len(norm) < min_addition_chars:    # short boilerplate is structural
                    continue
                if norm in frozen_blob or any(norm in n for n in needles) \
                        or any(norm in fc for fc in frozen_concat):
                    continue                          # frozen text (or a wrapped part of it)
                if any(norm in a for a in allowed_norm):
                    continue
                # a line made of frozen / allowed pieces: what is left over
                # must be separators, not a sentence added after the freeze
                rest = norm
                for c in covers:
                    if c in rest:
                        rest = rest.replace(c, "")
                if len(rest) < 20:
                    continue
                additions.append(line.strip()[:120])

    return {"ok": not missing and not additions, "checked": checked,
            "missing": missing, "additions": additions}


def default_allowed_extras(evidence_locker=None) -> List[str]:
    """Deterministic artifact content that is NOT semantic body:
    references (locker citation texts/titles/urls) and standard
    structural headings."""
    extras: List[str] = []
    if evidence_locker is not None:
        try:
            for ev in evidence_locker.get_all_evidence():
                extras.append(str(getattr(ev, "citation_text", "") or ""))
                extras.append(str(getattr(ev, "title", "") or ""))
                extras.append(str(getattr(ev, "url", "") or ""))
        except Exception:
            pass
    extras.extend([
        "参考文献", "引用文献", "目次", "References", "Sources",
        "Table of Contents", "図表一覧", "Figures and Tables",
        "用語集", "Glossary",
    ])
    # figure-first layout: the appendix heading, the executive summary's
    # key-number / key-figure headings and the Word page-top note
    try:
        from . import figure_layout as _layout
        for table in (_layout.APPENDIX_HEADING, _layout.KEY_NUMBERS_HEADING,
                      _layout.KEY_FIGURE_HEADING, _layout.WORD_PAGE_TOP_NOTE,
                      _layout.SOURCE_LABEL):
            extras.extend(table.values())
        for columns in _layout.KEY_NUMBERS_COLUMNS.values():
            extras.extend(columns)
    except Exception:
        pass
    return [e for e in extras if e]


def addition_floor(report_path) -> int:
    """The line length below which an artifact line is structural. A PDF
    line is one printed line (an 11 pt Japanese line is ~39 characters),
    so its floor is lower than a paragraph's."""
    from pathlib import Path
    return 28 if Path(str(report_path)).suffix.lower() == ".pdf" else 40


def check_artifact(manifest: Dict[str, Any], report_path,
                   evidence_locker=None, extra_allowed: Optional[List[str]] = None) -> Dict[str, Any]:
    """One-call artifact verification shared by run()/manual/CLI paths.

    Returns {"status": "pass"|"fail"|"skipped:<reason>",
             "checked", "missing", "additions"}.
    """
    if not manifest:
        return {"status": "skipped:no_manifest", "checked": 0,
                "missing": [], "additions": []}
    artifact_text = extract_artifact_text(report_path)
    if artifact_text is None:
        return {"status": "skipped:unreadable_format", "checked": 0,
                "missing": [], "additions": []}
    result = verify_frozen_in_artifact(
        manifest, artifact_text,
        allowed_extras=default_allowed_extras(evidence_locker) + list(extra_allowed or []),
        min_addition_chars=addition_floor(report_path))
    result["status"] = "pass" if result["ok"] else "fail"
    return result


def figure_semantics_markdown(collection, language: str = "ja",
                              section_id: str = "figures") -> str:
    """The figure semantics as a verifiable markdown section.

    This text joins the finalization chapters, so every LLM-generated
    figure title, caption and table cell passes through the SAME
    verification as the body — BEFORE the freeze. It is rendered
    verbatim afterwards (render-only section, never LLM-edited).
    """
    items = figure_semantics(collection)
    if not items:
        return ""
    title = "図表一覧" if language == "ja" else "Figures and Tables"
    lines = [f"## {section_id}. {title}", ""]
    # figure-first plan: the numbered figures in number order, under their
    # number (図N), before the rest (a run without a plan has no numbers:
    # its list is what it always was)
    items = sorted(items, key=lambda i: (0, int(i["number"])) if str(i.get("number") or "").isdigit()
                   else (1, 0))
    for item in items:
        label = {"figure": "図", "chart": "図", "table": "表"}.get(
            item["kind"], "図") if language == "ja" else item["kind"].title()
        if str(item.get("number") or "").isdigit():
            label = f"図{item['number']}" if language == "ja" else f"Figure {item['number']}"
        head = item["title"] or item["id"]
        lines.append(f"### {label}: {head}")
        caption = item["caption"] or ""
        if caption:
            lines.append(caption)
        chart_data = item.get("chart_data") or {}
        judgment = _present(chart_data.get("judgment")) if chart_data else ""
        alt = _alt_line(item.get("alt") or "", item["title"], caption, judgment)
        if alt:
            lines.append(alt)
        if item["kind"] == "table" and item.get("headers"):
            lines.append("")
            lines.append("| " + " | ".join(item["headers"]) + " |")
            lines.append("|" + "---|" * len(item["headers"]))
            # EVERY row is part of the verified text — no row cap
            for row in item.get("rows", []):
                lines.append("| " + " | ".join(row) + " |")
        if chart_data:
            # the judgment once: the chart caption already carries it
            if judgment and judgment not in caption:
                lines.append(("見るべき点: " if language == "ja" else "Key point: ")
                             + judgment)
            # chart series values/unit join the verified text too: one line
            # per series, label=value, missing values left out
            lines.extend(_series_lines(chart_data, language))
            axes = " / ".join(x for x in (_present(chart_data.get("x_axis")),
                                          _present(chart_data.get("y_axis")),
                                          _present(chart_data.get("size_axis")),
                                          _present(chart_data.get("unit"))) if x)
            if axes:
                lines.append(("軸・単位: " if language == "ja"
                              else "Axes/unit: ") + axes)
        lines.append("")
    return "\n".join(lines).strip()


# a value figure_semantics() stored for a gap (None / NaN) — never printed
_MISSING = {"", "none", "nan", "null"}


def _present(value) -> str:
    """The text of a stored value, '' when it is a gap ('None')."""
    text = "" if value is None else str(value).strip()
    return "" if text.lower() in _MISSING else text


def _alt_line(alt: str, title: str, caption: str, judgment: str) -> str:
    """The alt text, only when it says something the title, caption and
    judgment lines do not (a chart's alt is 'title: judgment')."""
    alt = (alt or "").strip()
    if not alt:
        return ""
    rest = alt
    if title and rest.startswith(title):
        rest = rest[len(title):].lstrip(" :：　")
    if not rest or rest == title or rest in (caption or "") or rest == judgment:
        return ""
    return alt


def _xy_label(x: str) -> str:
    """A line_xy point's x as its label ('2023.0' → '2023')."""
    try:
        f = float(x)
        return str(int(f)) if f.is_integer() else x
    except (TypeError, ValueError):
        return x


def _series_lines(chart_data: Dict[str, Any], language: str) -> List[str]:
    """'- name: label=value; …' — one compact line per series. A line_xy
    point ('x:y') prints as x=y (its x IS its label: the label array is
    not paired with points, some of which may have been dropped)."""
    head = "データ" if language == "ja" else "Data"
    out: List[str] = []
    labels = [str(l) for l in (chart_data.get("labels") or [])]
    values = chart_data.get("values") or []
    if values and not isinstance(values, dict):          # legacy {labels, values}
        pairs = [f"{l}={_present(v)}" for l, v in zip(labels, values) if _present(v)]
        if pairs:
            out.append(f"- {head}: " + "; ".join(pairs))
    series_map = chart_data.get("series") or {}
    if isinstance(series_map, list):                     # [{name, values}] shape
        series_map = {str(s.get("name", i)): s.get("values") or []
                      for i, s in enumerate(series_map) if isinstance(s, dict)}
    xy = _present(chart_data.get("form")) == "line_xy"
    for name, series in series_map.items():
        pairs = []
        for i, v in enumerate(series or []):
            text = _present(v)
            if not text:
                continue
            if xy or (not labels and ":" in text):       # a line_xy point 'x:y'
                x, _sep, y = text.rpartition(":")
                if _present(y) and _present(x):
                    pairs.append(f"{_xy_label(x)}={y}")
            elif i < len(labels):
                pairs.append(f"{labels[i]}={text}")
            else:
                pairs.append(text)
        if pairs:
            out.append(f"- {name or head}: " + "; ".join(pairs))
    return out

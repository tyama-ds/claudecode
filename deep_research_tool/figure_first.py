"""
Figure first: the figures of a report are planned BEFORE its chapters
are written.

- the program lists and scores every chart the data allows
  (``chartkit.candidates``) and chooses the web images from the texts
  known before writing (``FigureTableGenerator.select_web_images``);
- ONE LLM call per chapter picks ids from the ranked list (never a
  number, never a new chart);
- the chosen figures get one global number (図1 …) in report order;
- the writer is told each figure (number, title, what it shows, the
  values the program read from the data, the source);
- a figure stays in the body only if a paragraph of 150+ characters
  names it; the others go to the appendix and keep their number;
- the collection is then built from the plan (rendering only).

Files: figures/figure_plan.json (every candidate, chosen or not, and the
chapter plans) and figures/figure_registry.json ({id: {number,
placement, section, anchor}}). A loaded plan is never recomputed.

No import from main: everything the coordinator needs is injected.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .chartkit import candidates as chart_candidates
from .report import web_images
from .utils.timing import llm_stage

PLAN_VERSION = 1
PLAN_FILE = "figure_plan.json"
REGISTRY_FILE = "figure_registry.json"

# one figure per this many characters of a chapter's writing target
# (web_images.image_limit: an upper bound, never a target)
CHARS_PER_FIGURE = 1000
# a paragraph must be this long and name the figure to keep it in the body
PARAGRAPH_MIN_CHARS = 150
# figures used when the pick reply cannot be read: min(cap, this)
FALLBACK_FIGURES = 2
# candidates shown to the LLM per chapter
SHORTLIST_MAX = 12
# unchosen / demoted figures listed in the appendix (charts.html has all)
APPENDIX_MAX = 20
# the stage name the time budget records when the downloads are skipped
STAGE_WEB_IMAGES = "web_image_collection"

FIGURE_PICK_PROMPT_JA = """あなたは調査レポートの編集者です。章の題名と目的、そしてプログラムが用意した図の候補一覧（点数の高い順）が与えられます。この章の本文で実際に説明する価値のある図だけを、候補の id で選んでください。

規則:
- 選べるのは一覧にある id だけです。新しい図を作らない。id を書き換えない。
- 最大 {cap} 件（うちチャートは最大 {chart_cap} 件）。これは上限であって目標ではありません。価値のある図がなければ 0 件でかまいません。
- 同じデータを別の形式で描いた候補は、どちらか一方だけを選ぶ。
- 各図に、選んだ理由（この章で読者に何を読み取らせるか）を1文で書く。理由に数値は書かない（数値はプログラムが書きます）。
- 出力は次の JSON のみ: {"figures": [{"id": "候補のid", "reason": "理由"}]}"""

FIGURE_PICK_PROMPT_EN = """You are the editor of a research report. You get a chapter's title and purpose and a list of figure candidates prepared by program (best score first). Choose, by candidate id, only the figures worth explaining in this chapter's text.

Rules:
- Only ids from the list. Never invent a figure, never change an id.
- At most {cap} (of which at most {chart_cap} charts). An upper bound, not a target: zero is fine when no figure is worth it.
- Of two candidates that draw the same data in different forms, choose one.
- Give each figure one sentence saying why (what the reader should take from it). No numbers in the reason (the program writes the numbers).
- Output this JSON only: {"figures": [{"id": "candidate id", "reason": "why"}]}"""

FIGURE_PICK_PROMPTS = {"ja": FIGURE_PICK_PROMPT_JA, "en": FIGURE_PICK_PROMPT_EN}

_FIG_REF = re.compile(r"(?:図[\s　]*|(?<![A-Za-z])(?:Figure|Fig\.?)[\s　]*)([0-9０-９]+)")
_SKIP_LINE = re.compile(r"^\s*(?:#|\||!\[|```)")
# the source page's own figure number at the start of an image caption
# (図1 / 図1-2 / 図表3 / 第2図 / Figure 4: …): it would be read as the
# report's 図N, so it is dropped from the title, the brief and the caption
_SOURCE_LABEL = re.compile(
    r"^[\s　]*(?:(?:図表?|表|(?<![A-Za-z])(?:Figure|Fig\.?))[\s　]*[0-9０-９]+"
    r"(?:[\s　]*[-‐－−–.．・][\s　]*[0-9０-９]+)*"
    r"|第[\s　]*[0-9０-９]+[\s　]*図)[\s　]*[:：.．、)）]?[\s　]*", re.I)


def _without_source_label(text: str) -> str:
    return _SOURCE_LABEL.sub("", str(text or ""), count=1).strip()
_DIGITS = re.compile(r"[0-9]+(?:[.,][0-9]+)*")


@dataclass
class ChartSettings:
    """The chart settings the coordinator reads (see ``from_config``)."""
    style: str = "enhanced"
    new_forms: bool = True
    max_per_section: int = 3
    primary_domains: Tuple[str, ...] = ()
    include_charts: bool = True
    include_images: bool = True
    derived_metrics: bool = False
    derived_market_shares: bool = False
    derived_fill_missing: bool = False

    @classmethod
    def from_config(cls, report_config: Any) -> "ChartSettings":
        """From a ReportConfig-like object (read with getattr only)."""
        g = lambda name, default: getattr(report_config, name, default)     # noqa: E731
        style = str(g("chart_style", "enhanced") or "enhanced")
        return cls(
            style=style,
            new_forms=style == "enhanced" and bool(g("chart_new_forms", True)),
            max_per_section=max(1, int(g("chart_max_per_section", 3) or 3)),
            primary_domains=tuple(g("chart_primary_domains", None) or ()),
            include_charts=bool(g("auto_figures_include_charts", True)),
            include_images=bool(g("auto_figures_include_images", True)),
            derived_metrics=bool(g("derived_metrics", False)),
            derived_market_shares=bool(g("derived_market_shares", False)),
            derived_fill_missing=bool(g("derived_fill_missing", False)),
        )


def figure_numbers_in(text: str) -> List[int]:
    """Every figure number named in ``text`` (図3, 図 3, 図３, Figure 3)."""
    out = []
    for m in _FIG_REF.finditer(str(text or "")):
        try:
            out.append(int(unicodedata.normalize("NFKC", m.group(1))))
        except ValueError:
            continue
    return out


def names_figure(text: str, number: int, min_chars: int = PARAGRAPH_MIN_CHARS) -> bool:
    """True when some paragraph of at least ``min_chars`` characters
    names figure ``number``. A paragraph is one line of the text (LLM
    prose has no hard line breaks); headings, table rows, image lines
    and code fences are not paragraphs."""
    for line in str(text or "").splitlines():
        line = line.strip()
        if len(line) < min_chars or _SKIP_LINE.match(line):
            continue
        if number in figure_numbers_in(line):
            return True
    return False


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _section_key(sid: str) -> Tuple:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"[.]", str(sid)))


def _sort_sections(sids: Iterable[str]) -> List[str]:
    sids = list(sids)
    try:
        return sorted(sids, key=_section_key)
    except TypeError:
        return sorted(sids, key=str)


class FigureFirst:
    """The figure-first coordinator (see the module docstring).

    ``llm_client``: used for the pick call only (``generate(prompt,
    system_prompt=...)`` returning an object with ``content``).
    ``chart``: a :class:`ChartSettings` (or a ReportConfig-like object).
    ``generator``: a FigureTableGenerator, or a callable returning one.
    ``extract_numbers``: ``callable(session=..., evidence_locker=...)``
    returning the NumericalDataStore; called once, in ``build_catalogs``.
    ``budget``: a ScaleBudget or None (time budget: see ``prepare``).
    ``output_dir``: the figures directory (PNG files, charts.html, the
    plan and the registry).
    """

    def __init__(self, llm_client=None, language: str = "ja", chart: Any = None,
                 generator: Any = None, extract_numbers: Optional[Callable[..., Any]] = None,
                 budget: Any = None, output_dir: Any = None,
                 cancel: Optional[Callable[[], None]] = None, autosave: bool = True):
        self.llm = llm_client
        self.language = language or "ja"
        if chart is None:
            chart = ChartSettings()
        elif not isinstance(chart, ChartSettings):
            chart = ChartSettings.from_config(chart)
        self.chart: ChartSettings = chart
        self._generator_source = generator
        self._generator = None
        self.extract_numbers = extract_numbers
        self.budget = budget
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir else None
        self.cancel = cancel or (lambda: None)
        self.autosave = bool(autosave)

        self.catalogs: Dict[str, Any] = {}           # {section id: SectionCatalog}
        self.store = None
        self.ledger = None
        self.candidates: Dict[str, Dict[str, Any]] = {}
        self.chapters: Dict[str, Dict[str, Any]] = {}
        self.registry: Dict[str, Dict[str, Any]] = {}
        self.section_order: List[str] = []
        self.sections: Dict[str, Dict[str, Any]] = {}  # {sid: {title, goal, target}}
        self.enumeration: Dict[str, Dict[str, Any]] = {}
        self.web_image_rejected: List[Dict[str, Any]] = []
        self.skipped_stages: List[str] = []
        self.warnings: List[str] = []                 # Japanese, for the report's warnings
        self.loaded = False
        self.prepared = False
        self.charts_html_path: Optional[Path] = None
        self.charts_page: Tuple[List[Dict[str, Any]], List[Dict[str, Any]]] = ([], [])
        self.query = ""
        self._session = None
        self._locker = None
        self._profiles: Dict[str, Dict[str, float]] = {}
        self._number_floor = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # injected parts
    # ------------------------------------------------------------------

    def generator(self):
        """The FigureTableGenerator (built once from the factory)."""
        if self._generator is None:
            src = self._generator_source
            if src is None:
                from .report.figure_table_generator import FigureTableGenerator
                src = FigureTableGenerator(output_dir=self.output_dir, language=self.language)
            self._generator = src() if callable(src) and not hasattr(src, "select_web_images") else src
        return self._generator

    def bind(self, session, evidence_locker) -> None:
        """The session and the evidence the plan is about (a resumed run
        calls this, or prepare, before build_collection)."""
        self._session, self._locker = session, evidence_locker
        self.query = str(getattr(session, "query", "") or "") or self.query

    def set_ledger(self, ledger) -> None:
        """The claims ledger: its profile texts stand in for the unwritten
        body and its numeric claims are linked to the candidates. May be
        given before or after prepare (after: topics are re-scored as
        long as no chapter was picked)."""
        with self._lock:
            self.ledger = ledger
            if not self.prepared or self.loaded:
                return
            self._attach_claims()
            if not any(p.get("picked") for p in self.chapters.values()):
                self._build_profiles()
                for cand in self.candidates.values():
                    if cand.get("kind") == "chart" and not cand.get("adopted"):
                        cand["score"], cand["score_parts"] = chart_candidates.score_panel(
                            cand["panel"], self._profiles.get(cand["section"]))
            self._save_auto()

    def set_targets(self, targets: Dict[str, Any]) -> None:
        """New writing targets (characters per chapter): the caps of the
        chapters that were not picked yet follow them."""
        with self._lock:
            for sid, target in (targets or {}).items():
                sid = str(sid)
                self.sections.setdefault(sid, {})["target"] = self._int(target)
                plan = self.chapters.get(sid)
                if plan is not None and not plan.get("picked"):
                    plan["cap"], plan["chart_cap"] = self._caps(sid)

    @staticmethod
    def _int(value: Any) -> Optional[int]:
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _caps(self, sid: str) -> Tuple[int, int]:
        """(figures in the chapter, of which charts). A chapter whose
        writing target is known to be 0 (nothing researched) gets none;
        an unknown target (None) the fallback."""
        target = (self.sections.get(sid) or {}).get("target")
        if target is not None and target <= 0:
            return 0, 0
        cap = web_images.image_limit(target, CHARS_PER_FIGURE)
        return cap, min(cap, int(self.chart.max_per_section)) if self.chart.include_charts else 0

    # ------------------------------------------------------------------
    # prepare
    # ------------------------------------------------------------------

    def _read_sections(self, session, parts_by_section, targets) -> None:
        titles: Dict[str, Tuple[str, str]] = {}
        order: List[str] = []
        try:
            for it in session.research_plan.table_of_contents.get_flat_sections():
                sid = str(it.section)
                titles[sid] = (str(getattr(it, "title", "") or ""), str(getattr(it, "description", "") or ""))
                order.append(sid)
        except Exception:
            pass
        contents = getattr(session, "section_contents", None) or {}
        known = [str(s) for s in list(parts_by_section or {}) + list(contents) + list(targets or {})
                 if not str(s).startswith("_")]
        wanted = set(known)
        # chapters of the plan first (report order), then any other
        ordered = [s for s in order if s in wanted] if wanted else list(order)
        ordered += [s for s in _sort_sections(wanted) if s not in ordered]
        self.section_order = ordered
        for sid in ordered:
            data = contents.get(sid) if isinstance(contents.get(sid), dict) else {}
            title, goal = titles.get(sid, ("", ""))
            rec = self.sections.setdefault(sid, {})
            rec["title"] = str(data.get("title") or title or sid)
            rec["goal"] = goal
            if targets and (sid in targets):
                rec["target"] = self._int(targets[sid])
            rec.setdefault("target", None)

    def _evidence_ids(self, sid: str) -> List[str]:
        try:
            return [e.id for e in self._locker.get_section_evidence(sid)]
        except Exception:
            return []

    def build_catalogs(self, session, evidence_locker) -> Dict[str, Any]:
        """Step 2b / 2c: run the number extraction ONCE, apply the derived
        metrics (to a copy of the store) and build every chapter's
        catalog. Idempotent; ``prepare`` calls it."""
        from .chartkit import build_section_catalog
        from .chartkit.data_layer import DEFAULT_PRIMARY_DOMAINS, SourcePolicy

        with self._lock:
            self.bind(session, evidence_locker)
            if self.store is not None or self.loaded:
                return self.catalogs
            if not self.section_order:
                self._read_sections(session, {}, {})
            store = None
            if self.extract_numbers is not None and self.chart.include_charts:
                store = self.extract_numbers(session=session, evidence_locker=evidence_locker)
                # a cancel the extraction swallowed: nothing of it is kept
                self.cancel()
            if store is None:
                self.store = False                      # asked once, nothing to plot
                return self.catalogs
            if self.chart.derived_metrics:
                store = self._derived(store)
            self.store = store
            style, new_forms = self.chart.style, self.chart.new_forms
            policy = SourcePolicy.for_style(
                style, tuple(DEFAULT_PRIMARY_DOMAINS) + tuple(self.chart.primary_domains))
            for sid in self.section_order:
                if (self.chapters.get(sid) or {}).get("adopted"):
                    continue
                cat = build_section_catalog(store.data_points, sid, self._evidence_ids(sid),
                                            primary_domains=policy,
                                            drop_mixed_periods=(style == "enhanced"),
                                            new_forms=new_forms)
                self.catalogs[sid] = cat
                if self.output_dir is not None and not cat.is_empty():
                    try:
                        self.output_dir.mkdir(parents=True, exist_ok=True)
                        (self.output_dir / f"chart_data_{sid}.json").write_text(
                            json.dumps(cat.to_data(extended=new_forms), ensure_ascii=False, indent=1),
                            encoding="utf-8")
                    except Exception:
                        pass
            return self.catalogs

    def _derived(self, store):
        """Derived metrics on a COPY (other stages read the same store)."""
        try:
            from .evidence.numerical_extractor import DerivedMetricsCalculator
            store = copy.deepcopy(store)
            calculator = DerivedMetricsCalculator(store)
            store.add_many(calculator.calculate_all(include_shares=self.chart.derived_market_shares))
            if self.chart.derived_fill_missing:
                for series in store.get_time_series():
                    store.add_many(calculator.interpolate_missing_years(series))
        except Exception as e:
            print(f"[FigureFirst] derived metrics failed: {e}")
        return store

    def _generator_sections(self, session, parts_by_section) -> Dict[str, Dict[str, Any]]:
        """The section data select_web_images reads, for chapters that
        have no body yet: title, stored images, the sources' key points
        and the writing target."""
        contents = getattr(session, "section_contents", None) or {}
        out: Dict[str, Dict[str, Any]] = {}
        for sid in self.section_order:
            data = dict(contents.get(sid)) if isinstance(contents.get(sid), dict) else {}
            data.setdefault("title", self.sections[sid]["title"])
            images = list(data.get("images") or [])
            extracted = list(data.get("extracted_content") or [])
            for part in (parts_by_section or {}).get(sid) or []:
                points = _get(part, "key_points", None) or []
                if points:
                    extracted.append({"key_points": list(points)})
                for img in _get(part, "images", None) or []:
                    if isinstance(img, dict) and img.get("src") and \
                            not any(i.get("src") == img["src"] for i in images if isinstance(i, dict)):
                        images.append(img)
            data["images"], data["extracted_content"] = images, extracted
            data["target_chars"] = self.sections[sid].get("target")
            out[sid] = data
        return out

    def _ledger_texts(self) -> Dict[str, List[Tuple[str, float]]]:
        out: Dict[str, List[Tuple[str, float]]] = {}
        if self.ledger is None:
            return out
        for sid in self.section_order:
            try:
                out[sid] = [(str(t), float(w)) for t, w in self.ledger.profile_texts(sid) or []]
            except Exception:
                out[sid] = []
        return out

    def _build_profiles(self, gen_sections: Optional[Dict[str, Any]] = None) -> None:
        gen = self.generator()
        if gen_sections is None:
            gen_sections = self._gen_sections or {}
        texts = gen._section_profile_texts(self._session, self._locker, gen_sections, self._ledger_texts())
        self._profiles = web_images.build_section_profiles({str(k): v for k, v in texts.items()})

    _gen_sections: Optional[Dict[str, Any]] = None

    def _attach_claims(self) -> None:
        claims = getattr(self.ledger, "claims", None) or []
        by_ref: Dict[Tuple[str, str], List[str]] = {}
        for c in claims:
            ref = _get(c, "series_ref", None)
            cid = _get(c, "id", None)
            if ref and cid:
                by_ref.setdefault((str(_get(ref, "section", "")), str(_get(ref, "key", ""))), []).append(str(cid))
        for cand in self.candidates.values():
            if cand.get("kind") != "chart" or cand.get("adopted"):
                continue
            ids: List[str] = []
            for key in cand.get("series_keys") or []:
                ids += [i for i in by_ref.get((cand["section"], str(key)), []) if i not in ids]
            cand["claim_ids"] = ids

    def prepare(self, session, evidence_locker, parts_by_section, targets) -> None:
        """Steps 2b-2c: number extraction (once), catalogs, chart
        candidates (enumerated and scored), web images (chosen from the
        texts known before writing, downloaded and inspected) and every
        chapter's cap. No LLM call of its own.

        A loaded plan is not recomputed (the session is only bound).
        Past the time budget the web-image downloads are skipped
        (recorded with ``budget.skip_stage``); charts come from the one
        extraction pass only."""
        with self._lock:
            self.bind(session, evidence_locker)
            if self.loaded:
                return
            self._read_sections(session, parts_by_section, targets)
            for sid in self.section_order:
                plan = self.chapters.get(sid)
                if plan is None:
                    cap, chart_cap = self._caps(sid)
                    self.chapters[sid] = {"section": sid, "cap": cap, "chart_cap": chart_cap, "offered": [],
                                          "chosen": [], "judgments": {}, "demoted": [], "picked": False}
                elif not plan.get("picked"):
                    plan["cap"], plan["chart_cap"] = self._caps(sid)
            self._gen_sections = self._generator_sections(session, parts_by_section)
            self._build_profiles(self._gen_sections)

            self.build_catalogs(session, evidence_locker)
            if self.chart.include_charts:
                for sid in self.section_order:
                    cat = self.catalogs.get(sid)
                    if cat is None or cat.is_empty() or self.chapters[sid].get("adopted"):
                        continue
                    self.cancel()
                    stats: Dict[str, Any] = {}
                    found = chart_candidates.enumerate_candidates(
                        cat, self.chart.style, self.chart.new_forms, self._profiles.get(sid), stats=stats)
                    self.enumeration[sid] = stats
                    dropped = chart_candidates.dropped_summary(stats)
                    if dropped:
                        print(f"[FigureFirst] chapter {sid}: candidates left out — {dropped}")
                    for cand in found:
                        self.candidates[cand["id"]] = cand
            self._attach_claims()

            over_time = bool(self.budget is not None and self.budget.time_exceeded("figure planning"))
            if self.chart.include_images:
                if over_time:
                    self._skip(STAGE_WEB_IMAGES)
                else:
                    self._select_images(session, evidence_locker)
            # a plan made while the run was being cancelled is never saved
            # as final (a resumed run would reload it as it is)
            self.cancel()
            self.prepared = True
            n_charts = sum(1 for c in self.candidates.values() if c["kind"] == "chart")
            print(f"[FigureFirst] {n_charts} chart candidate(s), "
                  f"{len(self.candidates) - n_charts} web image(s) over {len(self.section_order)} chapter(s)")
            self._save_auto()

    def _skip(self, stage: str) -> None:
        if stage not in self.skipped_stages:
            self.skipped_stages.append(stage)
        try:
            self.budget.skip_stage(stage)
        except Exception:
            pass
        print(f"[FigureFirst] time budget exceeded: skipping {stage}")

    def _select_images(self, session, evidence_locker) -> None:
        gen = self.generator()
        sections = {sid: data for sid, data in (self._gen_sections or {}).items()
                    if not self.chapters[sid].get("adopted")}
        limits = {sid: self.chapters[sid]["cap"] for sid in sections}
        # a revision: the web images the kept chapters adopted are taken
        # (the same picture is never offered to a revised chapter again)
        adopted = {cid for cid, c in self.candidates.items()
                   if c.get("adopted") and c.get("kind") == "web_image"}
        try:
            gen._reset_image_dedup()
            register = getattr(gen, "_register_image", None)
            for cid in sorted(adopted) if register is not None else ():
                image = self.candidates[cid].get("image") or {}
                path = image.get("image_path")
                register(str((image.get("cand") or {}).get("src") or ""),
                         path if path and Path(path).is_file() else None, None)
            chosen = gen.select_web_images(session, evidence_locker, sections,
                                           ledger_texts=self._ledger_texts(), limits=limits)
        except Exception as e:
            print(f"[FigureFirst] web image selection failed: {e}")
            self.warnings.append(f"Web画像の選定に失敗しました（{str(e)[:120]}）。画像なしで続行します。")
            return
        self.web_image_rejected = list(gen.web_image_record.get("rejected", []))
        for sid, selections in chosen.items():
            for sel in selections:
                cand = self._image_candidate(str(sid), sel)
                if cand is not None and cand["id"] not in adopted:
                    self.candidates[cand["id"]] = cand

    def _image_candidate(self, sid: str, sel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        page = sel["cand"]
        src = str(page.get("src") or "")
        cid = "wi_" + hashlib.sha1(src.encode("utf-8")).hexdigest()[:12]
        path = sel.get("image_path")
        if not path and sel.get("image_data") and self.output_dir is not None:
            # a picture held in memory only: kept as a file so the plan can be reloaded
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"img_{cid[3:]}.png"
            Path(path).write_bytes(sel["image_data"])
        if not path:
            return None
        base = _without_source_label(web_images.caption_base(page))
        page_title = web_images.plain_text(page.get("page_title", ""), 120)
        host = re.sub(r"^[a-z]+://([^/]+).*$", r"\1", str(page.get("page_url") or src), flags=re.I)
        origin = page_title or host
        title = base or ("参考図" if self.language == "ja" else "Reference figure")
        score = float(sel["detail"].get("score") or 0.0)
        return {
            "id": cid, "kind": "web_image", "section": sid, "form": "image", "series_keys": [],
            "title": title,
            "shows": (f"{origin}に掲載の図" + (f"「{base}」" if base else "") + "。") if self.language == "ja"
            else f"A figure from {origin}" + (f": {base}." if base else "."),
            "key_values": [], "source_line": (f"出典: {origin}" + (f"（{host}）" if host and host != origin else "")),
            "claim_ids": [], "score": round(score, 4),
            # a web image is scored on text relevance alone (web_images.score_candidate)
            "score_parts": {"source": 0.0, "completeness": 0.0, "change": 0.0, "topic": round(score, 4)},
            "panel": None, "duplicate_of": None,
            "image": {"cand": {k: v for k, v in page.items() if isinstance(v, (str, int, float, bool, type(None)))},
                      "detail": sel["detail"], "image_path": str(path), "props": sel.get("props") or {}},
        }

    # ------------------------------------------------------------------
    # pick
    # ------------------------------------------------------------------

    def _ranked(self, sid: str) -> List[Dict[str, Any]]:
        own = [c for c in self.candidates.values() if c.get("section") == sid]
        return sorted(own, key=chart_candidates.sort_key)

    def _shortlist(self, sid: str) -> List[Dict[str, Any]]:
        ranked = self._ranked(sid)
        charts = [c for c in ranked if c["kind"] == "chart"]
        images = [c for c in ranked if c["kind"] != "chart"]
        short = [c for c in charts if not c.get("duplicate_of")][:SHORTLIST_MAX]
        short += [c for c in charts if c.get("duplicate_of")][:max(0, SHORTLIST_MAX - len(short))]
        return sorted(short + images, key=chart_candidates.sort_key)

    def _admit(self, sid: str, ids: Iterable[str], limit: int) -> List[str]:
        """The ids that fit the chapter's caps, in the given order: no id
        twice, no second form of one series set, charts within the chart cap."""
        plan = self.chapters[sid]
        chosen: List[str] = []
        sets: List[Tuple[str, ...]] = []
        charts = 0
        for cid in ids:
            cand = self.candidates.get(cid)
            if cand is None or cid in chosen or len(chosen) >= limit:
                continue
            if cand["kind"] == "chart":
                sig = tuple(sorted(cand.get("series_identity") or []))
                if charts >= plan["chart_cap"] or (sig and sig in sets):
                    continue
                sets.append(sig)
                charts += 1
            chosen.append(cid)
        return chosen

    @staticmethod
    def _parse_pick(text: str) -> Optional[List[Tuple[str, str]]]:
        """[(id, reason)] of a pick reply; None when it holds no JSON
        list of figures (code fences and prose around it are tolerated)."""
        s = str(text or "").strip()
        if not s:
            return None
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
        if m:
            s = m.group(1).strip()
        data = None
        for open_, close in (("{", "}"), ("[", "]")):
            a, b = s.find(open_), s.rfind(close)
            if a < 0 or b < a:
                continue
            try:
                data = json.loads(s[a:b + 1])
                break
            except json.JSONDecodeError:
                continue
        if isinstance(data, dict):
            data = data.get("figures", data.get("ids"))
        if not isinstance(data, list):
            return None
        out = []
        for item in data:
            if isinstance(item, str):
                out.append((item.strip(), ""))
            elif isinstance(item, dict) and item.get("id"):
                out.append((str(item["id"]).strip(), " ".join(str(item.get("reason") or "").split())))
        return out

    def pick_messages(self, sid: str, offered: List[Dict[str, Any]]) -> Dict[str, str]:
        plan = self.chapters[sid]
        ja = self.language == "ja"
        system = FIGURE_PICK_PROMPTS["ja" if ja else "en"] \
            .replace("{cap}", str(plan["cap"])).replace("{chart_cap}", str(plan["chart_cap"]))
        rows = [{"id": c["id"], "kind": "chart" if c["kind"] == "chart" else "web_image", "form": c["form"],
                 "title": c["title"], "shows": c["shows"], "score": c["score"]} for c in offered]
        listing = json.dumps(rows, ensure_ascii=False, indent=1)
        rec = self.sections.get(sid) or {}
        if ja:
            user = (f"調査テーマ: {self.query}\n章: {sid}. {rec.get('title', '')}\n章の目的: {rec.get('goal', '')}\n"
                    f"図の上限: {plan['cap']}（うちチャート {plan['chart_cap']}）\n図の候補（点数の高い順）:\n{listing}")
        else:
            user = (f"Topic: {self.query}\nChapter: {sid}. {rec.get('title', '')}\nPurpose: {rec.get('goal', '')}\n"
                    f"Max figures: {plan['cap']} (charts: {plan['chart_cap']})\nCandidates (best first):\n{listing}")
        return {"system": system, "user": user}

    def pick(self, sid: str) -> Dict[str, Any]:
        """The chapter plan: ONE LLM call (stage "figures") that chooses
        ids from the ranked shortlist, up to the cap. A reply that cannot
        be read (or a failed call) -> the top-scored candidates, up to
        min(cap, 2), no retry. An id that was not offered is ignored. A
        chapter without candidates makes no call. A chapter already
        picked (also: loaded, adopted) is returned as it is."""
        sid = str(sid)
        with self._lock:
            plan = self.chapters.get(sid)
            if plan is None:
                cap, chart_cap = self._caps(sid)
                plan = self.chapters[sid] = {"section": sid, "cap": cap, "chart_cap": chart_cap, "offered": [],
                                             "chosen": [], "judgments": {}, "demoted": [], "picked": False}
            if plan.get("picked"):
                return plan
            offered = self._shortlist(sid) if plan["cap"] > 0 else []
            plan["offered"] = [c["id"] for c in offered]
        if not offered:
            with self._lock:
                plan.update({"picked": True, "llm_called": False, "fallback": False})
                self._save_auto()
            return plan
        self.cancel()
        msgs = self.pick_messages(sid, offered)
        picks: Optional[List[Tuple[str, str]]] = None
        error = None
        try:
            with llm_stage("figures"):
                resp = self.llm.generate(msgs["user"], system_prompt=msgs["system"])
            picks = self._parse_pick(getattr(resp, "content", "") or "")
        except Exception as e:
            if type(e).__name__ == "RunCancelled":
                raise
            error = f"{type(e).__name__}: {e}"
        with self._lock:
            allowed = set(plan["offered"])
            known = [(i, r) for i, r in (picks or []) if i in allowed]
            ignored = [i for i, _r in (picks or []) if i not in allowed]
            fallback = picks is None or (bool(picks) and not known)
            if fallback:
                chosen = self._admit(sid, plan["offered"], min(plan["cap"], FALLBACK_FIGURES))
                judgments: Dict[str, str] = {}
            else:
                chosen = self._admit(sid, [i for i, _r in known], plan["cap"])
                judgments = {i: r for i, r in known if i in chosen and r}
            plan.update({"chosen": chosen, "judgments": judgments, "picked": True, "llm_called": True,
                         "fallback": fallback})
            if ignored:
                plan["ignored_ids"] = ignored
            if error:
                plan["error"] = error[:200]
            if fallback:
                print(f"[FigureFirst] chapter {sid}: pick reply not usable"
                      f"{' (' + error + ')' if error else ''}; using the top {len(chosen)} candidate(s)")
            self._save_auto()
            return plan

    # ------------------------------------------------------------------
    # numbers
    # ------------------------------------------------------------------

    def _next_number(self) -> int:
        used = [int(r.get("number") or 0) for r in self.registry.values()]
        return max(used + [self._number_floor]) + 1

    def _register(self, cid: str, placement: str) -> Dict[str, Any]:
        entry = self.registry.get(cid)
        if entry is None:
            n = self._next_number()
            entry = self.registry[cid] = {"number": n, "placement": placement,
                                          "section": self.candidates[cid]["section"], "anchor": f"fig-{n}"}
        return entry

    def assign_numbers(self) -> None:
        """One global numbering over the chosen figures, in report order
        (chapter order, then the order chosen). A figure that has a
        number keeps it for good; new figures continue after the
        highest number ever given."""
        with self._lock:
            order = [s for s in self.section_order if s in self.chapters]
            order += [s for s in _sort_sections(self.chapters) if s not in order]
            for sid in order:
                for cid in self.chapters[sid].get("chosen") or []:
                    if cid in self.candidates:
                        self._register(cid, "body")
            self._save_auto()

    def number_of(self, cid: str) -> Optional[int]:
        entry = self.registry.get(cid)
        return int(entry["number"]) if entry else None

    def body_ids(self, sid: Optional[str] = None) -> List[str]:
        """The figures that are in the body now, by number."""
        ids = [cid for cid, r in self.registry.items() if r.get("placement") == "body"
               and cid in self.candidates and (sid is None or r.get("section") == str(sid))]
        return sorted(ids, key=lambda c: self.registry[c]["number"])

    # ------------------------------------------------------------------
    # the writer's brief
    # ------------------------------------------------------------------

    @staticmethod
    def _value_text(kv: Dict[str, Any]) -> str:
        from .chartkit.facts import _fmt
        try:
            shown = _fmt(float(kv["value"]), str(kv.get("unit") or ""))
        except (TypeError, ValueError, KeyError):
            return ""
        return f"{kv.get('label')}={shown}"

    def brief(self, sid: str) -> str:
        """The chapter's figures for the writer, one line each: 図N, the
        title, what it shows, the values the program read (with units)
        and the source. '' when the chapter has none. (The heading and
        the writing rule around it are the writer prompt's.)"""
        lines = []
        ja = self.language == "ja"
        for cid in self.body_ids(sid):
            cand = self.candidates[cid]
            n = self.registry[cid]["number"]
            values = "、".join(v for v in (self._value_text(kv) for kv in cand.get("key_values") or []) if v)
            source = str(cand.get("source_line") or "").strip()
            if ja:
                line = f"- 図{n}「{cand['title']}」: {cand['shows']}"
                if values:
                    line += f" 主な値: {values}。"
                if source:
                    line += f" {source}"
            else:
                line = f"- Figure {n} \"{cand['title']}\": {cand['shows']}"
                if values:
                    line += f" Key values: {values}."
                if source:
                    line += f" {source}"
            lines.append(line)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # the paragraph check
    # ------------------------------------------------------------------

    def _check(self, sid: str, text: str, at: str) -> List[str]:
        plan = self.chapters.get(sid)
        if plan is None:
            return []
        demoted = []
        for cid in self.body_ids(sid):
            n = self.registry[cid]["number"]
            if names_figure(text, n):
                continue
            reason = (f"図{n}を名指しする{PARAGRAPH_MIN_CHARS}字以上の段落が本文にありません"
                      if self.language == "ja"
                      else f"no paragraph of {PARAGRAPH_MIN_CHARS}+ characters names Figure {n}")
            plan.setdefault("demoted", []).append({"id": cid, "reason": reason, "at": at})
            self.registry[cid]["placement"] = "appendix"
            demoted.append(cid)
        return demoted

    def after_write(self, sid: str, text: str) -> List[str]:
        """After the chapter is written: a figure stays in the body only
        if some paragraph of 150+ characters names it (図N, 図 N, full-
        width digits too). The others are moved to the appendix (reason
        recorded, at "write") and keep their number. Returns their ids."""
        with self._lock:
            demoted = self._check(str(sid), text, "write")
            self._save_auto()
            return demoted

    @staticmethod
    def _chapter_texts(chapters: Any) -> Dict[str, str]:
        out: Dict[str, str] = {}
        if isinstance(chapters, dict):
            items = [(k, v) for k, v in chapters.items()]
        else:
            items = [(None, c) for c in (chapters or [])]
        for key, value in items:
            if isinstance(value, str):
                sid, text = key, value
            else:
                sid = next((v for v in (_get(value, k) for k in ("section_id", "section", "id", "number"))
                            if v not in (None, "")), key)
                text = next((v for v in (_get(value, k) for k in ("content", "body", "text"))
                             if isinstance(v, str)), "")
            if sid is not None and not str(sid).startswith("_"):
                out[str(sid)] = str(text or "")
        return out

    def reconcile(self, chapters) -> Dict[str, Any]:
        """The same check on the FINAL text (after verification), at
        "verify". ``chapters``: {section id: text}, or chapter objects /
        dicts with a section id and their text. The text is never
        edited. Returns {"demoted": [ids], "unmatched": [{section,
        number}], "warnings": [Japanese sentences]}; ``unmatched`` are
        the 図N of the text that match no figure of the report."""
        with self._lock:
            texts = self._chapter_texts(chapters)
            demoted: List[str] = []
            for sid, text in texts.items():
                demoted += self._check(sid, text, "verify")
            known = {int(r["number"]) for r in self.registry.values()}
            unmatched = []
            for sid, text in texts.items():
                for n in sorted(set(figure_numbers_in(text))):
                    if n not in known:
                        unmatched.append({"section": sid, "number": n})
            warnings = []
            if demoted:
                nums = "、".join(f"図{self.registry[c]['number']}" for c in demoted)
                warnings.append(f"検証後の本文に説明の段落が残らなかった図（{nums}）を付録へ移しました（図番号はそのままです）。")
            if unmatched:
                refs = "、".join(f"第{u['section']}章の図{u['number']}" for u in unmatched[:8])
                warnings.append(f"本文が参照する図のうち、レポートに存在しない番号があります（{refs}"
                                f"{'…' if len(unmatched) > 8 else ''}）。本文は変更していません。")
            self.warnings += [w for w in warnings if w not in self.warnings]
            self._save_auto()
            return {"demoted": demoted, "unmatched": unmatched, "warnings": warnings}

    # ------------------------------------------------------------------
    # summary
    # ------------------------------------------------------------------

    def describe(self, cid: str) -> Optional[Dict[str, Any]]:
        """What the program knows about one figure (no panel)."""
        cand = self.candidates.get(cid)
        if cand is None:
            return None
        entry = self.registry.get(cid) or {}
        return {"id": cid, "number": entry.get("number"), "placement": entry.get("placement"),
                "anchor": entry.get("anchor"), "section": cand["section"], "kind": cand["kind"],
                "form": cand["form"], "title": cand["title"], "shows": cand["shows"],
                "key_values": [dict(kv) for kv in cand.get("key_values") or []],
                "source_line": cand.get("source_line") or "", "score": cand.get("score"),
                "claim_ids": list(cand.get("claim_ids") or [])}

    def summary_inputs(self) -> Dict[str, Any]:
        """{"figures": [...]}: the figures in the body (by number), each
        with id, number, title, section, what it shows, key values and
        source — the key-figure candidates of the summary prompt."""
        with self._lock:
            return {"figures": [self.describe(cid) for cid in self.body_ids()]}

    # ------------------------------------------------------------------
    # the collection
    # ------------------------------------------------------------------

    def appendix_ids(self) -> List[str]:
        """The appendix: the demoted figures and the unchosen candidates
        (one form per series set), best score first. Every figure that
        already has an appendix number (demoted, or placed there by an
        earlier build) stays — a number, once given, never disappears;
        unchosen candidates without a number fill the appendix up to
        APPENDIX_MAX."""
        body = set(self.body_ids())
        taken_sets = {tuple(sorted(self.candidates[c].get("series_identity") or []))
                      for c in body if self.candidates[c]["kind"] == "chart"}
        demoted = [c for c, r in self.registry.items()
                   if r.get("placement") == "appendix" and c in self.candidates]
        demoted_set = set(demoted)
        rest = [c for c in self.candidates.values() if c["id"] not in body and c["id"] not in demoted_set]
        picked: List[str] = []
        for cand in sorted((self.candidates[c] for c in demoted), key=chart_candidates.sort_key) + \
                sorted(rest, key=chart_candidates.sort_key):
            if len(picked) >= APPENDIX_MAX and cand["id"] not in demoted_set:
                break
            sig = tuple(sorted(cand.get("series_identity") or []))
            if cand["kind"] == "chart" and sig:
                if sig in taken_sets and cand["id"] not in demoted_set:
                    continue
                taken_sets.add(sig)
            if cand["kind"] != "chart" and cand["id"] not in demoted_set and not self.chart.include_images:
                continue
            picked.append(cand["id"])
        return sorted(picked, key=lambda c: chart_candidates.sort_key(self.candidates[c]))

    def _source_text(self, evidence_id, url):
        ev = None
        try:
            ev = (self._locker.get_evidence(evidence_id) if evidence_id else None) \
                or (self._locker.get_by_url(url) if url else None)
        except Exception:
            ev = None
        if ev is None:
            return None
        return (getattr(ev, "extracted_text", "") or "") or (getattr(ev, "content_excerpt", "") or "")

    def _safe_reason(self, cand: Dict[str, Any], reason: str) -> str:
        """The LLM's reason, usable as the 見るべき点 line only when every
        number in it is one the candidate itself states."""
        reason = " ".join(str(reason or "").split())
        if not reason:
            return ""
        own = json.dumps([cand.get("title"), cand.get("shows"), cand.get("key_values"),
                          (cand.get("panel") or {}).get("labels")], ensure_ascii=False, default=str)
        own = unicodedata.normalize("NFKC", own).replace(",", "")
        for num in _DIGITS.findall(unicodedata.normalize("NFKC", reason).replace(",", "")):
            if num not in own:
                return ""
        return reason

    def _chart_figure(self, cand: Dict[str, Any], entry: Dict[str, Any], record: Dict[str, Any]):
        from .chartkit import panel_semantics, render_png
        from .chartkit.facts import apply_facts
        from .chartkit.grounding import ground_panel
        from .report.figure_table_generator import Figure, FigureType, judgment_label

        style = self.chart.style
        panel = copy.deepcopy(cand["panel"])
        body = entry["placement"] == "body"
        if body:
            reason = self._safe_reason(cand, (self.chapters.get(cand["section"]) or {})
                                       .get("judgments", {}).get(cand["id"], ""))
            if reason:
                panel["judgment"] = reason
        try:
            g = ground_panel(panel, self._source_text)
        except Exception as e:
            g = {"checked": 0, "issues": [], "error": str(e)}
        panel["grounding"] = g
        if body:
            try:
                fx = apply_facts(panel, style)
            except Exception as e:
                fx = {"error": str(e)}
            if g["issues"] and style == "enhanced":
                panel["caption"] = (str(panel.get("caption") or "").rstrip()
                                    + f"　※{len(g['issues'])}点の値は出典本文で確認できませんでした（要確認）。")
        else:
            # the appendix prints one line: what the chart shows and its source
            fx = {}
            panel["caption"] = " ".join(x for x in (cand.get("shows"), cand.get("source_line")) if x)
            panel["judgment"] = ""
        path = render_png(panel, self.output_dir / f"chart_{panel['id']}.png", language=self.language,
                          style=style, embed_text=False)
        if fx.get("conflict"):
            record["conflicts"].append((panel, fx["conflict"]))
        if g["issues"]:
            record["ungrounded"].append((panel, g["issues"]))
        src = next((s.get("url") for ser in panel.get("series", [])
                    for s in (ser.get("sources") or []) if s and s.get("url")), None)
        caption = str(panel.get("caption") or "")
        judgment = str(panel.get("judgment") or "")
        figure = Figure(
            figure_id=panel["id"], figure_type=FigureType.CHART, title=str(panel.get("title") or ""),
            caption=(caption + ("　" + judgment_label(self.language) + judgment if judgment else "")).strip(),
            source_url=src, section_id=cand["section"], image_path=path,
            alt_text=f"{panel.get('title', '')}: {judgment}" if judgment else str(panel.get("title") or ""),
            chart_data=panel_semantics(panel),
        )
        return figure, panel

    def _image_figure(self, cand: Dict[str, Any], index: int):
        image = cand.get("image") or {}
        path = Path(str(image.get("image_path") or ""))
        if not path.is_absolute() and self.output_dir is not None:
            path = self.output_dir / path
        if not path.is_file():
            return None, None
        gen = self.generator()
        page = image.get("cand") or {}
        figure, entry = gen.web_image_figure(cand["section"], index, {
            "cand": page, "detail": image.get("detail") or
            {"score": cand.get("score"), "used": {}, "strong": [], "matched": []},
            "image_path": path, "image_data": None, "props": image.get("props") or {}})
        base = web_images.caption_base(page)
        clean = _without_source_label(base)
        if clean != base:
            # the source's own figure number never reaches the report
            figure.title = clean or ("参考図" if self.language == "ja" else "Reference figure")
            figure.caption = web_images.plain_text(gen._image_caption(
                clean, web_images.plain_text(page.get("page_title", ""), 120),
                page.get("page_url", "") or page.get("src", "")))
            entry["caption"] = figure.caption
        return figure, entry

    def build_collection(self, include_tables: bool = False):
        """(FigureTableCollection, FigureTableGenerator) built from the
        plan — rendering only, no LLM call for figures. Body figures
        carry placement "body" and their number; the appendix (see
        appendix_ids) placement "appendix", a one-line caption (what it
        shows + source) and a number after the body's (given once).
        charts.html lists every chart candidate (``charts_html_path``;
        its inputs are kept in ``charts_page``). ``include_tables``:
        also run the generator's table extraction, as the figure stage
        does today."""
        from .chartkit import render_html
        from .chartkit.facts import apply_facts
        from .chartkit.render_png import FONT_STATE
        from .report.figure_table_generator import FigureTableCollection

        with self._lock:
            gen = self.generator()
            if self.output_dir is None:
                self.output_dir = Path(gen.output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            collection = FigureTableCollection()
            body = self.body_ids()
            appendix = self.appendix_ids()
            for cid in appendix:                        # numbered once, by score, after the body
                self._register(cid, "appendix")
            record: Dict[str, Any] = {"conflicts": [], "ungrounded": []}
            drawn: Dict[str, Dict[str, Any]] = {}
            accepted: List[Dict[str, Any]] = []
            per_section: Dict[str, int] = {}
            failed: List[str] = []
            for cid in body + [c for c in appendix if c not in body]:
                cand, entry = self.candidates[cid], self.registry[cid]
                try:
                    if cand["kind"] == "chart":
                        figure, panel = self._chart_figure(cand, entry, record)
                        drawn[cid] = panel
                    else:
                        idx = per_section.get(cand["section"], 0) + 1
                        figure, acc = self._image_figure(cand, idx)
                        if figure is None:
                            failed.append(cid)
                            continue
                        per_section[cand["section"]] = idx
                        accepted.append(acc)
                except Exception as e:
                    print(f"[FigureFirst] figure {cid} not built: {e}")
                    failed.append(cid)
                    continue
                figure.number, figure.placement = int(entry["number"]), entry["placement"]
                figure.anchor, figure.plan_id = entry["anchor"], cid
                figure.shows = cand.get("shows") or None
                (collection.charts if cand["kind"] == "chart" else collection.figures).append(figure)
            if failed:
                self.warnings.append(f"計画した図のうち {len(failed)} 件を描画できませんでした"
                                     f"（{'、'.join(failed[:5])}）。")
            self._chart_warnings(record, bool(collection.charts), FONT_STATE)

            if self.chart.include_images or accepted:
                gen.web_image_record = {"accepted": accepted, "rejected": list(self.web_image_rejected)}
                gen._write_web_image_record(self.output_dir)

            # charts.html: every chart candidate, chapter by chapter
            panels, sections = [], []
            for sid in self.section_order + [s for s in _sort_sections(self.chapters)
                                             if s not in self.section_order]:
                ids = []
                for cand in self._ranked(sid):
                    if cand["kind"] != "chart":
                        continue
                    panel = drawn.get(cand["id"])
                    if panel is None:
                        panel = copy.deepcopy(cand["panel"])
                        try:
                            apply_facts(panel, self.chart.style)
                        except Exception:
                            pass
                    panels.append(panel)
                    ids.append(cand["id"])
                if ids:
                    sections.append({"title": f"{sid}. {(self.sections.get(sid) or {}).get('title', '')}",
                                     "panel_ids": ids})
            self.charts_page = (panels, sections)
            if panels:
                try:
                    page = render_html(panels, title=f"{self.query} — チャート",
                                       subtitle="数値はデータ層から。斜線＝換算・導出・推定・二次。各パネルに出所と見るべき点。",
                                       sections=sections)
                    self.charts_html_path = self.output_dir / "charts.html"
                    self.charts_html_path.write_text(page, encoding="utf-8")
                except Exception as e:
                    print(f"[FigureFirst] charts.html failed: {e}")
            self._write_yield(collection, drawn, failed)

            if include_tables and self._session is not None:
                try:
                    tables = gen.generate_from_recommendations(
                        session=self._session, evidence_locker=self._locker, recommendations=[],
                        include_images=False, include_tables=True, demoted_tables=[])
                    collection.tables.extend(tables.tables)
                except Exception as e:
                    print(f"[FigureFirst] table extraction failed: {e}")
            print(f"[FigureFirst] collection: {len(body)} body figure(s), {len(appendix)} in the appendix, "
                  f"{len(panels)} chart(s) in charts.html")
            self._save_auto()
            return collection, gen

    def _chart_warnings(self, record: Dict[str, Any], any_chart: bool, font_state: Dict[str, Any]) -> None:
        from .chartkit.grounding import PROBLEM_TEXT
        out = []
        if record["ungrounded"]:
            parts = []
            for panel, issues in record["ungrounded"][:4]:
                it = issues[0]
                parts.append(f"「{panel.get('title', '')}」{it.get('label')}={it.get('value')}: "
                             f"{PROBLEM_TEXT.get(it['problem'], it['problem'])}")
            n = sum(len(i) for _p, i in record["ungrounded"])
            out.append(f"チャートの {n} 点の値が出典本文で確認できませんでした（図は表示しています。"
                       f"要確認: " + "／".join(parts) + ("…" if len(record["ungrounded"]) > 4 else "") + "）。")
        if record["conflicts"]:
            parts = [f"「{p.get('title', '')}」の「{c['judgment'][:40]}」: {c['reason']}"
                     for p, c in record["conflicts"][:3]]
            out.append(f"データと食い違う可能性のある「見るべき点」が {len(record['conflicts'])} 件あります"
                       f"（文はそのままにしています。要確認: " + "／".join(parts) + "）。")
        if font_state.get("japanese_missing") and self.language == "ja" and any_chart:
            out.append("日本語フォントが見つからないため、チャート画像の日本語が□で表示される可能性が"
                       "あります（fonts-noto-cjk などを導入してください）。")
        self.warnings += [w for w in out if w not in self.warnings]

    def _write_yield(self, collection, drawn: Dict[str, Dict[str, Any]], failed: List[str]) -> None:
        """figures/chart_yield.json in the shape the chart stage writes,
        with what the plan did per chapter."""
        store = self.store if self.store not in (None, False) else None
        y: Dict[str, Any] = {"style": self.chart.style, "new_forms": self.chart.new_forms,
                             "figure_first": True,
                             "data_points": len(getattr(store, "data_points", []) or []), "chapters": {}}
        forms: Dict[str, int] = {}
        for sid, plan in self.chapters.items():
            cat = self.catalogs.get(sid)
            stats = self.enumeration.get(sid) or {}
            own = [c for c in self._ranked(sid) if c["kind"] == "chart"]
            y["chapters"][sid] = {
                "catalog": dict(getattr(cat, "stats", {}) or {}), "series": len(getattr(cat, "series", {}) or {}),
                "enumeration": {k: stats.get(k) for k in ("requested", "tried", "valid", "kept", "dropped")},
                "rejected": list(stats.get("rejected") or []),
                "valid": len(own), "rendered": sum(1 for c in own if c["id"] in drawn),
                "cap": plan.get("cap"), "chosen": list(plan.get("chosen") or []),
                "fallback": bool(plan.get("fallback")), "demoted": list(plan.get("demoted") or []),
                "panels": [{"id": c["id"], "form": c["form"], "form_requested": c.get("form_requested"),
                            "score": c["score"], "rendered": c["id"] in drawn,
                            "placement": (self.registry.get(c["id"]) or {}).get("placement")} for c in own]}
            for c in own:
                if c["id"] in drawn:
                    forms[c["form"]] = forms.get(c["form"], 0) + 1
        y.update({"warnings": list(self.warnings), "charts": len(collection.charts), "form_counts": forms,
                  "render_failed": list(failed)})
        try:
            (self.output_dir / "chart_yield.json").write_text(
                json.dumps(y, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        except Exception as e:
            print(f"[FigureFirst] chart_yield.json failed: {e}")

    # ------------------------------------------------------------------
    # files
    # ------------------------------------------------------------------

    @staticmethod
    def _figures_dir(directory) -> Path:
        directory = Path(directory)
        return directory if directory.name == "figures" else directory / "figures"

    def _save_auto(self) -> None:
        if self.autosave and self.output_dir is not None and (self.prepared or self.loaded):
            try:
                self.save()
            except Exception as e:
                print(f"[FigureFirst] plan not saved: {e}")

    def _portable(self, cand: Dict[str, Any], base: Path) -> Dict[str, Any]:
        image = cand.get("image")
        if not image or not image.get("image_path"):
            return cand
        out = dict(cand, image=dict(image))
        try:
            out["image"]["image_path"] = str(Path(image["image_path"]).resolve().relative_to(base.resolve()))
        except (ValueError, OSError):
            pass
        return out

    def to_plan(self, base: Optional[Path] = None) -> Dict[str, Any]:
        base = base or self.output_dir or Path(".")
        order = self.section_order + [s for s in _sort_sections(self.chapters) if s not in self.section_order]
        ranked = sorted(self.candidates.values(),
                        key=lambda c: (order.index(c["section"]) if c["section"] in order else len(order),)
                        + chart_candidates.sort_key(c))
        return {
            "version": PLAN_VERSION, "query": self.query, "language": self.language,
            "settings": {"style": self.chart.style, "new_forms": self.chart.new_forms,
                         "max_per_section": self.chart.max_per_section,
                         "chars_per_figure": CHARS_PER_FIGURE, "appendix_max": APPENDIX_MAX,
                         "score_weights": dict(chart_candidates.SCORE_WEIGHTS)},
            "section_order": list(order),
            "sections": {s: dict(self.sections.get(s) or {}) for s in order},
            "candidates": [self._portable(c, base) for c in ranked],
            "chapters": [self.chapters[s] for s in order if s in self.chapters],
            "enumeration": {s: {k: v for k, v in st.items() if k != "rejected"}
                            for s, st in self.enumeration.items()},
            "web_images": {"rejected": list(self.web_image_rejected)},
            "skipped_stages": list(self.skipped_stages),
            "number_floor": self._number_floor,
            "warnings": list(self.warnings),
        }

    def save(self, directory=None) -> Tuple[Path, Path]:
        """Write figures/figure_plan.json and figures/figure_registry.json
        (``directory``: the folder that holds ``figures``, or the figures
        folder itself; default: the output directory)."""
        with self._lock:
            base = self._figures_dir(directory) if directory is not None else self.output_dir
            if base is None:
                raise ValueError("no directory to save the figure plan to")
            base.mkdir(parents=True, exist_ok=True)
            plan_path, reg_path = base / PLAN_FILE, base / REGISTRY_FILE
            for path, data in ((plan_path, self.to_plan(base)), (reg_path, self.registry)):
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
                tmp.replace(path)
            return plan_path, reg_path

    def load(self, directory=None) -> bool:
        """Read a saved plan and registry. True when both were read: the
        plan is then used as it is (prepare only binds the session;
        picked chapters are not asked again; numbers stay)."""
        with self._lock:
            base = self._figures_dir(directory) if directory is not None else self.output_dir
            if base is None:
                return False
            try:
                plan = json.loads((base / PLAN_FILE).read_text(encoding="utf-8"))
                registry = json.loads((base / REGISTRY_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            if not isinstance(plan, dict) or not isinstance(registry, dict):
                return False
            self._take_plan(plan, registry)
            if self.output_dir is None:
                self.output_dir = base
            self.loaded = True
            return True

    def _take_plan(self, plan: Dict[str, Any], registry: Dict[str, Any]) -> None:
        self.query = str(plan.get("query") or self.query)
        self.section_order = [str(s) for s in plan.get("section_order") or []]
        self.sections = {str(k): dict(v) for k, v in (plan.get("sections") or {}).items()}
        self.candidates = {str(c["id"]): c for c in plan.get("candidates") or [] if isinstance(c, dict) and c.get("id")}
        self.chapters = {str(p["section"]): p for p in plan.get("chapters") or [] if isinstance(p, dict)}
        self.enumeration = dict(plan.get("enumeration") or {})
        self.web_image_rejected = list((plan.get("web_images") or {}).get("rejected") or [])
        self.skipped_stages = list(plan.get("skipped_stages") or [])
        self.warnings = list(plan.get("warnings") or [])
        self._number_floor = int(plan.get("number_floor") or 0)
        self.registry = {str(k): dict(v) for k, v in registry.items() if isinstance(v, dict)}

    # ------------------------------------------------------------------
    # revision
    # ------------------------------------------------------------------

    def adopt_parent(self, registry: Dict[str, Any], plan: Dict[str, Any], kept_sections: Iterable[str],
                     parent_dir: Any = None) -> List[str]:
        """Revision: the kept chapters keep the parent's figures, their
        placement and their numbers; nothing of them is enumerated or
        picked again. New figures are numbered after the highest number
        of the WHOLE parent registry (a number is never used twice).
        ``parent_dir``: the parent's figures folder (its web-image files
        are referred to there). Call before prepare. Returns the adopted
        figure ids."""
        with self._lock:
            kept = {str(s) for s in kept_sections or []}
            registry = registry if isinstance(registry, dict) else {}
            plan = plan if isinstance(plan, dict) else {}
            self._number_floor = max([self._number_floor] + [
                int(_get(r, "number", 0) or 0) for r in registry.values() if isinstance(r, dict)])
            base = self._figures_dir(parent_dir) if parent_dir is not None else None
            adopted: List[str] = []
            for chapter in plan.get("chapters") or []:
                if not isinstance(chapter, dict) or str(chapter.get("section")) not in kept:
                    continue
                sid = str(chapter["section"])
                for cid in [c for c in self.candidates if self.candidates[c].get("section") == sid]:
                    self.candidates.pop(cid)
                    self.registry.pop(cid, None)
                self.chapters[sid] = dict(copy.deepcopy(chapter), picked=True, adopted=True)
                if sid in (plan.get("sections") or {}):
                    self.sections[sid] = dict(plan["sections"][sid])
            for cand in plan.get("candidates") or []:
                if not isinstance(cand, dict) or str(cand.get("section")) not in kept or not cand.get("id"):
                    continue
                cand = dict(copy.deepcopy(cand), adopted=True)
                image = cand.get("image")
                if base is not None and image and image.get("image_path") \
                        and not Path(image["image_path"]).is_absolute():
                    image["image_path"] = str(base / image["image_path"])
                self.candidates[str(cand["id"])] = cand
                if cand["id"] in registry:
                    self.registry[str(cand["id"])] = dict(registry[cand["id"]])
                    adopted.append(str(cand["id"]))
            return adopted

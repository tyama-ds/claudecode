"""
Researcher - Main research orchestration module.
"""

import contextlib
import json
import threading
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict, Any, Callable
from uuid import uuid4

from ..evidence.locker import EvidenceLocker, Evidence, EvidenceType
from ..evidence.content_filter import (
    ContentFilter,
    ContentFilterConfig,
    create_moderate_filter,
)
from ..utils.helpers import ResearchWarnings
from ..utils.cancellation import RunCancelled
from ..utils.timing import llm_stage, pop_llm_stage, push_llm_stage
from ..search.base import SearchResult
from ..search.multilingual import MultilingualSearcher, MultilingualSearchResult
from ..config import CrawlMode, MultilingualSearchConfig, ResearchSourceMode
from ..utils.helpers import extract_json_from_response
from .local_store import LocalDocumentStore
from .query_generator import QueryGenerator, ResearchPlan, TableOfContents, TableOfContentsItem
from .content_extractor import ContentExtractor, ExtractedContent
from .site_crawler import SiteCrawler, CrawlResult, extract_keywords_from_topic
from .fast_crawler import FastCrawler, EvaluationMode, CrawlResult as FastCrawlResult
from .ai_crawler import AICrawler


class ResearchState(str, Enum):
    """States of the research process."""
    INITIALIZED = "initialized"
    PLANNING = "planning"
    RESEARCHING = "researching"
    SYNTHESIZING = "synthesizing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class ResearchIteration:
    """Record of a single research iteration."""
    iteration_number: int
    section: str
    queries_executed: List[str] = field(default_factory=list)
    sources_found: int = 0
    content_extracted: int = 0
    gaps_identified: List[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: Optional[str] = None
    stop_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "iteration_number": self.iteration_number,
            "section": self.section,
            "queries_executed": self.queries_executed,
            "sources_found": self.sources_found,
            "content_extracted": self.content_extracted,
            "gaps_identified": self.gaps_identified,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "stop_reason": self.stop_reason,
        }


@dataclass
class ResearchSession:
    """Complete research session data."""
    session_id: str = field(default_factory=lambda: str(uuid4())[:8])
    query: str = ""
    requirements: str = ""
    state: ResearchState = ResearchState.INITIALIZED
    research_plan: Optional[ResearchPlan] = None
    iterations: List[ResearchIteration] = field(default_factory=list)
    section_contents: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: Optional[str] = None
    error_message: Optional[str] = None
    # --- resumable checkpoint state -------------------------------------
    # sections whose content generation FINISHED (resume skips them)
    completed_sections: List[str] = field(default_factory=list)
    # coarse processing stage at the last save (planning / researching /
    # section_completed / synthesizing / completed / cancelled / error)
    stage: str = ""
    # non-secret snapshot of the run configuration (for resume / reuse)
    run_config: Dict[str, Any] = field(default_factory=dict)
    # every checkpoint taken: {"stage","reason","at","completed_sections"}
    checkpoints: List[Dict[str, Any]] = field(default_factory=list)
    # artifacts that were ACTUALLY written at the last checkpoint
    saved_artifacts: Dict[str, str] = field(default_factory=dict)
    # figure first (research every chapter, then write every chapter):
    # chapters whose RESEARCH finished and whose body is not written yet.
    # Their section_contents entry has the collected sources and an empty
    # content; a resumed run writes them without researching them again.
    researched_sections: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = {
            "session_id": self.session_id,
            "query": self.query,
            "requirements": self.requirements,
            "state": self.state.value,
            "research_plan": self.research_plan.to_dict() if self.research_plan else None,
            # shallow snapshots: sections may be researched concurrently
            # while a checkpoint serializes the session
            "iterations": [i.to_dict() for i in list(self.iterations)],
            "section_contents": dict(self.section_contents),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error_message": self.error_message,
            "completed_sections": list(self.completed_sections),
            "stage": self.stage,
            "run_config": self.run_config,
            "checkpoints": list(self.checkpoints),
            "saved_artifacts": dict(self.saved_artifacts),
        }
        if self.researched_sections:
            # only a two-phase run has the key (other sessions are saved
            # exactly as before)
            data["researched_sections"] = list(self.researched_sections)
        return data

    def save(self, filepath: Path) -> None:
        """Save session to file ATOMICALLY (temp file + rename).

        A crash or cancel in the middle of a write can never leave a
        half-written session JSON behind: readers see either the previous
        complete file or the new complete file.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        tmp = filepath.with_name(filepath.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, filepath)

    @classmethod
    def load(cls, filepath: Path) -> "ResearchSession":
        """Load session from file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        session = cls(
            session_id=data.get("session_id"),
            query=data.get("query", ""),
            requirements=data.get("requirements", ""),
            state=ResearchState(data.get("state", "initialized")),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            error_message=data.get("error_message"),
        )

        if data.get("research_plan"):
            session.research_plan = ResearchPlan.from_dict(data["research_plan"])

        session.iterations = [
            ResearchIteration(**i) for i in data.get("iterations", [])
        ]
        session.section_contents = data.get("section_contents", {})
        session.completed_sections = list(data.get("completed_sections", []))
        session.stage = data.get("stage", "") or ""
        session.run_config = dict(data.get("run_config", {}) or {})
        session.checkpoints = list(data.get("checkpoints", []) or [])
        session.saved_artifacts = dict(data.get("saved_artifacts", {}) or {})
        session.researched_sections = list(data.get("researched_sections", []) or [])

        return session

    def is_section_done(self, section_id: str) -> bool:
        """True when the section's content generation finished.

        Explicit ``completed_sections`` markers win; sessions saved by
        older versions fall back to "has non-empty content".
        """
        if section_id in self.completed_sections:
            return True
        data = self.section_contents.get(section_id) or {}
        return bool((data.get("content") or "").strip()) and \
            not self.completed_sections

    def is_section_researched(self, section_id: str) -> bool:
        """True when the section's research finished in a two-phase run
        and its collected sources are stored (written or not)."""
        return section_id in self.researched_sections and \
            isinstance(self.section_contents.get(section_id), dict)


class _ImozuruSearch:
    """The search client as the 芋づる式 tracer sees it: this run's
    cached client (same cache, same calls)."""

    def __init__(self, client):
        self._client = client

    def __getattr__(self, name):
        return getattr(self._client, name)

    def search(self, *args, **kwargs):
        return self._client.search(*args, **kwargs)

    def get_page_content(self, url):
        return self._client.get_page_content(url)


class _ImozuruGuardedSearch(_ImozuruSearch):
    """The same, for a client whose ``get_page_content`` takes
    ``url_check`` (every redirect hop is checked by the client)."""

    def get_page_content(self, url, url_check=None):
        if url_check is None:
            return self._client.get_page_content(url)
        return self._client.get_page_content(url, url_check=url_check)


class Researcher:
    """
    Main research orchestrator.

    Coordinates the research process including:
    - Query analysis and plan creation
    - Iterative web search and content extraction
    - Information synthesis
    - Evidence tracking
    """

    def __init__(
        self,
        llm_client,
        search_client,
        min_iterations: int = 3,
        max_iterations: int = 10,
        max_queries_per_iteration: int = 3,
        max_pages_per_query: int = 3,
        language: str = "ja",
        output_dir: Path = None,
        progress_callback: Callable[[str, float], None] = None,
        extended_mode: bool = False,
        crawl_max_pages: int = 10,
        crawl_max_depth: int = 2,
        crawl_max_sites: int = 3,
        crawl_relevance_threshold: float = 0.3,
        use_enhanced_synthesis: bool = True,
        content_filter: ContentFilter = None,
        filter_mode: str = "moderate",
        crawl_mode: CrawlMode = CrawlMode.STANDARD,
        fast_crawl_workers: int = 10,
        parallel_max_workers: int = 8,
        section_workers: int = 1,
        fast_crawl_batch_size: int = 5,
        ai_crawl_max_total_pages: int = 15,
        ai_crawl_max_depth: int = 3,
        ai_crawl_site_depth: int = 2,
        ai_crawl_max_llm_calls: int = 25,
        ai_crawl_max_pages_per_domain: int = 5,
        ai_crawl_politeness_delay: float = 1.0,
        selenium_headless: bool = True,
        selenium_browser: str = "chrome",
        selenium_proxies: dict = None,
        selenium_verify_ssl: bool = True,
        selenium_driver_path: str = None,
        importance_threshold: float = 0.6,
        min_high_importance_sources: int = 2,
        max_gap_fill_rounds: int = 1,
        planning_llm=None,
        crawling_llm=None,
        evaluation_llm=None,
        writing_llm=None,
        source_mode: ResearchSourceMode = ResearchSourceMode.WEB,
        multilingual_config: MultilingualSearchConfig = None,
        max_content_length: int = 50000,
        target_pages: int = None,
        target_characters: int = None,
        plan_review_callback=None,
        cancel_check: Callable[[], None] = None,
        run_config: Dict[str, Any] = None,
        fetch_cache=None,
        refresh_fetched: bool = False,
        source_urls: List[str] = None,
        url_crawl_depth: int = 0,
        url_max_pages: int = 30,
        preferred_domains: List[str] = None,
        reference_documents: List[Dict[str, Any]] = None,
        max_body_chars: int = None,
        deep_think_share: float = 0.0,
        extraction_max_tokens: int = None,
        extraction_max_chunks: int = None,
        scale=None,
        figure_first=None,
    ):
        """
        Initialize Researcher.

        Args:
            llm_client: LLM API client
            search_client: Web search client
            min_iterations: Minimum research iterations per section
            max_iterations: Maximum research iterations per section
            max_queries_per_iteration: Maximum queries to execute per iteration
            max_pages_per_query: Maximum pages to process per search query
            language: Target language
            output_dir: Directory for output files
            progress_callback: Callback for progress updates (message, percentage)
            extended_mode: Enable extended mode (deep site crawling)
            crawl_max_pages: Max pages to crawl per site in extended mode
            crawl_max_depth: Max link depth from seed URL
            crawl_max_sites: Max sites to crawl per search
            crawl_relevance_threshold: Min relevance score to include page
            use_enhanced_synthesis: Use multi-pass content generation for better quality
            content_filter: Content filter instance (None to use default based on filter_mode)
            filter_mode: Filter strictness: "strict", "moderate", "minimal", or "none"
            crawl_mode: Crawl mode (standard, fast_batch, fast_parallel, aicrawl)
            fast_crawl_workers: Max parallel workers for fast crawl mode
            fast_crawl_batch_size: Pages per batch in batch evaluation mode
            ai_crawl_max_total_pages: aicrawl - max pages fetched per section
            ai_crawl_max_depth: aicrawl - max link depth from search-result seeds
            ai_crawl_site_depth: aicrawl - max layers followed within one site
            ai_crawl_max_llm_calls: aicrawl - LLM decision call budget per section
            ai_crawl_max_pages_per_domain: aicrawl - max pages fetched per domain
            ai_crawl_politeness_delay: aicrawl - min seconds between same-domain fetches
            selenium_headless: ai_crawl_selenium - run the browser headless
            selenium_browser: ai_crawl_selenium - browser (chrome/edge/firefox)
            selenium_proxies: ai_crawl_selenium - proxy dict for the browser
            selenium_verify_ssl: ai_crawl_selenium - verify SSL certificates
            selenium_driver_path: ai_crawl_selenium - local WebDriver
                executable path (None lets webdriver-manager / Selenium
                Manager resolve one)
            importance_threshold: min importance score to count a source as
                high-importance for the research purpose
            min_high_importance_sources: sections with fewer high-importance
                sources trigger gap-fill re-search
            max_gap_fill_rounds: max re-search rounds per section when the
                collected information is insufficient
            planning_llm: LLM client for planning (research plan / queries);
                defaults to llm_client
            crawling_llm: LLM client for crawl decisions; defaults to llm_client
            evaluation_llm: LLM client for importance/quality/coherence
                evaluation; defaults to llm_client
            writing_llm: LLM client for prose generation (synthesis,
                executive summary); defaults to llm_client
            source_mode: Information sources: WEB (web only), LOCAL (local
                documents only; requires additional_documents at
                conduct_research), HYBRID (local documents + web)
            multilingual_config: Multilingual search configuration (None to disable)
            max_content_length: Maximum content length for extraction truncation
            target_pages: Target output page count (used for dynamic content sizing)
            target_characters: Target output character count (overrides target_pages)
            extraction_max_tokens: max_tokens of each page-chunk extraction
                call (None = the client's default)
            extraction_max_chunks: Most chunks one page is extracted from
                (None = ContentExtractor.MAX_CHUNKS, 8)
            plan_review_callback: Optional callback(plan, revise_fn) invoked
                after the research plan is generated and before the research
                loop starts. revise_fn(current_plan, instructions) returns an
                LLM-revised plan. The callback returns the plan to use, or
                None to keep the generated one.
            scale: report_scale.ScaleBudget of a neutral / saving run
                (None = full: the classic loop, unchanged)
            figure_first: the figure-first coordinator (an object with
                prepare / pick / assign_numbers / brief / after_write /
                summary_inputs). None = every chapter is researched and
                written in one go, exactly as before. With one, every
                chapter is researched first, the figures are planned,
                and then every chapter is written with its figures.
        """
        self.llm = llm_client
        self.planning_llm = planning_llm or llm_client
        self.crawling_llm = crawling_llm or llm_client
        self.evaluation_llm = evaluation_llm or llm_client
        self.writing_llm = writing_llm or llm_client
        from .cache import CachedSearchClient
        self.search = (search_client if isinstance(search_client, CachedSearchClient)
                       else CachedSearchClient(search_client))
        self.min_iterations = min_iterations
        self.max_iterations = max_iterations
        self.max_queries_per_iteration = max_queries_per_iteration
        self.max_pages_per_query = max_pages_per_query
        self.language = language
        self.output_dir = output_dir or Path("./output")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.query_generator = QueryGenerator(self.planning_llm, language)
        self.max_content_length = max_content_length

        # Store target length info (used to calculate per-section target after plan is created)
        self._target_pages = target_pages
        self._target_characters = target_characters
        # an upper bound only (from the user's hard ceiling): it sizes the
        # plan and caps each section, but never asks for more text
        self._max_body_chars = max_body_chars
        # part of each section's share kept free for the DeepThink
        # conclusion appended after drafting (0 = DeepThink off)
        self.deep_think_share = max(0.0, min(0.5, float(deep_think_share or 0)))
        # the planner sizes the table of contents to the body budget (a
        # 4,000-char summary must not be planned as 15-20 sections)
        self.query_generator.body_budget_chars = self._body_budget()
        # ContentExtractor is created without per-section target initially;
        # it will be updated in _execute_research_loop once we know the section count.
        self.parallel_max_workers = parallel_max_workers
        # sections researched at once (1 = the classic sequential loop)
        self.section_workers = max(1, int(section_workers or 1))
        self._sections_running: List[str] = []
        self._activity_lock = threading.Lock()
        self._checkpoint_lock = threading.RLock()
        self.content_extractor = ContentExtractor(
            self.writing_llm, language,
            evaluation_llm_client=self.evaluation_llm,
            max_parallel_workers=parallel_max_workers,
            # page extraction cost knobs (None = unchanged defaults)
            extraction_max_tokens=extraction_max_tokens,
            max_chunks=extraction_max_chunks,
        )
        self.content_extractor.max_selected_chars = max_content_length
        self._reset_timings()

        # Use enhanced multi-pass content generation for better quality
        self.use_enhanced_synthesis = use_enhanced_synthesis

        self.session: Optional[ResearchSession] = None
        self.evidence_locker: Optional[EvidenceLocker] = None
        self.progress_callback = progress_callback
        self.plan_review_callback = plan_review_callback
        # Run-level cancel token: raises RunCancelled when the user
        # cancelled. Consulted (via _check_cancel) before every new search /
        # page fetch / LLM extraction so nothing new starts after a cancel.
        self.cancel_check: Callable[[], None] = cancel_check or (lambda: None)
        # non-secret configuration snapshot stored in every checkpoint
        self.run_config: Dict[str, Any] = dict(run_config or {})
        # optional DISK cache shared across runs (pages + extractions);
        # refresh_fetched bypasses cached pages when the topic demands
        # up-to-date information. The in-run page cache lives in
        # CachedSearchClient (single-flight, per run).
        self.fetch_cache = fetch_cache
        self.refresh_fetched = bool(refresh_fetched)
        # sections to skip when resuming (already completed earlier)
        self._resume_skip: set = set()
        # figure first (None = the one-phase loop). See set_figure_first.
        self.figure_first = figure_first
        # the report's claims ledger (claims_ledger.ClaimsLedger), built
        # after the research phase of a two-phase run. A ledger set here
        # BEFORE resume_research is used as it is (never recomputed).
        self.claims_ledger = None
        # two-phase run: True while chapters are researched without being
        # written; the sources each chapter collected; the chapters this
        # run writes; the writing targets handed to the coordinator
        self._research_phase = False
        self._section_parts: Dict[str, List[ExtractedContent]] = {}
        self._write_sections: List[str] = []
        self.figure_targets: Dict[str, int] = {}
        # why the figure plan was given up (None = it was not)
        self.figure_first_error: Optional[str] = None
        # the part of the progress bar the section loop moves in (a
        # two-phase run gives the research and the writing a part each)
        self._loop_base, self._loop_span = 10.0, 70.0
        # sections finished in the current phase (None = the count of
        # completed sections, as in the one-phase loop)
        self._phase_done: Optional[int] = None

        # Multilingual search settings
        self.multilingual_config = multilingual_config
        self.multilingual_searcher: Optional[MultilingualSearcher] = None
        # (base, span) of the section being researched on the researcher's
        # 10–85 scale; sub-components (multilingual search, crawlers) report
        # their own 0–100 INSIDE that slice, never on the whole bar
        self._section_slice = (10.0, 0.0)
        # what the loop is doing right now (section / phase / counts) —
        # the status line under the Web UI's progress bars
        self.current_activity: Optional[Dict[str, Any]] = None
        if multilingual_config and multilingual_config.enabled:
            self.multilingual_searcher = MultilingualSearcher(
                config=multilingual_config,
                search_client=self.search,
                llm_client=llm_client,
                progress_callback=self._sub_progress,
                max_parallel_workers=parallel_max_workers,
            )
            if multilingual_config.search_regions:
                print(f"[Researcher] Locale (region) search enabled: "
                      f"regions={multilingual_config.search_regions}")
            else:
                print(f"[Researcher] Multilingual search enabled: languages={multilingual_config.search_languages}")

        # Extended mode settings
        self.extended_mode = extended_mode
        self.site_crawler: Optional[SiteCrawler] = None
        if extended_mode:
            self.site_crawler = SiteCrawler(
                search_client=self.search,
                llm_client=self.crawling_llm,
                max_pages=crawl_max_pages,
                max_depth=crawl_max_depth,
                relevance_threshold=crawl_relevance_threshold,
                language=language,
            )
            self.crawl_max_sites = crawl_max_sites

        # Content filter for ad/spam removal
        self.filter_mode = filter_mode
        if content_filter:
            self.content_filter = content_filter
        elif filter_mode == "strict":
            from ..evidence.content_filter import create_strict_filter
            self.content_filter = create_strict_filter()
        elif filter_mode == "moderate":
            self.content_filter = create_moderate_filter()
        elif filter_mode == "minimal":
            from ..evidence.content_filter import create_minimal_filter
            self.content_filter = create_minimal_filter()
        else:  # "none"
            self.content_filter = None

        # Fast crawl mode settings
        self.crawl_mode = crawl_mode
        self.fast_crawler: Optional[FastCrawler] = None
        if crawl_mode in (CrawlMode.FAST_BATCH, CrawlMode.FAST_PARALLEL):
            eval_mode = (
                EvaluationMode.BATCH if crawl_mode == CrawlMode.FAST_BATCH
                else EvaluationMode.PARALLEL
            )
            self.fast_crawler = FastCrawler(
                search_client=self.search,
                llm_client=self.crawling_llm,
                evaluation_mode=eval_mode,
                content_filter=self.content_filter,
                max_workers=min(fast_crawl_workers, parallel_max_workers),
                max_parallel_workers=parallel_max_workers,
                multilingual_searcher=self.multilingual_searcher,
                batch_size=fast_crawl_batch_size,
                language=language,
            )

        # AI crawl mode (LLM-driven crawling)
        self.ai_crawler: Optional[AICrawler] = None
        if crawl_mode == CrawlMode.AI_CRAWL:
            self.ai_crawler = AICrawler(
                search_client=self.search,
                llm_client=self.crawling_llm,
                content_filter=self.content_filter,
                max_total_pages=ai_crawl_max_total_pages,
                max_depth=ai_crawl_max_depth,
                max_site_depth=ai_crawl_site_depth,
                max_llm_calls=ai_crawl_max_llm_calls,
                max_pages_per_domain=ai_crawl_max_pages_per_domain,
                politeness_delay=ai_crawl_politeness_delay,
                language=language,
            )
        elif crawl_mode == CrawlMode.AI_CRAWL_SELENIUM:
            from .ai_crawler_selenium import AICrawlerSelenium
            self.ai_crawler = AICrawlerSelenium(
                search_client=self.search,
                llm_client=self.crawling_llm,
                content_filter=self.content_filter,
                max_total_pages=ai_crawl_max_total_pages,
                max_depth=ai_crawl_max_depth,
                max_site_depth=ai_crawl_site_depth,
                max_llm_calls=ai_crawl_max_llm_calls,
                max_pages_per_domain=ai_crawl_max_pages_per_domain,
                politeness_delay=ai_crawl_politeness_delay,
                language=language,
                headless=selenium_headless,
                browser=selenium_browser,
                proxies=selenium_proxies,
                verify_ssl=selenium_verify_ssl,
                driver_path=selenium_driver_path,
            )

        # crawlers honor the same cancel token (checked before every
        # search / fetch / LLM evaluation they start)
        for _crawler in (self.fast_crawler, self.ai_crawler):
            if _crawler is not None:
                try:
                    _crawler.cancel_check = self.cancel_check
                except Exception:
                    pass

        # Importance scoring / gap-fill settings
        self.importance_threshold = importance_threshold
        self.min_high_importance_sources = min_high_importance_sources
        self.max_gap_fill_rounds = max_gap_fill_rounds

        # Report scale (neutral / saving): a body budget split over a
        # flat plan, an evidence quota per section, a writing target that
        # follows the evidence. None = full (nothing below applies).
        self.scale = scale
        if scale is not None:
            from .. import report_scale as _rs
            self.query_generator.scale_plan = {
                "min_sections": _rs.SCALE_MIN_SECTIONS,
                "max_sections": _rs.SCALE_MAX_SECTIONS,
                "queries_per_section": _rs.SCALE_QUERIES_PER_SECTION,
                "body_chars": scale.settings.body_chars,
            }
            self.max_queries_per_iteration = min(
                int(self.max_queries_per_iteration), _rs.SCALE_QUERIES_PER_SECTION)
            self.max_gap_fill_rounds = min(
                int(self.max_gap_fill_rounds), scale.settings.gap_fill_rounds)
            if scale.settings.timed:
                # one writer call per section instead of outline + points
                # + integration (6-8 calls): the time budget cannot carry it
                self.use_enhanced_synthesis = False

        # Information source mode and local document store
        self.source_mode = source_mode
        self.local_store = LocalDocumentStore()
        # 指定 URL (source_mode urls / urls_web): fetched at the start of the
        # run and registered in the local store; the report is shown in
        # the result ("3 URLs, 2 fetched")
        self.source_urls = [str(u) for u in (source_urls or []) if u]
        self.url_crawl_depth = int(url_crawl_depth or 0)
        self.url_max_pages = int(url_max_pages or 30)
        self.preferred_domains = [str(d) for d in (preferred_domains or []) if d]
        self.url_source_report: Optional[Dict[str, Any]] = None
        # earlier research handed in as documents (feedback re-research):
        # registered in the local store at the start of a run / resume
        self.reference_documents = list(reference_documents or [])
        # 芋づる式 (imozuru): optional pre-pass between the plan and the
        # section loop. Both None = off (nothing of it runs, nothing is
        # imported). ``imozuru`` is any object with run(query,
        # requirements, plan) / documents() / summary();
        # ``imozuru_factory(out_dir)`` builds one once the session id (and
        # so the folder) is known; ``imozuru_loader(out_dir)`` reloads a
        # finished run on resume (default: ImozuruTracer.load).
        self.imozuru = None
        self.imozuru_factory: Optional[Callable[[Path], Any]] = None
        self.imozuru_loader: Optional[Callable[[Path], Any]] = None
        self.imozuru_chunks_per_section = 2
        # what the pre-pass reported (tracer summary, or {"skipped": ...})
        self.imozuru_summary: Optional[Dict[str, Any]] = None
        # the saved originals live in a store of their own, so the user's
        # documents (files / named URLs / references) are retrieved exactly
        # as without the pre-pass; created when the first original arrives
        self.imozuru_store: Optional[LocalDocumentStore] = None
        # sections that already received their originals (once per
        # section: gap-fill rounds never add more)
        self._imozuru_served: set = set()

    def set_figure_first(self, coordinator) -> None:
        """Attach (or with None detach) the figure-first coordinator
        before the research starts."""
        self.figure_first = coordinator

    # ------------------------------------------------------------------
    # 芋づる式 (imozuru) pre-pass
    # ------------------------------------------------------------------

    def _imozuru_enabled(self) -> bool:
        return self.imozuru is not None or self.imozuru_factory is not None

    def _imozuru_search(self):
        """The search client handed to the tracer: this run's cached
        client, exposing ``get_page_content(url, url_check=None)`` only
        when the wrapped client itself takes that keyword."""
        inner = getattr(self.search, "_client", self.search)
        try:
            import inspect
            guarded = "url_check" in inspect.signature(inner.get_page_content).parameters
        except (TypeError, ValueError, AttributeError):
            guarded = False
        return (_ImozuruGuardedSearch if guarded else _ImozuruSearch)(self.search)

    def _imozuru_dir(self) -> Path:
        """Folder of this session's pre-pass (created by the tracer)."""
        return self.output_dir / f"imozuru_{self.session.session_id}"

    def _load_imozuru(self, out_dir: Path):
        """A FINISHED pre-pass reloaded from its folder (no network / LLM),
        or None when there is none to reuse."""
        try:
            if self.imozuru_loader is not None:
                return self.imozuru_loader(out_dir)
            if not out_dir.is_dir():
                return None
            from .imozuru import ImozuruTracer
            return ImozuruTracer.load(out_dir)
        except Exception as e:
            print(f"[Imozuru] could not reload {out_dir}: {e}")
            return None

    def _imozuru_progress(self, message: Any = "", *_args, **_kwargs) -> None:
        """Tracer notes on the bar (the pre-pass sits at the end of the
        plan slice, so the bar does not move)."""
        text = str(message)
        if not text.startswith("芋づる式"):
            text = f"芋づる式: {text}"
        self._report_progress(text, 10)

    def _imozuru_skipped(self, message: str) -> None:
        ResearchWarnings.get_instance().add(
            ResearchWarnings.LOW, "Imozuru", message)
        self.imozuru_summary = {"skipped": message}
        self._report_progress(message, 10)

    def _run_imozuru(self, resume: bool = False, allow_run: bool = True) -> None:
        """Run (or, on resume, reload) the 芋づる式 pre-pass and register
        the saved originals in the local store, so the sections retrieve
        them like any other document. A failure or a skip is a LOW
        warning; only a cancel propagates — the research never aborts
        because of the pre-pass."""
        out_dir = self._imozuru_dir()
        self.imozuru_store = None
        self._imozuru_served = set()
        try:
            self._check_cancel()
            tracer = self._load_imozuru(out_dir) if resume else None
            if tracer is not None and allow_run:
                # a pre-pass the user cancelled is not a finished one
                try:
                    if (tracer.summary() or {}).get("stop_code") == "cancelled":
                        tracer = None
                except Exception:
                    tracer = None
            if tracer is not None:
                self._report_progress(
                    "芋づる式: 保存済みの原文を再利用します", 10)
            elif not allow_run:
                return
            else:
                tracer = self.imozuru
                if tracer is None:
                    tracer = self.imozuru_factory(out_dir)
                self._report_progress("芋づる式: 原文をたどっています...", 10)
                tracer.run(self.session.query, self.session.requirements,
                           self.session.research_plan)
                # a cancel requested while the tracer worked stops the
                # run here, before any section starts
                self._check_cancel()
            self.imozuru = tracer
            documents = list(tracer.documents() or [])
            summary = dict(tracer.summary() or {})
        except RunCancelled:
            raise
        except Exception as e:
            print(f"[Imozuru] failed: {e}")
            self._imozuru_skipped(
                f"芋づる式の実行に失敗したため、通常の調査だけで続行します（{str(e)[:200]}）")
            return

        added = 0
        store = LocalDocumentStore()
        for doc in documents:
            text = str(doc.get("text") or "")
            if not text.strip():
                continue
            url = str(doc.get("url") or "")
            before = store.document_count
            store.add_document(
                title=str(doc.get("title") or url or doc.get("file") or ""),
                content=text,
                path=str(doc.get("file") or ""),
                metadata={"source": "imozuru", "source_url": url,
                          "imozuru_file": str(doc.get("file") or "")},
            )
            added += max(0, store.document_count - before)
        self.imozuru_store = store if added else None
        self._imozuru_served = set()
        self.imozuru_summary = summary
        if summary.get("skipped"):
            ResearchWarnings.get_instance().add(
                ResearchWarnings.LOW, "Imozuru", str(summary["skipped"]))
        print(f"[Imozuru] {added} saved original(s) registered for the sections "
              f"(stop: {summary.get('stop_reason', '')})")
        self._report_progress(
            f"芋づる式: 原文 {added} 件を章の資料に加えました", 10)

    def _imozuru_has_documents(self) -> bool:
        store = self.imozuru_store
        return store is not None and not store.is_empty()

    def _imozuru_chunks(self, section: TableOfContentsItem, query_text: str,
                        keywords: List[str]) -> list:
        """At most ``imozuru_chunks_per_section`` chunks of the saved
        originals, ONCE per section (the first retrieval): a gap-fill
        round gets none, so the extra extraction calls per section never
        exceed that number."""
        if not self._imozuru_has_documents() or section.section in self._imozuru_served:
            return []
        self._imozuru_served.add(section.section)
        return self.imozuru_store.search(
            query=query_text,
            top_k=max(1, int(self.imozuru_chunks_per_section or 1)),
            keywords=keywords,
        )

    def _extra_source_documents(self) -> List[Dict[str, Any]]:
        """Documents beyond the user's files: the 指定 URL pages (fetched
        now; nothing readable raises) and the reference research handed
        in for a feedback revision."""
        docs: List[Dict[str, Any]] = []
        self.url_source_report = None
        if self.source_mode.uses_url_sources:
            from .url_sources import fetch_url_documents
            self._report_progress(
                f"Fetching {len(self.source_urls)} named URL(s)...", 2)
            url_docs, report = fetch_url_documents(
                self.source_urls, self.search,
                crawl_depth=self.url_crawl_depth, max_pages=self.url_max_pages,
                parallel_max_workers=self.parallel_max_workers,
                cancel_check=self._check_cancel,
                progress=lambda m: self._report_progress(m, 3))
            self.url_source_report = report
            for entry in report.get("failed", []):
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM, "Researcher",
                    f"指定 URL を取得できませんでした: {entry['url']} — {entry['error']}")
            if not url_docs:
                detail = "; ".join(f"{e['url']}: {e['error']}" for e in report.get("failed", [])[:5])
                raise ValueError(
                    "指定 URL から本文を取得できませんでした"
                    + (f"（{detail}）" if detail else ""))
            docs.extend(url_docs)
        if self.reference_documents:
            docs.extend(self.reference_documents)
            self._report_progress(
                f"Registering {len(self.reference_documents)} reference document(s) "
                "(earlier research / external reports)...", 3)
        return docs

    def _report_progress(self, message: str, percentage: float) -> None:
        """Report progress to callback if available."""
        if self.progress_callback:
            self.progress_callback(message, percentage)
        print(f"[{percentage:.1f}%] {message}")

    def _sub_progress(self, message: str, percentage: float) -> None:
        """A sub-component's own 0–100 (e.g. the multilingual search's
        "Translating queries…" … "complete" = 100) mapped into the first
        part of the current section's slice."""
        base, span = self._section_slice
        if percentage is None or percentage < 0:
            self._report_progress(message, base)
            return
        frac = max(0.0, min(100.0, float(percentage))) / 100.0
        self._report_progress(message, base + frac * span * 0.6)

    def conduct_research(
        self,
        query: str,
        requirements: str = "",
        additional_context: str = "",
        additional_documents: List[Dict[str, str]] = None,
    ) -> ResearchSession:
        """
        Conduct complete research process.

        Args:
            query: The research query/topic
            requirements: Specific research requirements
            additional_context: Additional context information
            additional_documents: List of additional documents with 'path' and 'content'

        Returns:
            Completed ResearchSession
        """
        # Local source mode requires documents to work from
        if self.source_mode == ResearchSourceMode.LOCAL and not additional_documents:
            raise ValueError(
                "source_mode='local' requires additional_documents "
                "(ローカル文献モードには文書の指定が必要です)"
            )
        if self.source_mode.uses_url_sources and not self.source_urls:
            raise ValueError(
                f"source_mode='{self.source_mode.value}' requires source_urls "
                "(指定 URL モードには URL の指定が必要です)"
            )

        # Initialize session
        self._reset_timings()
        self.search.clear_cache()
        self.content_extractor.extraction_cache.clear()
        if self.fast_crawler is not None:
            self.fast_crawler.context_cache.clear()
        self.session = ResearchSession(query=query, requirements=requirements)
        self.evidence_locker = EvidenceLocker(
            research_id=self.session.session_id,
            output_dir=self.output_dir / "evidence",
        )
        # a new run has no ledger yet (a resumed one may be handed its own)
        self.claims_ledger = None
        self._section_parts = {}
        self.figure_first_error = None

        # 指定 URL (fetched now) and reference research are documents too;
        # nothing readable among the named URLs = no run
        additional_documents = list(additional_documents or []) + self._extra_source_documents()

        # Register local documents for local/hybrid/URL/reference retrieval
        if additional_documents and (self.source_mode.uses_local_store
                                     or any((d.get("metadata") or {}).get("source") in ("url", "reference", "external")
                                            for d in additional_documents)):
            for doc in additional_documents:
                self.local_store.add_document(
                    title=doc.get("title", ""),
                    content=doc.get("content", ""),
                    path=str(doc.get("path", "")),
                    metadata=doc.get("metadata", {}),
                )
            print(f"[LocalStore] {self.local_store.document_count} documents, "
                  f"{self.local_store.chunk_count} chunks indexed "
                  f"(source_mode={self.source_mode.value})")

        try:
            # Phase 1: Planning
            self._report_progress("Creating research plan...", 5)
            self.session.state = ResearchState.PLANNING

            # Include additional documents in context
            context = additional_context
            if additional_documents:
                doc_summaries = []
                for doc in additional_documents:
                    # Add to evidence locker as user-provided. A page the
                    # user named (指定 URL) is NOT registered whole: its
                    # chunks become section evidence when a chapter uses
                    # them (with the section, importance and the page's
                    # own URL), and the fetch report lists the page.
                    full_content = doc.get("content", "")
                    doc_meta = doc.get("metadata", {}) or {}
                    if doc_meta.get("source") not in ("url", "reference", "external"):
                        self.evidence_locker.add_evidence(
                            url=doc.get("path", ""),
                            title=doc.get("title", Path(doc.get("path", "")).name),
                            content_excerpt=full_content[:1000],
                            extracted_text=full_content,
                            evidence_type=EvidenceType.USER_PROVIDED,
                            metadata=doc.get('metadata', {}),
                        )
                    doc_summaries.append(
                        f"Document: {doc.get('title', 'Unknown')}\n"
                        f"Content: {doc.get('content', '')[:2000]}"
                    )
                context += "\n\nAdditional Reference Documents:\n" + "\n---\n".join(doc_summaries)

            with llm_stage("plan"):
                self.session.research_plan = self.query_generator.create_research_plan(
                    query=query,
                    requirements=requirements,
                    additional_context=context,
                )

            self._report_progress(
                f"Research plan created with {len(self.session.research_plan.table_of_contents.items)} sections",
                10
            )

            # Phase 1.5: Plan review — let the user inspect / revise the plan
            # before any research starts (auto-continues on timeout)
            if self.plan_review_callback:
                self._report_progress("Waiting for plan review...", 10)

                def _revise(current_plan, instructions):
                    with llm_stage("plan"):
                        return self.query_generator.revise_research_plan(
                            plan=current_plan,
                            instructions=instructions,
                            query=query,
                            requirements=requirements,
                        )

                try:
                    # report scale: waiting for a person is not the run's
                    # work — the time budget's clock stops meanwhile
                    with (self.scale.paused() if self.scale is not None
                          else contextlib.nullcontext()):
                        reviewed = self.plan_review_callback(
                            self.session.research_plan, _revise
                        )
                    if reviewed is not None:
                        self.session.research_plan = reviewed
                        self._report_progress(
                            f"Plan updated: "
                            f"{len(reviewed.table_of_contents.items)} sections",
                            10,
                        )
                except Exception as e:
                    print(f"[PlanReview] Review step failed ({e}); "
                          f"continuing with the generated plan")

            # Phase 1.7: 芋づる式 (imozuru) pre-pass — off unless attached
            if self._imozuru_enabled():
                self._run_imozuru()

            # Phase 2: Research Loop
            self.session.state = ResearchState.RESEARCHING
            self._conduct_research_loop()

            # Phase 3: Synthesis
            self._report_progress("Synthesizing findings...", 85)
            self.session.state = ResearchState.SYNTHESIZING
            self._synthesize_findings()

            # Mark completion
            self.session.state = ResearchState.COMPLETED
            self.session.completed_at = datetime.now().isoformat()
            self._report_progress("Research completed!", 100)

            # Save session + evidence (atomic checkpoint) and the CSV export
            self._checkpoint("completed", "research finished")
            try:
                self.evidence_locker.export_to_csv()
            except Exception as csv_err:
                print(f"[Checkpoint] evidence CSV export failed: {csv_err}")

        except RunCancelled:
            # cancel ACCEPTED: nothing new starts; everything collected so
            # far (section bodies, evidence, stage) is persisted so the
            # run can be resumed instead of redone
            self.session.state = ResearchState.CANCELLED
            self.session.error_message = "cancelled by user"
            self._checkpoint("cancelled", "cancelled by user")
            raise
        except Exception as e:
            self.session.state = ResearchState.ERROR
            self.session.error_message = str(e)
            self._checkpoint("error", str(e)[:200])
            self._report_progress(f"Error: {e}", -1)
            raise
        finally:
            # Release browser resources held by Selenium-based crawlers
            if self.ai_crawler is not None and hasattr(self.ai_crawler, "close"):
                self.ai_crawler.close()

        return self.session

    def _body_target(self) -> Optional[int]:
        """Total body characters the drafts should land near (None = free).

        target_characters overrides target_pages, as documented; the
        ceiling (max_body_chars) only clamps — it is never the target."""
        target = None
        if getattr(self, "_target_characters", None):
            target = int(self._target_characters)
        elif getattr(self, "_target_pages", None):
            chars_per_page = 1500 if self.language == "ja" else 2500
            target = int(self._target_pages * chars_per_page)
        ceiling = getattr(self, "_max_body_chars", None)
        if target and ceiling:
            target = min(target, int(ceiling))
        return target

    def _body_budget(self) -> Optional[int]:
        """Total body characters the plan is sized for (None = free): the
        target, else the ceiling (a bound — see _conduct_research_loop)."""
        target = self._body_target()
        if target:
            return target
        ceiling = getattr(self, "_max_body_chars", None)
        return int(ceiling) if ceiling else None

    def _conduct_research_loop(self) -> None:
        """Execute the main research loop."""
        if not self.session or not self.session.research_plan:
            raise ValueError("Research session not properly initialized")

        toc = self.session.research_plan.table_of_contents
        sections = toc.get_flat_sections()
        total_sections = len(sections)

        # Debug: Log sections to be processed
        print(f"[DEBUG] Research loop starting with {total_sections} sections:")
        for s in sections:
            print(f"  - {s.section}: {s.title}")

        if total_sections == 0:
            print("[ERROR] No sections found in table of contents!")
            return

        # Calculate per-section character target and propagate to ContentExtractor.
        # When DeepThink appends a conclusion to every section afterwards,
        # its part of the share is kept free here so the drafted body plus
        # the appendix lands on the budget instead of ~25% over it.
        keep = 1.0 - float(getattr(self, "deep_think_share", 0.0) or 0.0)
        if self.scale is not None:
            # report scale: the body budget is split over the sections
            # (evenly); each section's writing target is fixed after its
            # research, from the evidence it has
            self.scale.plan_sections(
                [(s.section, s.title) for s in sections], keep=keep)
        total_target = self._body_target()
        if total_sections > 0 and total_target:
            target_per_section = max(1, int(total_target // total_sections * keep))
            self.content_extractor.target_chars_per_section = target_per_section
            print(f"[DEBUG] Dynamic content sizing: {total_target:,} total chars / "
                  f"{total_sections} sections = {target_per_section:,} chars/section")
        ceiling = getattr(self, "_max_body_chars", None)
        if total_sections > 0 and ceiling:
            # an upper bound per section only — never a size to fill
            self.content_extractor.max_chars_per_section = max(
                1, int(int(ceiling) // total_sections * keep))

        # Initial queries from plan
        available_queries = list(self.session.research_plan.search_queries)
        print(f"[DEBUG] Initial search queries: {len(available_queries)}")

        # Log crawl mode
        print(f"[DEBUG] Using crawl mode: {self.crawl_mode.value}")

        workers = self._section_workers(total_sections)
        k = max(1, self.max_queries_per_iteration)
        # every section takes the next k plan queries (exactly what the
        # sequential loop consumed), pre-sliced so sections can run
        # concurrently without sharing a mutable query list
        queries_for = {s.section: list(available_queries[i * k:(i + 1) * k])
                       for i, s in enumerate(sections)}
        self._sections_running = []

        def _reuse(section, section_idx):
            # resume: sections that already finished are reused verbatim
            section.status = "completed"
            if section.section not in self.session.completed_sections:
                self.session.completed_sections.append(section.section)
            if self.scale is not None:
                # report scale: listed with its size, no evidence counts,
                # never reported as thin
                from ..report.finalization import count_body_chars
                kept = (self.session.section_contents.get(section.section) or {})
                self.scale.mark_reused(
                    section.section, count_body_chars(kept.get("content", "") or ""))
            self._report_progress(
                f"Reusing completed section {section.section}. "
                f"{section.title}",
                self._loop_base + (section_idx / total_sections) * self._loop_span)

        if self.figure_first is not None:
            # figure first: research every chapter, plan the figures,
            # then write every chapter with its figures
            self._conduct_two_phase_loop(sections, queries_for, workers, _reuse)
        elif workers > 1:
            print(f"[DEBUG] Researching up to {workers} sections concurrently")
            self._run_sections_parallel(sections, queries_for, workers, _reuse)
        else:
            for section_idx, section in enumerate(sections):
                section_progress_base = 10 + (section_idx / total_sections) * 70
                self._section_slice = (section_progress_base, 70 / total_sections)
                if section.section in self._resume_skip:
                    _reuse(section, section_idx)
                    continue
                # no NEW section starts after a cancel was accepted
                self._check_cancel()
                with llm_stage("extraction"):
                    self._run_section(section, queries_for[section.section],
                                      section_idx, total_sections)
                self._complete_section(section)

        # Debug: Log final section contents
        print(f"[DEBUG] Research loop completed. Section contents keys: {list(self.session.section_contents.keys())}")
        # (the former cross-section "coherence check" LLM call was removed:
        # its result was stored under _coherence_check and never read)

    # ------------------------------------------------------------------
    # section-level execution (sequential or concurrent)
    # ------------------------------------------------------------------

    def _section_workers(self, total_sections: int) -> int:
        """How many sections may be researched at once: the
        ``section_workers`` knob bounded by the section count and
        ``parallel_max_workers``; crawl modes that keep a browser /
        frontier per run, and serial search clients, stay sequential."""
        cap = max(1, int(getattr(self, "section_workers", 1) or 1))
        if cap <= 1 or total_sections <= 1:
            return 1
        if self.crawl_mode in (CrawlMode.AI_CRAWL, CrawlMode.AI_CRAWL_SELENIUM):
            print("[Research] AI crawl keeps a browser/frontier per run: "
                  "sections are researched one at a time")
            return 1
        inner = getattr(self.search, "_client", None)
        if getattr(self.search, "requires_serial_access", False) or \
                getattr(inner, "requires_serial_access", False):
            print("[Research] serial search client: sections are "
                  "researched one at a time")
            return 1
        return max(1, min(cap, total_sections, self.parallel_max_workers))

    def _set_activity(self, section: TableOfContentsItem, section_idx: int,
                      total_sections: int, phase: str = "research") -> None:
        """The status line must already name this section when the
        "Researching:" message reaches the UI; ``running`` lists every
        section in flight when sections run concurrently."""
        with self._activity_lock:
            running = list(self._sections_running or [])
            pos = getattr(self, "_activity_pos", None)
            if pos is None:
                pos = self._activity_pos = {}
            pos[section.section] = (section_idx, total_sections)
        self.current_activity = {
            "phase": phase, "section": section.section,
            "title": section.title, "index": section_idx + 1,
            "total": total_sections,
            "done": len(self.session.completed_sections),
            "running": sorted(running, key=str),
        }

    def _set_phase(self, section: TableOfContentsItem, phase: str, **extra) -> None:
        """Relabel the status line for THIS section (a worker thread must
        not relabel whichever section started last)."""
        with self._activity_lock:
            idx, total = (getattr(self, "_activity_pos", None) or {}).get(
                section.section, (0, 0))
        self._set_activity(section, idx, total, phase=phase)
        if extra:
            self.current_activity = dict(self.current_activity, **extra)

    def _run_section(self, section: TableOfContentsItem,
                     section_queries: List[str], section_idx: int,
                     total_sections: int) -> None:
        """Research ONE section (local retrieval + the crawl-mode specific
        processing + immediate synthesis). Safe to run concurrently with
        other sections: the only shared state it writes is the evidence
        locker (locked) and this section's own session entry."""
        self._set_activity(section, section_idx, total_sections)
        # sequential: the section index places the bar; concurrent: only
        # COMPLETED sections move it (several sections start at once)
        if self._sections_running:
            done = (len(self.session.completed_sections) if self._phase_done is None
                    else self._phase_done)
            base = self._loop_base + (done / total_sections) * self._loop_span
        else:
            base = self._loop_base + (section_idx / total_sections) * self._loop_span
        self._report_progress(
            f"Researching: {section.section}. {section.title}", base)
        section.status = "in_progress"
        if self.scale is not None:
            # a section that starts after the time budget gets one minimal
            # pass (one query, reduced quota)
            rec = self.scale.begin_section(section.section)
            if rec is not None and rec.minimal_pass:
                from ..report_scale import TIME_EXCEEDED_QUERIES
                section_queries = list(section_queries[:TIME_EXCEEDED_QUERIES])

        # Local document retrieval (local / hybrid / 指定 URL source modes,
        # and reference research registered for a revision)
        local_parts: List[ExtractedContent] = []
        if self.source_mode.uses_local_store or not self.local_store.is_empty() \
                or self._imozuru_has_documents():
            local_parts = self._collect_local_parts(section, section_queries)

        if not self.source_mode.uses_web_search:
            # Local-only / 指定 URL のみ: no web search at all
            self._process_section_local_only(
                section=section,
                available_queries=section_queries,
                local_parts=local_parts,
            )
        # Web / hybrid: choose processing method based on crawl mode
        elif self.fast_crawler and self.crawl_mode in (CrawlMode.FAST_BATCH, CrawlMode.FAST_PARALLEL):
            # Fast crawl mode: parallel fetch + batch/parallel evaluation
            self._process_section_with_fast_crawler(
                section=section,
                available_queries=section_queries,
                section_idx=section_idx,
                total_sections=total_sections,
                extra_parts=local_parts,
            )
        elif self.ai_crawler and self.crawl_mode in (
            CrawlMode.AI_CRAWL, CrawlMode.AI_CRAWL_SELENIUM
        ):
            # AI crawl mode: LLM decides which links to follow
            self._process_section_with_ai_crawler(
                section=section,
                available_queries=section_queries,
                section_idx=section_idx,
                total_sections=total_sections,
                extra_parts=local_parts,
            )
        else:
            # Standard mode: sequential processing
            self._process_section_with_immediate_generation(
                section=section,
                available_queries=section_queries,
                section_idx=section_idx,
                total_sections=total_sections,
                extra_parts=local_parts,
            )

    def _complete_section(self, section: TableOfContentsItem) -> None:
        section.status = "completed"
        if section.section not in self.session.completed_sections:
            self.session.completed_sections.append(section.section)
        # ATOMIC checkpoint after every completed section: body,
        # evidence, stage and config are on disk before the next
        # section starts (a cancel/crash loses at most one section)
        self._checkpoint("section_completed",
                         f"section {section.section} completed")

    def _run_sections_parallel(self, sections, queries_for, workers,
                               reuse) -> None:
        """Research sections CONCURRENTLY (``workers`` at a time).

        Completed sections are checkpointed as they finish (in completion
        order, under the checkpoint lock); a cancel or an error stops
        new sections and propagates once the running ones return.
        """
        from concurrent.futures import as_completed
        from ..utils.concurrency import ContextThreadPoolExecutor

        total = len(sections)
        pending = []
        for idx, section in enumerate(sections):
            if section.section in self._resume_skip:
                reuse(section, idx)
            else:
                pending.append((idx, section))
        if not pending:
            return
        done = len(self.session.completed_sections)
        self._section_slice = (10 + done / total * 70, 70 / total)

        def _work(idx, section):
            self._check_cancel()
            with self._activity_lock:
                self._sections_running.append(section.section)
            try:
                with llm_stage("extraction"):
                    self._run_section(section, queries_for[section.section],
                                      idx, total)
            finally:
                with self._activity_lock:
                    if section.section in self._sections_running:
                        self._sections_running.remove(section.section)
            return section

        failure: Optional[BaseException] = None
        futures: Dict[Any, TableOfContentsItem] = {}
        with ContextThreadPoolExecutor(
                max_workers=min(workers, len(pending))) as ex:
            futures = {ex.submit(_work, idx, s): s for idx, s in pending}
            try:
                for fut in as_completed(futures):
                    section = fut.result()   # re-raises cancel / errors
                    self._complete_section(section)
                    done = len(self.session.completed_sections)
                    self._section_slice = (10 + done / total * 70, 70 / total)
                    self._report_progress(
                        f"Completed section {section.section}. "
                        f"{section.title} ({done}/{total})",
                        10 + done / total * 70)
            except BaseException as e:
                failure = e
                for f in futures:
                    f.cancel()
        if failure is not None:
            # the executor has waited for the in-flight workers: sections
            # that FINISHED meanwhile are complete work and are
            # checkpointed before the error / cancel propagates (a resume
            # reuses them instead of researching them again)
            for fut, section in futures.items():
                if fut.done() and not fut.cancelled() and fut.exception() is None \
                        and section.section not in self.session.completed_sections:
                    try:
                        self._complete_section(fut.result())
                    except Exception as e:
                        print(f"[Research] checkpoint of finished section "
                              f"{section.section} failed: {e}")
            raise failure

    # ------------------------------------------------------------------
    # figure first: research every chapter, then write every chapter
    # ------------------------------------------------------------------

    # where the two phases sit on the loop's 10–80 part of the bar:
    # research 10–55, figure planning 55–57, writing 57–80
    _RESEARCH_PHASE_BAR = (10.0, 45.0)
    _FIGURE_PLAN_BAR = 55.0
    _WRITE_PHASE_BAR = (57.0, 23.0)

    def _conduct_two_phase_loop(self, sections, queries_for, workers, reuse) -> None:
        """The section loop of a figure-first run.

        1. research phase: every chapter is crawled, extracted, scored
           and gap-filled; its sources are stored (checkpoint
           "section_researched"), nothing is written
        2. ``_after_research``: ledger, budget shares, the coordinator's
           prepare / pick / assign_numbers
        3. write phase: every chapter is written with its figure brief
           (checkpoint "section_completed", as in the one-phase loop)

        A resumed run reuses completed chapters verbatim and researched
        chapters from their stored sources. Cancel and the scale's time
        budget are checked between the steps.
        """
        total = len(sections)
        session = self.session
        self._section_parts = {}
        to_research, to_write = [], []
        try:
            # ---- 1. research ------------------------------------------------
            self._loop_base, self._loop_span = self._RESEARCH_PHASE_BAR
            for idx, section in enumerate(sections):
                sid = section.section
                record = session.section_contents.get(sid) or {}
                if sid in self._resume_skip:
                    # written by the run this one resumes: kept verbatim;
                    # its stored sources still count for the ledger
                    reuse(section, idx)
                    self._section_parts[sid] = self._parts_from_record(record)
                elif session.is_section_researched(sid):
                    # researched by the run this one resumes: only written
                    self._section_parts[sid] = self._parts_from_record(record)
                    to_write.append((idx, section))
                    self._report_progress(
                        f"Reusing researched section {sid}. {section.title}",
                        self._loop_base + (idx / total) * self._loop_span)
                else:
                    to_research.append((idx, section))
                    to_write.append((idx, section))

            def _research(idx, section):
                with llm_stage("extraction"):
                    self._run_section(section, queries_for[section.section], idx, total)

            self._research_phase = True
            try:
                self._run_phase(to_research, workers, _research,
                                self._mark_researched, "Researched", total,
                                done=total - len(to_research))
            finally:
                self._research_phase = False

            # ---- 2. ledger, shares, figures --------------------------------
            self._write_sections = [s.section for _i, s in to_write]
            self._report_progress("Planning figures...", self._FIGURE_PLAN_BAR)
            self.current_activity = {"phase": "figures"}
            parts_by_section = {s.section: self._section_parts.get(s.section, [])
                                for s in sections}
            self._after_research(parts_by_section)

            # ---- 3. writing -------------------------------------------------
            self._loop_base, self._loop_span = self._WRITE_PHASE_BAR

            def _write(idx, section):
                with llm_stage("writing"):
                    self._write_researched(section, idx, total)

            self._run_phase(to_write, workers, _write, self._complete_section,
                            "Completed", total, done=total - len(to_write))
        finally:
            self._research_phase = False
            self._phase_done = None
            self._loop_base, self._loop_span = 10.0, 70.0

    def _run_phase(self, pending, workers, work, finish, label, total, done=0) -> None:
        """Run ``work(idx, section)`` for every pending chapter of one
        phase, ``workers`` at a time, and ``finish(section)`` (the
        checkpoint) on this thread as each one returns. Sequential when
        ``workers`` is 1. A cancel or an error stops new chapters and
        propagates once the running ones returned; chapters that
        finished meanwhile are still checkpointed."""
        if not pending:
            return
        span = self._loop_span / total
        if workers <= 1 or len(pending) <= 1:
            self._sections_running = []
            self._phase_done = None
            for idx, section in pending:
                self._section_slice = (self._loop_base + idx / total * self._loop_span, span)
                # no NEW chapter starts after a cancel was accepted
                self._check_cancel()
                work(idx, section)
                finish(section)
            return

        from concurrent.futures import as_completed
        from ..utils.concurrency import ContextThreadPoolExecutor

        self._phase_done = done
        self._section_slice = (self._loop_base + done / total * self._loop_span, span)

        def _work(idx, section):
            self._check_cancel()
            with self._activity_lock:
                self._sections_running.append(section.section)
            try:
                work(idx, section)
            finally:
                with self._activity_lock:
                    if section.section in self._sections_running:
                        self._sections_running.remove(section.section)
            return section

        failure: Optional[BaseException] = None
        finished: set = set()
        futures: Dict[Any, TableOfContentsItem] = {}
        with ContextThreadPoolExecutor(
                max_workers=min(workers, len(pending))) as ex:
            futures = {ex.submit(_work, idx, s): s for idx, s in pending}
            try:
                for fut in as_completed(futures):
                    section = fut.result()   # re-raises cancel / errors
                    finish(section)
                    finished.add(section.section)
                    done += 1
                    self._phase_done = done
                    at = self._loop_base + done / total * self._loop_span
                    self._section_slice = (at, span)
                    self._report_progress(
                        f"{label} section {section.section}. "
                        f"{section.title} ({done}/{total})", at)
            except BaseException as e:
                failure = e
                for f in futures:
                    f.cancel()
        self._phase_done = None
        if failure is not None:
            for fut, section in futures.items():
                if fut.done() and not fut.cancelled() and fut.exception() is None \
                        and section.section not in finished:
                    try:
                        finish(fut.result())
                    except Exception as e:
                        print(f"[Research] checkpoint of finished section "
                              f"{section.section} failed: {e}")
            raise failure

    def _mark_researched(self, section: TableOfContentsItem) -> None:
        """Checkpoint after a chapter's research: its sources, the
        evidence and the stage are on disk before the next one starts."""
        if section.section not in self.session.researched_sections:
            self.session.researched_sections.append(section.section)
        self._checkpoint("section_researched",
                         f"section {section.section} researched")

    def _store_researched(self, section: TableOfContentsItem,
                          parts: List[ExtractedContent]) -> None:
        """Research phase: finish the chapter's research (scoring; under
        a scale also the gap-fill round) and store its sources instead of
        writing. The entry has an EMPTY content, so nothing takes the
        chapter for written."""
        sid = section.section
        parts = parts if parts is not None else []
        if parts:
            if self.scale is not None:
                self._scale_prepare_section(section, parts)
            else:
                # (without a scale the gap-fill rounds judge the written
                # text, so they stay with the writing)
                self._score_importance(section, parts)
                parts.sort(key=lambda p: (p.importance_score or p.relevance_score),
                           reverse=True)
        # the scoring and the gap-fill swallow a cancel (a failed call =
        # fallback values): a chapter a cancel cut short is never stored,
        # nor checkpointed as researched — a resumed run researches it again
        self._check_cancel()
        self._section_parts[sid] = parts
        from ..report.web_images import order_for_storage
        self.session.section_contents[sid] = {
            "title": section.title,
            "content": "",
            "summary": "",
            "confidence": "medium" if parts else "low",
            "sources": [ec.source_url for ec in parts],
            "images": order_for_storage(
                [img for ec in parts for img in ec.images], 12),
            "gaps": [],
            "extracted_content": [self._extracted_record(ec) for ec in parts],
        }
        section.sources = [ec.source_url for ec in parts]
        print(f"[DEBUG] Section {sid} researched: {len(parts)} parts stored")

    @staticmethod
    def _parts_from_record(record: Dict[str, Any]) -> List[ExtractedContent]:
        """The sources of a chapter as a saved session stores them."""
        parts = []
        for ec in (record or {}).get("extracted_content") or []:
            if not isinstance(ec, dict):
                continue
            parts.append(ExtractedContent(
                source_url=ec.get("url", "") or "",
                source_title=ec.get("title", "") or "",
                raw_content=ec.get("raw_content", "") or "",
                processed_content=ec.get("content", "") or "",
                key_points=list(ec.get("key_points") or []),
                images=list(ec.get("images") or []),
                relevance_score=float(ec.get("relevance_score") or 0.0),
                importance_score=float(ec.get("importance_score") or 0.0),
                extraction_notes="restored",
            ))
        return parts

    def _coordinator_catalogs(self):
        """The chapter catalogs, when the coordinator has them
        (``catalogs``: a {chapter id: catalog} attribute or a method
        returning one). None when it has none (yet)."""
        source = getattr(self.figure_first, "catalogs", None)
        if callable(source):
            try:
                source = source()
            except Exception as e:
                print(f"[FigureFirst] catalogs unavailable: {e}")
                source = None
        return source or None

    def _hand_over_ledger(self) -> None:
        setter = getattr(self.figure_first, "set_ledger", None)
        if callable(setter):
            setter(self.claims_ledger)

    def _after_research(self, parts_by_section: Dict[str, List[ExtractedContent]]) -> None:
        """Between the two phases (no chapter is being researched or
        written): build the claims ledger, reweight the chapters' shares
        of the body budget, fix the writing targets, then let the
        coordinator plan the figures: prepare -> pick per chapter ->
        assign_numbers.

        A failure of the figure plan never stops the report: it is
        reported and the chapters are written without figures."""
        from ..claims_ledger import build_ledger

        coord = self.figure_first
        self._check_cancel()
        built_here = self.claims_ledger is None
        if built_here:
            self.claims_ledger = build_ledger(
                parts_by_section, self.evidence_locker, self._coordinator_catalogs())
        if self.scale is not None:
            self.scale.time_exceeded("figure planning")
            self.scale.reweight_shares(self.claims_ledger.weights())
        targets: Dict[str, int] = {}
        for sid in self._write_sections:
            parts = parts_by_section.get(sid) or []
            if self.scale is not None:
                targets[sid] = int(self.scale.set_target(
                    sid, parts, self.importance_threshold)) if parts else 0
            else:
                targets[sid] = int(self.content_extractor._section_size()) if parts else 0
        self.figure_targets = targets
        self.figure_first_error = None
        try:
            with llm_stage("figures"):
                self._hand_over_ledger()
                coord.prepare(self.session, self.evidence_locker, parts_by_section, targets)
                if built_here and not self.claims_ledger.numeric():
                    # the catalogs exist only once the coordinator has
                    # extracted the numbers: the numeric claims are added
                    # now (statement claims keep their ids; the shares
                    # stay as they were handed over)
                    catalogs = self._coordinator_catalogs()
                    if catalogs:
                        self.claims_ledger = build_ledger(
                            parts_by_section, self.evidence_locker, catalogs)
                        self._hand_over_ledger()
                for sid in self._write_sections:
                    self._check_cancel()
                    if self.scale is not None:
                        self.scale.time_exceeded(f"figure pick {sid}")
                    coord.pick(sid)
                coord.assign_numbers()
        except RunCancelled:
            raise
        except Exception as e:
            self.figure_first_error = f"{type(e).__name__}: {e}"
            print(f"[FigureFirst] figure planning failed: {e}")
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "FigureFirst",
                f"図の事前計画に失敗したため、本文は図の指定なしで執筆しました。Error: {e}")
        self._checkpoint("figures_planned", "figure plan ready")

    def _figure_brief(self, section_id: str) -> str:
        if self.figure_first is None or self.figure_first_error:
            return ""
        try:
            return str(self.figure_first.brief(section_id) or "")
        except Exception as e:
            print(f"[FigureFirst] no brief for section {section_id}: {e}")
            return ""

    def _write_researched(self, section: TableOfContentsItem,
                          section_idx: int, total_sections: int) -> None:
        """Write phase: one chapter from its stored sources, with its
        figure brief; the coordinator then checks the text."""
        sid = section.section
        self._set_activity(section, section_idx, total_sections, phase="write")
        if self._sections_running:
            base = self._loop_base + ((self._phase_done or 0) / total_sections) * self._loop_span
        else:
            base = self._loop_base + (section_idx / total_sections) * self._loop_span
        self._report_progress(f"Writing: {sid}. {section.title}", base)
        section.status = "in_progress"
        if self.scale is not None:
            # (recorded only: the chapter is written all the same)
            self.scale.time_exceeded(f"writing {sid}")
        parts = self._section_parts.get(sid) or []
        self._generate_and_save_section_content(
            section, parts, figure_brief=self._figure_brief(sid), prepared=True)
        if self.figure_first_error:
            return
        text = (self.session.section_contents.get(sid) or {}).get("content", "") or ""
        try:
            demoted = self.figure_first.after_write(sid, text) or []
            if demoted:
                print(f"[FigureFirst] Section {sid}: {len(demoted)} figure(s) "
                      f"without a paragraph moved to the appendix")
        except RunCancelled:
            raise
        except Exception as e:
            print(f"[FigureFirst] after_write failed for section {sid}: {e}")

    def _process_section_with_fast_crawler(
        self,
        section: TableOfContentsItem,
        available_queries: List[str],
        section_idx: int,
        total_sections: int,
        extra_parts: List[ExtractedContent] = None,
    ) -> None:
        """
        Process a section using fast crawler mode.

        This method:
        1. Uses FastCrawler for parallel fetching and evaluation
        2. Generates section content from evaluated pages
        """
        if not self.fast_crawler:
            # Fallback to standard processing
            return self._process_section_with_immediate_generation(
                section, available_queries, section_idx, total_sections
            )

        section_content_parts: List[ExtractedContent] = list(extra_parts or [])

        # Progress callback for fast crawler
        def fast_progress(msg: str, current: int, total: int):
            # inside this section's slice (never into the next section's)
            span = self._loop_span / total_sections
            self._report_progress(
                f"{section.section}: {msg}",
                self._loop_base + (section_idx / total_sections) * self._loop_span
                + (current / max(total, 1)) * span * 0.8
            )

        # Get queries for this section
        queries = self._queries_with_preferred_domains(
            available_queries[:self.max_queries_per_iteration])
        if not queries:
            # Generate queries if none available
            queries = self.query_generator.generate_follow_up_queries(
                section, "", [],
                research_topic=self.session.query,
            )

        print(f"[FastCrawler] Processing section {section.section} with {len(queries)} queries")

        # Use FastCrawler for parallel fetch and batch/parallel evaluation
        crawl_result: FastCrawlResult = self.fast_crawler.crawl_and_evaluate(
            queries=queries,
            section_context=f"{section.section}. {section.title}: {section.description}",
            research_topic=self.session.query,  # Pass original research topic for context-aware evaluation
            max_pages_per_query=self.max_pages_per_query,
            min_relevance_score=0.2,
            progress_callback=fast_progress,
        )

        print(f"[FastCrawler] Found {len(crawl_result.pages)} relevant pages "
              f"(fetch: {crawl_result.total_fetch_time:.1f}s, eval: {crawl_result.total_eval_time:.1f}s)")

        # Convert evaluated pages to ExtractedContent
        for page in crawl_result.pages:
            # Create ExtractedContent from evaluated page
            extracted = ExtractedContent(
                source_url=page.url,
                source_title=page.title,
                raw_content=page.content,
                processed_content=page.processed_content or page.content[:2000],
                key_points=page.key_points,
                relevance_score=page.relevance_score,
                extraction_notes=f"fast_crawler ({self.crawl_mode.value})",
                metadata=dict(page.metadata),
            )
            section_content_parts.append(extracted)

            # Add to evidence locker
            full_text = page.content or page.processed_content or ""
            self.evidence_locker.add_evidence(
                url=page.url,
                title=page.title,
                content_excerpt=page.processed_content[:500] if page.processed_content else page.snippet,
                extracted_text=full_text,
                evidence_type=EvidenceType.WEB_PAGE,
                search_query=page.metadata.get("query", ""),
                section_reference=section.section,
                relevance_score=page.relevance_score,
                metadata=dict(page.metadata),
            )

        # Create research iteration record
        iter_record = ResearchIteration(
            iteration_number=1,
            section=section.section,
            queries_executed=queries,
            sources_found=crawl_result.pages_fetched,
            content_extracted=len(crawl_result.pages),
        )
        iter_record.completed_at = datetime.now().isoformat()
        self.session.iterations.append(iter_record)

        if self.scale is not None:
            # report scale: go on crawling until the evidence quota is
            # reached or a step adds nothing new (one pass in saving)
            self._scale_crawl_until_stop(section, section_content_parts)

        # Generate and save section content
        print(f"[FastCrawler] Section {section.section} complete. Parts: {len(section_content_parts)}")
        self._generate_and_save_section_content(section, section_content_parts)

    def _process_section_with_ai_crawler(
        self,
        section: TableOfContentsItem,
        available_queries: List[str],
        section_idx: int,
        total_sections: int,
        extra_parts: List[ExtractedContent] = None,
    ) -> None:
        """
        Process a section using AI crawl mode (LLM-driven crawling).

        Seeds a crawl from search results, then lets the LLM read each page
        and decide which links to follow next.
        """
        if not self.ai_crawler:
            # Fallback to standard processing
            return self._process_section_with_immediate_generation(
                section, available_queries, section_idx, total_sections
            )

        section_content_parts: List[ExtractedContent] = list(extra_parts or [])

        def ai_progress(msg: str, current: int, total: int):
            span = self._loop_span / total_sections
            self._report_progress(
                f"{section.section}: {msg}",
                self._loop_base + (section_idx / total_sections) * self._loop_span
                + (current / max(total, 1)) * span * 0.8
            )

        queries = self._queries_with_preferred_domains(
            available_queries[:self.max_queries_per_iteration])
        if not queries:
            queries = self.query_generator.generate_follow_up_queries(
                section, "", []
            )

        print(f"[AICrawler] Processing section {section.section} with {len(queries)} queries")

        crawl_result: FastCrawlResult = self.ai_crawler.crawl_and_evaluate(
            queries=queries,
            section_context=f"{section.section}. {section.title}: {section.description}",
            research_topic=self.session.query,
            max_pages_per_query=self.max_pages_per_query,
            min_relevance_score=0.2,
            progress_callback=ai_progress,
        )

        print(f"[AICrawler] Found {len(crawl_result.pages)} relevant pages "
              f"({crawl_result.pages_fetched} fetched, "
              f"eval: {crawl_result.total_eval_time:.1f}s)")

        for page in crawl_result.pages:
            extracted = ExtractedContent(
                source_url=page.url,
                source_title=page.title,
                raw_content=page.content,
                processed_content=page.processed_content or page.content[:2000],
                key_points=page.key_points,
                relevance_score=page.relevance_score,
                extraction_notes=f"ai_crawler (depth={page.metadata.get('depth', 0)}, "
                                 f"decided_by={page.metadata.get('decided_by', 'llm')})",
                metadata=dict(page.metadata),
            )
            section_content_parts.append(extracted)

            self.evidence_locker.add_evidence(
                url=page.url,
                title=page.title,
                content_excerpt=page.processed_content[:500] if page.processed_content else page.snippet,
                extracted_text=page.content or "",
                evidence_type=EvidenceType.WEB_PAGE,
                search_query=page.metadata.get("query", "aicrawl"),
                section_reference=section.section,
                relevance_score=page.relevance_score,
                metadata=dict(page.metadata),
            )

        iter_record = ResearchIteration(
            iteration_number=1,
            section=section.section,
            queries_executed=queries,
            sources_found=crawl_result.pages_fetched,
            content_extracted=len(crawl_result.pages),
        )
        iter_record.completed_at = datetime.now().isoformat()
        self.session.iterations.append(iter_record)

        print(f"[AICrawler] Section {section.section} complete. Parts: {len(section_content_parts)}")
        self._generate_and_save_section_content(section, section_content_parts)

    def _check_cancel(self):
        check = getattr(self, 'cancel_check', None)
        if check is not None:
            check()

    def _reset_timings(self):
        from ..utils.timing import StageTimings
        self.timings = StageTimings()
        self.content_extractor.timings = self.timings
        self.search._timings = self.timings

    def performance_snapshot(self):
        """Detailed call timings, excluding reused cache results and content."""
        snapshot = self.timings.snapshot()
        snapshot['measurement'] = 'summed_elapsed_per_call; parallel calls may overlap; failures are exceptions'
        snapshot['cache'] = {
            'fetch': {'hits': self.search._page_cache.hits, 'misses': self.search._page_cache.misses},
            'extract': {'hits': self.content_extractor.extraction_cache.hits,
                        'misses': self.content_extractor.extraction_cache.misses},
        }
        return snapshot

    def _fetch_section_result(self, result, section, queries):
        """Worker: fetch/extract only. Evidence/session commits happen in order."""
        from urllib.parse import urlsplit
        from .cache import canonical_url

        if self.content_filter and not self.content_filter.filter_url(result.url).should_include:
            return []
        collected = []
        try:
            self._check_cancel()
            page = self._fetch_page_cached(result.url)
            if (getattr(page, 'metadata', {}) or {}).get('error'):
                raise RuntimeError(page.metadata['error'])
            candidates = [(result.url, result.title, page)]
            doc_urls = set()
            for link in (getattr(page, 'links', []) or []):
                url = link.get('url', '')
                if not urlsplit(url).path.lower().endswith(('.pdf', '.xlsx', '.xls', '.docx', '.csv')):
                    continue
                if canonical_url(url) in doc_urls or canonical_url(url) == canonical_url(result.url):
                    continue
                doc_urls.add(canonical_url(url))
                try:
                    self._check_cancel()
                    doc = self._fetch_page_cached(url)
                    candidates.append((url, link.get('text') or doc.title, doc))
                except Exception as exc:
                    self._check_cancel()
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.HIGH, 'Researcher',
                        f'Document extraction failed: {url[:80]}. Error: {exc}')
                if len(doc_urls) >= 2:
                    break
            for url, title, source in candidates:
                self._check_cancel()
                try:
                    if (getattr(source, 'metadata', {}) or {}).get('error'):
                        ResearchWarnings.get_instance().add(
                            ResearchWarnings.HIGH, 'Researcher',
                            f"Source unavailable: {url[:80]}. Error: {source.metadata['error']}")
                        continue
                    raw = source.text_content or ''
                    if not raw.strip():
                        continue
                    if self.content_filter and not self.content_filter.filter_content(
                            url=url, title=title, content=raw).should_include:
                        continue
                    self._check_cancel()
                    extracted = self._extract_cached(
                        raw_content=raw, source_url=url, source_title=title,
                        section_context=f'{section.section}. {section.title}',
                        research_query=' | '.join(queries),
                    )
                    if extracted.relevance_score < 0.2:
                        continue
                    if not extracted.images:
                        extracted.images = [dict(img, page_title=title, page_url=url)
                                            for img in (getattr(source, 'images', []) or [])[:5]
                                            if img.get('src')]
                    result_meta = getattr(result, 'metadata', None) or {}
                    source_meta = getattr(source, 'metadata', None) or {}
                    metadata = {**source_meta, **extracted.metadata, 'search_queries': queries}
                    if result_meta.get('region'):
                        metadata['region'] = result_meta['region']
                    extracted.metadata = metadata
                    evidence = dict(
                        url=url, title=title, content_excerpt=extracted.processed_content[:500],
                        extracted_text=raw,
                        evidence_type=(EvidenceType.PDF_DOCUMENT if urlsplit(url).path.lower().endswith('.pdf')
                                       else EvidenceType.WEB_PAGE),
                        search_query=' | '.join(queries), section_reference=section.section,
                        relevance_score=extracted.relevance_score, metadata=metadata,
                    )
                    if result_meta.get('source_language'):
                        evidence.update(source_language=result_meta['source_language'],
                                        is_translated=result_meta.get('is_translated', False),
                                        translation_confidence=result_meta.get('translation_confidence', 1.0))
                    collected.append((extracted, evidence))
                except Exception as exc:
                    self._check_cancel()
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.HIGH, 'Researcher',
                        f'Source extraction failed for {url[:80]}. Error: {exc}')
        except Exception as exc:
            self._check_cancel()
            ResearchWarnings.get_instance().add(
                ResearchWarnings.HIGH, 'Researcher',
                f'Content extraction failed for {result.url[:80]}. Error: {exc}')
        return collected

    def _process_section_with_immediate_generation(
        self, section: TableOfContentsItem, available_queries: List[str],
        section_idx: int, total_sections: int,
        extra_parts: List[ExtractedContent] = None,
    ) -> None:
        """Bounded parallel I/O with deterministic evidence and section updates."""
        from ..utils.concurrency import ContextThreadPoolExecutor as ThreadPoolExecutor
        from ..utils.concurrency import effective_workers
        from .cache import canonical_url, content_hash

        parts = []
        by_url, by_text = {}, {}
        def add_unique(part):
            url = canonical_url(part.source_url)
            digest = content_hash(part.raw_content or part.processed_content)
            existing = by_url.get(url) or by_text.get(digest)
            if existing is not None:
                # A new question can retrieve a different span of one source.
                # Merge the support while preserving a single source count.
                changed = False
                if part.processed_content and part.processed_content not in existing.processed_content:
                    existing.processed_content += '\n\n' + part.processed_content
                    changed = True
                for field in ('key_points', 'quotes', 'images'):
                    values = getattr(existing, field)
                    for value in getattr(part, field):
                        if value not in values:
                            values.append(value)
                            changed = True
                for field in ('source_spans', 'search_queries'):
                    values = existing.metadata.setdefault(field, [])
                    for value in part.metadata.get(field, []):
                        if value not in values:
                            values.append(value)
                by_url[url] = existing
                by_text[digest] = existing
                return changed
            by_url[url] = part
            by_text[digest] = part
            parts.append(part)
            return True
        for part in extra_parts or []:
            add_unique(part)
        attempted_contexts = set()

        def context_key(url, source_queries):
            normalized = tuple(sorted(set(' '.join(q.casefold().split()) for q in source_queries)))
            return canonical_url(url), normalized

        for iteration in range(1, self.max_iterations + 1):
            record = ResearchIteration(iteration_number=iteration, section=section.section)
            if iteration == 1 and available_queries:
                queries = self._queries_with_preferred_domains(
                    available_queries[:self.max_queries_per_iteration])
            else:
                current = '\n'.join(p.processed_content for p in parts)
                gaps = self.query_generator.identify_gaps(section, current, self.session.requirements)
                record.gaps_identified = gaps
                queries = self.query_generator.generate_follow_up_queries(
                    section, current, gaps, research_topic=self.session.query,
                )[:self.max_queries_per_iteration]
            if not queries:
                break
            record.queries_executed = list(queries)

            def search_query(query):
                self._check_cancel()
                try:
                    if self.multilingual_searcher:
                        results, _ = self.multilingual_searcher.search_parallel(query)
                        return [SearchResult(
                            title=r.title, url=r.url, snippet=r.snippet,
                            metadata={'source_language': r.source_language, 'region': r.region,
                                      'is_translated': r.is_translated,
                                      'translation_confidence': r.translation_confidence},
                        ) for r in results]
                    self._check_cancel()
                    return self.search.search(query)
                except Exception as exc:
                    self._check_cancel()
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.HIGH, 'Researcher', f'Search failed: {query[:60]}. Error: {exc}')
                    return []

            search_cap = 4 if getattr(self.search, 'supports_concurrent_search', False) is True else 1
            workers = effective_workers(self.parallel_max_workers, search_cap, len(queries))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                searched = list(executor.map(search_query, queries))
            candidates = {}
            for query, results in zip(queries, searched):
                record.sources_found += len(results)
                for result in results[:self.max_pages_per_query]:
                    # strict normalization (trailing slash, utm_*, case,
                    # query order): one page is fetched/extracted once per
                    # section even when two queries spell its URL differently
                    key = self._normalize_url(result.url)
                    if key not in candidates:
                        candidates[key] = (result, [])
                    if query not in candidates[key][1]:
                        candidates[key][1].append(query)
            candidates = {url: item for url, item in candidates.items()
                          if context_key(url, item[1]) not in attempted_contexts}
            if candidates:
                workers = effective_workers(self.parallel_max_workers, 4, len(candidates))
                def fetch(item):
                    result, source_queries = item
                    return self._fetch_section_result(result, section, source_queries)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    # map preserves search ranking; workers never mutate the locker.
                    for collected in executor.map(fetch, candidates.values()):
                        for extracted, evidence in collected:
                            if extracted.metadata.get('extraction_complete', True):
                                attempted_contexts.add(context_key(
                                    extracted.source_url, evidence.get('metadata', {}).get('search_queries', [])))
                            updated = add_unique(extracted)
                            merged = by_url[canonical_url(extracted.source_url)]
                            evidence['metadata'] = {**evidence.get('metadata', {}),
                                                    'source_spans': merged.metadata.get('source_spans', []),
                                                    'search_queries': merged.metadata.get('search_queries', [])}
                            self.evidence_locker.add_evidence(**evidence)
                            if updated:
                                record.content_extracted += 1
            record.completed_at = datetime.now().isoformat()
            self.session.iterations.append(record)
            if self.scale is not None:
                # report scale: stop on the evidence quota, on saturation
                # (a step without new distinct evidence), on the time
                # budget, or when the steps are used up
                reason = self.scale.note_step(section.section, parts)
                if reason:
                    record.stop_reason = f'scale_{reason}'
                    break
                continue
            if iteration >= self.min_iterations and len(parts) >= 2:
                record.stop_reason = 'minimum_iterations_and_sources_satisfied'
                break
            # Repeated searches without new evidence should not consume all rounds.
            if iteration > 1 and not record.content_extracted:
                record.stop_reason = 'no_new_evidence'
                break
        self._generate_and_save_section_content(section, parts)

    def _generate_and_save_section_content(
        self,
        section: TableOfContentsItem,
        section_content_parts: List[ExtractedContent],
        figure_brief: str = "",
        prepared: bool = False,
    ) -> None:
        """
        Immediately generate and save content for a section.
        This is called right after research for each section completes.

        Two-phase run (figure first): during the research phase the parts
        are scored and STORED instead of written (_store_researched); the
        write phase calls this again with ``prepared=True`` (scoring and
        the scale's gap-fill are done) and the section's ``figure_brief``.

        Before synthesis, every collected part is scored for importance
        (relevance to the overall research purpose) and the scores are
        stored on the evidence locker. When too few high-importance sources
        exist, gap-fill rounds generate follow-up queries from the collected
        information and fetch additional sources (revisiting sites is
        allowed when the query differs).
        """
        if self._research_phase:
            self._store_researched(section, section_content_parts)
            return
        print(f"[DEBUG] Generating content for section {section.section}...")
        # only a section with figures passes the brief on (every other
        # call is the one made before figure first existed)
        brief_kw = {"figure_brief": figure_brief} if figure_brief else {}

        if section_content_parts:
            scaled = self.scale is not None
            if scaled and prepared:
                synthesized = self._scale_write_prepared(
                    section, section_content_parts, **brief_kw)
            elif scaled:
                # report scale: quota-based gap-fill BEFORE the one writing
                # pass, written to min(share, what the evidence supports)
                synthesized = self._scale_write_section(section, section_content_parts)
            else:
                if not prepared:
                    self._score_importance(section, section_content_parts)
                    section_content_parts.sort(
                        key=lambda p: (p.importance_score or p.relevance_score),
                        reverse=True,
                    )

                self._set_phase(section, "write")
                synthesized = self._synthesize_parts(
                    section, section_content_parts, **brief_kw)

            # Gap-fill: re-search when high-importance information is thin
            # (LLM calls of a round count as gap-fill, re-writing included)
            gap_stage = push_llm_stage("gap_fill", sticky=True)
            try:
                for round_num in range(0 if scaled else self.max_gap_fill_rounds):
                    if not self._needs_gap_fill(section_content_parts, synthesized):
                        break

                    gaps = synthesized.get("information_gaps", []) or []
                    print(f"[GapFill] Section {section.section}: insufficient "
                          f"high-importance sources, round {round_num + 1} "
                          f"(gaps: {gaps[:3]})")
                    self._set_phase(section, "gapfill", round=round_num + 1)

                    gathered_summary = "\n".join(
                        f"- {p.source_title}: {p.processed_content[:200]}"
                        for p in section_content_parts[:8]
                    )
                    follow_up_queries = self.query_generator.generate_follow_up_queries(
                        section, gathered_summary, gaps,
                    )[:self.max_queries_per_iteration]

                    if not follow_up_queries:
                        break

                    new_parts = self._collect_additional_parts(
                        section, follow_up_queries,
                        exclude_urls={self._normalize_url(p.source_url)
                                      for p in section_content_parts})
                    if not new_parts:
                        print(f"[GapFill] No new sources found for section {section.section}")
                        break

                    # Deduplicate against already-collected parts (same URL AND
                    # same content = duplicate; same URL with different detail is
                    # kept, so re-crawled pages with new content survive)
                    seen = {
                        (p.source_url, p.processed_content[:100])
                        for p in section_content_parts
                    }
                    fresh = [
                        p for p in new_parts
                        if (p.source_url, p.processed_content[:100]) not in seen
                    ]
                    if not fresh:
                        break

                    print(f"[GapFill] Added {len(fresh)} new sources")
                    section_content_parts.extend(fresh)
                    self._score_importance(section, section_content_parts)
                    section_content_parts.sort(
                        key=lambda p: (p.importance_score or p.relevance_score),
                        reverse=True,
                    )
                    synthesized = self._synthesize_parts(
                        section, section_content_parts, **brief_kw)
            finally:
                # popped on an exception too: the label is sticky
                pop_llm_stage(gap_stage)

            content = synthesized.get("content", "")
            print(f"[DEBUG] Generated content length: {len(content)} chars")

            if synthesized.get("no_evidence"):
                pass    # report scale: the one-line statement is the section
            elif not content or len(content) < 50:
                # Fallback: create content from raw extracted parts
                print(f"[WARNING] Synthesis returned empty, using fallback")
                content = self._create_fallback_content(section, section_content_parts)

            # usable image candidates first: a cap must not keep one page's
            # logo and drop a captioned figure of a later source
            from ..report.web_images import order_for_storage
            self.session.section_contents[section.section] = {
                "title": section.title,
                "content": content,
                "summary": synthesized.get("summary", ""),
                "confidence": synthesized.get("confidence_level", "medium"),
                "sources": [ec.source_url for ec in section_content_parts],
                "images": order_for_storage(
                    [img for ec in section_content_parts for img in ec.images], 12),
                "gaps": synthesized.get("information_gaps", []),
                "extracted_content": [
                    self._extracted_record(ec) for ec in section_content_parts
                ],
            }

            section.content = content
            section.sources = [ec.source_url for ec in section_content_parts]
            print(f"[DEBUG] Section {section.section} saved with {len(content)} chars")
            if scaled:
                self._scale_record_section(section, content)

        else:
            # No content extracted - generate placeholder with explanation
            print(f"[WARNING] No content extracted for section {section.section}")
            placeholder = self._create_placeholder_content(section)
            if self.scale is not None:
                # report scale: one line saying that nothing was found
                from ..report_scale import no_evidence_text
                placeholder = no_evidence_text(self.language)

            self.session.section_contents[section.section] = {
                "title": section.title,
                "content": placeholder,
                "summary": "",
                "confidence": "low",
                "sources": [],
                "images": [],
                "gaps": [f"All content for section '{section.title}'"],
            }
            section.content = placeholder
            if self.scale is not None:
                self.scale.set_target(section.section, [])
                self._scale_record_section(section, placeholder)

    def _extracted_record(self, ec: ExtractedContent) -> Dict[str, Any]:
        """One source as the session stores it. A two-phase run also
        keeps the importance and the images, so a resumed run can write
        the chapter from the stored sources."""
        record = {
            "title": ec.source_title,
            "url": ec.source_url,
            "content": ec.processed_content,
            "raw_content": ec.raw_content,
            "key_points": ec.key_points,
            "relevance_score": ec.relevance_score,
        }
        if self.figure_first is not None:
            record["importance_score"] = ec.importance_score
            record["images"] = list(ec.images or [])
        return record

    def _collect_local_parts(
        self,
        section: TableOfContentsItem,
        available_queries: List[str],
        queries_override: List[str] = None,
    ) -> List[ExtractedContent]:
        """
        Retrieve section-relevant content from the local document store.

        Chunks are keyword-retrieved, then LLM-extracted like web pages so
        they flow through the same relevance/importance pipeline.
        """
        if self.local_store.is_empty() and not self._imozuru_has_documents():
            return []

        queries = queries_override or available_queries[:self.max_queries_per_iteration]
        query_text = " ".join(
            [section.title, section.description] + list(queries)
        ).strip()
        keywords = extract_keywords_from_topic(
            f"{section.title} {section.description}"
        )

        chunks = []
        if not self.local_store.is_empty():
            chunks = self.local_store.search(
                query=query_text,
                top_k=max(self.max_pages_per_query * 2, 4),
                keywords=keywords,
            )
            if not chunks:
                print(f"[LocalStore] No relevant chunks for section {section.section}")
        # 芋づる式: the saved originals come AFTER the user's documents and
        # from their own store — they never take a user chunk's place
        imozuru_chunks = self._imozuru_chunks(section, query_text, keywords)
        if imozuru_chunks:
            print(f"[Imozuru] Section {section.section}: "
                  f"{len(imozuru_chunks)} chunk(s) of saved originals")
        if not chunks and not imozuru_chunks:
            return []
        if chunks:
            print(f"[LocalStore] Section {section.section}: {len(chunks)} candidate chunks")
        chunks = list(chunks) + list(imozuru_chunks)

        parts: List[ExtractedContent] = []

        def _extract(chunk):
            self._check_cancel()
            return self.content_extractor.extract_relevant_content(
                raw_content=chunk.content,
                source_url=chunk.source_url,
                source_title=chunk.doc_title,
                section_context=f"{section.section}. {section.title}",
                research_query=self.session.query,
            )

        # chunk extraction is one LLM call each: run them concurrently
        # (same cap as web-page extraction); evidence commits stay in
        # chunk order on this thread
        from ..utils.concurrency import ContextThreadPoolExecutor, effective_workers
        workers = effective_workers(self.parallel_max_workers, 4, len(chunks))
        if workers > 1:
            with ContextThreadPoolExecutor(max_workers=workers) as ex:
                extracted_all = list(ex.map(_extract, chunks))
        else:
            extracted_all = [_extract(c) for c in chunks]
        for chunk, extracted in zip(chunks, extracted_all):
            if extracted.relevance_score >= 0.2:
                chunk_meta = dict(getattr(chunk, 'metadata', {}) or {})
                origin = chunk_meta.get("source")          # url | reference | external | None
                from_url = origin == "url"
                from_ref = origin == "reference"
                from_ext = origin == "external"
                # an original saved by the 芋づる式 pre-pass: a Web page,
                # cited by its own URL and title
                from_imo = origin == "imozuru"
                if from_url or from_ref or from_ext:
                    # a page the user named (ranked ahead of search results,
                    # see _score_importance), one an earlier research read
                    # (cited by its real URL) or a chapter of an external
                    # research report (secondary information, capped)
                    extracted.metadata["source"] = origin
                    extracted.metadata["seed_url"] = chunk_meta.get("seed_url")
                parts.append(extracted)
                self.evidence_locker.add_evidence(
                    url=chunk.source_url,
                    title=chunk.doc_title,
                    content_excerpt=extracted.processed_content[:500],
                    extracted_text=chunk.content,
                    evidence_type=(EvidenceType.WEB_PAGE if (from_url or from_ref or from_imo)
                                   else EvidenceType.USER_PROVIDED),
                    search_query=("source_urls" if from_url else
                                  "reference_research" if from_ref else
                                  "external_report" if from_ext else
                                  "imozuru" if from_imo else "local_documents"),
                    section_reference=section.section,
                    relevance_score=extracted.relevance_score,
                    access_method=("url" if from_url else "reference" if from_ref else
                                   "external" if from_ext else
                                   "imozuru" if from_imo else "local"),
                    metadata={**chunk_meta,
                              'source_spans': extracted.metadata.get('source_spans', []),
                              'document_path': chunk.doc_path,
                              'chunk_index': chunk.chunk_index},
                )
        return parts

    # 指定 URL を重視: a page the user named outranks search results unless
    # the editor scored it as clearly peripheral
    URL_SOURCE_MIN_IMPORTANCE = 0.8
    # 外部の調査資料 (feedback re-research): secondary information
    EXTERNAL_MAX_IMPORTANCE = 0.5

    def _queries_with_preferred_domains(self, queries: List[str]) -> List[str]:
        """urls_web: search the preferred hosts first (one site: query per
        host on the first query), then the open web."""
        if not self.preferred_domains or not queries or not self.source_mode.uses_web_search:
            return list(queries)
        first = queries[0]
        site_queries = [f"site:{d} {first}" for d in self.preferred_domains[:3]]
        return site_queries + [q for q in queries if q not in site_queries]

    def _process_section_local_only(
        self,
        section: TableOfContentsItem,
        available_queries: List[str],
        local_parts: List[ExtractedContent],
    ) -> None:
        """Process a section using local documents only (no web access)."""
        queries = available_queries[:self.max_queries_per_iteration]

        iter_record = ResearchIteration(
            iteration_number=1,
            section=section.section,
            queries_executed=queries or ["local_documents"],
            sources_found=len(local_parts),
            content_extracted=len(local_parts),
        )
        iter_record.completed_at = datetime.now().isoformat()
        self.session.iterations.append(iter_record)

        print(f"[LocalOnly] Section {section.section}: {len(local_parts)} parts from local documents")
        self._generate_and_save_section_content(section, local_parts)

    def _synthesize_parts(
        self,
        section: TableOfContentsItem,
        section_content_parts: List[ExtractedContent],
        single_pass: bool = False,
        figure_brief: str = "",
    ) -> Dict[str, Any]:
        """Run the configured synthesis mode over the collected parts
        (``single_pass``: one writer call whatever the mode;
        ``figure_brief``: the section's figures, figure first only)."""
        with llm_stage("writing"):
            if figure_brief:
                return self.timings.call('synthesis', self._synthesize_parts_impl,
                                         section, section_content_parts, single_pass,
                                         figure_brief)
            return self.timings.call('synthesis', self._synthesize_parts_impl,
                                     section, section_content_parts, single_pass)

    # ------------------------------------------------------------------
    # report scale (neutral / saving)
    # ------------------------------------------------------------------

    def _scale_crawl_until_stop(self, section: TableOfContentsItem,
                                parts: List[ExtractedContent],
                                single: bool = False) -> None:
        """After a section's first crawl step: record the evidence and,
        while the scale says to go on, crawl again with follow-up queries
        (new sources only). ``single``: the crawl mode does one pass."""
        from ..report_scale import STOP_EXHAUSTED
        sid = section.section
        reason = self.scale.note_step(sid, parts)
        step = 1
        while reason is None and not single:
            self._check_cancel()
            summary = "\n".join(
                f"- {p.source_title}: {p.processed_content[:200]}" for p in parts[:8])
            queries = self.query_generator.generate_follow_up_queries(
                section, summary, [], research_topic=self.session.query,
            )[:self.max_queries_per_iteration]
            new_parts = []
            if queries:
                new_parts = self._collect_additional_parts(
                    section, queries,
                    exclude_urls={self._normalize_url(p.source_url) for p in parts})
            seen = {self._normalize_url(p.source_url) for p in parts}
            fresh = [p for p in new_parts
                     if self._normalize_url(p.source_url) not in seen]
            parts.extend(fresh)
            step += 1
            record = ResearchIteration(
                iteration_number=step, section=sid, queries_executed=list(queries),
                sources_found=len(new_parts), content_extracted=len(fresh))
            record.completed_at = datetime.now().isoformat()
            self.session.iterations.append(record)
            reason = self.scale.note_step(sid, parts)
            if reason:
                record.stop_reason = f'scale_{reason}'
        if reason is None:
            rec = self.scale.section(sid)
            if rec is not None:
                rec.stop_reason = STOP_EXHAUSTED

    def _scale_write_section(self, section: TableOfContentsItem,
                             parts: List[ExtractedContent]) -> Dict[str, Any]:
        """Score, gap-fill when the section is under half its quota (one
        round, never after the time budget), then write ONCE to
        min(the section's share, what its evidence supports)."""
        self._scale_prepare_section(section, parts)
        return self._scale_write_prepared(section, parts)

    def _scale_prepare_section(self, section: TableOfContentsItem,
                               parts: List[ExtractedContent]) -> None:
        """The research half: the single crawl step of one-pass crawl
        modes, importance scoring, and the one gap-fill round."""
        sid = section.section
        rec = self.scale.section(sid)
        if rec is not None and rec.crawl_steps == 0:
            # crawl modes with a single pass (local documents, AI crawl)
            self._scale_crawl_until_stop(section, parts, single=True)

        def score():
            self._score_importance(section, parts)
            parts.sort(key=lambda p: (p.importance_score or p.relevance_score),
                       reverse=True)

        score()
        if self.max_gap_fill_rounds > 0 and self.scale.needs_gap_fill(sid):
            with llm_stage("gap_fill", sticky=True):
                print(f"[GapFill] Section {sid}: {rec.distinct_evidence} of "
                      f"{rec.quota} evidence (under half the quota), one round")
                self._set_phase(section, "gapfill", round=1)
                rec.gap_fill = True
                summary = "\n".join(
                    f"- {p.source_title}: {p.processed_content[:200]}" for p in parts[:8])
                queries = self.query_generator.generate_follow_up_queries(
                    section, summary, [])[:self.max_queries_per_iteration]
                new_parts = self._collect_additional_parts(
                    section, queries,
                    exclude_urls={self._normalize_url(p.source_url) for p in parts},
                ) if queries else []
                seen = {(p.source_url, p.processed_content[:100]) for p in parts}
                fresh = [p for p in new_parts
                         if (p.source_url, p.processed_content[:100]) not in seen]
                if fresh:
                    print(f"[GapFill] Added {len(fresh)} new sources")
                    parts.extend(fresh)
                    score()

    def _scale_write_prepared(self, section: TableOfContentsItem,
                              parts: List[ExtractedContent],
                              figure_brief: str = "") -> Dict[str, Any]:
        """The writing half: fix the target from the evidence (and the
        section's share, which a figure-first run has reweighted by now)
        and write once."""
        sid = section.section
        rec = self.scale.section(sid)
        target = self.scale.set_target(sid, parts, self.importance_threshold)
        print(f"[Scale] Section {sid}: {rec.distinct_evidence if rec else '?'} distinct "
              f"evidence -> target {target:,} chars")
        if target <= 0:
            # no evidence at all: the section is one line saying so — no
            # writer call, nothing padded
            from ..report_scale import no_evidence_text
            return {"content": no_evidence_text(self.language), "summary": "",
                    "confidence_level": "low", "no_evidence": True,
                    "information_gaps": [f"All content for section '{section.title}'"]}
        self._set_phase(section, "write")
        brief_kw = {"figure_brief": figure_brief} if figure_brief else {}
        with self.content_extractor.section_target(target):
            return self._synthesize_parts(
                section, parts, single_pass=bool(rec is not None and rec.minimal_pass),
                **brief_kw)

    def _scale_record_section(self, section: TableOfContentsItem, content: str) -> None:
        """Record the written size and, for a section cut by time or thin
        on evidence, leave a note for the report's warnings."""
        from ..report.finalization import count_body_chars
        self.scale.set_actual(section.section, count_body_chars(content or ""))
        note = self.scale.section_note(section.section)
        if note:
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "ReportScale", note)

    def _synthesize_parts_impl(self, section, section_content_parts, single_pass=False,
                               figure_brief=""):
        # the brief is passed only when there is one: without figures the
        # writer is called exactly as before
        brief_kw = {"figure_brief": figure_brief} if figure_brief else {}
        if self.use_enhanced_synthesis and not single_pass:
            print(f"[DEBUG] Using enhanced multi-pass synthesis")
            return self.content_extractor.synthesize_section_content_enhanced(
                section_title=section.title,
                section_description=section.description,
                extracted_contents=section_content_parts,
                requirements=self.session.requirements,
                **brief_kw,
            )
        return self.content_extractor.synthesize_section_content(
            section_title=section.title,
            section_description=section.description,
            extracted_contents=section_content_parts,
            requirements=self.session.requirements,
            **brief_kw,
        )

    def _needs_gap_fill(
        self,
        parts: List[ExtractedContent],
        synthesized: Dict[str, Any],
    ) -> bool:
        """Decide whether a section needs a gap-fill re-search round.

        Signals (any one triggers a bounded gap-fill round):
        - too few high-importance sources for the research purpose
        - the synthesis reports concrete unanswered points
          (information_gaps — real gaps, not a hardcoded empty list)
        - low synthesis confidence
        Note: this is an EVIDENCE-level check during collection; length or
        prose depth never triggers a search here (the finalization loop
        separates RESEARCH from REWRITE_FROM_EVIDENCE).
        """
        high_importance = [
            p for p in parts
            if (p.importance_score or p.relevance_score) >= self.importance_threshold
        ]
        if len(high_importance) < self.min_high_importance_sources:
            return True
        if synthesized.get("information_gaps"):
            return True
        if synthesized.get("confidence_level") == "low":
            return True
        return False

    def _score_importance(
        self,
        section: TableOfContentsItem,
        parts: List[ExtractedContent],
    ) -> None:
        """
        Score each collected part's importance to the research purpose.

        One LLM call rates all parts (0-1) against the overall research
        purpose (query + requirements). Scores are stored on the parts and
        propagated to the matching evidence in the evidence locker. On
        failure, relevance_score is used as the importance.
        """
        if not parts:
            return

        items_text = "\n".join(
            f"{i}. [{p.source_title[:60]}] {p.processed_content[:300]}"
            for i, p in enumerate(parts, 1)
        )

        if self.language == "ja":
            prompt = f"""あなたは調査プロジェクトの編集責任者です。収集した各情報が、調査目的にとってどれだけ重要かを採点してください。

【調査目的】{self.session.query}
【調査要件】{self.session.requirements or "特になし"}
【対象セクション】{section.section}. {section.title}

【収集した情報】
{items_text}

各情報に 0.0〜1.0 の重要度を付けてください。
- 0.8以上: 調査目的の核心に直接答える情報（具体的な数値・事実・一次情報）
- 0.5〜0.7: 調査目的の理解に役立つ背景・補足情報
- 0.4以下: 周辺的・重複的・一般論のみの情報

JSONで出力:
{{"scores": [{{"index": 1, "importance": 0.9}}, {{"index": 2, "importance": 0.4}}]}}

JSONのみを出力:"""
        else:
            prompt = f"""You are the research project's editor. Score how important each collected item is to the research purpose.

Research purpose: {self.session.query}
Requirements: {self.session.requirements or "None"}
Target section: {section.section}. {section.title}

Collected items:
{items_text}

Rate each item 0.0-1.0:
- >= 0.8: directly answers the core of the research purpose (concrete numbers, facts, primary information)
- 0.5-0.7: background/supporting information
- <= 0.4: peripheral, duplicated, or generic-only information

Output JSON:
{{"scores": [{{"index": 1, "importance": 0.9}}, {{"index": 2, "importance": 0.4}}]}}

Output JSON only:"""

        scores: Dict[int, float] = {}
        try:
            with llm_stage("scoring"):
                response = self.evaluation_llm.generate(prompt)
            data = extract_json_from_response(response.content)
            for entry in data.get("scores", []):
                try:
                    idx = int(entry.get("index", 0))
                    score = float(entry.get("importance", 0.0))
                except (TypeError, ValueError):
                    continue
                if 1 <= idx <= len(parts):
                    scores[idx] = min(max(score, 0.0), 1.0)
        except Exception as e:
            print(f"[WARNING] Importance scoring failed: {e}")

        for i, part in enumerate(parts, 1):
            part.importance_score = scores.get(i, part.relevance_score)
            if (part.metadata or {}).get("source") == "url" and part.importance_score < 0.4:
                pass        # the editor found the named page peripheral: keep that
            elif (part.metadata or {}).get("source") == "url":
                part.importance_score = max(part.importance_score, self.URL_SOURCE_MIN_IMPORTANCE)
            elif (part.metadata or {}).get("source") == "external":
                # an external research report is secondary information:
                # it never outranks a primary page
                part.importance_score = min(part.importance_score, self.EXTERNAL_MAX_IMPORTANCE)
            if self.evidence_locker:
                self.evidence_locker.update_importance_by_url(
                    url=part.source_url,
                    score=part.importance_score,
                    section=section.section,
                )

    def _collect_additional_parts(
        self,
        section: TableOfContentsItem,
        queries: List[str],
        exclude_urls: set = None,
    ) -> List[ExtractedContent]:
        """
        Collect additional sources for gap-fill using the active source mode.

        Local mode re-queries the document store with the new queries; web
        and hybrid modes use the active crawl mode (crawler visited-sets
        reset per call, so previously visited sites are re-crawled when the
        new queries lead back to them). Hybrid also re-queries local
        documents.
        """
        parts: List[ExtractedContent] = []

        # Local retrieval with the NEW queries (local / hybrid / 指定 URL / references)
        if self.source_mode.uses_local_store or not self.local_store.is_empty():
            parts.extend(self._collect_local_parts(
                section, [], queries_override=queries,
            ))
            if not self.source_mode.uses_web_search:
                return parts

        crawler = self.ai_crawler or self.fast_crawler
        if crawler:
            try:
                crawl_result = crawler.crawl_and_evaluate(
                    queries=queries,
                    section_context=f"{section.section}. {section.title}: {section.description}",
                    research_topic=self.session.query,
                    max_pages_per_query=self.max_pages_per_query,
                    min_relevance_score=0.2,
                )
            except Exception as e:
                print(f"[GapFill] Crawl failed: {e}")
                return parts

            for page in crawl_result.pages:
                parts.append(ExtractedContent(
                    source_url=page.url,
                    source_title=page.title,
                    raw_content=page.content,
                    processed_content=page.processed_content or page.content[:2000],
                    key_points=page.key_points,
                    relevance_score=page.relevance_score,
                    extraction_notes="gap_fill",
                    metadata=dict(page.metadata),
                ))
                self.evidence_locker.add_evidence(
                    url=page.url,
                    title=page.title,
                    content_excerpt=(page.processed_content or "")[:500] or page.snippet,
                    extracted_text=page.content,
                    evidence_type=EvidenceType.WEB_PAGE,
                    search_query=page.metadata.get("query", "gap_fill"),
                    section_reference=section.section,
                    relevance_score=page.relevance_score,
                    metadata=dict(page.metadata),
                )
            return parts

        # Standard gap-fill shares the same bounded fetch/extraction path.
        from ..utils.concurrency import ContextThreadPoolExecutor as ThreadPoolExecutor
        from ..utils.concurrency import effective_workers
        from .cache import canonical_url, content_hash
        candidates = {}
        for query in queries[:2]:
            try:
                self._check_cancel()
                results = self.search.search(query, max_results=self.max_pages_per_query)
                for result in results[:self.max_pages_per_query]:
                    key = self._normalize_url(result.url)
                    if exclude_urls and key in exclude_urls:
                        continue                 # already cited by this section
                    if key not in candidates:
                        candidates[key] = (result, [])
                    candidates[key][1].append(query)
            except Exception as exc:
                print(f'[GapFill] Search failed for {query}: {exc}')
        if candidates:
            workers = effective_workers(self.parallel_max_workers, 4, len(candidates))
            seen = {content_hash(p.raw_content or p.processed_content) for p in parts}
            def fetch(item):
                result, source_queries = item
                return self._fetch_section_result(result, section, source_queries)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for collected in executor.map(fetch, candidates.values()):
                    for extracted, evidence in collected:
                        self.evidence_locker.add_evidence(**evidence)
                        digest = content_hash(extracted.raw_content or extracted.processed_content)
                        if digest not in seen:
                            seen.add(digest)
                            parts.append(extracted)
        return parts

    def _create_fallback_content(
        self,
        section: TableOfContentsItem,
        parts: List[ExtractedContent],
    ) -> str:
        """Create fallback content from raw extracted parts."""
        if not parts:
            return self._create_placeholder_content(section)

        content_pieces = []
        for i, part in enumerate(parts[:5], 1):
            if part.processed_content:
                content_pieces.append(f"{part.processed_content[:500]}")

        if content_pieces:
            combined = "\n\n".join(content_pieces)
            if self.language == "ja":
                return f"【{section.title}】\n\n{combined}"
            return f"**{section.title}**\n\n{combined}"

        return self._create_placeholder_content(section)

    def _create_placeholder_content(self, section: TableOfContentsItem) -> str:
        """Create placeholder content for sections with no data."""
        if self.language == "ja":
            return f"このセクション「{section.title}」の情報を自動的に収集できませんでした。追加のリサーチが必要です。"
        return f"Information for section '{section.title}' could not be gathered automatically. Additional research is needed."

    def _check_report_coherence(self) -> None:
        """
        Check the logical coherence of the entire report.
        Uses LLM to verify sections flow naturally.
        """
        if not self.session or not self.session.section_contents:
            print("[WARNING] No content to check for coherence")
            return

        print(f"[DEBUG] Checking report coherence...")

        # Prepare content summary for coherence check
        sections_text = []
        for section_id, content in self.session.section_contents.items():
            if section_id.startswith("_"):
                continue
            title = content.get("title", section_id)
            text = content.get("content", "")[:500]
            sections_text.append(f"Section {section_id}: {title}\n{text}...")

        if not sections_text:
            print("[WARNING] No sections to check")
            return

        coherence_prompt = f"""Review the following report sections and identify any logical inconsistencies or gaps:

{chr(10).join(sections_text)}

Return JSON:
{{
    "is_coherent": true/false,
    "issues": ["issue1", "issue2"],
    "suggestions": ["suggestion1", "suggestion2"]
}}"""

        try:
            response = self.evaluation_llm.generate(coherence_prompt)
            result = extract_json_from_response(response.content)
            self.session.section_contents["_coherence_check"] = result
            print(f"[DEBUG] Coherence check: {result.get('is_coherent', 'unknown')}")
            if result.get("issues"):
                print(f"[DEBUG] Issues found: {result['issues']}")
        except Exception as e:
            print(f"[WARNING] Coherence check failed: {e}")
            ResearchWarnings.get_instance().add(
                ResearchWarnings.HIGH,
                "Researcher",
                f"Cross-section coherence check failed entirely. "
                f"Logical inconsistencies may exist between sections. Error: {e}",
            )

    def _conduct_extended_research(
        self,
        section: TableOfContentsItem,
        initial_results: List[SearchResult],
        section_content_parts: List[ExtractedContent],
    ) -> Dict[str, Any]:
        """
        Conduct extended research by crawling sites from initial search results.

        Args:
            section: Current section being researched
            initial_results: Initial search results with URLs to crawl
            section_content_parts: Existing content parts to add to

        Returns:
            Dictionary with crawl results and suggested queries
        """
        if not self.site_crawler:
            return {"crawl_results": [], "suggested_queries": []}

        # a note inside the current section (-1 would read as an error)
        self._report_progress(
            f"Extended mode: Crawling sites for {section.section}",
            self._section_slice[0]
        )

        # Extract keywords from section
        keywords = extract_keywords_from_topic(
            f"{section.title} {section.description}"
        )

        # Get existing content summary
        existing_content = "\n".join(
            ec.processed_content[:500] for ec in section_content_parts
        )

        # Get seed URLs from initial results
        seed_urls = [r.url for r in initial_results[:5]]

        # Crawl sites
        crawl_results = self.site_crawler.crawl_multiple_sites(
            seed_urls=seed_urls,
            research_topic=f"{section.title}",
            keywords=keywords,
            section_context=f"{section.section}. {section.title}",
            existing_content=existing_content,
            max_sites=self.crawl_max_sites,
        )

        all_suggested_queries = []

        # Process crawl results
        for crawl_result in crawl_results:
            self._report_progress(
                f"Found {crawl_result.pages_relevant} relevant pages at {crawl_result.root_domain}",
                -1
            )

            # Add discovered topics to suggested queries
            all_suggested_queries.extend(crawl_result.suggested_queries)

            # Extract content from relevant crawled pages
            for crawled_page in crawl_result.crawled_pages:
                if crawled_page.relevance_score >= 0.3:
                    # Create ExtractedContent from crawled page
                    self._check_cancel()
                    extracted = self.content_extractor.extract_relevant_content(
                        raw_content=crawled_page.content,
                        source_url=crawled_page.url,
                        source_title=crawled_page.title,
                        section_context=f"{section.section}. {section.title}",
                        research_query=f"{section.title} (crawled)",
                    )

                    if extracted.relevance_score >= 0.3:
                        section_content_parts.append(extracted)

                        # Add to evidence locker
                        self.evidence_locker.add_evidence(
                            url=crawled_page.url,
                            title=crawled_page.title,
                            content_excerpt=extracted.processed_content[:500],
                            extracted_text=crawled_page.content,
                            evidence_type=EvidenceType.WEB_PAGE,
                            search_query=f"crawled from {crawl_result.root_domain}",
                            section_reference=section.section,
                            relevance_score=extracted.relevance_score,
                        )

        return {
            "crawl_results": crawl_results,
            "suggested_queries": list(set(all_suggested_queries))[:5],
        }

    def _synthesize_findings(self) -> None:
        """Synthesize all findings into cohesive content."""
        if not self.session:
            return
        self.current_activity = {"phase": "summary"}

        # Create overall summary
        sections_summary = []
        for section_num, content in self.session.section_contents.items():
            sections_summary.append(
                f"Section {section_num}: {content.get('title', '')}\n"
                f"Summary: {content.get('summary', '')[:200]}"
            )

        # figure first: the summary call also picks the key numbers and
        # the key figure BY ID (the program writes values and sources).
        # Without candidates the three pieces are empty and the prompt is
        # exactly the one before.
        key_numbers, key_figures = self._summary_candidates()
        key_block, key_rule, key_json = self._summary_key_prompt(key_numbers, key_figures)
        # a figure-first run always stores key_numbers / key_figure_id
        # (empty when there was nothing to choose from)
        keyed = self.figure_first is not None or self.claims_ledger is not None

        if self.language == "ja":
            summary_prompt = f"""【調査テーマ】{self.session.query}
【調査要件】{self.session.requirements}

【各セクションの要約】
{chr(10).join(sections_summary)}
{key_block}
上記をもとに、報告書の冒頭に置くエグゼクティブサマリーを作成してください。

要件:
- executive_summary は600〜900字程度。常体（である調）の自然な日本語で、翻訳調を避け、段落として流れるように書く（箇条書きにしない）。文末表現が単調に繰り返されないよう変化をつける。
- 全セクションを横断する主要な発見 → 結論 → 今後の調査課題、の順で論じる。
- key_findings は本文と重複してよいが、各項目は体言止めか短文で簡潔に。
{key_rule}
JSONで出力:
{{"executive_summary": "...", "key_findings": ["..."], "recommendations": ["..."], "overall_confidence": "high/medium/low"{key_json}}}

JSONのみを出力:"""
        else:
            summary_prompt = f"""Research Topic: {self.session.query}

Section Summaries:
{chr(10).join(sections_summary)}
{key_block}
Requirements: {self.session.requirements}

Write in {self.language}.

Create an executive summary of the research findings (300-500 words).
Include:
1. Key findings across all sections
2. Main conclusions
3. Recommendations for further research
4. Confidence level assessment
{key_rule}
Return as JSON:
{{"executive_summary": "...", "key_findings": [...], "recommendations": [...], "overall_confidence": "high/medium/low"{key_json}}}"""

        with llm_stage("summary"):
            response = self.writing_llm.generate(summary_prompt)

        try:
            synthesis = extract_json_from_response(response.content)
            self.session.section_contents["_executive_summary"] = synthesis
            if keyed:
                self._resolve_summary_keys(synthesis, key_numbers, key_figures)
        except (json.JSONDecodeError, ValueError) as _sum_err:
            ResearchWarnings.get_instance().add(
                ResearchWarnings.HIGH,
                "Researcher",
                f"Executive summary generation failed (JSON parse error). "
                f"Summary, key_findings, and recommendations are empty placeholders. "
                f"Error: {_sum_err}",
            )
            self.session.section_contents["_executive_summary"] = {
                "executive_summary": "Summary generation failed",
                "key_findings": [],
                "recommendations": [],
                "overall_confidence": "low",
            }
            if keyed:
                self._resolve_summary_keys(
                    self.session.section_contents["_executive_summary"],
                    key_numbers, key_figures)

    # how many key numbers the summary shows, and how many are offered
    SUMMARY_KEY_NUMBERS_MIN = 3
    SUMMARY_KEY_NUMBERS_MAX = 5
    SUMMARY_KEY_NUMBER_CANDIDATES = 8

    def _summary_candidates(self):
        """(key number candidates, figure candidates) of a figure-first
        run: up to 8 numbers of the claims ledger, most important first,
        and the figures the coordinator chose, each with an id. Both
        empty without a coordinator and a ledger."""
        if self.figure_first is None and self.claims_ledger is None:
            return [], []
        inputs: Dict[str, Any] = {}
        if self.figure_first is not None and not self.figure_first_error:
            try:
                inputs = dict(self.figure_first.summary_inputs() or {})
            except Exception as e:
                print(f"[FigureFirst] summary inputs unavailable: {e}")
        numbers: List[Dict[str, Any]] = []
        if self.claims_ledger is not None:
            try:
                numbers = list(self.claims_ledger.key_numbers(
                    self.SUMMARY_KEY_NUMBER_CANDIDATES))
            except Exception as e:
                print(f"[FigureFirst] key numbers unavailable: {e}")
        if not numbers:
            # a coordinator may offer its own list (same fields)
            numbers = [dict(n) for n in inputs.get("key_numbers") or []
                       if isinstance(n, dict)][:self.SUMMARY_KEY_NUMBER_CANDIDATES]
        numbers = [n for n in numbers if n.get("id")]
        figures = [dict(f) for f in inputs.get("figures") or []
                   if isinstance(f, dict) and f.get("id")]
        return numbers, figures

    def _summary_key_prompt(self, numbers, figures):
        """(candidate block, rule line, JSON keys) added to the summary
        prompt; three empty strings when there is nothing to choose."""
        if not numbers and not figures:
            return "", "", ""
        ja = self.language == "ja"
        lines: List[str] = []
        if numbers:
            lines.append("【主要な数値の候補】" if ja else "Key number candidates:")
            for n in numbers:
                shown = n.get("text") or " ".join(
                    str(x) for x in (n.get("label"), n.get("value"), n.get("unit")) if x not in (None, ""))
                source = n.get("source") or n.get("source_url") or ""
                tail = (f"（出典: {source}）" if ja else f" (source: {source})") if source else ""
                lines.append(f"- {n['id']}: {shown}{tail}")
        if figures:
            lines.append("【図の候補】" if ja else "Figure candidates:")
            for f in figures:
                number = f.get("number")
                head = (f"図{number} " if number else "")
                title = str(f.get("title") or f.get("shows") or "")
                lines.append(f"- {f['id']}: {head}{title}".rstrip())
        block = "\n" + "\n".join(lines) + "\n"
        lo, hi = self.SUMMARY_KEY_NUMBERS_MIN, self.SUMMARY_KEY_NUMBERS_MAX
        rules, keys = [], ""
        if numbers:
            rules.append(
                f"- key_number_ids には、上の数値の候補から要約の要点となるものを{lo}〜{hi}個、IDで選ぶ"
                f"（値や出典は書き写さない。候補にないIDは書かない）。" if ja else
                f"5. key_number_ids: choose {lo}-{hi} of the key number candidates above BY ID "
                f"(do not copy values or sources; no id that is not listed).")
            keys += ', "key_number_ids": ["..."]'
        if figures:
            rules.append(
                "- key_figure_id には、上の図の候補から要約に最もふさわしい図を1つ、IDで選ぶ"
                "（候補にないIDは書かない）。" if ja else
                "6. key_figure_id: choose the ONE figure candidate above that fits the summary "
                "best, BY ID (no id that is not listed).")
            keys += ', "key_figure_id": "..."'
        return block, "\n".join(rules) + "\n", keys

    def _resolve_summary_keys(self, synthesis, numbers, figures) -> None:
        """Turn the reply's ids into the stored result: ``key_numbers``
        (value, unit, label, source — written by the program) and
        ``key_figure_id``. Unknown ids are dropped; too few numbers are
        filled up by importance (the candidates' order)."""
        if not isinstance(synthesis, dict):
            return
        by_id = {str(n["id"]): n for n in numbers}
        picked: List[str] = []
        raw = synthesis.pop("key_number_ids", None)
        for cid in (raw if isinstance(raw, list) else []):
            cid = str(cid).strip()
            if cid in by_id and cid not in picked:
                picked.append(cid)
        picked = picked[:self.SUMMARY_KEY_NUMBERS_MAX]
        for n in numbers:
            if len(picked) >= min(self.SUMMARY_KEY_NUMBERS_MIN, len(by_id)):
                break
            if str(n["id"]) not in picked:
                picked.append(str(n["id"]))
        synthesis["key_numbers"] = [{
            "id": cid,
            "label": by_id[cid].get("label", ""),
            "value": by_id[cid].get("value"),
            "unit": by_id[cid].get("unit", ""),
            "source": by_id[cid].get("source", ""),
            "source_url": by_id[cid].get("source_url", ""),
            "text": by_id[cid].get("text", ""),
        } for cid in picked]
        figure_ids = [str(f["id"]) for f in figures]
        chosen = str(synthesis.get("key_figure_id") or "").strip()
        if chosen not in figure_ids:
            # no (valid) choice: the best-scored figure, else the first
            ranked = sorted(figures, key=lambda f: -float(f.get("score") or 0.0))
            chosen = str(ranked[0]["id"]) if ranked else ""
        synthesis["key_figure_id"] = chosen or None

    def get_session(self) -> Optional[ResearchSession]:
        """Get current research session."""
        return self.session

    def get_evidence_locker(self) -> Optional[EvidenceLocker]:
        """Get evidence locker."""
        return self.evidence_locker

    def resume_research(
        self,
        session_path: Path,
        additional_iterations: int = 2,
    ) -> ResearchSession:
        """
        Resume a previous research session.

        Args:
            session_path: Path to saved session file
            additional_iterations: Additional iterations to run

        Returns:
            Updated ResearchSession
        """
        self.session = ResearchSession.load(session_path)
        # a revised session carries its lineage (parent, revision plan,
        # feedback); the checkpoint writes this run's config, so keep those
        # ("figure_parent": a figure-first revision's parent plan, adopted
        # again when the revision itself is resumed)
        for key in ("parent_session_id", "revision_mode", "revision", "feedback", "revised_at",
                    "external_reports", "figure_parent"):
            if key in (self.session.run_config or {}) and key not in self.run_config:
                self.run_config[key] = self.session.run_config[key]

        # Load evidence if available
        evidence_path = self.output_dir / "evidence" / f"evidence_{self.session.session_id}.json"
        if evidence_path.exists():
            self.evidence_locker = EvidenceLocker.load_from_json(evidence_path)
        else:
            self.evidence_locker = EvidenceLocker(
                research_id=self.session.session_id,
                output_dir=self.output_dir / "evidence",
            )

        if self.scale is not None and self.session.research_plan is not None \
                and self.session.state == ResearchState.COMPLETED:
            # report scale: nothing is researched again — every chapter is
            # listed as kept (with its size, never as thin on evidence)
            from ..report.finalization import count_body_chars
            flat = self.session.research_plan.table_of_contents.get_flat_sections()
            self.scale.plan_sections([(s.section, s.title) for s in flat])
            for s in flat:
                kept = self.session.section_contents.get(s.section) or {}
                self.scale.mark_reused(
                    s.section, count_body_chars(kept.get("content", "") or ""))

        # Continue research: COMPLETED sections are reused verbatim, only
        # the unfinished ones are processed, and the resumed result is
        # persisted with the same atomic checkpoint as a fresh run
        if self.session.state != ResearchState.COMPLETED:
            sections = []
            if self.session.research_plan is not None:
                sections = self.session.research_plan.table_of_contents \
                    .get_flat_sections()
            self._resume_skip = {
                s.section for s in sections
                if self.session.is_section_done(s.section)}
            self.resume_plan = {
                "reused": sorted(self._resume_skip),
                "to_process": [s.section for s in sections
                               if s.section not in self._resume_skip],
            }
            print(f"[Resume] reusing {len(self.resume_plan['reused'])} "
                  f"completed section(s), processing "
                  f"{len(self.resume_plan['to_process'])}")
            self.min_iterations = additional_iterations
            self.session.state = ResearchState.RESEARCHING
            self.session.error_message = None
            try:
                # 指定 URL pages and reference research are documents for
                # the sections still to be researched (feedback revision)
                for doc in self._extra_source_documents():
                    self.local_store.add_document(
                        title=doc.get("title", ""), content=doc.get("content", ""),
                        path=str(doc.get("path", "")), metadata=doc.get("metadata", {}))
                # 芋づる式: a finished pre-pass is reloaded from its folder
                # (no network / LLM), an unfinished one runs again; a
                # feedback revision (a session with a parent) never runs it
                if self._imozuru_enabled() and self.session.research_plan is not None \
                        and "parent_session_id" not in (self.session.run_config or {}):
                    self._run_imozuru(
                        resume=True, allow_run=bool(self.resume_plan["to_process"]))
                self._conduct_research_loop()
                self._synthesize_findings()
                self.session.state = ResearchState.COMPLETED
                self.session.completed_at = datetime.now().isoformat()
                self._checkpoint("completed", "resumed research finished")
            except RunCancelled:
                self.session.state = ResearchState.CANCELLED
                self._checkpoint("cancelled", "cancelled during resume")
                raise
            except Exception as e:
                self.session.state = ResearchState.ERROR
                self.session.error_message = str(e)
                self._checkpoint("error", str(e)[:200])
                raise
            finally:
                self._resume_skip = set()
        else:
            # the research loop had finished before the run died: every
            # section is reused verbatim (the breakdown says so instead
            # of showing 0 reused / 0 processed)
            sections = []
            if self.session.research_plan is not None:
                sections = self.session.research_plan.table_of_contents \
                    .get_flat_sections()
            self.resume_plan = {
                "reused": [s.section for s in sections],
                "to_process": [],
            }
            # 芋づる式: only its summary is restored (nothing to research)
            if self._imozuru_enabled() \
                    and "parent_session_id" not in (self.session.run_config or {}):
                self._run_imozuru(resume=True, allow_run=False)

        return self.session

    # ------------------------------------------------------------------
    # checkpoints / dedup / disk-cache helpers
    # ------------------------------------------------------------------

    def _checkpoint(self, stage: str, reason: str = "") -> Dict[str, str]:
        """Persist session + evidence ATOMICALLY and record what was saved.

        Returns the artifacts that were ACTUALLY written (the UI shows
        "saved" only for these). Never raises — a failed save is reported
        as a warning, and the run's own outcome is unaffected.
        """
        with self._checkpoint_lock:
            return self._checkpoint_locked(stage, reason)

    def _checkpoint_locked(self, stage: str, reason: str = "") -> Dict[str, str]:
        saved: Dict[str, str] = {}
        if self.session is None:
            return saved
        self.session.stage = stage
        if self.scale is not None:
            # report scale: the time used so far — a resumed run continues
            # this clock instead of getting a fresh time budget
            self.run_config["scale_elapsed_minutes"] = round(
                self.scale.elapsed_minutes(), 2)
        self.session.run_config = dict(self.run_config)
        self.session.checkpoints.append({
            "stage": stage,
            "reason": reason,
            "at": datetime.now().isoformat(),
            "completed_sections": list(self.session.completed_sections),
        })
        if self.evidence_locker is not None:
            try:
                ev_path = self.evidence_locker.export_to_json()
                if Path(ev_path).exists():
                    saved["evidence_json"] = str(ev_path)
            except Exception as e:
                print(f"[Checkpoint] evidence export failed: {e}")
        session_path = self.output_dir / f"session_{self.session.session_id}.json"
        saved["session"] = str(session_path)
        self.session.saved_artifacts = dict(saved)
        try:
            self.session.save(session_path)
        except Exception as e:
            print(f"[Checkpoint] session save failed: {e}")
            saved.pop("session", None)
            self.session.saved_artifacts = dict(saved)
        return saved

    @staticmethod
    def _normalize_url(url: str) -> str:
        """Canonical form for duplicate detection (scheme/host case,
        trailing slash, fragment, tracking parameters, query order)."""
        from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
        if not url:
            return ""
        try:
            parts = urlsplit(url.strip())
        except Exception:
            return url.strip().lower()
        query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                 if not k.lower().startswith(("utm_", "fbclid", "gclid"))]
        path = parts.path.rstrip("/") or "/"
        return urlunsplit((parts.scheme.lower() or "https",
                           parts.netloc.lower(), path,
                           urlencode(sorted(query)), ""))

    def _independent_source_count(self, parts: List[ExtractedContent]) -> int:
        """Distinct sources by normalized URL (duplicates never inflate)."""
        return len({self._normalize_url(p.source_url) for p in parts
                    if getattr(p, "source_url", "")})

    @property
    def page_reuse_hits(self) -> int:
        """Pages served from the in-run cache instead of refetched."""
        cache = getattr(self.search, "_page_cache", None)
        return int(getattr(cache, "hits", 0) or 0)

    def _freshness_demanded(self) -> bool:
        """True when the topic/requirements ask for up-to-date information
        (recency markers) or the user chose to refresh fetched pages."""
        if self.refresh_fetched:
            return True
        try:
            from ..report.finalization_runner import _FRESHNESS_MARKERS
            text = f"{getattr(self.session, 'query', '')} " \
                   f"{getattr(self.session, 'requirements', '')}"
            return bool(_FRESHNESS_MARKERS.search(text))
        except Exception:
            return False

    def _fetch_page_cached(self, url: str):
        """Fetch a page through the run cache (CachedSearchClient: one
        fetch per URL per run) and, when a disk cache is attached, reuse
        pages fetched by EARLIER runs too — unless the topic demands fresh
        information."""
        key = self._normalize_url(url)
        memo = self.__dict__.setdefault("_page_memo", {})
        if key in memo:
            return memo[key]
        if self.fetch_cache is not None:
            entry = self.fetch_cache.get_page(
                key, refresh=self._freshness_demanded())
            if entry is not None:
                from types import SimpleNamespace
                print(f"[Cache] reusing page from disk cache: {url[:60]}")
                page = SimpleNamespace(
                    url=url, title=entry.get("title", ""),
                    text_content=entry.get("text", ""), html_content="",
                    images=[], links=[],
                    metadata={"cached": True,
                              "fetched_at": entry.get("fetched_at")})
                memo[key] = page
                return page
        page = self.search.get_page_content(url)
        memo[key] = page
        if self.fetch_cache is not None:
            try:
                meta = getattr(page, "metadata", {}) or {}
                if getattr(page, "text_content", "") and not meta.get("error"):
                    self.fetch_cache.put_page(
                        key, page.text_content,
                        title=getattr(page, "title", "") or "",
                        etag=str(meta.get("etag", "") or ""),
                        last_modified=str(meta.get("last_modified", "") or ""))
            except Exception:
                pass
        return page

    def _extract_cached(self, raw_content: str, source_url: str,
                        source_title: str, section_context: str,
                        research_query: str) -> ExtractedContent:
        """LLM extraction with a content-addressed DISK cache: identical
        (content, section, query, model, prompt version, chunk cap, reply
        cap) never costs a second LLM call, even across runs."""
        cache = self.fetch_cache
        key = None
        if cache is not None:
            from .fetch_cache import EXTRACTION_PROMPT_VERSION
            extractor = self.content_extractor
            # the model that extracts (the evaluation LLM; the writing one
            # when there is no separate evaluation model)
            model = str(getattr(getattr(extractor, "eval_llm", None), "model", "")
                        or getattr(self.writing_llm, "model", "") or "")
            # chunk cap / chunk size / reply cap change the result: own key
            # where they bind for this page (defaults keep the key older
            # versions wrote)
            key_chunks, key_window = extractor.cache_shape(raw_content)
            key = cache.extraction_key(
                raw_content, section_context, research_query, model,
                EXTRACTION_PROMPT_VERSION,
                max_chunks=key_chunks,
                max_tokens=extractor.extraction_max_tokens,
                window=key_window)
            hit = cache.get_extraction(key)
            if hit and isinstance(hit.get("extracted"), dict):
                d = hit["extracted"]
                try:
                    return ExtractedContent(
                        source_url=source_url, source_title=source_title,
                        raw_content=raw_content,
                        processed_content=d.get("processed_content", ""),
                        key_points=list(d.get("key_points", [])),
                        quotes=list(d.get("quotes", [])),
                        relevance_score=float(d.get("relevance_score", 0.0)),
                        extraction_notes=(d.get("extraction_notes", "")
                                          + " [cache]").strip(),
                        metadata=dict(d.get("metadata", {}) or {}))
                except Exception:
                    pass
        extracted = self.content_extractor.extract_relevant_content(
            raw_content=raw_content, source_url=source_url,
            source_title=source_title, section_context=section_context,
            research_query=research_query)
        if cache is not None and key is not None and \
                extracted.metadata.get("extraction_complete", True):
            try:
                cache.put_extraction(key, {
                    "processed_content": extracted.processed_content,
                    "key_points": list(extracted.key_points),
                    "quotes": list(extracted.quotes),
                    "relevance_score": extracted.relevance_score,
                    "extraction_notes": extracted.extraction_notes,
                    "metadata": {k: v for k, v in extracted.metadata.items()
                                 if isinstance(v, (str, int, float, bool, list, dict))},
                })
            except Exception:
                pass
        return extracted

    def expand_section_content(
        self,
        section_ids: List[str],
        additional_iterations: int = 2,
        focus_on_gaps: bool = True,
    ) -> Dict[str, Any]:
        """
        Expand content for specific sections by running additional research.

        This is used when content is shorter than the target page/character count.
        Runs additional research iterations focused on expanding the specified sections.

        Args:
            section_ids: List of section IDs to expand
            additional_iterations: Number of additional iterations per section
            focus_on_gaps: Whether to focus on previously identified gaps

        Returns:
            Dictionary with expansion results
        """
        if not self.session or not self.session.research_plan:
            raise ValueError("Research session not initialized")

        self._report_progress(
            f"Expanding content for {len(section_ids)} sections...",
            0
        )

        expansion_results = {
            "sections_expanded": [],
            "characters_added": 0,
            "new_sources": 0,
        }

        toc = self.session.research_plan.table_of_contents
        sections_map = {s.section: s for s in toc.get_flat_sections()}

        for idx, section_id in enumerate(section_ids):
            section = sections_map.get(section_id)
            if not section:
                continue

            progress = ((idx + 1) / len(section_ids)) * 100
            self._report_progress(
                f"Expanding section {section_id}: {section.title}",
                progress * 0.8  # Leave 20% for synthesis
            )

            # Get existing content and gaps
            existing_content = self.session.section_contents.get(section_id, {})
            existing_text = existing_content.get("content", "")
            original_length = len(existing_text)
            gaps = existing_content.get("gaps", [])
            # sources already cited by this section (normalized), grown as
            # expansion queries return new ones — a page is fetched and
            # extracted at most once per section across all iterations
            expansion_seen_urls = {self._normalize_url(u)
                                   for u in existing_content.get("sources", []) if u}

            # Collect new content parts
            new_content_parts: List[ExtractedContent] = []

            # Run additional iterations
            for iteration in range(additional_iterations):
                iter_record = ResearchIteration(
                    iteration_number=len(self.session.iterations) + 1,
                    section=section_id,
                )

                # Generate queries focusing on gaps or expanding content
                if focus_on_gaps and gaps:
                    queries = self.query_generator.generate_follow_up_queries(
                        section, existing_text, gaps,
                        research_topic=self.session.query,
                    )
                    iter_record.gaps_identified = gaps
                else:
                    # Generate deeper queries for the section
                    queries = self._generate_expansion_queries(
                        section, existing_text
                    )

                iter_record.queries_executed = queries

                # Execute searches
                for query in queries[:self.max_queries_per_iteration]:
                    try:
                        # Use multilingual search if enabled
                        if self.multilingual_searcher:
                            ml_results, _ = self.multilingual_searcher.search_parallel(query)
                            results = [
                                SearchResult(
                                    title=mr.title,
                                    url=mr.url,
                                    snippet=mr.snippet,
                                    metadata={
                                        "source_language": mr.source_language,
                                        "region": mr.region,
                                        "is_translated": mr.is_translated,
                                    },
                                )
                                for mr in ml_results
                            ]
                        else:
                            self._check_cancel()
                            results = self.search.search(query)
                        iter_record.sources_found += len(results)

                        for result in results[:self.max_pages_per_query]:
                            try:
                                # Skip if we already have this source (normalized:
                                # utm_* / trailing slash / case variants count once)
                                norm_url = self._normalize_url(result.url)
                                if norm_url in expansion_seen_urls:
                                    continue
                                expansion_seen_urls.add(norm_url)

                                # Apply content filter
                                if self.content_filter:
                                    url_filter_result = self.content_filter.filter_url(result.url)
                                    if not url_filter_result.should_include:
                                        continue

                                self._check_cancel()
                                page = self._fetch_page_cached(result.url)

                                # Apply content filter to page content
                                if self.content_filter:
                                    content_filter_result = self.content_filter.filter_content(
                                        url=result.url,
                                        title=result.title,
                                        content=page.text_content,
                                    )
                                    if not content_filter_result.should_include:
                                        continue

                                # Extraction selects a bounded set of spans across the full source.
                                raw_content = page.text_content

                                self._check_cancel()
                                extracted = self.content_extractor.extract_relevant_content(
                                    raw_content=raw_content,
                                    source_url=result.url,
                                    source_title=result.title,
                                    section_context=f"{section.section}. {section.title}",
                                    research_query=query,
                                )

                                if extracted.relevance_score >= 0.3:
                                    new_content_parts.append(extracted)
                                    iter_record.content_extracted += 1

                                    self.evidence_locker.add_evidence(
                                        url=result.url,
                                        title=result.title,
                                        content_excerpt=extracted.processed_content[:500],
                                        extracted_text=raw_content,
                                        evidence_type=EvidenceType.WEB_PAGE,
                                        search_query=query,
                                        section_reference=section_id,
                                        relevance_score=extracted.relevance_score,
                                    )

                                    expansion_results["new_sources"] += 1

                            except Exception as e:
                                print(f"Content extraction error: {e}")
                                continue

                        time.sleep(0.5)

                    except Exception as e:
                        print(f"Search error: {e}")
                        continue

                iter_record.completed_at = datetime.now().isoformat()
                self.session.iterations.append(iter_record)

            # Merge new content with existing
            if new_content_parts:
                merged = self._merge_expanded_content(
                    section=section,
                    existing_content=existing_content,
                    new_parts=new_content_parts,
                )

                self.session.section_contents[section_id] = merged
                characters_added = len(merged.get("content", "")) - original_length
                expansion_results["characters_added"] += max(0, characters_added)
                expansion_results["sections_expanded"].append(section_id)

        # Re-synthesize findings with new content
        self._report_progress("Re-synthesizing with expanded content...", 90)
        self._synthesize_findings()

        self._report_progress("Content expansion complete", 100)

        return expansion_results

    def _generate_expansion_queries(
        self,
        section: TableOfContentsItem,
        existing_content: str,
    ) -> List[str]:
        """
        Generate queries to expand section content with more depth.

        Args:
            section: Section to expand
            existing_content: Existing content

        Returns:
            List of expansion queries
        """
        research_topic = self.session.query

        topic_anchor = ""
        if research_topic:
            topic_anchor = f"""
Original Research Topic: {research_topic}
IMPORTANT: All queries must stay within the context of this research topic. Do not generate generic queries."""

        prompt = f"""Based on this section and its existing content, generate search queries to find additional detailed information.
{topic_anchor}
Section: {section.section}. {section.title}
Description: {section.description}

Existing Content (summary):
{existing_content[:1000]}...

Generate 3 search queries that would find:
1. More detailed data or statistics related to this topic
2. Expert opinions or analysis on this topic
3. Case studies or specific examples

Return as JSON array: ["query1", "query2", "query3"]"""

        try:
            response = self.planning_llm.generate(prompt)
            content = response.content
            start = content.find("[")
            end = content.rfind("]") + 1
            if start != -1 and end > start:
                queries = json.loads(content[start:end])
                return queries[:3]
        except Exception:
            pass

        # Fallback queries
        return [
            f"{section.title} detailed analysis",
            f"{section.title} statistics data",
            f"{section.title} examples cases",
        ]

    def _merge_expanded_content(
        self,
        section: TableOfContentsItem,
        existing_content: Dict[str, Any],
        new_parts: List[ExtractedContent],
    ) -> Dict[str, Any]:
        """
        Merge new content with existing section content.

        Args:
            section: Section being expanded
            existing_content: Existing section content
            new_parts: New extracted content parts

        Returns:
            Merged content dictionary
        """
        # Synthesize new content
        new_synthesized = self.content_extractor.synthesize_section_content(
            section_title=section.title,
            section_description=section.description,
            extracted_contents=new_parts,
            requirements=self.session.requirements if self.session else "",
        )

        existing_text = existing_content.get("content", "")
        new_text = new_synthesized.get("content", "")

        # Use LLM to merge content coherently
        merge_prompt = f"""Merge the existing content with new additional content for this section.
The result should be a coherent, well-structured section that includes all information without repetition.

Section: {section.title}

EXISTING CONTENT:
{existing_text}

NEW ADDITIONAL CONTENT:
{new_text}

Create a merged version that:
1. Integrates all information naturally
2. Avoids repetition
3. Maintains good flow and structure
4. Preserves all important facts and citations

Return the merged content as a single text block (no JSON, just the merged text):"""

        try:
            response = self.writing_llm.generate(merge_prompt)
            merged_text = response.content.strip()
        except Exception:
            # Fallback: just append
            merged_text = existing_text + "\n\n" + new_text

        # Merge sources
        existing_sources = existing_content.get("sources", [])
        new_sources = [ec.source_url for ec in new_parts]
        all_sources = list(set(existing_sources + new_sources))

        # Merge images
        existing_images = existing_content.get("images", [])
        new_images = [img for ec in new_parts for img in ec.images]
        from ..report.web_images import order_for_storage
        all_images = order_for_storage(existing_images + new_images, 12)

        # Update gaps (remove gaps that may have been addressed)
        remaining_gaps = new_synthesized.get("information_gaps", [])

        # Preserve and extend per-source evidence. Dropping this key made the
        # V2 report generator fall back to the weak synthesized-content path
        # for every expanded section (i.e. whenever target_pages /
        # target_characters was set), losing raw content and [SOURCE N] data.
        existing_extracted = list(existing_content.get("extracted_content", []))
        existing_extracted.extend({
            "title": ec.source_title,
            "url": ec.source_url,
            "content": ec.processed_content,
            "raw_content": ec.raw_content,
            "key_points": ec.key_points,
            "relevance_score": ec.relevance_score,
        } for ec in new_parts)

        return {
            "title": section.title,
            "content": merged_text,
            "summary": new_synthesized.get("summary", existing_content.get("summary", "")),
            "confidence": new_synthesized.get("confidence_level", "medium"),
            "sources": all_sources,
            "images": all_images,
            "gaps": remaining_gaps,
            "extracted_content": existing_extracted,
            "expanded": True,
        }

"""
Main module for Deep Research Tool.

This module provides the main interface for conducting automated research.
"""

import json
import logging
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Tuple

from .utils.helpers import ResearchWarnings, ensure_utf8_output
from .config import (Config, LLMProvider, SearchMethod, ReportFormat,
                     ReportGeneratorVersion, ResearchSourceMode,
                     figure_first_off_reason, figure_first_or_default,
                     figure_placement_or_default, resolve_figure_first)
from .api import get_client
from .api.base import get_token_stats, reset_token_stats
from .search import get_search_client
from .research.researcher import Researcher, ResearchSession
from .research.manual_researcher import ManualResearcher, ManualTableOfContents
from .evidence.locker import EvidenceLocker
from .verification.verifier import Verifier
from .report.generator import ReportGenerator
from .report.length_controller import ContentLengthController, LengthTarget
from .report.v2 import ReportGeneratorV2, ReportFormatError, ReportContext, WritingStyle, TargetAudience
from .report.v3 import DocxReportGeneratorV3
from .report.figure_table_generator import FigureTableGenerator, add_figures_to_report
from .evidence.numerical_extractor import (
    NumericalDataExtractor,
    NumericalDataStore,
    DerivedMetricsCalculator,
)
from .report.chart_analyzer import ChartAnalyzer, ChartRecommendation
from .utils.document_reader import DocumentReader, auto_detect_additional_documents
from .thinking import DeepThinkProcessor, DeepThinkConfig as ThinkingConfig
from .thinking.reasoning_chain import ConsistencyMode
from .estimation import FermiEstimator, FermiEstimationConfig as EstimationConfig
from .utils.concurrency import ContextThreadPoolExecutor, effective_workers
from .utils.run_state import research_progress
from .report_scale import ScaleBudget, ScaleSettings, apply_report_scale
from .figure_first import PLAN_FILE as FIGURE_PLAN_FILE
from .figure_first import REGISTRY_FILE as FIGURE_REGISTRY_FILE
from .figure_first import FigureFirst


# Style/Audience mapping for V2
_STYLE_MAP = {
    "formal": WritingStyle.FORMAL,
    "business": WritingStyle.BUSINESS,
    "technical": WritingStyle.TECHNICAL,
    "executive": WritingStyle.EXECUTIVE,
    "casual": WritingStyle.CASUAL,
}

_AUDIENCE_MAP = {
    "expert": TargetAudience.EXPERT,
    "business": TargetAudience.BUSINESS,
    "engineer": TargetAudience.ENGINEER,
    "general": TargetAudience.GENERAL,
    "student": TargetAudience.STUDENT,
}


def _figure_placement(config) -> str:
    """config.report.figure_placement ('inline' for anything unknown).
    It only concerns numbered figures, which only a figure-first run has."""
    return figure_placement_or_default(getattr(config.report, "figure_placement", None))


class RunFigureFirst(FigureFirst):
    """The figure-first coordinator as a run of the tool uses it.

    - figure_plan.json says which session it belongs to (several runs
      may share one output folder: a plan is only ever reloaded by its
      own session, or adopted by a revision of that session);
    - the claims ledger the researcher hands over is written to
      ``claims_dir``/claims_<session>.json as soon as it is complete, so a run that stops
      while the chapters are written finds it again (the chapter
      catalogs it was built from are not kept);
    - ``max_charts_total`` (config.report.chart_max_total, 0 = no limit)
      is applied BEFORE the figures are numbered: of the charts the
      chapters chose, the best scored stay (a tie: report order); the
      others leave the chapter plan with a reason (at "total_cap") and
      are offered to the appendix like every unchosen candidate. The
      writer is never told about them and the numbering has no hole.
      Charts that already have a number (a reloaded plan, the kept
      chapters of a revision) always stay.
    """

    max_charts_total = 0
    session_id: Optional[str] = None
    claims_dir: Optional[Path] = None

    def _session_id(self) -> Optional[str]:
        return getattr(self._session, "session_id", None) or self.session_id

    @property
    def claims_path(self) -> Optional[Path]:
        sid = self._session_id()
        if self.claims_dir is None or not sid:
            return None
        return Path(self.claims_dir) / f"claims_{sid}.json"

    def to_plan(self, base=None) -> Dict[str, Any]:
        plan = super().to_plan(base)
        plan["session_id"] = self._session_id()
        plan["max_charts_total"] = int(self.max_charts_total or 0)
        return plan

    def _take_plan(self, plan, registry) -> None:
        super()._take_plan(plan, registry)
        self.session_id = plan.get("session_id") or None

    def save(self, directory=None):
        """figure_plan.json / figure_registry.json, and a copy of both
        under the session's own name: a later run in the same folder (a
        revision) overwrites the first two, never the session's copy."""
        import shutil
        with self._lock:
            plan_path, reg_path = super().save(directory)
            sid = self._session_id()
            if sid:
                own_plan, own_registry = session_plan_files(plan_path.parent, sid)
                for path, own in ((plan_path, own_plan), (reg_path, own_registry)):
                    try:
                        tmp = own.with_suffix(own.suffix + ".tmp")
                        shutil.copyfile(path, tmp)
                        tmp.replace(own)
                    except OSError as e:
                        print(f"[FigureFirst] copy of the plan for session {sid}: {e}")
            return plan_path, reg_path

    def take_saved_plan(self, plan, registry, directory) -> bool:
        """Use a plan and registry read from disk (read_figure_plan) as
        ``load`` uses the files it reads."""
        with self._lock:
            self._take_plan(plan, registry)
            if self.output_dir is None:
                self.output_dir = Path(directory)
            self.loaded = True
            return True

    def save_ledger(self) -> Optional[Path]:
        """Write the claims ledger (None when there is none, or nowhere
        to write it). Never raises."""
        if self.ledger is None or self.claims_path is None or not hasattr(self.ledger, "save"):
            return None
        try:
            return Path(self.ledger.save(self.claims_path))
        except Exception as e:
            print(f"[FigureFirst] claims ledger not saved: {e}")
            return None

    def set_ledger(self, ledger) -> None:
        super().set_ledger(ledger)
        if self.prepared and not self.loaded:
            # the ledger with its numeric claims (rebuilt after prepare)
            self.save_ledger()

    def _apply_total_cap(self) -> List[str]:
        cap = int(self.max_charts_total or 0)
        if cap <= 0:
            return []
        order = [s for s in self.section_order if s in self.chapters]
        order += [s for s in self.chapters if s not in order]
        chosen = [(sid, cid) for sid in order for cid in (self.chapters[sid].get("chosen") or [])
                  if (self.candidates.get(cid) or {}).get("kind") == "chart"]
        if len(chosen) <= cap:
            return []
        fixed = [pair for pair in chosen if pair[1] in self.registry]
        free = [pair for pair in chosen if pair[1] not in self.registry]
        rank = {pair: i for i, pair in enumerate(chosen)}
        free.sort(key=lambda pair: (-float(self.candidates[pair[1]].get("score") or 0.0), rank[pair]))
        dropped = free[max(0, cap - len(fixed)):]
        reason = (f"レポート全体のチャート上限（{cap}件）を超えたため、点数の高い図を本文に残しました"
                  if self.language == "ja"
                  else f"over the report-wide chart limit ({cap}); the best scored charts stay in the text")
        for sid, cid in dropped:
            plan = self.chapters[sid]
            plan["chosen"] = [c for c in plan.get("chosen") or [] if c != cid]
            (plan.get("judgments") or {}).pop(cid, None)
            plan.setdefault("demoted", []).append({"id": cid, "reason": reason, "at": "total_cap"})
        if dropped:
            print(f"[FigureFirst] report-wide chart limit {cap}: {len(dropped)} chosen chart(s) "
                  f"left for the appendix")
        return [cid for _sid, cid in dropped]

    def assign_numbers(self) -> None:
        with self._lock:
            self._apply_total_cap()
        super().assign_numbers()
        self.save_ledger()


def session_plan_files(figures_dir, session_id: str) -> Tuple[Path, Path]:
    """The session's own copy of its plan and registry (several runs may
    share one figures folder; the shared files hold the latest run's)."""
    safe = re.sub(r"[^\w.-]", "_", str(session_id))
    base = Path(figures_dir)
    return (base / f"figure_plan_{safe}.json", base / f"figure_registry_{safe}.json")


def read_figure_plan(figures_dir, session_id: Optional[str] = None,
                     query: Optional[str] = None):
    """(plan, registry) of figures/figure_plan.json + figure_registry.json
    when both can be read AND the plan belongs to ``session_id`` (a plan
    that names no session: when its query is ``query``); else (None, None).
    The session's own copy is read first (a later run in the same folder
    replaced the shared files)."""
    base = Path(figures_dir)
    candidates = [(base / FIGURE_PLAN_FILE, base / FIGURE_REGISTRY_FILE)]
    if session_id:
        candidates.insert(0, session_plan_files(base, session_id))
    for plan_path, registry_path in candidates:
        found = _read_plan_files(plan_path, registry_path, session_id, query)
        if found[0] is not None:
            return found
    return None, None


def _read_plan_files(plan_path: Path, registry_path: Path, session_id: Optional[str],
                     query: Optional[str]):
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(plan, dict) or not isinstance(registry, dict):
        return None, None
    owner = plan.get("session_id")
    if owner:
        if session_id is None or str(owner) != str(session_id):
            return None, None
    elif query is None or str(plan.get("query") or "") != str(query):
        return None, None
    return plan, registry


def _create_report_generator(
    config: Config,
    llm_client,
    output_dir: Path = None,
) -> tuple:
    """
    Create appropriate report generator based on config.

    Returns:
        Tuple of (generator, version_tag)
        version_tag: "v1", "v2", or "v3"
    """
    output_dir = output_dir or config.report.output_dir / "reports"

    if config.report.generator_version == ReportGeneratorVersion.V3:
        # Create V3 generator (DOCX-native)
        writing_style = _STYLE_MAP.get(
            config.report.v2_writing_style,
            WritingStyle.BUSINESS
        )
        target_audience = _AUDIENCE_MAP.get(
            config.report.v2_target_audience,
            TargetAudience.BUSINESS
        )

        generator = DocxReportGeneratorV3(
            llm_client=llm_client,
            writing_style=writing_style,
            target_audience=target_audience,
            technical_level=config.report.v2_technical_level,
            enable_consistency_check=config.report.v2_enable_consistency_check,
            enable_two_phase=config.report.v2_enable_two_phase,
            language=config.research.language,
            target_pages=config.report.target_pages,
            target_characters=config.report.target_characters,
            figure_placement=_figure_placement(config),
        )
        return generator, "v3"

    elif config.report.generator_version == ReportGeneratorVersion.V2:
        # Create V2 generator
        writing_style = _STYLE_MAP.get(
            config.report.v2_writing_style,
            WritingStyle.BUSINESS
        )
        target_audience = _AUDIENCE_MAP.get(
            config.report.v2_target_audience,
            TargetAudience.BUSINESS
        )

        generator = ReportGeneratorV2(
            llm_client=llm_client,
            writing_style=writing_style,
            target_audience=target_audience,
            technical_level=config.report.v2_technical_level,
            enable_consistency_check=config.report.v2_enable_consistency_check,
            enable_two_phase=config.report.v2_enable_two_phase,
            enable_polish=config.report.v2_enable_polish,
            language=config.research.language,
            target_pages=config.report.target_pages,
            target_characters=config.report.target_characters,
            figure_placement=_figure_placement(config),
        )
        return generator, "v2"
    else:
        # Create V1 generator
        generator = ReportGenerator(
            output_dir=output_dir,
            include_toc=config.report.include_toc,
            include_citations=config.report.include_citations,
            include_images=config.report.include_images,
            language=config.research.language,
            figure_placement=_figure_placement(config),
        )
        return generator, "v1"


def _report_titles(session) -> list:
    """Text a renderer prints around the body that is not part of it: the
    report title (the plan's, else the query) and the session id."""
    if session is None:
        return []
    plan = getattr(session, "research_plan", None)
    out = [getattr(plan, "title", "") if plan else "", getattr(session, "query", ""),
           getattr(session, "session_id", "")]
    # the chapter headings and table-of-contents lines (V1 bodies do not
    # carry their own titles)
    try:
        for item in plan.table_of_contents.get_flat_sections() if plan else []:
            out.append(f"{item.section}. {item.title}")
            out.append(str(item.title))
    except Exception:
        pass
    return [str(t) for t in out if t]


# RunCancelled lives in utils.cancellation so the researcher/crawlers can
# raise it without importing main; re-exported here for existing callers.
from .utils.cancellation import RunCancelled  # noqa: E402


def build_search_client(config: Config):
    """The search / page-fetch client a run with this config uses (also
    used on its own, e.g. to check the user's 指定 URL before a run)."""
    kwargs = {
        "max_results": config.search.max_results,
        "timeout": config.search.page_load_timeout,
        "extract_images": config.search.extract_images,
        "max_images": config.search.max_images_per_page,
    }

    # Add proxy settings
    if config.proxy.is_configured():
        kwargs["proxies"] = config.proxy.get_proxies_dict()
        kwargs["verify_ssl"] = config.proxy.verify_ssl

    if config.search.method == SearchMethod.SELENIUM:
        kwargs["headless"] = config.search.headless
        kwargs["browser"] = config.search.browser
        kwargs["implicit_wait"] = config.search.implicit_wait
        kwargs["driver_path"] = config.search.driver_path
    elif config.search.method == SearchMethod.DUCKDUCKGO:
        kwargs["region"] = config.search.region
        kwargs["safe_search"] = config.search.safe_search
        kwargs["simplify_min_results"] = config.search.query_simplify_min_results
        kwargs["simplify_max_retries"] = config.search.query_simplify_max_retries
        kwargs["waf_mitigation"] = config.search.waf_mitigation
        kwargs["per_domain_delay"] = config.search.per_domain_delay

    return get_search_client(
        method=config.search.method.value,
        **kwargs
    )


def locals_for_revise(scope: Dict[str, Any]) -> Dict[str, Any]:
    """revise_report's arguments, forwarded to _revise_report."""
    keys = ("parent_session_path", "feedback", "mode", "reference_session_paths",
            "parent_job_id", "progress_callback", "plan_review_callback", "live_sink",
            "cancel_event", "external_reports", "external_fetch_urls",
            "external_body_as_evidence")
    return {k: scope[k] for k in keys}


class DeepResearchTool:
    """
    Main interface for the Deep Research Tool.

    Orchestrates the complete research workflow including:
    - Query analysis and research planning
    - Web search and content extraction
    - Information synthesis
    - Verification for hallucinations
    - Report generation

    Example usage:

        # Basic usage with environment variables for API keys
        from deep_research_tool import DeepResearchTool, Config

        config = Config()
        tool = DeepResearchTool(config)
        result = tool.run("AI trends in healthcare 2024")

        # With explicit configuration
        from deep_research_tool import create_config

        config = create_config(
            provider="anthropic",
            anthropic_api_key="your-key",
            model="claude-3-5-sonnet-20241022",
            search_method="selenium",
            research_iterations=5,
            output_format="docx",
        )

        tool = DeepResearchTool(config)
        result = tool.run(
            query="Renewable energy market analysis",
            requirements="Focus on solar and wind energy in Asia Pacific region",
            additional_documents=["reference.pdf", "previous_report.docx"],
        )

    For Jupyter Notebook usage, see the example notebooks in the examples/ directory.
    """

    # report scale: the clock of the time budget (tests inject a fake one)
    # and the run's ledger (None = full, or no run yet)
    scale_clock = staticmethod(time.monotonic)
    scale_budget = None

    def __init__(self, config: Config = None):
        """
        Initialize DeepResearchTool.

        Args:
            config: Configuration object. If not provided, uses defaults
                   with environment variables for API keys.
        """
        # Keep console output from crashing on non-cp932 characters (Windows)
        ensure_utf8_output()

        # Log the running version so it's always clear which installed copy
        # is executing (helps diagnose stale-install issues)
        from . import __version__
        print(f"[DeepResearchTool] version {__version__}")

        self.config = config or Config()
        self._validate_config()
        # report scale (neutral / saving): the knobs it depends on are
        # tightened once, before any client reads them (full: no change)
        apply_report_scale(self.config)
        self._setup_logging()

        # Initialize components
        self.llm_client = self._create_llm_client()
        self.stage_llm_clients = self._create_stage_llm_clients()
        self.search_client = self._create_search_client()
        self.researcher = None
        self.verifier = None
        self.report_generator = None
        self.deep_think_processor = None

        # Initialize DeepThink if enabled
        if self.config.deep_think.enabled:
            self._init_deep_think()

    def _init_deep_think(self) -> None:
        """Initialize DeepThink processor."""
        # Map config consistency_mode string to enum
        mode_map = {
            "warn": ConsistencyMode.WARN,
            "revise": ConsistencyMode.REVISE,
            "strict": ConsistencyMode.STRICT,
        }
        consistency_mode = mode_map.get(
            self.config.deep_think.consistency_mode,
            ConsistencyMode.WARN
        )

        thinking_config = ThinkingConfig(
            enabled=True,
            level=self.config.deep_think.level,
            reasoning_iterations=self.config.deep_think.reasoning_iterations,
            consistency_threshold=self.config.deep_think.consistency_threshold,
            consistency_mode=consistency_mode,
            fidelity_threshold=self.config.deep_think.fidelity_threshold,
            _expansion_tolerance=self.config.deep_think._expansion_tolerance,
            _deviation_weights=self.config.deep_think._deviation_weights,
        )

        # kept for per-section cloning: the processor's validator/metrics
        # are stateful, so parallel sections each get their own instance
        self._thinking_config = thinking_config
        self.deep_think_processor = DeepThinkProcessor(
            llm_client=self.llm_client,
            config=thinking_config,
            language=self.config.research.language,
        )

    def _setup_logging(self) -> None:
        """Configure logging based on config settings."""
        logger = logging.getLogger("deep_research_tool")
        level = logging.DEBUG if self.config.verbose else logging.INFO
        logger.setLevel(level)

        # Add file handler if log_file is configured
        if self.config.log_file:
            self.config.log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(self.config.log_file, encoding="utf-8")
            file_handler.setLevel(level)
            formatter = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    def _validate_config(self) -> None:
        """Validate configuration."""
        errors = self.config.validate()
        if errors:
            raise ValueError(f"Configuration errors: {'; '.join(errors)}")

    def _create_llm_client(self):
        """Create LLM client based on configuration."""
        kwargs = {
            "provider": self.config.api.provider.value,
            "api_key": self.config.api.get_active_api_key(),
            "model": self.config.api.get_active_model(),
            "max_tokens_limit": self.config.api.max_tokens_limit,
            "http_proxy": self.config.proxy.http_proxy,
            "https_proxy": self.config.proxy.https_proxy,
            "verify_ssl": self.config.proxy.verify_ssl,
        }

        # Custom endpoint (corporate gateway / local server); None = official
        kwargs["base_url"] = self.config.api.get_active_base_url()

        # Add local LLM specific settings
        if self.config.api.provider == LLMProvider.LOCAL:
            kwargs["backend"] = self.config.api.local_backend.value
            kwargs["local_timeout"] = self.config.api.local_timeout
            kwargs["local_concurrency"] = self.config.api.local_concurrency
            kwargs["local_think"] = self.config.api.local_think
            kwargs["local_num_ctx"] = self.config.api.local_num_ctx

        return get_client(**kwargs)

    # Web UI wording for the delegated roles / stages (error prefixes,
    # progress log, execution panel)
    ROLE_LABELS = {"verification": "最終本文の検証（クレーム抽出・判定）",
                   "revision": "検証後の本文修正"}
    STAGE_LABELS = {"planning": "計画", "crawling": "クロール判断",
                    "evaluation": "評価・採点", "writing": "文章作成"}

    def _delegated_local_model(self) -> Optional[str]:
        """Model name for a role-delegated local client: the configured
        local_model (⚙設定 / --local-model / run_research(local_model=));
        when it is still the dataclass default and the backend is not
        Ollama, None so the backend's own default applies (the default
        tag is an Ollama tag)."""
        from dataclasses import fields as _fields
        from .config import APIConfig
        api = self.config.api
        model = api.local_model
        if getattr(api, "local_model_explicit", False):
            # the user typed it (even if it equals the default tag)
            return model or None
        default = next(f.default for f in _fields(APIConfig)
                       if f.name == "local_model")
        backend = getattr(api.local_backend, "value", api.local_backend)
        if model == default and backend != "ollama":
            return None
        return model or None

    def _create_stage_llm_clients(self) -> dict:
        """
        Create per-stage LLM clients from config.api.stage_overrides and
        the role-delegated local clients from research.local_llm_role.

        Stages without an override are absent from the returned dict and
        fall back to the default client. A local server used while the
        main provider is something else is wrapped in DelegatedLLMClient:
        errors name the role and the setting that caused the local call,
        the server is checked once before the run starts, and after the
        first failure the role falls back to the main client (recorded,
        ``research.local_llm_fallback``).

        Role routing (verify / draft / all) fills ``self.role_llm_clients``
        ("verification" / "revision") and is consumed ONLY by the
        finalization runner: the research-stage extraction / synthesis
        clients are never replaced by it (they used to be, which made an
        "all OpenAI" run depend on the local server for every page).
        An explicit stage override for 'evaluation' / 'writing' still
        wins there.
        """
        from .api.delegation import DelegatedLLMClient
        main_provider = self.config.api.provider
        main_client = getattr(self, "llm_client", None)
        fallback_enabled = bool(getattr(self.config.research,
                                        "local_llm_fallback", True))

        def _delegate(client, role_label, setting_label):
            return DelegatedLLMClient(
                client, fallback=main_client, role_label=role_label,
                setting_label=setting_label,
                fallback_enabled=fallback_enabled)

        clients = {}
        for stage, spec in (self.config.api.stage_overrides or {}).items():
            provider = spec.get("provider", self.config.api.provider.value)
            api_key = spec.get("api_key") or {
                "openai": self.config.api.openai_api_key,
                "anthropic": self.config.api.anthropic_api_key,
                "local": self.config.api.local_api_key,
            }.get(provider)

            kwargs = {
                "provider": provider,
                "api_key": api_key,
                "model": spec.get("model"),
                "http_proxy": self.config.proxy.http_proxy,
                "https_proxy": self.config.proxy.https_proxy,
                "verify_ssl": self.config.proxy.verify_ssl,
                "base_url": spec.get(
                    "base_url",
                    self.config.api.get_base_url_for(provider),
                ),
            }
            if provider == "local":
                # per-stage model box > ⚙設定 モデル名 (--local-model) >
                # backend default
                kwargs["model"] = spec.get("model") or self._delegated_local_model()
                kwargs["backend"] = spec.get(
                    "backend",
                    self.config.api.local_backend.value,
                )
                kwargs["local_timeout"] = self.config.api.local_timeout
                kwargs["local_concurrency"] = self.config.api.local_concurrency
                kwargs["local_think"] = self.config.api.local_think
                kwargs["local_num_ctx"] = self.config.api.local_num_ctx

            client = get_client(**kwargs)
            if provider == "local" and main_provider != LLMProvider.LOCAL:
                label = self.STAGE_LABELS.get(stage, stage)
                client = _delegate(
                    client, f"工程別: {label}",
                    f"工程別のAI切り替え → {label} = ローカル")
            clients[stage] = client
            print(f"[StageLLM] {stage}: {provider} / "
                  f"{kwargs.get('model') or 'default model'}")

        # --- Local LLM role routing (feature flag, default off) -------
        # local_llm_role delegates the FINALIZATION roles (claim
        # verification and/or the post-verification rewrite) to the
        # user's OWN local server. The base_url must have been set
        # explicitly (config or LOCAL_LLM_BASE_URL) — this code never
        # invents an endpoint, and the client only ever talks to it as
        # the result of the user starting a run.
        self.role_llm_clients = {}
        role = getattr(self.config.research, "local_llm_role", "off")
        if role and role != "off" and main_provider != LLMProvider.LOCAL:
            base_url = self.config.api.local_base_url
            if base_url:
                local_kwargs = {
                    "provider": "local",
                    "api_key": self.config.api.local_api_key,   # optional
                    "model": self._delegated_local_model(),
                    "http_proxy": self.config.proxy.http_proxy,
                    "https_proxy": self.config.proxy.https_proxy,
                    "verify_ssl": self.config.proxy.verify_ssl,
                    "base_url": base_url,
                    "backend": self.config.api.local_backend.value,
                    "local_timeout": self.config.api.local_timeout,
                    "local_concurrency": self.config.api.local_concurrency,
                    "local_think": self.config.api.local_think,
                    "local_num_ctx": self.config.api.local_num_ctx,
                }
                try:
                    local_client = get_client(**local_kwargs)
                except Exception as e:
                    print(f"[RoleLLM] local client unavailable: {e}")
                    local_client = None
                if local_client is not None:
                    routed = {"verify": ("verification",),
                              "draft": ("revision",),
                              "all": ("verification", "revision")}[role]
                    for key in routed:
                        self.role_llm_clients[key] = _delegate(
                            local_client, self.ROLE_LABELS[key],
                            f"⚙設定 → ロールルーティング = {role}")
                    masked = "(api key set)" if \
                        self.config.api.local_api_key else "(no api key)"
                    print(f"[RoleLLM] local_llm_role={role}: "
                          f"{', '.join(routed)} -> {base_url} "
                          f"(model {getattr(local_client, 'model', None)}) "
                          f"{masked}; research-stage clients stay on "
                          f"{main_provider.value}; fallback="
                          f"{'on' if fallback_enabled else 'off'}")
            else:
                print("[RoleLLM] local_llm_role is set but no "
                      "local_base_url is configured — routing skipped")
        return clients

    def _finalization_llms(self):
        """(eval_llm, writing_llm) for the finalization runner: an explicit
        stage override wins, then the role-delegated local client, then
        None (= the main client)."""
        stages = getattr(self, "stage_llm_clients", None) or {}
        roles = getattr(self, "role_llm_clients", None) or {}
        return (stages.get("evaluation") or roles.get("verification"),
                stages.get("writing") or roles.get("revision"))

    def _delegated_clients(self) -> List[Tuple[str, Any]]:
        """Every DelegatedLLMClient of this run: [(key, client)] with key
        'role:<verification|revision>' or 'stage:<stage>'."""
        from .api.delegation import DelegatedLLMClient
        out: List[Tuple[str, Any]] = []
        for key, client in (getattr(self, "role_llm_clients", None) or {}).items():
            if isinstance(client, DelegatedLLMClient):
                out.append((f"role:{key}", client))
        for stage, client in (getattr(self, "stage_llm_clients", None) or {}).items():
            if isinstance(client, DelegatedLLMClient):
                out.append((f"stage:{stage}", client))
        return out

    def llm_routing_snapshot(self) -> Dict[str, Any]:
        """Which provider serves which stage / role in this run: the
        default client, explicit stage overrides and the delegated local
        roles with their preflight / fallback state. Never contains
        secrets; shown by the Web UI and stored in performance_<id>.json."""
        import os
        from .api.delegation import DelegatedLLMClient, provider_name
        api = self.config.api

        def _describe(client):
            if isinstance(client, DelegatedLLMClient):
                return client.describe()
            return {"provider": provider_name(client),
                    "model": getattr(client, "model", None),
                    "base_url": getattr(client, "base_url", None)}

        stages = {s: _describe(c) for s, c in
                  (getattr(self, "stage_llm_clients", None) or {}).items()}
        roles = {k: _describe(c) for k, c in
                 (getattr(self, "role_llm_clients", None) or {}).items()}
        delegated = [d for d in [*stages.values(), *roles.values()]
                     if d.get("setting")]
        env_url = os.getenv("LOCAL_LLM_BASE_URL")
        url_source = None
        if api.local_base_url:
            url_source = ("env:LOCAL_LLM_BASE_URL"
                          if env_url and api.local_base_url == env_url
                          else "settings")
        try:
            default_model = api.get_active_model()
        except Exception:
            default_model = None
        return {
            "default": {"provider": api.provider.value, "model": default_model},
            "stages": stages,
            "roles": roles,
            "local_llm_role": getattr(self.config.research, "local_llm_role", "off"),
            "local_base_url": api.local_base_url,
            "local_url_source": url_source,
            "fallback_enabled": bool(getattr(self.config.research,
                                             "local_llm_fallback", True)),
            "delegated": bool(delegated),
            "tripped": any(d.get("tripped") for d in delegated),
        }

    def _announce_and_preflight_delegation(self, progress_callback=None) -> None:
        """Say which roles / stages go to a local server (the Web UI log
        shows it) and check that server ONCE before any research starts.
        Raises DelegatedLLMUnavailable: a run never begins against a
        dead or misconfigured delegated server."""
        delegated = self._delegated_clients()
        if not delegated:
            return

        def _say(msg):
            print(f"[RoleLLM] {msg}")
            if progress_callback:
                progress_callback(msg, 1)

        # a reused tool instance re-arms the local route for every run
        for _key, client in delegated:
            client.reset_run_state()
        for _key, client in delegated:
            d = client.describe()
            _say(f"ローカルLLMへ委譲: {d['role']} → {d['base_url']}"
                 f"（モデル {d['model'] or '既定'}、{d['setting']}、"
                 f"失敗時は{'メインのプロバイダで続行' if d['fallback_enabled'] else 'エラー停止'}）")
        results: Dict[int, Dict[str, Any]] = {}
        for _key, client in delegated:
            shared = results.get(id(client.delegate))
            if shared is not None:
                client.preflight_result = dict(shared)
                continue
            d = client.describe()
            _say(f"ローカルLLMの疎通確認中: {d['base_url']}")
            result = client.preflight()
            results[id(client.delegate)] = result
            _say(f"ローカルLLMの疎通確認 OK（{result['seconds']} 秒）")

    def _create_search_client(self):
        """Create search client based on configuration."""
        return build_search_client(self.config)

    @staticmethod
    def search_client_for(config: Config):
        """The search / page-fetch client a run with this config uses."""
        return build_search_client(config)

    def _create_content_filter(self):
        """Create content filter based on configuration."""
        from .evidence.content_filter import (
            ContentFilter,
            ContentFilterConfig,
            create_strict_filter,
            create_moderate_filter,
            create_minimal_filter,
        )
        from .config import ContentFilterMode

        filter_mode = self.config.research.content_filter_mode

        if filter_mode == ContentFilterMode.NONE:
            return None
        elif filter_mode == ContentFilterMode.STRICT:
            content_filter = create_strict_filter()
        elif filter_mode == ContentFilterMode.MINIMAL:
            content_filter = create_minimal_filter()
        else:  # MODERATE (default)
            content_filter = create_moderate_filter()

        # Add custom blocked domains
        for domain in self.config.research.custom_blocked_domains:
            content_filter.add_blocked_domain(domain)

        # Add custom whitelisted domains
        for domain in self.config.research.custom_whitelisted_domains:
            content_filter.add_whitelisted_domain(domain)

        return content_filter

    def _save_final_body(self, session, outcome, output_dir) -> Optional[Path]:
        """Write final_body_<session>.json: the frozen, verified chapters
        (display-numbered) with their status axes and manifest hash."""
        try:
            path = Path(output_dir) / f"final_body_{session.session_id}.json"
            data = {
                "session_id": session.session_id,
                "saved_at": datetime.now().isoformat(),
                "decision": outcome.get("decision"),
                "status": self._status_axes(),
                "chapters": dict(outcome.get("chapters") or {}),
                "raw_chapters": dict(outcome.get("raw_chapters") or {}),
                "ordered_evidence_ids": list(outcome.get("ordered_evidence_ids")
                                             or []),
                # how the verification used each source (restored on resume)
                "evidence_support": outcome.get("evidence_support"),
                "manifest_hash": getattr(self, "semantic_manifest_hash", None),
            }
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            os.replace(tmp, path)
            return path
        except Exception as e:
            print(f"[FinalBody] save failed: {e}")
            return None

    def _collect_timings(self, run_token_stats) -> Dict[str, Any]:
        """Measured stage durations + API/reuse counters (no estimates)."""
        timer = getattr(self, "timer", None)
        if timer is None:
            return {}
        try:
            timer.set_count("api_calls", int(run_token_stats.total_calls))
        except Exception:
            pass
        cache = getattr(self, "fetch_cache", None)
        if cache is not None:
            for k, v in cache.stats().items():
                timer.set_count(f"cache_{k}", v)
        researcher = getattr(self, "researcher", None)
        if researcher is not None:
            timer.set_count("page_reuse_in_run",
                            int(getattr(researcher, "page_reuse_hits", 0)))
        runner = getattr(self, "finalization_runner", None)
        vcache = getattr(runner, "verification_cache", None)
        if vcache is not None:
            timer.set_count("verification_cache_hits", int(vcache.hits))
        timer.finish()
        return timer.to_dict()

    def _run_config_snapshot(self) -> Dict[str, Any]:
        """Non-secret configuration snapshot stored in every checkpoint
        (resume / "duplicate these conditions"). NEVER contains API keys."""
        c = self.config
        try:
            return {
                "provider": c.api.provider.value,
                "model": c.api.get_active_model(),
                "search_method": c.search.method.value,
                "crawl_mode": c.research.crawl_mode.value,
                "source_mode": c.research.source_mode.value,
                "language": c.research.language,
                "min_iterations": c.research.min_iterations,
                "max_iterations": c.research.max_iterations,
                "max_queries_per_iteration": c.research.max_queries_per_iteration,
                "max_pages_per_query": c.research.max_pages_per_query,
                "parallel_max_workers": c.research.parallel_max_workers,
                "verification_enabled": bool(c.enable_verification),
                "verification_profile": c.research.verification_profile,
                "report_version": c.report.generator_version.value,
                "output_format": c.report.format.value,
                "auto_figures": bool(c.report.auto_figures),
                "target_pages": c.report.target_pages,
                "target_characters": c.report.target_characters,
                "research_engine": getattr(c.research, "research_engine", "builtin"),
                "engine_options": dict(getattr(c.research, "engine_options", None) or {}),
                "source_urls": list(getattr(c.research, "source_urls", None) or []),
                "url_crawl_depth": getattr(c.research, "url_crawl_depth", 0),
                "preferred_domains": list(getattr(c.research, "preferred_domains", None) or []),
                "engine_max_time_seconds": getattr(c.research, "engine_max_time_seconds", None),
                # 芋づる式: recorded only when on (an off run's snapshot is unchanged)
                **({"imozuru": True,
                    "imozuru_max_rounds": c.research.imozuru_max_rounds,
                    "imozuru_max_sources": c.research.imozuru_max_sources,
                    "imozuru_chunks_per_section": c.research.imozuru_chunks_per_section,
                    "imozuru_max_seconds": c.research.imozuru_max_seconds}
                   if getattr(c.research, "imozuru", False) else {}),
                # report scale: recorded only when not pro (the snapshot of
                # a classic run is unchanged), always under the current name
                **({"report_scale": ScaleSettings.from_config(c).scale,
                    "scale_body_chars": c.research.scale_body_chars,
                    "scale_time_budget_minutes": c.research.scale_time_budget_minutes}
                   if ScaleSettings.from_config(c).active else {}),
                # figure first: recorded only when on (the snapshot of any
                # other run is unchanged); a resumed run, a verify-only run
                # and a revision that keeps chapters follow this record
                **({"figure_first": "on",
                    "figure_placement": _figure_placement(c)}
                   if resolve_figure_first(c) else {}),
                # 考察 (skill insight): recorded only when on (an off run's
                # snapshot is unchanged); resume / verify-only follow it
                **({"insight": True,
                    "insight_max_lenses": c.research.insight_max_lenses,
                    "insight_max_checks": c.research.insight_max_checks,
                    "insight_max_seconds": c.research.insight_max_seconds}
                   if getattr(c.research, "insight", False) else {}),
                # image-reading model: recorded only when a use is on
                **({"vlm": {"model": c.api.vlm_model,
                            "image_check": c.report.vlm_image_check,
                            "chart_read": c.report.vlm_chart_read,
                            "max_images": c.report.vlm_max_images}}
                   if getattr(c.api, "vlm_model", "") and
                   (getattr(c.report, "vlm_image_check", "off") != "off" or
                    getattr(c.report, "vlm_chart_read", "off") != "off") else {}),
            }
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # feedback re-research (キャッチボール)
    # ------------------------------------------------------------------
    def revise_report(
        self,
        *,
        parent_session_path: str,
        feedback: str,
        mode: str = "add",
        reference_session_paths: Optional[List[str]] = None,
        parent_job_id: Optional[str] = None,
        progress_callback: Callable[[str, float], None] = None,
        plan_review_callback: Callable = None,
        live_sink=None,
        cancel_event: Optional[threading.Event] = None,
        external_reports: Optional[List[Dict[str, Any]]] = None,
        external_fetch_urls: bool = True,
        external_body_as_evidence: bool = True,
    ) -> Dict[str, Any]:
        """A NEW version of a finished report from the reader's feedback.

        ``external_reports`` = [{label?, path? | text?}]: research produced
        elsewhere (OpenAI Deep Research …). It is compared with the report
        topic by topic and the comparison joins the feedback (conflict →
        revise that chapter, external-only topic → add a chapter, agreement
        → record only); its chapters become secondary-information documents
        (``external_body_as_evidence``) and the URLs it cites are fetched as
        primary sources (``external_fetch_urls``). The feedback text may be
        empty when external material is given.

        add / revise: the LLM turns the feedback into a per-chapter plan
        (keep / revise / add) — shown through ``plan_review_callback`` when
        given — a new session reuses the kept chapters and the research
        loop processes the others (``resume_research``), with the named
        URLs (config.research.source_urls) and the evidence pages of the
        reference research registered as documents. full, or an external
        engine: the feedback joins the requirements and the research
        starts from scratch. The original session is never modified.
        Returns run()'s result plus ``kind="revision"`` and ``revision``
        (per-chapter actions, counts, acknowledged remarks)."""
        # the warnings recorded before the inner run() (unreadable material,
        # planner fallback, cited URLs not fetched) must reach the result:
        # without a job-bound collector run() would reset them
        if ResearchWarnings.current() is None:
            ResearchWarnings.reset_if_idle()
            ResearchWarnings.bind(ResearchWarnings.get_instance())
            try:
                return self._revise_report(**locals_for_revise(locals()))
            finally:
                ResearchWarnings.unbind()
        return self._revise_report(**locals_for_revise(locals()))

    def _revise_report(self, *, parent_session_path, feedback, mode, reference_session_paths,
                       parent_job_id, progress_callback, plan_review_callback, live_sink,
                       cancel_event, external_reports, external_fetch_urls,
                       external_body_as_evidence) -> Dict[str, Any]:
        from .revision import (MODES, build_revised_session, evidence_path_for,
                               plan_revision, reference_documents,
                               reference_summaries, review_plan_for, revision_summary,
                               seed_locker)
        from . import external_reports as ext
        if mode not in MODES:
            raise ValueError(f"unknown revision mode: {mode} (add / revise / full)")
        # one cancel event for the whole call: request_cancel() (the Web UI's
        # 中止) reaches the preparation (comparison, cited-URL fetch) and the
        # inner run() alike
        cancel_event = cancel_event or threading.Event()
        self.cancel_event = cancel_event

        def _cancel_check():
            if cancel_event.is_set():
                raise RunCancelled("cancelled by user")
        feedback = (feedback or "").strip()
        materials = ext.load_external_reports(external_reports or [])
        usable_materials = [m for m in materials if not m.error]
        for m in materials:
            if m.error:
                ResearchWarnings.get_instance().add(
                    "MEDIUM", "External", f"外部の調査資料「{m.label}」を読めませんでした（{m.error}）")
        if not feedback and not usable_materials:
            raise ValueError("フィードバックの本文が空です（外部の調査資料も読めませんでした）"
                             if materials else "フィードバックの本文が空です")
        parent_path = Path(parent_session_path)
        if not parent_path.is_file():
            raise ValueError(f"元の調査のセッションが見つかりません: {parent_path}")
        parent = ResearchSession.load(parent_path)
        if parent.research_plan is None or not parent.section_contents:
            raise ValueError("元の調査に章がないため、フィードバック再調査はできません")
        parent_evidence = evidence_path_for(parent_path, parent)
        # report scale: a re-research keeps the scale of the original run
        # unless this run's settings choose one
        from .revision import inherit_figure_first, inherit_report_scale
        if inherit_report_scale(self.config, parent.run_config, mode):
            apply_report_scale(self.config)
        # figure first: add / revise keep chapters — they follow the
        # original's choice (decided below, once the plan says which
        # chapters are kept); full follows this run's settings
        self._revision_figures = None

        def _progress(message: str, pct: float) -> None:
            if progress_callback:
                progress_callback(message, pct)

        rc = self.config.research
        ref_paths = [str(p) for p in (reference_session_paths or []) if p]
        _progress("過去の調査の根拠を読み込んでいます" if ref_paths else "フィードバックを読み込んでいます", 1)
        ref_docs, ref_info = reference_documents(ref_paths)
        ref_notes = reference_summaries(ref_paths)
        external_engine = str(getattr(rc, "research_engine", "builtin") or "builtin") != "builtin"
        planner_llm = (getattr(self, "stage_llm_clients", None) or {}).get("planning") or self.llm_client

        # --- external research material: compare, then material + cited URLs
        comparison = ext.Comparison(topics=[], source="none")
        ext_docs: List[Dict[str, Any]] = []
        cited_docs: List[Dict[str, Any]] = []
        cited: List[str] = []
        cited_report: Optional[Dict[str, Any]] = None
        if usable_materials:
            _cancel_check()
            _progress(f"外部の調査資料 {len(usable_materials)} 件を本レポートと照合しています", 1)
            comparison = ext.compare_reports(planner_llm, parent, usable_materials,
                                             language=rc.language)
            _cancel_check()
            if external_body_as_evidence and not external_engine:
                ext_docs = ext.external_documents(usable_materials)
            if external_fetch_urls:
                already = set(rc.source_urls or [])
                cited = [u for u in ext.cited_urls(usable_materials) if u not in already]
            if cited and external_engine:
                # an external engine reads the pages itself (input_urls)
                from .research.url_sources import MAX_URLS
                rc.source_urls = list(dict.fromkeys(list(rc.source_urls or []) + cited))[:MAX_URLS]
                if rc.source_mode == ResearchSourceMode.WEB:
                    rc.source_mode = ResearchSourceMode.URLS_WEB
            elif cited:
                from .research.url_sources import fetch_url_documents
                _progress(f"外部資料が引用する URL {len(cited)} 件を取得しています", 1)
                cited_docs, cited_report = fetch_url_documents(
                    cited, self.search_client, crawl_depth=0, max_pages=len(cited),
                    parallel_max_workers=rc.parallel_max_workers, cancel_check=_cancel_check)
                for d in cited_docs:
                    d.setdefault("metadata", {})["cited_by_external"] = True
                failed = cited_report.get("failed") or []
                if failed:
                    ResearchWarnings.get_instance().add(
                        "MEDIUM", "External",
                        f"外部資料が引用する URL のうち {len(failed)} 件を取得できず、根拠にしていません: "
                        + "、".join(f["url"] for f in failed[:5]) + ("…" if len(failed) > 5 else ""))
        comparison_text = ext.comparison_instructions(comparison, "add" if mode == "full" else mode)
        effective_feedback = "\n\n".join(x for x in (feedback, comparison_text) if x)
        if not effective_feedback:
            effective_feedback = "外部の調査資料を踏まえて、内容を一次資料で確認・補強する。"
        writing_rule = ext.WRITING_RULE if ext_docs else ""
        feedback_context = f"【読者からのフィードバック（第 {parent.session_id} 版への意見）】\n{effective_feedback}"
        extra_docs = ref_docs + ext_docs + cited_docs

        parent_ev_ids: Dict[str, Any] = {"ids": None}

        def _external_result(result_rev: Dict[str, Any]) -> None:
            if not materials:
                return
            locker = self.researcher.get_evidence_locker() if getattr(self, "researcher", None) else None
            url_report = cited_report or getattr(getattr(self, "researcher", None), "url_source_report", None)
            summary = ext.external_summary(
                materials, comparison, locker=locker, revision=result_rev, cited=cited,
                url_report=url_report, body_as_evidence=bool(ext_docs),
                fetch_cited=external_fetch_urls, parent_evidence_ids=parent_ev_ids["ids"])
            result_rev["external"] = summary
            for sid in summary["external_only_sections"]:
                ResearchWarnings.get_instance().add(
                    "MEDIUM", "External",
                    f"第{sid}章は外部の調査資料（二次情報）だけを根拠にしています。"
                    "一次資料で確認してください")

        if mode == "full" or external_engine:
            rp = plan_revision(self.llm_client, parent, effective_feedback, "full", language=rc.language)
            requirements = parent.requirements or ""
            requirements = (requirements + "\n\n" if requirements else "") + \
                f"【追加要件（フィードバック）】{effective_feedback[:3000]}"
            if writing_rule:
                requirements += f"\n【出典の書き方】{writing_rule}"
            self._revision_reference_docs = extra_docs if not external_engine else []
            try:
                result = self.run(query=parent.query, requirements=requirements,
                                  additional_context=feedback_context,
                                  progress_callback=progress_callback,
                                  plan_review_callback=plan_review_callback,
                                  live_sink=live_sink, cancel_event=cancel_event)
            finally:
                self._revision_reference_docs = []
            new_session = self.researcher.get_session() if getattr(self, "researcher", None) else parent
            result["kind"] = "revision"
            result["revision"] = revision_summary(
                parent, new_session, rp, self.researcher.get_evidence_locker()
                if getattr(self, "researcher", None) else None,
                parent_job_id=parent_job_id, feedback=feedback, references=ref_info)
            result["revision"]["engine_rerun"] = external_engine
            _external_result(result["revision"])
            return result

        _progress("フィードバックから修正計画を作成しています", 2)
        k = max(1, int(rc.max_queries_per_iteration or 3))
        preview = ext.comparison_preview(comparison)

        def _review_plan(rp_):
            plan_ = review_plan_for(rp_, parent)
            if preview:
                plan_.summary = (plan_.summary + "\n" if plan_.summary else "") + preview
            return plan_
        holder = {"rp": plan_revision(planner_llm, parent, effective_feedback, mode,
                                      language=rc.language, k=k, reference_summaries=ref_notes)}
        if plan_review_callback is not None:
            def revise_fn(_current, instructions):
                holder["rp"] = plan_revision(planner_llm, parent, effective_feedback, mode,
                                             language=rc.language, k=k,
                                             extra_instructions=instructions,
                                             reference_summaries=ref_notes)
                return _review_plan(holder["rp"])
            plan_review_callback(_review_plan(holder["rp"]), revise_fn)
        _cancel_check()
        rp = holder["rp"]
        if not rp.changes:
            raise ValueError("フィードバックから修正すべき章が見つかりませんでした"
                             "（記録のみの意見のようです）")

        out_dir = Path(self.config.report.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        session = build_revised_session(parent, rp, k=k, feedback=effective_feedback)
        if writing_rule:
            session.requirements = (session.requirements + "\n" if session.requirements else "") + \
                f"【出典の書き方】{writing_rule}"
        # figure first: the kept chapters keep their figures and numbers.
        # A parent without a figure plan (not a figure-first run, or its
        # plan files are gone) = the revision runs without figure first.
        from .revision import parent_figure_plan
        kept_ids = [str(sid) for sid in session.completed_sections]
        self._revision_figures = (
            None if external_engine
            else parent_figure_plan(parent_path, parent, kept_ids))
        if self._revision_figures is None:
            session.run_config.pop("figure_first", None)
            session.run_config.pop("figure_placement", None)
            session.run_config.pop("figure_parent", None)
        else:
            # where the kept chapters' figures come from: a run that
            # resumes this revision adopts them again
            session.run_config["figure_parent"] = {"session_path": str(parent_path.resolve()),
                                                   "kept": list(kept_ids)}
        inherit_figure_first(self.config, session.run_config, mode)
        # 考察 (skill insight): this request's choice, not the parent's — the
        # resumed re-research reads it back (the old chapter is never carried:
        # only plan chapters are copied)
        from .revision import set_insight_record
        set_insight_record(session.run_config, self.config)
        # never inherit an earlier revision's material list
        session.run_config.pop("external_reports", None)
        if materials:
            session.run_config["external_reports"] = [m.info() for m in materials]
        locker = seed_locker(parent_evidence, session.session_id, out_dir)
        parent_evidence_ids = {e.id for e in locker.get_all_evidence()}
        parent_ev_ids["ids"] = parent_evidence_ids
        session_path = out_dir / f"session_{session.session_id}.json"
        saved: Dict[str, str] = {"session": str(session_path)}
        try:
            ev_path = locker.export_to_json()
            saved["evidence_json"] = str(ev_path)
        except Exception as e:  # noqa: BLE001 - the parent's evidence is optional
            ResearchWarnings.get_instance().add(
                "MEDIUM", "Revision", f"元の根拠を新しい調査に引き継げませんでした（{e}）")
        session.saved_artifacts = saved
        session.save(session_path)
        _progress(f"修正計画: 直す {len(rp.by_action('revise'))} 章・追加 "
                  f"{len(rp.by_action('add'))} 章・そのまま {len(rp.by_action('keep'))} 章", 3)

        self._revision_reference_docs = extra_docs
        try:
            result = self.run(query=parent.query, requirements=session.requirements,
                              additional_context=feedback_context,
                              progress_callback=progress_callback,
                              plan_review_callback=None, live_sink=live_sink,
                              cancel_event=cancel_event, resume_from=str(session_path))
        finally:
            self._revision_reference_docs = []
            self._revision_figures = None
        new_session = self.researcher.get_session() or session
        result["kind"] = "revision"
        result["revision"] = revision_summary(
            parent, new_session, rp, self.researcher.get_evidence_locker(),
            parent_job_id=parent_job_id, feedback=feedback, references=ref_info,
            parent_evidence_ids=parent_evidence_ids)
        result["revision"]["engine_rerun"] = False
        _external_result(result["revision"])
        return result

    def _create_engine_researcher(self, engine_id: str, raw_progress,
                                  cancel_check):
        """The Researcher-compatible driver for an external engine, or a
        ValueError naming what is missing (unknown / not installed engine,
        non-Web sources, no local server URL). Engine results are always
        rendered by the V1 generator (its chapter bodies are the engine's
        text; V2/V3 would rewrite them)."""
        from .engines import get_engine, engine_display_name
        from .engines.adapter import EngineResearcher
        from .engines.llm_profile import (llm_run_config, proxy_env,
                                          search_run_config)
        rc = self.config.research
        name = engine_display_name(engine_id)
        if rc.source_mode.uses_local_files:
            raise ValueError(
                f"{name} は手元の資料（source_mode={rc.source_mode.value}）を扱えません。"
                "使用する資料を「Web only」か「Listed URLs …」にするか、内蔵エンジンを選んでください")
        # EngineUnavailable (ValueError); the search client is lent to the
        # engines that search through this tool (Open Deep Research → MCP)
        engine = get_engine(engine_id, self.config, search_client=self.search_client)
        if self.config.report.generator_version != ReportGeneratorVersion.V1:
            old = self.config.report.generator_version.value
            ResearchWarnings.get_instance().add(
                "MEDIUM", "Engine",
                f"外部エンジン（{name}）の結果は V1 のレポート生成で出力します"
                f"（設定の {old} は使いません）")
            self.config.report.generator_version = ReportGeneratorVersion.V1
        llm = llm_run_config(self.config)                # ValueError: no local URL
        return EngineResearcher(
            engine,
            output_dir=self.config.report.output_dir,
            language=rc.language,
            llm_client=self.llm_client,
            search_client=self.search_client,
            progress_callback=self.progress_plan.research_callback(raw_progress),
            cancel_check=cancel_check,
            run_config=self._run_config_snapshot(),
            llm=llm,
            search=search_run_config(self.config),
            proxy_env=proxy_env(self.config),
            options=dict(rc.engine_options or {}),
            max_time_seconds=rc.engine_max_time_seconds,
            fetch_sources=True,
            parallel_max_workers=rc.parallel_max_workers,
            # 指定 URL: the engine researches those pages only (urls) or
            # those pages first plus the web (urls_web)
            source_urls=list(rc.source_urls or []) if rc.source_mode.uses_url_sources else [],
            complement_urls=(rc.source_mode == ResearchSourceMode.URLS_WEB),
        )

    def _url_sources_summary(self) -> Optional[Dict[str, Any]]:
        """What became of the user's 指定 URL (None unless that mode ran):
        requested / fetched / failed pages and how much evidence came from
        them."""
        rc = self.config.research
        if not getattr(rc.source_mode, "uses_url_sources", False):
            return None
        researcher = getattr(self, "researcher", None)
        out: Dict[str, Any] = {
            "mode": rc.source_mode.value,
            "requested": len(rc.source_urls or []),
            "crawl_depth": int(rc.url_crawl_depth or 0),
            "preferred_domains": list(rc.preferred_domains or []),
            "engine": getattr(self, "research_engine_id", "builtin"),
        }
        report = getattr(researcher, "url_source_report", None)
        if report:
            out.update({k: report.get(k) for k in ("fetched", "crawled", "pages", "failed")})
        try:
            locker = researcher.get_evidence_locker() if researcher is not None else None
            if locker is not None:
                out["evidence_count"] = sum(
                    1 for e in locker.get_all_evidence()
                    if getattr(e, "access_method", "") == "url"
                    or (getattr(e, "metadata", {}) or {}).get("source") == "url")
        except Exception:
            pass
        return out

    def _attach_imozuru(self) -> None:
        """Attach the 芋づる式 (imozuru) pre-pass to this run's researcher —
        called only when the option is on. It needs the built-in
        researcher and a source mode that searches the Web; otherwise it
        is skipped with a LOW warning and the research runs as usual."""
        rc = self.config.research
        self._imozuru_skip = None
        if not rc.source_mode.uses_web_search:
            self._imozuru_skip = "Webを使わない資料モードでは skill imozuru は実行しません"
        elif getattr(self, "research_engine_id", "builtin") != "builtin":
            self._imozuru_skip = "外部の調査エンジンでは skill imozuru は実行しません"
        if self._imozuru_skip:
            ResearchWarnings.get_instance().add(
                ResearchWarnings.LOW, "Imozuru", self._imozuru_skip)
            return
        r = self.researcher
        r.imozuru_chunks_per_section = rc.imozuru_chunks_per_section
        # the folder needs the session id, so the tracer is built by the
        # researcher right before it runs (module-level factory: a seam)
        r.imozuru_factory = lambda out_dir: build_imozuru_tracer(
            r.planning_llm, r._imozuru_search(), out_dir,
            max_rounds=rc.imozuru_max_rounds, max_sources=rc.imozuru_max_sources,
            max_seconds=rc.imozuru_max_seconds,
            chunks_per_section=rc.imozuru_chunks_per_section,
            cancel_check=r._check_cancel, progress=r._imozuru_progress)

    def _imozuru_summary(self) -> Optional[Dict[str, Any]]:
        """What the 芋づる式 pre-pass did (None unless the option is on):
        the tracer's summary (stop reason, rounds, counts, points located,
        folder) plus how much evidence came from its originals, or
        ``{"skipped": reason}``."""
        if not getattr(self.config.research, "imozuru", False):
            return None
        if getattr(self, "_imozuru_skip", None):
            return {"skipped": self._imozuru_skip}
        researcher = getattr(self, "researcher", None)
        summary = getattr(researcher, "imozuru_summary", None)
        if not summary:
            return None
        out = dict(summary)
        try:
            out.setdefault("folder", str(researcher._imozuru_dir()))
            locker = researcher.get_evidence_locker()
            if locker is not None:
                out["evidence_count"] = sum(
                    1 for e in locker.get_all_evidence()
                    if getattr(e, "access_method", "") == "imozuru")
        except Exception:
            pass
        return out

    def _engine_summary(self) -> Optional[Dict[str, Any]]:
        """What the external engine reported (None for the built-in loop)."""
        r = getattr(self, "researcher", None)
        if r is None or not hasattr(r, "engine_id"):
            return None
        from .engines.llm_profile import describe_profile
        result = getattr(r, "result", None)
        caps = getattr(r, "capabilities", None)
        return {
            "id": r.engine_id,
            "name": r.engine_name,
            "version": getattr(caps, "version", None),
            "elapsed_seconds": getattr(r, "engine_elapsed", None),
            "metrics": result.metrics.model_dump(mode="json") if result else None,
            "ingest": dict(getattr(r, "ingest_stats", None) or {}),
            "warnings": list(getattr(r, "engine_warnings", None) or []),
            "artifacts": dict(getattr(r, "engine_artifacts", None) or {}),
            "llm": describe_profile(getattr(r, "llm_run_config", None)),
            "resumed": dict(getattr(r, "resume_plan", None) or {}) or None,
        }

    def _status_axes(self, semantic_artifact_check=None,
                     semantic_drift: bool = False) -> Dict[str, str]:
        """Process / verification / quality — three independent facts.

        process:      completed | cancelled
        verification: performed | skipped | cancelled | timeout | failed
        quality:      passed | limitations | failed | unverified
        """
        outcome = getattr(self, "finalization_outcome", None) or {}
        decision = outcome.get("decision")
        verdict = outcome.get("verdict")
        verified_failed = bool(
            verdict is not None
            and getattr(getattr(verdict, "metrics", None),
                        "verification_failed", False))
        # a resumed run reuses the frozen body without its verdict: the
        # status saved with that body says whether the check had failed
        saved = outcome.get("restored_status") if outcome.get("restored") else None
        if isinstance(saved, dict) and saved.get("verification") == "failed":
            verified_failed = True

        if not self.config.enable_verification:
            verification = "skipped"
        elif not outcome:
            verification = "skipped"
        elif decision == "cancelled":
            verification = "cancelled"
        elif decision == "timeout":
            verification = "timeout"
        elif verified_failed:
            verification = "failed"
        else:
            verification = "performed"

        process = "cancelled" if decision == "cancelled" else "completed"

        if semantic_artifact_check == "fail" or semantic_drift:
            quality = "failed"
        elif verification != "performed":
            quality = "unverified"
        elif decision == "accept":
            quality = "passed"
        elif decision in ("finalize_with_limitations",):
            quality = "limitations"
        else:
            quality = "failed"
        return {"process": process, "verification": verification,
                "quality": quality, "decision": decision or "",
                "artifact_check": semantic_artifact_check or "skipped"}

    def concurrency_snapshot(self) -> Dict[str, Any]:
        """Configured vs MEASURED parallelism of the current run.

        configured.llm: the client-side cap on simultaneous LLM requests
        (local client ``max_concurrency``; cloud providers have no
        client cap, so the run-wide ``parallel_max_workers`` applies).
        activity: per-stage in-flight counts (active / peak / total) from
        the run's ActivityGauge; run_permits: the shared LLM+HTTP permits.
        """
        client = getattr(self, "llm_client", None)
        provider = None
        try:
            provider = self.config.api.provider.value
        except Exception:
            pass
        local_cap = getattr(client, "max_concurrency", None)
        workers = getattr(getattr(self.config, "research", None),
                          "parallel_max_workers", None)
        if provider == "local":
            llm_cap = local_cap if local_cap is not None else workers
        else:
            llm_cap = workers

        # Caps that bind SPECIFIC stages: a delegated / stage-override local
        # client serializes its own calls at its max_concurrency (default
        # 1) even when the main provider is cloud and shows "8" above.
        def _cap_of(client):
            if client is None:
                return llm_cap
            if getattr(client, "tripped", False):
                return llm_cap            # fell back to the main client
            local = getattr(client, "delegate", client)
            cap = getattr(local, "max_concurrency", "__none__")
            if cap == "__none__":
                return llm_cap            # cloud client: run-wide limit
            return cap if cap is not None else workers

        delegated: Dict[str, Any] = {}
        try:
            for key, client in self._delegated_clients():
                delegated[key] = _cap_of(client)
        except Exception:
            pass
        try:
            eval_llm, writing_llm = self._finalization_llms()
        except Exception:
            eval_llm, writing_llm = None, None
        gauge = getattr(self, "activity_gauge", None)
        limits = getattr(self, "run_limits", None)
        return {
            "provider": provider,
            "configured": {
                "llm": llm_cap,
                "local_concurrency": local_cap,
                "parallel_max_workers": workers,
                # effective caps of the verification / revision calls
                "verification_llm": _cap_of(eval_llm),
                "revision_llm": _cap_of(writing_llm),
                "delegated": delegated,
            },
            "activity": gauge.snapshot() if gauge is not None else {},
            "run_permits": {
                "active": limits.run_limiter.active if limits else 0,
                "peak": limits.run_peak if limits else 0,
                "limit": limits.parallel_max_workers if limits else workers,
            },
        }

    def _verification_snapshot(self) -> Optional[Dict[str, Any]]:
        vp = getattr(self, "verification_progress", None)
        if vp is None:
            return None
        try:
            return vp.snapshot()
        except Exception:
            return None

    def progress_snapshot(self) -> Optional[Dict[str, Any]]:
        """Overall progress of the current run: the stage slices decided
        at start, the current stage, the live overall value (moved by the
        verification counters while verifying) and the one-line activity
        (what is being done right now). None before run()."""
        plan = getattr(self, "progress_plan", None)
        if plan is None:
            return None
        snap = plan.snapshot(self._verification_snapshot())
        snap["activity"] = self.current_activity()
        return snap

    def current_activity(self) -> Optional[Dict[str, Any]]:
        """One line (Japanese) of what the run is doing RIGHT NOW, from the
        live run state: the chapter being researched / written, DeepThink
        progress, verification counters … Shown under the progress bars."""
        plan = getattr(self, "progress_plan", None)
        if plan is None:
            return None
        stage = plan.current
        researcher = getattr(self, "researcher", None)
        act = getattr(researcher, "current_activity", None) if researcher is not None else None
        detail: Dict[str, Any] = {}

        def _sec(a):
            s = str(a.get("section", ""))
            name = f"第{s}章" if "." not in s else f"{s} 節"
            title = a.get("title") or ""
            return f"{name}「{title}」" if title else name

        if stage == "plan":
            text = "調査計画（題名・目次・検索クエリ）を作成しています"
        elif stage == "research":
            if act and act.get("phase") == "engine":
                # an external engine: its stage, not a chapter of ours
                detail = dict(act)
                label = act.get("stage_label") or act.get("stage") or ""
                counts = (f"（{act.get('index')}/{act.get('total')}）"
                          if act.get("total") and act.get("index") else "")
                text = f"{act.get('engine')} が調査しています: {label}{counts}"
            elif act:
                detail = dict(act)
                counts = ""
                if act.get("total"):
                    counts = (f"（{act.get('index')}/{act.get('total')} 章目、"
                              f"完了 {act.get('done', 0)} 章）")
                phase = act.get("phase")
                running = [str(s) for s in (act.get("running") or [])]
                if phase == "write":
                    text = f"{_sec(act)}を執筆しています{counts}"
                elif phase == "gapfill":
                    text = f"{_sec(act)}の不足情報を追加調査しています（{act.get('round')} 回目）"
                elif phase == "summary":
                    text = "全章の要旨・結論を作成しています"
                elif phase == "figures":
                    # figure first: between the research and the writing
                    text = "調べた資料から各章で使う図を選び、図番号を決めています"
                elif len(running) >= 2:
                    text = (f"第{'・'.join(running)}章を並列に調査しています"
                            f"（完了 {act.get('done', 0)}/{act.get('total')} 章）")
                else:
                    text = f"{_sec(act)}の情報を検索・取得・抽出しています{counts}"
            else:
                text = "調査を準備しています"
        elif stage == "deep_think":
            note = getattr(self, "activity_note", "")
            text = "DeepThink で各章を推敲しています" + (f"（{note}）" if note else "")
        elif stage == "evidence_review":
            text = "収集した根拠を見直して各章を補強しています"
        elif stage == "fermi":
            text = "フェルミ推定を実行しています"
        elif stage == "figures":
            if self._planned_figures() is not None:
                text = "計画した図表を作成し、本文の「図N」と結び付けています"
            else:
                text = "数値データから図表を生成しています"
        elif stage == "insight":
            # 考察: the pass reports its step (lenses / checks done)
            text = getattr(self, "activity_note", "") or "台帳の数値を計算で突き合わせています"
        elif stage == "writing":
            total = None
            try:
                sess = researcher.get_session() if researcher is not None else None
                plan_obj = getattr(sess, "research_plan", None) if sess else None
                total = len(plan_obj.table_of_contents.items) if plan_obj else None
            except Exception:
                total = None
            done = None
            sink = getattr(self, "live_sink", None)
            try:
                # run() wraps the caller's sink in a CompositeSink: look
                # inside it for the one that keeps a snapshot (Web UI)
                candidates = list(getattr(sink, "sinks", None) or ([sink] if sink is not None else []))
                snap = next((s.snapshot() for s in candidates if hasattr(s, "snapshot")), None)
                if snap is not None:
                    done = len([1 for v in (snap.get("sections") or {}).values()
                                if (v or {}).get("text")])
            except Exception:
                done = None
            if total and done is not None and done < total:
                text = f"第{done + 1}章を執筆しています（{done}/{total} 章完了）"
            elif total and done is not None:
                text = f"全 {total} 章の執筆が終わり、レポートを組み立てています"
            else:
                text = "レポートを生成しています"
        elif stage == "verification":
            snap = self._verification_snapshot()
            if snap and snap.get("phase") not in (None, "idle"):
                label = snap.get("phase_label") or snap.get("phase")
                parts = []
                if snap.get("claims_total"):
                    parts.append(f"クレーム {snap.get('claims_done', 0)}/{snap.get('claims_total')}")
                if snap.get("max_rounds"):
                    parts.append(f"{snap.get('round') or 1}/{snap.get('max_rounds')} 周目")
                text = f"最終本文を検証しています: {label}" + (f"（{'、'.join(parts)}）" if parts else "")
            else:
                text = "最終本文の検証を準備しています"
        elif stage == "rendering":
            text = "最終文書を出力しています（図表の挿入・形式変換・保存）"
        elif stage == "done":
            text = "完了"
        else:
            text = ""
        out: Dict[str, Any] = {"stage": stage, "text": text}
        if detail:
            out["detail"] = detail
        return out

    def _warn_if_llm_serialized(self, snapshot: Dict[str, Any]) -> None:
        """A local server that never served two requests at once while
        the client was allowed to send several is worth a warning: the
        parallel setting is not taking effect server-side."""
        try:
            from .utils.helpers import ResearchWarnings
            configured = snapshot.get("configured") or {}
            activity = snapshot.get("activity") or {}
            llm = activity.get("llm") or {}
            verify = activity.get("verify") or {}
            if snapshot.get("provider") == "local":
                cap = configured.get("llm") or 1
                if cap > 1 and llm.get("total", 0) >= 10 and llm.get("peak", 0) <= 1:
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.MEDIUM, "LLM",
                        f"ローカルLLMの同時リクエスト上限は {cap} ですが、この実行で"
                        f"同時に処理された要求は最大 1 件でした（{llm.get('total')} 回）。"
                        "サーバー側が並列処理していない可能性があります（Ollama: "
                        "OLLAMA_NUM_PARALLEL、llama.cpp: -np、vLLM: --max-num-seqs を確認）。")
                elif cap == 1 and llm.get("total", 0) >= 10:
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.MEDIUM, "LLM",
                        f"ローカルLLMの同時リクエスト上限が 1（既定）のため、この実行の "
                        f"LLM 呼び出し {llm.get('total')} 回はすべて 1 本ずつ処理されました。"
                        "サーバーが複数リクエストを処理できるなら、⚙設定 → ローカルLLM →"
                        "「同時リクエスト上限」を上げると検証・執筆が並列になります。")
                return
            # cloud main provider with the verification / revision calls
            # delegated to a local server: its own cap binds those stages
            vcap = configured.get("verification_llm")
            if vcap == 1 and verify.get("total", 0) >= 10:
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM, "LLM",
                    f"検証の LLM 呼び出し（{verify.get('total')} 回）は、委譲先ローカルLLM の"
                    "同時リクエスト上限 1（既定）で 1 本ずつ処理されました。⚙設定 → "
                    "ローカルLLM →「同時リクエスト上限」を上げると検証が並列になります。")
        except Exception:
            pass

    def current_plan(self) -> Optional[Dict[str, Any]]:
        """The research plan as an OUTLINE (title, summary, table of
        contents with section numbers / titles / descriptions, search
        queries, key terms) once the researcher created or loaded it —
        the Web UI shows it during AND after the run. The chapter bodies
        the researcher stores on the TOC items are deliberately left out:
        this dict travels in every status poll and in the history ledger."""
        researcher = getattr(self, "researcher", None)
        if researcher is None:
            return None
        try:
            session = researcher.get_session()
            plan = getattr(session, "research_plan", None) if session else None
            if plan is None:
                return None
            full = plan.to_dict()
        except Exception:
            return None

        def _item(it):
            return {
                "section": it.get("section"), "title": it.get("title"),
                "description": it.get("description", ""),
                "status": it.get("status"),
                "subsections": [_item(s) for s in (it.get("subsections") or [])],
            }
        toc = full.get("table_of_contents") or {}
        return {
            "title": full.get("title"),
            "summary": full.get("summary"),
            "table_of_contents": {"items": [_item(i) for i in (toc.get("items") or [])]},
            "search_queries": list(full.get("search_queries") or []),
            "key_terms": list(full.get("key_terms") or []),
            "created_at": full.get("created_at"),
        }

    def current_saved_artifacts(self) -> Dict[str, str]:
        """Artifacts the researcher has ACTUALLY written so far (checkpoint
        files that exist on disk). Empty until the first checkpoint."""
        researcher = getattr(self, "researcher", None)
        if researcher is None:
            return {}
        try:
            session = researcher.get_session()
        except Exception:
            return {}
        if session is None:
            return {}
        return dict(getattr(session, "saved_artifacts", {}) or {})

    def request_cancel(self) -> None:
        """Cancel the running research (thread-safe, idempotent).

        Sets the run-level cancel event (checked at every progress event
        and stage boundary — no NEW LLM/search/fetch work starts after
        it) and requests the SAFE verification cancel so an in-flight
        finalization stops at its next checkpoint too.
        """
        event = getattr(self, "cancel_event", None)
        if event is not None:
            event.set()
        progress = getattr(self, "verification_progress", None)
        if progress is not None:
            try:
                progress.cancel()
            except Exception:
                pass

    def run(
        self,
        query: str,
        requirements: str = "",
        additional_context: str = "",
        additional_documents: List[str] = None,
        progress_callback: Callable[[str, float], None] = None,
        plan_review_callback: Callable = None,
        live_sink=None,
        cancel_event: Optional[threading.Event] = None,
        resume_from: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run the complete research workflow.

        Args:
            query: The research query/topic
            requirements: Specific research requirements
            additional_context: Additional context information
            additional_documents: List of paths to additional documents
            progress_callback: Callback function for progress updates
                              (message: str, percentage: float)
            plan_review_callback: Optional callback(plan, revise_fn) invoked
                after the research plan is generated, before research starts.
                When None and config.research.plan_review is True, a console
                prompt with a timeout (config.research.plan_review_timeout)
                is used in interactive sessions

        Returns:
            Dictionary containing:
            - session_id: Unique session identifier
            - report_path: Path to generated report
            - evidence_json: Path to evidence JSON file
            - evidence_csv: Path to evidence CSV file
            - verification_html: Path to verification report (if enabled)
            - session: ResearchSession object
            - evidence_locker: EvidenceLocker object
        """
        # Reset warning collector for this run (kept when another run is
        # already active, so parallel Web UI jobs don't wipe each other)
        ResearchWarnings.reset_if_idle()

        # --- run-level cancellation ------------------------------------
        # request_cancel() (GUI Stop / Web UI cancel) sets the event and
        # cancels verification; every progress event and every explicit
        # stage boundary is a checkpoint — after it fires, no NEW LLM /
        # search / fetch work starts and the run exits as CANCELLED with
        # its partial artifacts (never as a normal completion). Permits
        # are released by the leaf `finally` blocks as usual.
        self.cancel_event = cancel_event or threading.Event()

        def _cancel_checkpoint():
            if self.cancel_event.is_set():
                raise RunCancelled("cancelled by user")
        self._cancel_checkpoint = _cancel_checkpoint

        _user_progress_cb = progress_callback

        def progress_callback(message, percentage,
                              _cb=_user_progress_cb):
            _cancel_checkpoint()
            if _cb:
                _cb(message, percentage)

        # --- one overall 0–100 bar --------------------------------------
        # Every stage reports its OWN 0–100; the plan maps it onto that
        # stage's slice (weights depend on the enabled features), so the
        # bar reaches 100 only when the run is complete. `raw_progress`
        # receives overall values; `progress_callback` below takes
        # stage-relative ones (None = a note, negative = error marker).
        # A resumed run (also a revision's re-research) follows the 考察
        # (skill insight) and image-model choices its session records —
        # decided before the progress plan, which gives insight a slice
        recorded = self._recorded_run_config(resume_from) if resume_from else None
        if recorded is not None:
            from .revision import inherit_insight, inherit_vlm
            inherit_insight(self.config, recorded, "add")
            inherit_vlm(self.config, recorded, "add")
        from .utils.progress import ProgressPlan
        self.progress_plan = ProgressPlan.for_config(self.config)
        self.activity_note = ""
        # (a live run's own figure plan decides what the edits keep)
        self._verify_keeps_figure_refs = False
        raw_progress = progress_callback
        progress_callback = self.progress_plan.callback(raw_progress)
        # reports made AFTER a (possibly cancelled) verification, while the
        # partial artifacts are rendered: informational only, never a
        # cancel checkpoint — a cancelled run must still write its files
        quiet_progress = self.progress_plan.callback(_user_progress_cb)

        # --- measured stage timings (facts only; no speed-up claims) ----
        from .utils.timing import StageTimer
        self.timer = StageTimer()
        # --- report scale (saving / neutral; None = pro) -----------------
        # the ledger of the body / evidence / time budgets; its clock
        # starts here, at the start of the run
        # A resumed run (also the re-research of a revision, which resumes a
        # prepared session) works on chapters that already exist: it takes
        # the scale those were made with (absent = pro), never this
        # request's, and its clock continues where the interrupted run
        # stopped instead of starting a fresh time budget.
        carried_minutes = 0.0
        if resume_from:
            if recorded is not None:
                from .revision import inherit_figure_first, inherit_report_scale
                inherit_report_scale(self.config, recorded, "add")
                # figure first: the run being resumed decides (its chapters
                # were researched and written one way or the other)
                inherit_figure_first(self.config, recorded, "add")
                try:
                    carried_minutes = max(0.0, float(recorded.get("scale_elapsed_minutes") or 0))
                except (TypeError, ValueError):
                    carried_minutes = 0.0
        scale_settings = apply_report_scale(self.config)
        self.scale_budget = (ScaleBudget(scale_settings, clock=self.scale_clock,
                                         elapsed_minutes=carried_minutes)
                             if scale_settings.active else None)
        # --- page / extraction reuse cache (local disk, under output) ----
        from .research.fetch_cache import FetchCache
        rc_ = self.config.research
        cache_dir = getattr(rc_, "cache_dir", None) or \
            (Path(self.config.report.output_dir) / ".cache")
        self.fetch_cache = FetchCache(
            Path(cache_dir), max_age_hours=rc_.cache_max_age_hours,
            enabled=bool(rc_.cache_reuse))

        # --- run-scoped concurrency + token accounting ---
        # One RunLimits per run: every leaf LLM/HTTP call takes a composed
        # permit (run cap = parallel_max_workers, process cap = 16 shared
        # by all Web UI jobs in this server process). One run-local
        # TokenUsageStats per run: parallel jobs never mix their numbers
        # and another job's reset cannot clear them.
        from .utils.concurrency import RunLimits
        from .api.base import TokenUsageStats
        from .verification.runtime import VerificationProgress
        # live verification progress (phases / counters / cancel) — the
        # Web UI polls this and can request a safe cancellation
        self.verification_progress = VerificationProgress()
        from .utils.timing import StageTimings
        self.stage_timings = StageTimings()
        run_limits = RunLimits(self.config.research.parallel_max_workers)
        self.run_limits = run_limits
        # measured in-flight counts (llm / fetch / extract / verify) for
        # the UI's 設定 vs 実測 display; bound to this run's context
        from .utils.concurrency import bind_activity_gauge
        self.activity_gauge = bind_activity_gauge()
        run_token_stats = TokenUsageStats()
        self.run_token_stats = run_token_stats
        role_clients = list((getattr(self, "role_llm_clients", None) or {}).values())
        for _client in [self.llm_client, *self.stage_llm_clients.values(),
                        *role_clients]:
            try:
                _client.concurrency_limiter = run_limits
                _client.token_stats = run_token_stats
                _client.cancel_check = _cancel_checkpoint
                self._wire_retry(_client)
            except Exception:
                pass
        try:
            self.search_client.concurrency_limiter = run_limits
            self.search_client.cancel_check = _cancel_checkpoint
        except Exception:
            pass
        # image model (VLM): made on first need, once per run (and wired
        # like the clients above); nothing when both uses are off
        self._vlm_reset()

        # --- delegated local LLM (ロールルーティング / 工程別=ローカル) ---
        # announce it in the progress log and check the server ONCE now,
        # so a dead local server is reported before the research starts
        # instead of hours later
        self._announce_and_preflight_delegation(progress_callback)

        # Log informational note when both enhanced_synthesis and V2 two_phase are active
        if (self.config.research.use_enhanced_synthesis
                and self.config.report.generator_version == ReportGeneratorVersion.V2
                and self.config.report.v2_enable_two_phase):
            print("[Info] Both use_enhanced_synthesis and v2_enable_two_phase are active. "
                  "These are complementary: enhanced_synthesis improves information "
                  "gathering quality (research layer), while two_phase improves "
                  "report writing quality (report layer).")

        doc_contents = []
        if additional_documents:
            reader = DocumentReader()
            for doc_path in additional_documents:
                doc = reader.read_document(Path(doc_path))
                if not doc.error:
                    doc_contents.append({
                        "path": doc.filepath,
                        "title": doc.title or doc.filename,
                        "content": doc.content,
                    })

        # Initialize researcher with content filter
        content_filter = self._create_content_filter()
        # A tool instance can be run repeatedly. Reuse connections, never
        # the previous run's snapshots or cache counters for a new query.
        from .research.cache import CachedSearchClient
        if isinstance(self.search_client, CachedSearchClient):
            self.search_client = self.search_client._client

        # Plan review: explicit callback wins; otherwise use the console
        # prompt (with auto-continue timeout) when enabled in config
        if plan_review_callback is None and self.config.research.plan_review:
            from .utils.plan_review import make_console_plan_review_callback
            plan_review_callback = make_console_plan_review_callback(
                timeout=self.config.research.plan_review_timeout,
                language=self.config.research.language,
            )

        # An external research engine (GPT Researcher / Open Deep Research /
        # mock) replaces ONLY the research loop: EngineResearcher offers the
        # Researcher's surface and ingests the engine's report + sources
        # into the same session / evidence structures (see engines/).
        self.research_engine_id = str(getattr(rc_, "research_engine", "builtin")
                                      or "builtin")
        engine_researcher = None
        if self.research_engine_id != "builtin":
            engine_researcher = self._create_engine_researcher(
                self.research_engine_id, raw_progress, _cancel_checkpoint)
        self.researcher = engine_researcher or Researcher(
            llm_client=self.llm_client,
            search_client=self.search_client,
            min_iterations=self.config.research.min_iterations,
            max_iterations=self.config.research.max_iterations,
            max_queries_per_iteration=self.config.research.max_queries_per_iteration,
            max_pages_per_query=self.config.research.max_pages_per_query,
            language=self.config.research.language,
            output_dir=self.config.report.output_dir,
            # the researcher's 0–10 (plan) / 10–100 (loop) land on the
            # plan / research slices of the overall bar
            progress_callback=self.progress_plan.research_callback(raw_progress),
            extended_mode=self.config.research.extended_mode,
            crawl_max_pages=self.config.research.crawl_max_pages,
            crawl_max_depth=self.config.research.crawl_max_depth,
            crawl_max_sites=self.config.research.crawl_max_sites,
            crawl_relevance_threshold=self.config.research.crawl_relevance_threshold,
            use_enhanced_synthesis=self.config.research.use_enhanced_synthesis,
            content_filter=content_filter,
            filter_mode=self.config.research.content_filter_mode.value,
            crawl_mode=self.config.research.crawl_mode,
            fast_crawl_workers=self.config.research.fast_crawl_workers,
            parallel_max_workers=self.config.research.parallel_max_workers,
            section_workers=getattr(self.config.research,
                                    "research_section_workers", 1),
            fast_crawl_batch_size=self.config.research.fast_crawl_batch_size,
            ai_crawl_max_total_pages=self.config.research.ai_crawl_max_total_pages,
            ai_crawl_max_depth=self.config.research.ai_crawl_max_depth,
            ai_crawl_site_depth=self.config.research.ai_crawl_site_depth,
            ai_crawl_max_llm_calls=self.config.research.ai_crawl_max_llm_calls,
            ai_crawl_max_pages_per_domain=self.config.research.ai_crawl_max_pages_per_domain,
            ai_crawl_politeness_delay=self.config.research.ai_crawl_politeness_delay,
            selenium_headless=self.config.search.headless,
            selenium_browser=self.config.search.browser,
            selenium_proxies=self.config.proxy.get_proxies_dict(),
            selenium_verify_ssl=self.config.proxy.verify_ssl,
            selenium_driver_path=self.config.search.driver_path,
            importance_threshold=self.config.research.importance_threshold,
            min_high_importance_sources=self.config.research.min_high_importance_sources,
            max_gap_fill_rounds=self.config.research.max_gap_fill_rounds,
            planning_llm=self.stage_llm_clients.get("planning"),
            crawling_llm=self.stage_llm_clients.get("crawling"),
            evaluation_llm=self.stage_llm_clients.get("evaluation"),
            writing_llm=self.stage_llm_clients.get("writing"),
            source_mode=self.config.research.source_mode,
            multilingual_config=self.config.multilingual if self.config.multilingual.enabled else None,
            max_content_length=self.config.research.max_content_length,
            target_pages=self.config.report.target_pages,
            # the WRITING target (fixed-mode target / target_characters /
            # target_pages, clamped under the hard ceiling): the
            # research-stage writer drafts every section body, so it must
            # see the size the user asked for. The ceiling goes separately
            # as a bound — on its own it is never a size to fill.
            target_characters=self.config.report.writing_target_chars(
                self.config.research.language),
            max_body_chars=self.config.report.writing_ceiling_chars(),
            deep_think_share=self._deep_think_share(),
            # page extraction cost (None / 8 = the defaults)
            extraction_max_tokens=self.config.research.extraction_max_tokens,
            extraction_max_chunks=self.config.research.extraction_max_chunks,
            plan_review_callback=plan_review_callback,
            cancel_check=_cancel_checkpoint,
            run_config=self._run_config_snapshot(),
            fetch_cache=self.fetch_cache,
            refresh_fetched=bool(rc_.refresh_fetched),
            source_urls=list(rc_.source_urls or []),
            url_crawl_depth=rc_.url_crawl_depth,
            url_max_pages=rc_.url_max_pages,
            preferred_domains=list(rc_.preferred_domains or []),
            # feedback revision: pages of the earlier research as documents
            reference_documents=list(getattr(self, "_revision_reference_docs", None) or []),
            # report scale ledger (None = full: the classic loop)
            scale=self.scale_budget,
        )

        # figure first: the coordinator joins the built-in research loop
        # (never an external engine: resolve_figure_first is False there)
        figure_first = self._figure_first_setup(resume_from, _cancel_checkpoint)
        if figure_first is not None and hasattr(self.researcher, "set_figure_first"):
            self.researcher.set_figure_first(figure_first)
            if resume_from:
                # the ledger of the interrupted run is loaded, never
                # rebuilt (the chapter catalogs it came from are not kept)
                _sid = self._recorded_session_id(resume_from)
                _ledger_path = self._figure_first_ledger_path(_sid) if _sid else None
                if _ledger_path is not None and _ledger_path.is_file():
                    try:
                        from .claims_ledger import ClaimsLedger
                        self.researcher.claims_ledger = ClaimsLedger.load(_ledger_path)
                        figure_first.set_ledger(self.researcher.claims_ledger)
                    except Exception as e:
                        print(f"[FigureFirst] claims ledger unreadable ({e}); it is rebuilt")
        elif figure_first is not None:
            self.figure_first = figure_first = None

        self.researcher.cancel_check = _cancel_checkpoint
        for worker_name in ("content_extractor", "fast_crawler"):
            worker = getattr(self.researcher, worker_name, None)
            if worker is not None:
                worker.cancel_check = _cancel_checkpoint

        # 芋づる式 (imozuru): attached only when switched on
        if getattr(rc_, "imozuru", False):
            self._attach_imozuru()

        # Conduct research. On cancel/error the researcher has ALREADY
        # persisted an atomic checkpoint (bodies, evidence, stage); the
        # artifacts it actually wrote are exposed for the UI before the
        # exception propagates — a cancelled run reports what was saved,
        # never "saved" for files that do not exist.
        self.partial_artifacts = {}
        self.partial_research = None
        self.timer.start("research")
        try:
            if resume_from:
                # GUI/CLI resume: completed sections are reused verbatim,
                # only unfinished ones are researched (see Researcher)
                session = self.stage_timings.call(
                    "research", self.researcher.resume_research, Path(resume_from))
                self.resume_plan = getattr(self.researcher, "resume_plan", None)
            else:
                session = self.stage_timings.call("research", self.researcher.conduct_research,
                    query=query,
                    requirements=requirements,
                    additional_context=additional_context,
                    additional_documents=doc_contents,
                )
        except (RunCancelled, Exception):
            self.timer.stop("research", interrupted=True)
            sess = self.researcher.get_session()
            if sess is not None:
                self.partial_artifacts = dict(sess.saved_artifacts)
                self.partial_session_id = sess.session_id
                # figure first: chapters may be researched but not written.
                # Exposed only then, so a run without researched-but-
                # unwritten chapters (pro, figure first off) reports
                # exactly what it reported before.
                _progress = research_progress(sess)
                if _progress.get("unwritten"):
                    self.partial_research = _progress
            raise
        self.timer.stop("research")
        # the engine's own warnings (missing metrics, unread sources, …)
        # join the run's 要確認事項
        for _w in list(getattr(self.researcher, "engine_warnings", None) or []):
            ResearchWarnings.get_instance().add(
                "LOW", f"Engine:{self.research_engine_id}", str(_w))

        evidence_locker = self.researcher.get_evidence_locker()
        research_search = getattr(self.researcher, "search", None)
        if research_search is not None:
            self.search_client = research_search
        # a resumed session may still hold the 考察 / 付録E chapter of the
        # interrupted run: never seen by DeepThink, Fermi or the figures —
        # it is rebuilt from its record (no-op when nothing is marked)
        self._drop_layer_chapters(session)
        # figure first: ledger on disk, a reloaded plan bound to the session
        self._figure_first_after_research(session, evidence_locker)

        # --- stage checkpoints (resume after a crash / disconnect) ------
        # run_state_<id>.json records every stage that completed and its
        # artifacts; a resumed run skips those stages. The research loop
        # keeps its own per-section checkpoints (handled above).
        from .utils.run_state import RunState
        state_path = (Path(self.config.report.output_dir)
                      / f"run_state_{session.session_id}.json")
        self._resuming = bool(resume_from)
        self.run_state = RunState.load(state_path) if resume_from else RunState(state_path)
        if not self.run_state.done("research"):
            self.run_state.mark(
                "research",
                session=(getattr(session, "saved_artifacts", {}) or {}).get("session"),
                evidence_json=(getattr(session, "saved_artifacts", {}) or {}).get("evidence_json"))

        # --- live report sinks (Web UI preview and/or Word COM) ---
        # Everything emitted before on_finalized is a watermarked DRAFT;
        # the verified final body replaces it at freeze.
        self.finalization_outcome = None
        live_sink = self._build_live_sink(live_sink, session)
        self.live_sink = live_sink
        if live_sink is not None and session.research_plan:
            toc = [{"section": it.section, "title": it.title}
                   for it in (session.research_plan.table_of_contents
                              .get_flat_sections())]
            live_sink.on_plan(session.research_plan.title, toc)

        # Character/page targets are RENDERING preferences, never a search
        # trigger: a shortfall is only noted here. Missing information is
        # researched exclusively through the Coverage Ledger (critical
        # requirement gaps) inside the finalization loop; a still-short
        # but complete body ends with limitations, not padding.
        # (Measured after the DeepThink stage below: with DeepThink on the
        # research-stage writer leaves part of each share for the appended
        # conclusion, so the drafts alone always look short.)
        _cancel_checkpoint()      # stage boundary: research finished

        # Save pre-DeepThink content snapshot for Fermi estimation context.
        # DeepThink modifies session.section_contents in place, which could
        # bias Fermi estimation toward DeepThink's reasoning rather than
        # raw evidence. We preserve the original content for Fermi's context.
        _pre_deep_think_content = None
        if self.config.deep_think.enabled and self.config.fermi_estimation.enabled:
            import copy
            _pre_deep_think_content = copy.deepcopy(session.section_contents)

        # Apply DeepThink processing if enabled
        deep_think_results = None
        if self.config.deep_think.enabled and self.deep_think_processor:
            self.progress_plan.enter("deep_think")
            if self._skip_stage("deep_think", progress_callback,
                                require=str(self._stage_json_path("deep_think"))):
                deep_think_results = self._load_stage_json("deep_think")
            elif self._scale_time_skip("deep_think"):
                pass        # report scale: past the time budget
            else:
                session, deep_think_results = self.stage_timings.call("deep_think", self._apply_deep_think,
                    session=session,
                    evidence_locker=evidence_locker,
                    progress_callback=progress_callback,
                )
                self._mark_stage("deep_think",
                                 deep_think=self._save_stage_json("deep_think", deep_think_results))

        self._note_length_shortfall(session, progress_callback)

        # Evidence export happens AFTER report finalization (further below)
        # so that evidence added by the final research rounds is included
        # in the JSON/CSV exports and the references registry.
        evidence_json = None
        evidence_csv = None

        # ------------------------------------------------------------------
        # Pipeline ordering (finalization spec):
        #   ALL report versions (V1 / V2 / V3) run the SAME finalization
        #   pipeline on the common chapter form:
        #     generation result -> {section_id: text} -> verify -> decide
        #     -> act -> re-verify -> freeze -> deterministic render.
        #   V1: enhancement first, then finalization right before render
        #       (after the Fermi section joined the body).
        #   V2/V3: chapter generation, then finalization of the final
        #       candidate body (with Fermi/glossary/warnings already in
        #       it), then deterministic rendering.
        # ------------------------------------------------------------------
        verification_html = None
        verification_result = None
        legacy_v1 = (self.config.report.generator_version
                     == ReportGeneratorVersion.V1)

        if legacy_v1:
            self.progress_plan.enter("evidence_review")
            if self._skip_stage("evidence_review", progress_callback):
                pass        # the reviewed sections are in the saved session
            elif self.scale_budget is not None:
                # report scale: the enhancement adds text without a cap —
                # the sections stay as the research stage wrote them
                print("[Scale] evidence enhancement is off "
                      f"(report scale: {self.scale_budget.settings.scale})")
                self.scale_budget.skip_stage("evidence_enhancement")
                self._mark_stage("evidence_review")
            else:
                if progress_callback:
                    progress_callback(
                        "Reviewing all evidence for report enhancement...", 0)
                session = self.stage_timings.call("evidence_enhancement", self._enhance_sections_with_full_evidence,
                    session=session,
                    evidence_locker=evidence_locker,
                    query=query,
                )
                self._mark_stage("evidence_review")
            # live report: V1 section drafts become visible here
            if live_sink is not None:
                for _sid, _sdata in session.section_contents.items():
                    if _sid.startswith("_") or not _sdata.get("content"):
                        continue
                    live_sink.on_section(_sid, _sdata.get("title", _sid),
                                         _sdata["content"], draft=True)
            # V1 verification now runs through the SAME finalization
            # pipeline as V2/V3 — in the V1 branch below, after the Fermi
            # section exists, immediately before rendering.

        # Generate report (the generator is created here; the writing
        # stage itself starts later, after Fermi / figures)
        if progress_callback:
            progress_callback("Preparing report generation...", None)

        generator, version_tag = _create_report_generator(
            config=self.config,
            llm_client=self.stage_llm_clients.get("writing", self.llm_client),
            output_dir=self.config.report.output_dir / "reports",
        )
        self.report_generator = generator
        # live report: V2/V3 emit every chapter draft/update as it is
        # written (V1 sections were emitted after enhancement above)
        if hasattr(generator, "live_sink"):
            generator.live_sink = live_sink
        # figure first: V2/V3 rewrite the chapters — each prompt gets the
        # chapter's figure brief; every renderer gets the registry
        self._figure_first_briefs(generator)
        if self._planned_figures() is not None:
            generator.figure_registry = self._planned_figures().registry

        # Stage-1 adaptive length: the pre-draft allocation from the
        # research plan feeds draft generation (audit item 10). V2/V3
        # accept per-section character targets; V1 keeps its
        # synthesis-side length control and is covered by stages 2-3 in
        # the finalization loop.
        if version_tag in ("v2", "v3") and session.research_plan:
            from .report.length_planner import LengthPlanner
            rp = self.config.report
            stage1 = LengthPlanner(
                language=self.config.research.language,
                length_mode=rp.length_mode,
                preferred_body_chars=(rp.preferred_body_chars
                                      or rp.target_characters),
                hard_min_body_chars=rp.hard_min_body_chars,
                hard_max_body_chars=rp.hard_max_body_chars,
                length_tolerance=rp.length_tolerance,
            )
            plan_sections = [
                {"section": it.section, "title": it.title}
                for it in (session.research_plan.table_of_contents
                           .get_flat_sections())]
            stage1_plans = stage1.initial_allocation(plan_sections)
            generator.section_char_targets = {
                sid: p.provisional_chars for sid, p in stage1_plans.items()}
            if self.scale_budget is not None:
                # report scale: each chapter is written to the target its
                # evidence supports (never above its share of the budget)
                generator.section_char_targets.update({
                    rec.section_id: rec.target_chars
                    for rec in self.scale_budget.sections() if rec.target_chars})

        # --- Run Fermi estimation early (before report save) ---
        # This must happen before DOCX/PDF conversion so that the Fermi
        # section is included in non-text formats.
        fermi_results = None
        fermi_markdown = ""
        if self.config.fermi_estimation.enabled:
            self.progress_plan.enter("fermi")
            saved_fermi = (self._load_stage_json("fermi")
                           if self._skip_stage("fermi", progress_callback,
                                               require=str(self._stage_json_path("fermi")))
                           else None)
            if isinstance(saved_fermi, dict):
                fermi_results = saved_fermi.get("results")
                fermi_markdown = saved_fermi.get("markdown") or ""
            elif self._scale_time_skip("fermi"):
                pass        # report scale: past the time budget
            else:
                if progress_callback:
                    progress_callback("Running Fermi estimation...", 0)

                fermi_results, fermi_markdown = self.stage_timings.call("fermi", self._run_fermi_estimation,
                    session=session,
                    evidence_locker=evidence_locker,
                    query=query,
                    pre_deep_think_content=_pre_deep_think_content,
                )
                self._mark_stage("fermi", fermi=self._save_stage_json(
                    "fermi", {"results": fermi_results, "markdown": fermi_markdown}))

        # --- ALL semantic figure work happens BEFORE finalization -------
        # Chart data, titles, captions and table cells are generated (and
        # PNGs rendered) here, so the figure semantics join the body for
        # verification and are FROZEN with it. After the freeze, figures
        # are only INSERTED deterministically.
        figure_collection = None
        fig_generator = None
        figures_embedded = False       # V1 PDF / HTML and V2 HTML place the figures while rendering
        v2_figures_placed = 0
        v2_tables: list = []
        if self.config.report.auto_figures:
            self.progress_plan.enter("figures")
            # image model: made here too when the figures are restored (a
            # resume makes no VLM call; 付録E is rebuilt from the figures)
            self._vision_use()
            figures_dir = Path(self.config.report.output_dir) / "reports" / "figures"
            collection_path = figures_dir / "figures_tables.json"
            figures_artifact = self.run_state.artifact("figures") if self.run_state else None
            if self._skip_stage("figures", progress_callback, require=figures_artifact):
                if figures_artifact:
                    figure_collection, fig_generator = self._restore_figures(Path(figures_artifact))
                    figure_collection = self._figure_first_sync(figure_collection, fig_generator)
                else:
                    # the earlier attempt produced no figures: nothing to
                    # restore (and nothing to regenerate)
                    figure_collection, fig_generator = None, None
            else:
                if progress_callback:
                    progress_callback("Generating figures and tables...", 0)
                try:
                    figure_collection, fig_generator = \
                        self.stage_timings.call("figures", self._generate_figure_collection,
                            session=session, evidence_locker=evidence_locker)
                except Exception as e:
                    print(f"[AutoFigures] Failed with error: {e}. "
                          f"Continuing without figures.")
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.MEDIUM, "AutoFigures",
                        f"Figure/table generation failed entirely. Report will "
                        f"not contain auto-generated figures or tables. "
                        f"Error: {e}",
                    )
                    figure_collection, fig_generator = None, None
                # the generated collection on disk: a resumed run reuses
                # the rendered PNGs / tables instead of regenerating them
                if figure_collection is not None and fig_generator is not None:
                    try:
                        figures_dir.mkdir(parents=True, exist_ok=True)
                        fig_generator.export_collection(figure_collection, collection_path)
                        self._mark_stage("figures", figures=collection_path)
                    except Exception as e:
                        print(f"[AutoFigures] collection export failed: {e}")
                else:
                    self._mark_stage("figures")

        # --- 考察 (skill insight): calculations + other viewpoints ---------
        # Between the figures and the writing: the ledger, the locker and
        # the numbers exist; nothing is verified yet and the warnings
        # appendix has not taken its snapshot. Off = nothing runs (no file,
        # key, slice or result key).
        insight_record = None
        insight_key = None
        self._insight_files = {}
        self._insight_failed = ""
        self._insight_reused = False
        if self._insight_enabled():
            self.progress_plan.enter("insight")
            insight_record = self._run_insight_stage(
                session, evidence_locker, query, progress_callback)
        elif getattr(self.config.research, "insight", False):
            self._insight_warn(ResearchWarnings.LOW,
                               "外部の調査エンジンでは skill insight（考察）は実行しません")

        extras_flags = {}
        semantic_freeze_hash = None
        result = None      # V2/V3 GenerationResult (V1 writes from the session)
        if not self.config.enable_verification:
            self._annotate_evidence(evidence_locker)    # no verification to wait for
        if version_tag == "v3":
            # V3: DOCX-native generation flow
            self.progress_plan.enter("writing")
            if progress_callback:
                progress_callback("Generating report...", 0)
            result = self.stage_timings.call("writing", generator.generate_report,
                research_topic=query,
                research_plan=session.research_plan,
                section_contents=session.section_contents,
            )
            # the generated title is printed above the body (not part of it)
            self._report_titles = [getattr(getattr(result, "context", None), "report_title", "") or ""]
            # figure first: the summary's key numbers / key figure open the report
            key_numbers_key = self._add_key_numbers_chapter(result, session, figure_collection)
            # 考察: after the body chapters (render-only, claim-exempt)
            insight_key = self._attach_insight_chapter(result, session, insight_record,
                                                       evidence_locker)

            # Finalization loop: verify the final candidate body — with
            # Fermi / glossary / warnings / FIGURE SEMANTICS already IN
            # it — and only then freeze it (V3 rendering is deterministic)
            if self.config.enable_verification:
                extra_chapters, extras_flags = self._build_extra_chapters(
                    generator, result, fermi_markdown,
                    figure_collection=figure_collection)
                self.progress_plan.enter("verification")
                if self._skip_stage("verification", progress_callback) and \
                        self._restore_finalization(session, result, evidence_locker):
                    verification_result = None
                    verification_html = self._restored_verification_html
                    fermi_markdown = ""        # the frozen body already has it
                else:
                    verification_result, verification_html = \
                        self.stage_timings.call("verification", self._run_finalization_loop,
                            result=result,
                            session=session,
                            evidence_locker=evidence_locker,
                            query=query,
                            requirements=requirements,
                            progress_callback=progress_callback,
                            extra_chapters=extra_chapters,
                            render_only=[extras_flags.get("figures_key"), key_numbers_key],
                            citation_exempt=[key_numbers_key]
                            + self._layer_keys(extras_flags.get("vlm_key")),
                            **({"claim_exempt": self._layer_keys(insight_key,
                                                                 extras_flags.get("vlm_key"))}
                               if insight_key or extras_flags.get("vlm_key") else {}),
                        )
                    if extras_flags.get("fermi"):
                        fermi_markdown = ""    # already in the verified body
                    self._mark_verification_done(session, verification_html)
                # figure first: the final text decides which figures stay
                # in the body — before the freeze
                figure_collection = self._figure_first_reconcile(
                    {sid: ch.content for sid, ch in result.chapters.items()},
                    figure_collection, fig_generator)
                semantic_freeze_hash = self._freeze_semantics(
                    {sid: ch.content for sid, ch in result.chapters.items()},
                    figure_collection)
            else:
                figure_collection = self._figure_first_reconcile(
                    {sid: ch.content for sid, ch in result.chapters.items()},
                    figure_collection, fig_generator)
                # 付録E (image model's estimates): a chapter of its own
                self._add_image_estimate_chapter(result, figure_collection)
                self._insight_checkpoint(insight_key)

            # Warnings text for the DOCX: with a FROZEN body nothing is
            # appended after the freeze (the verified snapshot is already
            # in the body; later warnings are run metadata only).
            warnings_text = ""
            warnings_collector = ResearchWarnings.get_instance()
            if warnings_collector.has_warnings() and \
                    not semantic_freeze_hash:
                language = getattr(self.config.research, "language", "en")
                warnings_text = warnings_collector.to_report_section(language)

            # Build DOCX directly via python-docx API
            output_dir = self.config.report.output_dir / "reports"
            self.progress_plan.enter("rendering")
            quiet_progress("Rendering the final document...", 0)
            report_path = self.stage_timings.call("rendering", generator.generate_and_save,
                result=result,
                output_dir=output_dir,
                filename=f"report_{session.session_id}",
                evidence_locker=evidence_locker,
                figure_collection=figure_collection,
                include_glossary=(self.config.report.v2_include_glossary
                                  and not extras_flags.get("glossary")),
                fermi_markdown=fermi_markdown,
                warnings_text=warnings_text,
                **({"figure_registry": self._planned_figures().registry}
                   if self._planned_figures() is not None else {}),
            )

        elif version_tag == "v2":
            # V2: Use new generation flow
            self.progress_plan.enter("writing")
            if progress_callback:
                progress_callback("Generating report...", 0)
            result = self.stage_timings.call("writing", generator.generate_report,
                research_topic=query,
                research_plan=session.research_plan,
                section_contents=session.section_contents,
            )
            # the generated title is printed above the body (not part of it)
            self._report_titles = [getattr(getattr(result, "context", None), "report_title", "") or ""]
            # figure first: the summary's key numbers / key figure open the report
            key_numbers_key = self._add_key_numbers_chapter(result, session, figure_collection)
            # 考察: after the body chapters (render-only, claim-exempt)
            insight_key = self._attach_insight_chapter(result, session, insight_record,
                                                       evidence_locker)

            # Finalization loop: verify the final candidate body — with
            # Fermi / glossary / warnings already IN it — act on
            # structured findings (research / rewrite / compress /
            # finalize-with-limitations), re-verify after every change,
            # then FREEZE. Everything after this point is deterministic
            # rendering (markdown assembly, format conversion).
            if self.config.enable_verification:
                extra_chapters, extras_flags = self._build_extra_chapters(
                    generator, result, fermi_markdown,
                    figure_collection=figure_collection)
                self.progress_plan.enter("verification")
                if self._skip_stage("verification", progress_callback) and \
                        self._restore_finalization(session, result, evidence_locker):
                    verification_result = None
                    verification_html = self._restored_verification_html
                    fermi_markdown = ""        # the frozen body already has it
                else:
                    verification_result, verification_html = \
                        self.stage_timings.call("verification", self._run_finalization_loop,
                            result=result,
                            session=session,
                            evidence_locker=evidence_locker,
                            query=query,
                            requirements=requirements,
                            progress_callback=progress_callback,
                            extra_chapters=extra_chapters,
                            render_only=[extras_flags.get("figures_key"), key_numbers_key],
                            citation_exempt=[key_numbers_key]
                            + self._layer_keys(extras_flags.get("vlm_key")),
                            **({"claim_exempt": self._layer_keys(insight_key,
                                                                 extras_flags.get("vlm_key"))}
                               if insight_key or extras_flags.get("vlm_key") else {}),
                        )
                    if extras_flags.get("fermi"):
                        fermi_markdown = ""    # already in the verified body
                    self._mark_verification_done(session, verification_html)
                # figure first: the final text decides which figures stay
                # in the body — before the freeze
                figure_collection = self._figure_first_reconcile(
                    {sid: ch.content for sid, ch in result.chapters.items()},
                    figure_collection, fig_generator)
                semantic_freeze_hash = self._freeze_semantics(
                    {sid: ch.content for sid, ch in result.chapters.items()},
                    figure_collection)
            else:
                figure_collection = self._figure_first_reconcile(
                    {sid: ch.content for sid, ch in result.chapters.items()},
                    figure_collection, fig_generator)
                # 付録E (image model's estimates): a chapter of its own
                self._add_image_estimate_chapter(result, figure_collection)
                self._insight_checkpoint(insight_key)

            # Generate final document as markdown
            self.progress_plan.enter("rendering")
            quiet_progress("Rendering the final document...", 0)
            final_doc = self.stage_timings.call("rendering", generator.generate_final_document,
                result,
                include_glossary=(self.config.report.v2_include_glossary
                                  and not extras_flags.get("glossary")),
                evidence_locker=evidence_locker,
            )

            # Append Fermi estimation to markdown BEFORE format conversion
            # (only when the finalization did not already verify it)
            if fermi_markdown:
                final_doc += fermi_markdown

            # Warnings: with a FROZEN body nothing is appended after the
            # freeze — the verified snapshot (if any) is already in the
            # body, and warnings raised later are OPERATIONAL metadata
            # (result["warnings"] / GUI), never unverified report text.
            warnings_collector = ResearchWarnings.get_instance()
            if warnings_collector.has_warnings() and \
                    not semantic_freeze_hash:
                language = getattr(self.config.research, "language", "en")
                final_doc += warnings_collector.to_report_section(language)

            # V2 HTML / PDF: the charts and images go into the markdown before
            # it is converted, then are embedded in the page / drawn into the
            # PDF (the post-render insertion cannot edit V2's HTML or a PDF)
            fmt_value = str(getattr(self.config.report.format, "value",
                                    self.config.report.format)).lower()
            # the tables reach the page through the verified 図表一覧 when there
            # is one; without verification they are inserted here
            v2_tables = [] if (figure_collection is None or extras_flags.get("figures_key")) \
                else list(figure_collection.tables)
            v2_html_figures = (fmt_value in ("html", "pdf") and figure_collection is not None
                               and fig_generator is not None
                               and bool(figure_collection.figures or figure_collection.charts or v2_tables))
            if v2_html_figures:
                from .report.figure_table_generator import FigureTableCollection
                final_doc = fig_generator.add_figures_to_markdown(final_doc, FigureTableCollection(
                    figures=list(figure_collection.figures), charts=list(figure_collection.charts),
                    tables=v2_tables))

            # Save to file in the configured format (DOCX/PDF/HTML/MD)
            output_dir = self.config.report.output_dir / "reports"
            report_path = self.stage_timings.call("rendering", generator.save_report,
                markdown_content=final_doc,
                output_dir=output_dir,
                filename=f"report_{session.session_id}",
                format=self.config.report.format,
                strict_format=self.config.report.strict_format,
            )
            if v2_html_figures and Path(report_path).suffix.lower() == ".html":
                figures_embedded = True        # the post-render insertion must not run again
                try:
                    page = Path(report_path).read_text(encoding="utf-8")
                    page = fig_generator._embed_images_in_html(page, figure_collection)
                    Path(report_path).write_text(page, encoding="utf-8")
                    v2_figures_placed = page.count('src="data:image') + sum(
                        1 for t in v2_tables if t.title and t.title in page)
                except Exception as e:
                    print(f"[AutoFigures] embedding figures in the V2 HTML failed: {e}")
            elif v2_html_figures or (figure_collection is not None and fmt_value == "pdf"):
                # PDF — or the Markdown it fell back to: the figures are
                # already in it, the post-render insertion (which cannot
                # edit a PDF) must not run again
                figures_embedded = True
                if not v2_html_figures:
                    images = 0
                elif Path(report_path).suffix.lower() == ".pdf":
                    images = int(getattr(generator, "pdf_images_embedded", 0) or 0)
                else:
                    images = sum(1 for f in list(figure_collection.figures) + list(figure_collection.charts)
                                 if f.image_path and Path(f.image_path).exists())
                v2_figures_placed = images + sum(
                    1 for t in v2_tables if t.title and t.title in final_doc)
        else:
            # V1: common finalization on the session sections BEFORE the
            # deterministic render. The Fermi section joins the body
            # first so it is part of what gets verified (audit item 5).
            # 考察: a session entry after the body chapters (the V1 renderer
            # prints entries outside the plan in insertion order)
            insight_key = self._attach_insight_chapter(None, session, insight_record,
                                                       evidence_locker)
            finalized = False
            if self.config.enable_verification:
                if fermi_markdown:
                    # never appended to a layer chapter (考察 / 付録E)
                    v1_keys = [k for k in session.section_contents
                               if not k.startswith("_")
                               and not self._is_layer_chapter(session.section_contents[k])]
                    if v1_keys:
                        last = v1_keys[-1]
                        prev = session.section_contents[last].get("content", "")
                        session.section_contents[last]["content"] = (
                            prev.rstrip() + "\n" + fermi_markdown)
                        fermi_markdown = ""
                self.progress_plan.enter("verification")
                if self._skip_stage("verification", progress_callback) and \
                        self._restore_finalization(session, None, evidence_locker):
                    verification_result = None
                    verification_html = self._restored_verification_html
                else:
                    # 付録E (image model's estimates): verified after 付録D
                    # as a render-only, citation- and claim-exempt chapter
                    vlm_appendix = self._image_estimate_appendix(figure_collection)
                    verification_result, verification_html = \
                        self.stage_timings.call("verification", self._run_finalization_v1,
                            session=session,
                            evidence_locker=evidence_locker,
                            query=query,
                            requirements=requirements,
                            progress_callback=progress_callback,
                            figure_collection=figure_collection,
                            **({"vlm_appendix": vlm_appendix[1]} if vlm_appendix else {}),
                        )
                    self._mark_verification_done(session, verification_html)
                finalized = True
                # figure first: the final text decides which figures stay
                # in the body — before the freeze
                figure_collection = self._figure_first_reconcile(
                    {sid: sd.get("content", "")
                     for sid, sd in session.section_contents.items()
                     if not sid.startswith("_") and sd.get("content")},
                    figure_collection, fig_generator)
                # V1 stores the executive summary / key findings OUTSIDE
                # the chapter map — they are semantic content the reader
                # sees, so they join the freeze as manifest extras
                semantic_freeze_hash = self._freeze_semantics(
                    {sid: sd.get("content", "")
                     for sid, sd in session.section_contents.items()
                     if not sid.startswith("_") and sd.get("content")},
                    figure_collection,
                    extras=self._summary_freeze_extras(session))
            else:
                figure_collection = self._figure_first_reconcile(
                    {sid: sd.get("content", "")
                     for sid, sd in session.section_contents.items()
                     if not sid.startswith("_") and sd.get("content")},
                    figure_collection, fig_generator)
                # 付録E: a marked session entry after 考察 (kept by a later
                # verify-only / re-output; never cut by the length adjustment)
                vlm_key = self._attach_image_estimate_entry(session, figure_collection)
                self._insight_checkpoint(insight_key or vlm_key)

            # After finalization the body is FROZEN: the legacy length
            # adjustment must never rewrite a verified body, so the
            # targets are only applied on the unverified path.
            self.progress_plan.enter("writing")
            quiet_progress("Generating report...", 0)
            # PDF / HTML: the renderer places the frozen figures under
            # their chapters itself (the post-render insertion only knows
            # Markdown and Word)
            fmt_value = str(getattr(self.config.report.format, "value",
                                    self.config.report.format)).lower()
            if figure_collection is not None and fmt_value in ("pdf", "html"):
                generator.figure_collection = figure_collection
                figures_embedded = True
            elif figure_collection is not None and self._planned_figures() is not None:
                # Markdown / Word: the renderer only prints the summary's
                # key figure; the body figures are inserted after it
                generator.figure_collection = figure_collection
            report_path = self.stage_timings.call("writing", generator.generate_report,
                session=session,
                evidence_locker=evidence_locker,
                format=self.config.report.format,
                verification_result=None,
                target_pages=None if finalized else self.config.report.target_pages,
                target_characters=(None if finalized
                                   else self.config.report.target_characters),
            )

            # For V1 non-markdown formats, fermi section was not included
            # in the generator. Append to markdown files only (verified
            # bodies already contain it).
            if fermi_markdown and Path(report_path).suffix.lower() == ".md":
                self._append_text_to_file(Path(report_path), fermi_markdown)

        # Export evidence AFTER finalization (audit item 13): the exports,
        # references and registry include evidence added by the final
        # research rounds, in the final citation order.
        self.progress_plan.enter("rendering")
        if self.config.research.save_evidence:
            self._annotate_evidence(evidence_locker)
            evidence_format = self.config.research.evidence_format
            if evidence_format in ("json", "both"):
                evidence_json = evidence_locker.export_to_json()
            if evidence_format in ("csv", "both"):
                evidence_csv = evidence_locker.export_to_csv()

        # Deterministic figure INSERTION (V3 embeds inline during
        # generate_and_save). The collection was generated and verified
        # BEFORE the freeze; no LLM runs here.
        figures_report_path = None
        # how many of the generated figures reached the report body, when
        # that is known (the history shows it next to the generated counts)
        figures_placement = None
        if figures_embedded:
            if version_tag == "v2":
                n_items = (len(figure_collection.figures) + len(figure_collection.charts)
                           + len(v2_tables))
                placed = v2_figures_placed
            else:
                n_items = (len(figure_collection.figures) + len(figure_collection.tables)
                           + len(figure_collection.charts))
                placed = int(getattr(generator, "figures_inserted", 0) or 0)
            figures_placement = {"placed": int(placed), "total": int(n_items)}
            print(f"[AutoFigures] {placed}/{n_items} figure(s)/table(s) placed by the "
                  f"{Path(report_path).suffix.lstrip('.').upper()} renderer")
            dropped = getattr(generator, "pdf_figures_dropped", None)
            if n_items and (placed < n_items or dropped):
                why = (f"PDF のレイアウトに失敗したため、図の画像を外し表を文章の形で入れ直しました（{dropped}）"
                       if dropped else "読めない画像などは入れていません")
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM, "AutoFigures",
                    f"{n_items}件の図表のうち、レポート本体に入ったのは{placed}件です。{why}"
                    f"（画像ファイルは figures/ に保存されています）。")
            try:
                figures_dir = Path(getattr(fig_generator, "output_dir", "")) if fig_generator else None
                if figures_dir:
                    fig_generator.export_collection(figure_collection,
                                                    figures_dir / "figures_tables.json")
            except Exception as e:
                print(f"[AutoFigures] Failed to export collection metadata: {e}")
        elif figure_collection is not None and version_tag != "v3":
            # after a (possibly cancelled) verification: never a checkpoint
            quiet_progress("Inserting figures and tables...", 40)
            try:
                figures_report_path = self._insert_figures_into_report(
                    report_path=Path(report_path),
                    collection=figure_collection,
                    generator=fig_generator,
                )
            except Exception as e:
                print(f"[AutoFigures] Insertion failed: {e}. "
                      f"Continuing with original report.")
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM,
                    "AutoFigures",
                    f"Figure insertion failed. The report keeps its "
                    f"original content without figures. Error: {e}",
                )
                figures_report_path = None

            if figures_report_path and not Path(figures_report_path).exists():
                print(f"[AutoFigures] Output file not found: {figures_report_path}. "
                      f"Falling back to original report.")
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM,
                    "AutoFigures",
                    f"Figure-enhanced report file not found on disk. "
                    f"Falling back to original report without figures.",
                )
                figures_report_path = None
            if figures_report_path is None:
                # the report keeps its original content without figures
                figures_placement = {"placed": 0, "total": (
                    len(figure_collection.figures) + len(figure_collection.tables)
                    + len(figure_collection.charts))}

        # Determine the active report path
        active_report_path = Path(figures_report_path) if figures_report_path else Path(report_path)

        # Clean up search client if selenium
        if hasattr(self.search_client, 'close'):
            self.search_client.close()

        # Warnings handling. With a FROZEN body, post-freeze text appends
        # are forbidden (the artifact check would rightly flag them as
        # unverified additions): operational warnings raised after the
        # freeze stay in the RUN METADATA (result["warnings"], GUI) and
        # never enter the report body. Without a freeze (verification
        # off) the legacy in-report append remains.
        # figure first: the renderers' layout notes and the plan's warnings
        self._figure_first_flush_warnings()
        warnings_collector = ResearchWarnings.get_instance()
        if version_tag == "v1" and warnings_collector.has_warnings() \
                and not semantic_freeze_hash:
            self._append_warnings_to_report(
                active_report_path, warnings_collector)

        # Hard length bounds are ABSOLUTE constraints independent of the
        # verification toggle: with verification off there is no edit
        # loop to fix a violation (padding / mechanical truncation are
        # forbidden), so a violation is reported as a CRITICAL warning —
        # never a silent normal completion.
        rp_cfg = self.config.report
        if not self.config.enable_verification and (
                rp_cfg.hard_min_body_chars or rp_cfg.hard_max_body_chars):
            # the SAME count the result / UI reports (V1: the chapters as
            # rendered — shrunk when a page target applied — plus the
            # executive summary; V2/V3: the generated chapters)
            _chars = self._length_summary(session, result)["body_chars"]
            if rp_cfg.hard_max_body_chars and \
                    _chars > rp_cfg.hard_max_body_chars:
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.CRITICAL, "LengthBounds",
                    f"本文({_chars}字)が上限(hard_max_body_chars="
                    f"{rp_cfg.hard_max_body_chars})を超過しています。検証無効の"
                    f"ため自動圧縮は行われません。このレポートは正常完了では"
                    f"ありません。")
            if rp_cfg.hard_min_body_chars and \
                    _chars < rp_cfg.hard_min_body_chars:
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.CRITICAL, "LengthBounds",
                    f"本文({_chars}字)が下限(hard_min_body_chars="
                    f"{rp_cfg.hard_min_body_chars})に達していません。水増しは"
                    f"行いません。追加調査で情報を増やしてください。")

        # Persist the FINAL VERIFIED body as its own artifact: later
        # re-outputs (summary / other formats) start from the frozen
        # text, never from the pre-finalization session JSON
        self._mark_stage("rendering", report=active_report_path)
        final_body_path = None
        if getattr(self, "finalization_outcome", None):
            final_body_path = self._save_final_body(
                session, self.finalization_outcome,
                self.config.report.output_dir)

        # Semantic freeze check: the content about to ship must hash
        # IDENTICALLY to the snapshot taken at freeze time. Renderers may
        # only have done non-semantic work since (layout, format
        # conversion, deterministic insertion of the frozen figures).
        semantic_output_hash = None
        semantic_artifact_check = None
        if semantic_freeze_hash:
            if version_tag == "v1":
                output_chapters = {
                    sid: sd.get("content", "")
                    for sid, sd in session.section_contents.items()
                    if not sid.startswith("_") and sd.get("content")}
                _extras = self._summary_freeze_extras(session)
            else:
                output_chapters = {sid: ch.content
                                   for sid, ch in result.chapters.items()}
                _extras = None
            semantic_output_hash = self._check_semantics_at_output(
                output_chapters, figure_collection, semantic_freeze_hash,
                extras=_extras)
            # audit item D: the check must also REBUILD from the actual
            # saved artifact — not only re-hash the in-memory object
            semantic_artifact_check = self._check_semantics_in_artifact(
                active_report_path, evidence_locker=evidence_locker, session=session)

        # Live report: deliver the VERIFIED final body (replaces drafts,
        # removes watermarks, appends references) and release the sinks.
        if live_sink is not None:
            try:
                refs = self._reference_citations(evidence_locker)
                outcome = getattr(self, "finalization_outcome", None)
                axes = self._status_axes()
                if outcome is not None:
                    live_sink.on_finalized(outcome["chapters"], refs,
                                           verification=axes)
                else:
                    final_chapters = {
                        sid: sd.get("content", "")
                        for sid, sd in session.section_contents.items()
                        if not sid.startswith("_") and sd.get("content")}
                    live_sink.on_finalized(final_chapters, refs,
                                           verification=axes)
            except Exception as e:
                print(f"[LiveReport] finalize event failed: {e}")
            finally:
                try:
                    live_sink.close()
                except Exception:
                    pass

        # Persist timings separately from report semantics. Rendering and
        # verification can be compared without placing internals in the body.
        performance = self.stage_timings.snapshot()
        if isinstance(getattr(self.researcher, "timings", None), StageTimings):
            performance["research_details"] = self.researcher.performance_snapshot()
        performance["token_usage"] = run_token_stats.to_dict()
        performance["max_concurrency_observed"] = run_limits.run_peak
        performance["llm_concurrency"] = self.concurrency_snapshot()
        self._warn_if_llm_serialized(performance["llm_concurrency"])
        # which provider served which role (delegation, preflight, fallback)
        performance["llm_routing"] = self.llm_routing_snapshot()
        for name, cache in (
            ("pages", getattr(self.search_client, "_page_cache", None)),
            ("extractions", getattr(getattr(self.researcher, "content_extractor", None), "extraction_cache", None)),
        ):
            if cache is not None and isinstance(getattr(cache, "hits", None), int):
                performance.setdefault("cache", {})[name] = {"hits": cache.hits, "misses": cache.misses}
        # figure first: what the plan did and the LLM calls per stage (the
        # keys exist only in a figure-first run)
        figure_first_summary = self._figure_first_summary(session, figure_collection)
        if figure_first_summary is not None:
            performance["figure_first"] = figure_first_summary
        # 考察 (skill insight): the keys exist only when it is on
        insight_summary = self._insight_summary(insight_record)
        if insight_summary is not None:
            performance["insight"] = {
                **insight_summary,
                **({"seconds": ({} if insight_summary.get("reused")
                                else dict((insight_record or {}).get("seconds") or {}))}
                   if isinstance(insight_record, dict) else {})}
        # image model (VLM): the key exists only when a use was active
        vlm_summary = self._vlm_summary()
        if figure_first_summary is not None or insight_summary is not None \
                or vlm_summary is not None:
            try:
                performance["llm_calls_by_stage"] = run_token_stats.stage_calls()
            except Exception:
                pass
        performance_path = self.config.report.output_dir / f"performance_{session.session_id}.json"
        import json
        performance_path.write_text(json.dumps(performance, ensure_ascii=False, indent=2), encoding="utf-8")
        # report scale: the budget ledger next to the performance file
        scale_summary = self._write_scale_budget(session, result, run_token_stats)

        # the ONLY 100 of the run: everything is written
        self.progress_plan.done(_user_progress_cb, "Completed")

        # Get token usage statistics
        token_stats = get_token_stats()

        return {
            "session_id": session.session_id,
            "report_path": str(active_report_path),
            "report_path_original": str(report_path),
            "figures_report_path": str(figures_report_path) if figures_report_path else None,
            # the chart page (Chart.js, offline) when the spec engine drew charts
            "charts_html": (str(self.charts_html_path)
                            if getattr(self, "charts_html_path", None) else None),
            "evidence_json": str(evidence_json),
            # None stays None (the UI must not offer a file called "None")
            "evidence_csv": str(evidence_csv) if evidence_csv else None,
            "verification_html": str(verification_html) if verification_html else None,
            # the figures GENERATED for the report, and how many reached its
            # body when that is known (shown in the history)
            # the body's MEASURED size against the length setting (the UI
            # used to echo only the target, so a 30x overshoot was silent)
            "length": self._length_summary(session, result),
            "figures": ({"charts": len(figure_collection.charts),
                         "tables": len(figure_collection.tables),
                         "images": len(figure_collection.figures),
                         **(figures_placement or {})}
                        if figure_collection is not None else None),
            "session": session,
            "evidence_locker": evidence_locker,
            "verification_result": verification_result,
            "deep_think_results": deep_think_results,
            "fermi_estimation_results": fermi_results,
            "performance": performance,
            "performance_json": str(performance_path),
            "llm_routing": performance["llm_routing"],
            "token_usage": run_token_stats.to_dict(),
            "max_concurrency_observed": run_limits.run_peak,
            "semantic_manifest_hash_at_freeze": semantic_freeze_hash,
            "semantic_manifest_hash_at_output": semantic_output_hash,
            "semantic_artifact_check": semantic_artifact_check,
            # a mismatching artifact is NEVER a normal completion: the
            # run is reported failed/incomplete, not silently successful
            "run_status": (
                "failed_semantic_check"
                if (semantic_artifact_check == "fail"
                    or (semantic_freeze_hash and semantic_output_hash
                        and semantic_output_hash != semantic_freeze_hash))
                else "completed"),
            # THREE separate axes — "the process ended", "verification was
            # performed", "the quality gate passed" are different facts
            # and are never collapsed into one green checkmark
            "status": self._status_axes(
                semantic_artifact_check=semantic_artifact_check,
                semantic_drift=bool(
                    semantic_freeze_hash and semantic_output_hash
                    and semantic_output_hash != semantic_freeze_hash)),
            "saved_artifacts": {
                **(getattr(session, "saved_artifacts", {}) or {}),
                **({"final_body": str(final_body_path)}
                   if final_body_path else {}),
                **({"report": str(active_report_path)}
                   if active_report_path else {}),
                # figure first: the plan, the registry and the claims ledger
                **({k: v for k, v in figure_first_summary.items()
                    if k in ("figure_plan", "figure_registry", "claims") and v}
                   if figure_first_summary is not None else {}),
                # 考察: the record and the work log (only when written)
                **{k: str(v) for k, v in (getattr(self, "_insight_files", None) or {}).items()
                   if k in ("insight", "insight_log") and v}},
            "resume_plan": self._resume_plan_for_result(),
            # which engine did the research (None = the built-in loop) and
            # what it reported: version, elapsed, metrics, ingestion counts
            "research_engine": getattr(self, "research_engine_id", "builtin"),
            "engine": self._engine_summary(),
            # 指定 URL: requested / fetched / failed pages, evidence from them
            "url_sources": self._url_sources_summary(),
            # 芋づる式: the pre-pass summary (the key exists only when on)
            **({"imozuru": self._imozuru_summary()}
               if getattr(self.config.research, "imozuru", False) else {}),
            # the plan that was researched (table of contents / queries)
            "research_plan": self.current_plan(),
            "timings": self._collect_timings(run_token_stats),
            "verification_summary": (getattr(self, "finalization_outcome",
                                             None) or {}).get(
                "verification_summary"),
            "verification_cancelled": (getattr(self, "finalization_outcome",
                                               None) or {}).get(
                "decision") == "cancelled",
            "warnings": warnings_collector.to_dict_list(),
            "warning_count": warnings_collector.count(),
            # report scale: the key exists only when the scale is not full
            **({"scale": scale_summary} if scale_summary is not None else {}),
            # figure first: the key exists only when the run planned its figures
            **({"figure_first": figure_first_summary}
               if figure_first_summary is not None else {}),
            # 考察 (skill insight): the key exists only when it is on
            **({"insight": insight_summary} if insight_summary is not None else {}),
            # image model (VLM): the key exists only when a use was active
            **({"vlm": vlm_summary} if vlm_summary is not None else {}),
        }

    @staticmethod
    def _recorded_run_config(session_path) -> Optional[Dict[str, Any]]:
        """The run_config a saved session recorded ({} when it has none;
        None when the file cannot be read)."""
        try:
            data = json.loads(Path(session_path).read_text(encoding="utf-8"))
            recorded = data.get("run_config") if isinstance(data, dict) else None
            return dict(recorded) if isinstance(recorded, dict) else {}
        except Exception:
            return None

    # optional stages a saving run drops once its time budget is
    # exceeded: ledger name -> what the report's warnings call it
    _SCALE_OPTIONAL_STAGES = {
        "deep_think": "DeepThink（深掘り考察）",
        "fermi": "フェルミ推定",
        "table_extraction": "表の抽出",
        "web_image_collection": "Web 画像の収集",
        # 考察: only the hypotheses are dropped (the calculation layer stays)
        "insight": "考察の仮説（別の視点）",
        # image model (VLM): no further requests (the rule decisions stay)
        "web_image_vlm": "画像モデル（VLM）による Web 画像の選別とグラフの読み取り",
    }

    def _scale_time_skip(self, stage: str) -> bool:
        """True when ``stage`` (an optional one) must be skipped because a
        saving run is past its time budget; recorded in the ledger and
        in the report's warnings. Asked right before the stage starts."""
        budget = getattr(self, "scale_budget", None)
        if budget is None or not budget.time_exceeded(stage):
            return False
        if stage not in budget.skipped_stages:
            label = self._SCALE_OPTIONAL_STAGES.get(stage, stage)
            print(f"[Scale] time budget exceeded: skipping {stage}")
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "ReportScale",
                f"時間の目安（約{budget.settings.time_budget_minutes:g}分）を超えたため、"
                f"{label}を省きました。")
        budget.skip_stage(stage)
        return True

    def _write_scale_budget(self, session, gen_result, run_token_stats) -> Optional[Dict[str, Any]]:
        """Write ``budget_<session>.json`` (scale, budgets, per-section
        quota / evidence / target / actual size / stop reason, measured
        rates, LLM calls per stage) and return its content for the result.
        None for a full run: no file, no result key."""
        budget = getattr(self, "scale_budget", None)
        if budget is None:
            return None
        from .report.finalization import count_body_chars
        # the sizes of the FINAL body (after verification) where known
        final_texts: Dict[str, str] = {}
        if gen_result is not None and getattr(gen_result, "chapters", None):
            final_texts = {sid: getattr(ch, "content", "") or ""
                           for sid, ch in gen_result.chapters.items()}
        elif session is not None:
            final_texts = {sid: (sd.get("content", "") or "")
                           for sid, sd in (session.section_contents or {}).items()
                           if not str(sid).startswith("_") and isinstance(sd, dict)}
        for rec in budget.sections():
            if final_texts.get(rec.section_id):
                rec.actual_chars = count_body_chars(final_texts[rec.section_id])
        try:
            calls = run_token_stats.stage_calls()
        except Exception:
            calls = {}
        summary = budget.to_dict(llm_calls=calls)
        path = self.config.report.output_dir / f"budget_{session.session_id}.json"
        try:
            path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")
            summary["budget_file"] = str(path)
        except Exception as e:
            print(f"[Scale] budget file not written: {e}")
        return summary

    # ------------------------------------------------------------------
    # 考察 (skill insight): the calculation / other-viewpoint chapter
    # ------------------------------------------------------------------
    # what the result shows when the pass did not run although it is on
    _INSIGHT_SKIPPED = {
        "engine": "外部の調査エンジンでは実行しません",
        "error": "エラーのため作れませんでした（要確認事項を参照）",
    }

    def _insight_enabled(self) -> bool:
        """skill insight is on and the built-in research loop ran."""
        rc = getattr(getattr(self, "config", None), "research", None)
        return bool(getattr(rc, "insight", False)) and \
            str(getattr(rc, "research_engine", "builtin") or "builtin") == "builtin"

    @staticmethod
    def _is_layer_chapter(sdata) -> bool:
        """A session entry the program wrote as a layer chapter (考察 /
        the image-estimate appendix): render-only, claim-exempt, not body."""
        from .insight.models import LAYER_MARKER
        return isinstance(sdata, dict) and bool(sdata.get(LAYER_MARKER))

    @staticmethod
    def _is_image_estimate_key(key) -> bool:
        """The image-estimate appendix (付録E): V2 / V3 carry it without a
        session entry, so it is known by its key."""
        k = str(key or "")
        return k.startswith("付録E") or k.startswith("Appendix E")

    def _uncounted_layer_keys(self, session) -> set:
        """Keys of the session's layer chapters (outside the body length)."""
        contents = getattr(session, "section_contents", None) or {}
        return {str(k) for k, sd in contents.items() if self._is_layer_chapter(sd)}

    def _drop_layer_chapters(self, session) -> List[str]:
        """Pop every section_contents entry carrying the layer marker (a
        resumed session can still hold the interrupted run's chapter);
        returns the keys. The chapter is rebuilt from its record."""
        contents = getattr(session, "section_contents", None)
        if not isinstance(contents, dict):
            return []
        keys = [sid for sid, sd in contents.items() if self._is_layer_chapter(sd)]
        for sid in keys:
            contents.pop(sid, None)
        if keys:
            print(f"[Insight] stale layer chapter(s) removed before the stages: {keys}")
        return keys

    def _insight_warn(self, severity: str, message: str) -> None:
        """One report warning (付録C) of the insight pass, never twice."""
        collector = ResearchWarnings.get_instance()
        if any(w.get("source") == "Insight" and w.get("message") == message
               for w in collector.to_dict_list()):
            return
        collector.add(severity, "Insight", message)

    def _insight_forward_warnings(self, record) -> None:
        """The record's own warnings join the report's: LOW, except an
        error in the hypothesis step (MEDIUM)."""
        from .insight.runner import WARNINGS
        error_heads = {WARNINGS[lang]["error"].split("{error}")[0] for lang in WARNINGS}
        for text in (record or {}).get("warnings") or []:
            text = str(text or "").strip()
            if not text:
                continue
            severity = (ResearchWarnings.MEDIUM if any(text.startswith(h) for h in error_heads)
                        else ResearchWarnings.LOW)
            self._insight_warn(severity, text)

    def _insight_store(self, session=None, evidence_locker=None):
        """(numbers, source) for the insight pass — the run's existing
        extraction, NEVER a new one (``_numerical_store_for`` can start
        one): the figure-first pass, the classic figure stage's cached
        pass of this locker, or (a resumed run) the saved
        numerical_data.json of the same query; else (None, "none")."""
        planned = getattr(self, "_figure_first_numbers", None)
        if planned not in (None, False):
            return planned, "figure_first"
        cached = getattr(self, "_numerical_store_cache", None)
        if cached and cached[1] is not None:
            key = cached[0]
            if evidence_locker is None or (isinstance(key, tuple) and key
                                           and key[0] == id(evidence_locker)):
                return cached[1], "classic"
        if getattr(self, "_resuming", False):
            path = self._figures_dir() / "numerical_data.json"
            if path.is_file():
                try:
                    store = NumericalDataStore.load_from_json(path)
                    query = str(getattr(session, "query", "") or "")
                    if query and str(store.research_topic or "") == query:
                        return store, "file"
                except Exception as e:
                    print(f"[Insight] numerical data file unreadable: {e}")
        return None, "none"

    def _insight_plan_top_ids(self, session) -> List[str]:
        try:
            return [str(it.section) for it in session.research_plan.table_of_contents.items]
        except Exception:
            return [str(sid) for sid in (session.section_contents or {})
                    if not str(sid).startswith("_") and "." not in str(sid)]

    def _insight_inputs(self, session, evidence_locker, query, *, allow_llm: bool,
                        deadline: float, llm_skip_reason: str = "", progress=None):
        """InsightInputs of this run, collected with no LLM call."""
        from .api.delegation import provider_name
        from .chartkit.data_layer import DEFAULT_PRIMARY_DOMAINS, SourcePolicy
        from .claims_ledger import build_ledger, statement_units
        from .insight.chapter import insight_section_key
        from .insight.lenses import small_context
        from .insight.runner import InsightInputs
        from .report.finalization_runner import classify_new_evidence
        from .report_scale import insight_chapter_max_chars
        rc, rp = self.config.research, self.config.report
        language = rc.language
        contents = session.section_contents or {}
        body = {sid: sd for sid, sd in contents.items()
                if not str(sid).startswith("_") and isinstance(sd, dict)
                and not self._is_layer_chapter(sd)}
        parts = {sid: sd.get("extracted_content") or [] for sid, sd in body.items()}
        store, store_source = self._insight_store(session, evidence_locker)
        ledger = getattr(self.researcher, "claims_ledger", None)
        ledger_source = "figure_first"
        if ledger is None:
            ledger, ledger_source = build_ledger(parts, evidence_locker), "built"
        summary = contents.get("_executive_summary") or {}
        key_ids = [str(k.get("id")) for k in (summary.get("key_numbers") or [])
                   if isinstance(k, dict) and k.get("id")]
        scale = ScaleSettings.from_config(self.config).scale
        eval_llm, writing_llm = self._finalization_llms()
        lens_llm = writing_llm or self.llm_client
        judge_llm = eval_llm or self.llm_client
        lenses = int(rc.insight_max_lenses)
        policy = SourcePolicy.for_style(
            str(getattr(rp, "chart_style", "enhanced") or "enhanced"),
            tuple(DEFAULT_PRIMARY_DOMAINS) + tuple(getattr(rp, "chart_primary_domains", None) or ()))
        checkpoint = getattr(self.researcher, "_checkpoint", None)
        return InsightInputs(
            query=query, language=language,
            key=insight_section_key(self._insight_plan_top_ids(session),
                                    taken=set(contents) | {"0"}, language=language),
            scale=scale, session_id=session.session_id,
            store_points=list(store.data_points) if store is not None else None,
            store_source=store_source, ledger=ledger, ledger_source=ledger_source,
            units=statement_units(parts, evidence_locker), locker=evidence_locker,
            policy=policy, body_texts={sid: str(sd.get("content") or "") for sid, sd in body.items()},
            key_number_ids=key_ids,
            limits={"lenses": lenses, "checks": int(rc.insight_max_checks),
                    "seconds": int(rc.insight_max_seconds),
                    "chapter_chars": insight_chapter_max_chars(scale, language)},
            allow_llm=bool(allow_llm),
            allow_search=bool(getattr(rc.source_mode, "uses_web_search", True)),
            deadline=float(deadline), current_year=datetime.now().year,
            lens_llm=lens_llm, judge_llm=judge_llm, search_client=self.search_client,
            content_filter=getattr(self.researcher, "content_filter", None),
            local_small_context=small_context(provider_name(lens_llm) == "local",
                                              getattr(self.config.api, "local_num_ctx", None)),
            workers=max(1, min(max(lenses, 1), self._parallel_cap())),
            progress=progress,
            cancel_check=getattr(self, "_cancel_checkpoint", None),
            checkpoint=((lambda: checkpoint("insight", "insight check pages"))
                        if callable(checkpoint) else None),
            classify=classify_new_evidence,
            llm_skip_reason=llm_skip_reason,
        )

    def _run_insight_stage(self, session, evidence_locker, query,
                           progress_callback=None) -> Optional[Dict[str, Any]]:
        """The insight pass (two steps: the program's calculations, then
        hypotheses from other viewpoints checked by one search each).
        Returns its record, or None when it failed (a MEDIUM warning;
        the run goes on without the chapter). A cancel propagates."""
        from .insight import record as insight_rec
        from .insight.runner import run_insight_pass
        from .report_scale import (INSIGHT_SAVING_END_FRACTION,
                                   INSIGHT_SAVING_START_FRACTION)
        if self.config.deep_think.enabled:
            self._insight_warn(ResearchWarnings.LOW,
                               "DeepThink の推敲文は本文に入り、層の印がありません（考察の章とは別物です）")
        # resume: a completed pass is reloaded (no LLM, no search)
        path = self._stage_json_path("insight")
        if self._skip_stage("insight", progress_callback, require=str(path)):
            rec = self._load_stage_json("insight")
            if isinstance(rec, dict) and insight_rec.evidence_present(rec, evidence_locker):
                self._insight_forward_warnings(rec)
                # its calls and seconds are the earlier attempt's, not this run's
                self._insight_reused = True
                return rec
            print("[Resume] insight: the saved record cites evidence that is gone; computed again")
            state = getattr(self, "run_state", None)
            if state is not None and "insight" in state.resumed_from:
                state.resumed_from.remove("insight")
        # gates: the hypotheses (LLM / search) only while time allows
        allow_llm, skip_reason = True, ""
        budget = getattr(self, "scale_budget", None)
        if self._scale_time_skip("insight"):
            allow_llm, skip_reason = False, "time_budget"
        elif budget is not None and budget.settings.timed and \
                budget.elapsed_minutes() > (INSIGHT_SAVING_START_FRACTION
                                            * budget.settings.time_budget_minutes):
            budget.skip_stage("insight_hypotheses")
            self._insight_warn(ResearchWarnings.LOW,
                               "時間の目安に近いため、考察の仮説を省き、計算の層だけを載せました。")
            allow_llm, skip_reason = False, "start_gate"
        now = time.time()
        deadline = now + float(self.config.research.insight_max_seconds)
        if budget is not None and budget.settings.timed:
            left = (INSIGHT_SAVING_END_FRACTION * budget.settings.time_budget_minutes
                    - budget.elapsed_minutes()) * 60.0
            deadline = min(deadline, now + max(0.0, left))

        def progress(text: str) -> None:
            self.activity_note = str(text or "")
            if progress_callback:
                progress_callback(self.activity_note, None)

        try:
            inputs = self._insight_inputs(session, evidence_locker, query, allow_llm=allow_llm,
                                          deadline=deadline, llm_skip_reason=skip_reason,
                                          progress=progress)
            rec = self.stage_timings.call("insight", run_insight_pass, inputs)
        except RunCancelled:
            raise
        except Exception as e:  # noqa: BLE001 - the run goes on without the chapter
            print(f"[Insight] the pass failed: {e}")
            self._insight_failed = f"{type(e).__name__}: {str(e)[:160]}"
            self._insight_warn(ResearchWarnings.MEDIUM,
                               f"考察（skill insight）を作れなかったため、考察の章はありません: {self._insight_failed}")
            return None
        finally:
            self.activity_note = ""
        self._insight_forward_warnings(rec)
        saved = self._save_stage_json("insight", rec)
        if saved is not None:
            self._mark_stage("insight", insight=saved)
        return rec

    def _insight_save(self, record) -> None:
        """The record (rechecked, with its chapter block) and its work log
        next to the other run files."""
        from .insight import record as insight_rec
        files: Dict[str, Any] = {}
        saved = self._save_stage_json("insight", record)
        if saved is not None:
            files["insight"] = saved.resolve()
        try:
            sid = str(record.get("session_id") or "") or "run"
            log = insight_rec.write_log(
                Path(self.config.report.output_dir) / f"insight_{sid}.md", record)
            files["insight_log"] = Path(log).resolve()
        except Exception as e:
            print(f"[Insight] work log not written: {e}")
        self._insight_files = files

    def _attach_insight_chapter(self, result, session, record,
                                evidence_locker=None) -> Optional[str]:
        """Re-check the record against the locker, render the chapter and
        check its layers; put it into the session (V1, and the citations
        of every version) and into ``result.chapters`` (V2 / V3). Returns
        its key, or None when there is no chapter (nothing printable, a
        failed layer check: warned)."""
        if not isinstance(record, dict):
            return None
        from .insight import record as insight_rec
        from .insight.chapter import (chapter_title, insight_section_key,
                                      render_insight_chapter, validate_layers)
        from .insight.models import LAYER_CHAPTER_INSIGHT, LAYER_MARKER
        from .insight.runner import WARNINGS
        from .report_scale import insight_chapter_max_chars
        language = self.config.research.language
        lang = "en" if language == "en" else "ja"
        contents = session.section_contents
        key = None
        nothing = False
        try:
            dropped = insight_rec.recheck(record, evidence_locker)
            note = insight_rec.recheck_note(dropped, language)
            if note:
                self._insight_warn(ResearchWarnings.LOW, note)
            # the key: after the body chapters, never an existing one
            taken = {str(k) for k, sd in contents.items() if not self._is_layer_chapter(sd)}
            taken |= {str(k) for k in (getattr(result, "chapters", None) or {})} | {"0"}
            if str(record.get("key") or "") in taken or not record.get("key"):
                record["key"] = insight_section_key(self._insight_plan_top_ids(session),
                                                    taken=taken, language=language)
            scale = str(record.get("scale") or ScaleSettings.from_config(self.config).scale)
            cap = int((record.get("limits") or {}).get("chapter_chars")
                      or insight_chapter_max_chars(scale, lang))
            md, sources = render_insight_chapter(
                record, language=language, max_chars=cap,
                model_name=str((record.get("model") or {}).get("lens") or ""))
            if not md.strip():
                nothing = True
                self._insight_warn(ResearchWarnings.LOW, WARNINGS[lang]["empty"])
            else:
                problems = validate_layers(md, record, language)
                if problems:
                    self._insight_warn(ResearchWarnings.MEDIUM,
                                       "考察の章の書式の確認に失敗したため、載せませんでした: "
                                       + "; ".join(str(p) for p in problems[:3]))
                    record.setdefault("chapter", {})["chars"] = 0
                else:
                    key = str(record["key"])
        except RunCancelled:
            raise
        except Exception as e:  # noqa: BLE001 - the report goes on without it
            print(f"[Insight] the chapter could not be attached: {e}")
            self._insight_warn(ResearchWarnings.MEDIUM,
                               f"考察の章を作れなかったため、載せませんでした: {type(e).__name__}: {str(e)[:160]}")
            key = None
        if key is None:
            self._insight_not_attached(record, evidence_locker, empty=nothing)
        if key is not None:
            urls = [str(s.get("url")) for s in sources if isinstance(s, dict) and s.get("url")]
            contents[key] = {"title": chapter_title(language), "content": md, "summary": "",
                             "sources": urls, "extracted_content": [],
                             LAYER_MARKER: LAYER_CHAPTER_INSIGHT}
            if result is not None and getattr(result, "chapters", None) is not None:
                chapter = self._make_extra_chapter(key, md)
                chapter.citations = list(urls)
                result.chapters[key] = chapter
        self._insight_save(record)
        return key

    def _insight_not_attached(self, record, evidence_locker, *, empty: bool) -> None:
        """No chapter: the record says so (no key, nothing printed; status
        "empty" when nothing was printable, else "not_attached") and the
        check pages the pass registered leave the locker (nothing cites
        them)."""
        from .insight.checker import drop_check_pages
        chapter = record.setdefault("chapter", {})
        record["key"] = None
        chapter["chars"] = 0
        chapter["printed"] = {"findings": [], "hypotheses": [], "calcs": []}
        record["status"] = "empty" if empty else "not_attached"
        try:
            gone = drop_check_pages(evidence_locker)
        except Exception as e:  # noqa: BLE001 - the report goes on
            print(f"[Insight] check pages not removed: {e}")
            gone = []
        if gone:
            checkpoint = getattr(getattr(self, "researcher", None), "_checkpoint", None)
            if callable(checkpoint):
                try:
                    checkpoint("insight_not_attached", "insight check pages removed")
                except Exception as e:
                    print(f"[Insight] session checkpoint after removing check pages failed: {e}")

    def _insight_checkpoint(self, insight_key) -> None:
        """An unverified run: the session on disk gets the attached 考察
        entry (a later verify-only / regenerate finds it there)."""
        if not insight_key:
            return
        checkpoint = getattr(getattr(self, "researcher", None), "_checkpoint", None)
        if callable(checkpoint):
            try:
                checkpoint("insight_attached", "insight chapter attached")
            except Exception as e:
                print(f"[Insight] session checkpoint after the chapter failed: {e}")

    def _insight_summary(self, record) -> Optional[Dict[str, Any]]:
        """``result["insight"]``: None when skill insight is off; the
        record's summary (with the files' full paths); or
        {"skipped": reason} when it is on but did not run."""
        if not getattr(self.config.research, "insight", False):
            return None
        if not self._insight_enabled():
            return {"skipped": self._INSIGHT_SKIPPED["engine"]}
        if not isinstance(record, dict):
            return {"skipped": self._INSIGHT_SKIPPED["error"]}
        from .insight import record as insight_rec
        files = getattr(self, "_insight_files", None) or {}
        named = dict(record)
        named["files"] = {"record": str(files.get("insight") or ""),
                          "log": str(files.get("insight_log") or "")}
        out = insight_rec.summary(named)
        if getattr(self, "_insight_reused", False):
            # reloaded on resume: this run made no insight call
            out["reused"] = True
            out["earlier_attempt"] = {k: out[k] for k in ("llm_calls", "searches", "fetches")}
            out["earlier_attempt"]["seconds"] = dict(record.get("seconds") or {})
            out.update({"llm_calls": 0, "searches": 0, "fetches": 0})
        return out


    # ------------------------------------------------------------------
    # figure first (the figures are planned before the chapters are written)
    # ------------------------------------------------------------------
    # the run's coordinator (None = off: every stage is the classic one)
    figure_first = None
    # the ONE numerical store of a figure-first run (extracted inside the
    # coordinator's prepare; Fermi and the figure stage read it)
    _figure_first_numbers = None
    # what a revision takes over from its parent:
    # {"plan", "registry", "kept", "dir"} (set by _revise_report)
    _revision_figures = None
    # verify-only of a report written with a figure plan (set by
    # verify_report; a live run's own plan decides there)
    _verify_keeps_figure_refs = False
    # the coordinator's warnings already passed on / the renderers' notes
    _figure_first_warned = None
    _figure_layout_notes = None

    def _figures_dir(self) -> Path:
        return Path(self.config.report.output_dir) / "reports" / "figures"

    # ------------------------------------------------------------------
    # image-reading model (VLM): the optional web-image veto and chart
    # reading (付録E). Off by default; with both uses off nothing here runs
    # (no import, no client, no file, no result key).
    # ------------------------------------------------------------------
    # the run's vision.use.VisionUse, made once on first need (None = off)
    _vlm_use = None
    _vlm_use_made = False

    def _vlm_reset(self) -> None:
        """A new run makes its own use (the request cap and the counters
        are per run)."""
        self._vlm_use = None
        self._vlm_use_made = False

    def _vlm_requested(self) -> bool:
        """One of the two VLM uses is not "off" (the model and the saved
        benchmark profile decide later whether it runs)."""
        rp = getattr(getattr(self, "config", None), "report", None)
        return any(str(getattr(rp, name, "off") or "off").strip().lower() != "off"
                   for name in ("vlm_image_check", "vlm_chart_read"))

    def _vision_use(self):
        """The run's VisionUse, made once (thread-safe) and handed to every
        figure generator of the run; None when both uses are off, no model
        is set, the client cannot be built or the profile allows neither
        use (make_vision_use adds the LOW warnings)."""
        if self._vlm_use_made:
            return self._vlm_use
        lock = self.__dict__.setdefault("_vlm_lock", threading.Lock())
        with lock:
            if self._vlm_use_made:
                return self._vlm_use
            use = None
            if self._vlm_requested():
                try:
                    from .vision.use import make_vision_use
                    use = make_vision_use(self.config, should_stop=self._vlm_should_stop,
                                          cache_dir=self._figures_dir())
                except RunCancelled:
                    raise
                except Exception as e:  # noqa: BLE001 - the VLM is optional
                    print(f"[VLM] the image model is not used: {e}")
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.LOW, "VLM",
                        f"画像モデルを準備できなかったため、使いませんでした: {type(e).__name__}")
                    use = None
                if use is not None:
                    self._wire_vision_llm(use)
            self._vlm_use = use
            self._vlm_use_made = True
        return use

    def _wire_vision_llm(self, use) -> None:
        """The run's concurrency limiter, token statistics, cancel check and
        retry settings on the image model's local client (as on every other
        client of the run); the client's own notes (a model name the client
        replaced) join the report's warnings."""
        llm = getattr(use, "llm", None)
        if llm is not None:
            try:
                if getattr(self, "run_limits", None) is not None:
                    llm.concurrency_limiter = self.run_limits
                if getattr(self, "run_token_stats", None) is not None:
                    llm.token_stats = self.run_token_stats
                cancel = getattr(self, "_cancel_checkpoint", None)
                if callable(cancel):
                    llm.cancel_check = cancel
                self._wire_retry(llm)
            except Exception:
                pass
        collector = ResearchWarnings.get_instance()
        for note in list(getattr(getattr(use, "client", None), "warnings", None) or []):
            note = str(note or "").strip()
            if note and not any(w.get("source") == "VLM" and w.get("message") == note
                                for w in collector.to_dict_list()):
                collector.add(ResearchWarnings.LOW, "VLM", note)

    def _vlm_should_stop(self) -> bool:
        """Asked before every image-model request: a saving run past its time
        budget stops them (recorded once as the skipped stage
        "web_image_vlm"). The figure stage asks from parallel threads."""
        if getattr(self, "scale_budget", None) is None:
            return False
        lock = self.__dict__.setdefault("_vlm_stop_lock", threading.Lock())
        with lock:
            return self._scale_time_skip("web_image_vlm")

    def _vlm_summary(self) -> Optional[Dict[str, Any]]:
        """``result["vlm"]``: the use's summary, or None when no use exists."""
        use = self._vlm_use if self._vlm_use_made else None
        if use is None:
            return None
        try:
            return dict(use.summary())
        except Exception as e:
            print(f"[VLM] summary unavailable: {e}")
            return None

    def _image_estimate_appendix(self, figure_collection) -> Optional[Tuple[str, str]]:
        """(key, markdown) of 付録E — what the image model read from the web
        figures, printed as estimates (never facts; values only for a model
        graded A) — or None. Built from ``Figure.vlm_estimate`` alone (no
        VLM call), so a resumed run rebuilds it from the restored figures.
        Only when chart reading is asked for; render-only, citation-exempt,
        claim-exempt and outside the body length wherever it is placed."""
        rp = getattr(getattr(self, "config", None), "report", None)
        if figure_collection is None or \
                str(getattr(rp, "vlm_chart_read", "off") or "off").strip().lower() == "off":
            return None
        try:
            from .vision.estimate_chapter import SECTION_ID, build_estimate_appendix
            language = self.config.research.language
            use = self._vlm_use if self._vlm_use_made else None
            summary = use.summary() if use is not None else {}
            markdown = build_estimate_appendix(figure_collection, language, summary)
        except RunCancelled:
            raise
        except Exception as e:  # noqa: BLE001 - the report goes on without it
            print(f"[VLM] the image-estimate appendix could not be built: {e}")
            return None
        if not markdown or not markdown.strip():
            return None
        key = SECTION_ID["en" if str(language).lower().startswith("en") else "ja"]
        return key, markdown.strip()

    @staticmethod
    def _image_estimate_marker() -> Dict[str, str]:
        """The session marker of 付録E (render-only, citation- and
        claim-exempt, outside the body; dropped before a resume's stages)."""
        from .insight.models import LAYER_CHAPTER_IMAGE_ESTIMATE, LAYER_MARKER
        return {LAYER_MARKER: LAYER_CHAPTER_IMAGE_ESTIMATE}

    @staticmethod
    def _layer_keys(*keys) -> List[str]:
        """The layer chapters' keys that exist (考察 / 付録E)."""
        return [str(k) for k in keys if k]

    def _add_image_estimate_chapter(self, result, figure_collection) -> Optional[str]:
        """V2 / V3 without verification: 付録E as a chapter of the result
        (after the body chapters; never verified). Returns its key."""
        if result is None or getattr(result, "chapters", None) is None:
            return None
        built = self._image_estimate_appendix(figure_collection)
        if built is None:
            return None
        key, markdown = built
        result.chapters[key] = self._make_extra_chapter(key, markdown)
        return key

    def _attach_image_estimate_entry(self, session, figure_collection) -> Optional[str]:
        """V1 without verification: 付録E as a marked session entry (after
        the body and 考察; the V1 renderer prints entries outside the plan
        in insertion order; never cut by the length adjustment). Returns
        its key, or None."""
        built = self._image_estimate_appendix(figure_collection)
        if built is None:
            return None
        key, markdown = built
        session.section_contents.pop(key, None)
        session.section_contents[key] = {
            "title": key, "content": markdown, "summary": "",
            "sources": [], "extracted_content": [],
            **self._image_estimate_marker()}
        return key

    def _new_figure_generator(self, figures_dir=None) -> FigureTableGenerator:
        """The FigureTableGenerator of the figure stage (with the run's
        image-model use, when one is active)."""
        generator = self._build_figure_generator(figures_dir)
        use = self._vision_use()
        if use is not None:
            # on the instance, never the class: parallel Web jobs share it
            generator.vlm_use = use
        return generator

    def _build_figure_generator(self, figures_dir=None) -> FigureTableGenerator:
        proxies = None
        if self.config.proxy.is_configured():
            proxies = self.config.proxy.get_proxies_dict()
        return FigureTableGenerator(
            llm_client=self.llm_client,
            output_dir=figures_dir or self._figures_dir(),
            language=self.config.research.language,
            max_images_per_section=self.config.report.auto_figures_max_images,
            image_min_score=self.config.report.auto_figures_image_min_score,
            image_chars_per_image=self.config.report.auto_figures_image_chars_per_image,
            proxies=proxies,
            verify_ssl=self.config.proxy.verify_ssl,
            chart_library=self.config.report.chart_library,
            max_workers=min(self.config.report.figure_max_workers,
                            self.config.research.parallel_max_workers),
            concurrency_limiter=getattr(self, "run_limits", None),
        )

    def _figure_first_extract(self, session=None, evidence_locker=None):
        """The coordinator's number extraction (step 2b): the run's one
        pass. None when the numerical extraction is switched off."""
        if not self.config.report.numerical_extraction:
            return None
        store = self._numerical_store_for(session, evidence_locker)
        # the extraction swallows a cancel (every failed call = no numbers):
        # an extraction a cancel cut short is never kept, saved or reused
        ff = getattr(self, "figure_first", None)
        if ff is not None:
            try:
                ff.cancel()
            except BaseException:
                self._numerical_store_cache = None
                raise
        self._figure_first_numbers = store
        if store is not None:
            # kept with the plan: a resumed run reloads these numbers
            # instead of extracting them again (Fermi, summary tables)
            try:
                self._figures_dir().mkdir(parents=True, exist_ok=True)
                store.save_to_json(self._figures_dir() / "numerical_data.json")
            except Exception as e:
                print(f"[FigureFirst] numerical data file: {e}")
        return store

    @staticmethod
    def _recorded_session_id(session_path) -> Optional[str]:
        try:
            data = json.loads(Path(session_path).read_text(encoding="utf-8"))
            return str(data.get("session_id") or "") or None
        except Exception:
            return None

    def _figure_first_setup(self, resume_from=None, cancel=None):
        """The coordinator of this run, or None when figure first is off
        (config.resolve_figure_first; the caller never asks for an
        external engine). A resumed run reloads its own plan (never
        recomputed); the re-research of a revision adopts the kept
        chapters' figures and numbers from its parent."""
        self.figure_first = None
        self._figure_first_numbers = None
        self._figure_first_warned = set()
        self._figure_layout_notes = []
        revision = self._revision_figures
        self._revision_figures = None
        reason = figure_first_off_reason(self.config)
        if reason is not None:
            # asked for explicitly ("on") but not possible for this run:
            # say why (auto / off stay silent)
            note = {
                "engine": "外部の調査エンジンでは「図を先に決める」は使えないため、本文のあとで図を作ります",
                "no_figures": "図表の自動生成がオフのため、「図を先に決める」は使いませんでした",
                "chart_engine": "チャートエンジンが legacy のため、「図を先に決める」は使いませんでした",
            }.get(reason)
            if note and figure_first_or_default(getattr(self.config.report, "figure_first", None)) == "on":
                ResearchWarnings.get_instance().add(ResearchWarnings.LOW, "FigureFirst", note)
            return None
        figures_dir = self._figures_dir()
        ff = RunFigureFirst(
            llm_client=self.stage_llm_clients.get("evaluation", self.llm_client),
            language=self.config.research.language,
            chart=self.config.report,
            generator=lambda: self._new_figure_generator(figures_dir),
            extract_numbers=self._figure_first_extract,
            budget=getattr(self, "scale_budget", None),
            output_dir=figures_dir,
            cancel=cancel,
        )
        ff.max_charts_total = int(getattr(self.config.report, "chart_max_total", 0) or 0)
        ff.claims_dir = Path(self.config.report.output_dir)
        if resume_from:
            session_id = self._recorded_session_id(resume_from)
            plan, registry = read_figure_plan(figures_dir, session_id) if session_id else (None, None)
            if plan is not None and ff.take_saved_plan(plan, registry, figures_dir):
                print(f"[FigureFirst] figure plan of session {session_id} reloaded "
                      f"({len(ff.candidates)} candidate(s), {len(ff.registry)} numbered)")
                store_path = figures_dir / "numerical_data.json"
                if self.config.report.numerical_extraction and store_path.is_file():
                    # the numbers of the interrupted attempt: the run's one
                    # extraction pass is not made again (a file of another
                    # query is not taken)
                    try:
                        store = NumericalDataStore.load_from_json(store_path)
                        if str(store.research_topic or "") == str(plan.get("query") or ""):
                            self._figure_first_numbers = store
                    except Exception as e:
                        print(f"[FigureFirst] numerical data file: {e}")
            else:
                if not revision:
                    # a revision resumed on its own (run(resume_from=...))
                    # before its plan was saved: the parent's figures again
                    revision = self._figure_parent_on_resume(resume_from)
                if revision:
                    adopted = ff.adopt_parent(revision["registry"], revision["plan"],
                                              revision["kept"], parent_dir=revision["dir"])
                    print(f"[FigureFirst] revision: {len(adopted)} figure(s) of "
                          f"{len(revision['kept'])} kept chapter(s) keep their numbers")
        self.figure_first = ff
        return ff

    @staticmethod
    def _figure_parent_on_resume(session_path) -> Optional[Dict[str, Any]]:
        """What a resumed figure-first revision takes over from its parent
        (revision.parent_figure_plan), from the parent recorded in its
        run_config ("figure_parent"); None for any other session. A parent
        whose plan cannot be read any more is said in a warning."""
        try:
            data = json.loads(Path(session_path).read_text(encoding="utf-8"))
        except Exception:
            return None
        rc = (data.get("run_config") if isinstance(data, dict) else None) or {}
        ref = rc.get("figure_parent")
        if not isinstance(ref, dict) or rc.get("revision_mode") not in ("add", "revise"):
            return None
        from .revision import parent_figure_plan
        found = None
        try:
            parent_path = Path(str(ref.get("session_path") or ""))
            if parent_path.is_file():
                parent = ResearchSession.load(parent_path)
                # only the parent the revision names (never another session)
                if str(parent.session_id) == str(rc.get("parent_session_id") or ""):
                    found = parent_figure_plan(parent_path, parent,
                                               [str(s) for s in ref.get("kept") or []])
        except Exception as e:
            print(f"[FigureFirst] parent figure plan on resume: {e}")
        if found is None:
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "FigureFirst",
                "元のレポートの図の計画を読めなかったため、残した章の図番号を引き継げませんでした。"
                "残した章の本文の「図N」が別の図を指していないか確認してください。")
        return found

    def _figure_first_ledger_path(self, session_id) -> Path:
        return Path(self.config.report.output_dir) / f"claims_{session_id}.json"

    def _planned_figures(self):
        """The coordinator when this run HAS a figure plan (made or
        reloaded, and not failed); else None — the stages then work as
        they do without figure first."""
        ff = self.figure_first
        if ff is None or not (ff.prepared or ff.loaded):
            return None
        if getattr(getattr(self, "researcher", None), "figure_first_error", None):
            return None
        return ff

    def _figure_first_flush_warnings(self) -> None:
        """The coordinator's warnings and the renderers' layout notes join
        the run's warnings (each once)."""
        seen = self._figure_first_warned
        if seen is None:
            seen = self._figure_first_warned = set()
        ff = self.figure_first
        for text in list(getattr(ff, "warnings", None) or []):
            if text not in seen:
                seen.add(text)
                ResearchWarnings.get_instance().add(ResearchWarnings.LOW, "FigureFirst", str(text))
        notes = list(self._figure_layout_notes or [])
        notes += list(getattr(getattr(self, "report_generator", None), "layout_notes", None) or [])
        for text in notes:
            if text not in seen:
                seen.add(text)
                ResearchWarnings.get_instance().add(ResearchWarnings.LOW, "FigureLayout", str(text))
        budget = getattr(self, "scale_budget", None)
        for stage in list(getattr(ff, "skipped_stages", None) or []):
            key = ("skipped", stage)
            if key in seen:
                continue
            seen.add(key)
            label = self._SCALE_OPTIONAL_STAGES.get(stage, stage)
            minutes = getattr(getattr(budget, "settings", None), "time_budget_minutes", None)
            about = f"（約{minutes:g}分）" if minutes else ""
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "ReportScale",
                f"時間の目安{about}を超えたため、{label}を省きました。")

    def _figure_first_after_research(self, session, evidence_locker) -> None:
        """Right after the research loop: bind a reloaded plan to the
        session (a run resumed after its research never calls prepare),
        write the claims ledger, pass the plan's warnings on."""
        ff = self.figure_first
        if ff is None:
            return
        if ff.loaded:
            ff.bind(session, evidence_locker)
        ledger = getattr(self.researcher, "claims_ledger", None)
        if ledger is not None and hasattr(ledger, "save"):
            try:
                ledger.save(self._figure_first_ledger_path(session.session_id))
            except Exception as e:
                print(f"[FigureFirst] claims ledger not saved: {e}")
        if not (ff.prepared or ff.loaded):
            print("[FigureFirst] no figure plan for this session: the figure stage "
                  "runs without one")
        self._figure_first_flush_warnings()

    def _figure_collection_from_plan(self, ff, session, evidence_locker):
        """The figure stage of a run with a plan: nothing is extracted,
        specified or selected again — the collection is rendered from the
        plan; tables and the live figures as in the classic stage.
        Returns (collection, generator) or (None, None)."""
        import traceback
        figures_dir = self._figures_dir()
        figures_dir.mkdir(parents=True, exist_ok=True)
        self.charts_html_path = None
        include_tables = bool(self.config.report.auto_figures_include_tables)
        if include_tables and self._scale_time_skip("table_extraction"):
            include_tables = False
        try:
            if ff._session is None:
                ff.bind(session, evidence_locker)
            collection, generator = ff.build_collection(include_tables=include_tables)
        except Exception as e:
            print(f"[AutoFigures] Figure generation from the plan failed: {e}")
            traceback.print_exc()
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "AutoFigures",
                f"Figure/table/chart generation failed. "
                f"Report will not contain any auto-generated visual elements. Error: {e}")
            return None, None
        self.charts_html_path = ff.charts_html_path
        store_path = figures_dir / "numerical_data.json"
        store = ff.store if ff.store not in (None, False) else None
        try:
            if store is not None:
                store.save_to_json(store_path)
            elif ff.loaded and store_path.is_file():
                # a reloaded plan: the numbers of the interrupted attempt
                store = NumericalDataStore.load_from_json(store_path)
        except Exception as e:
            print(f"[AutoFigures] numerical data file: {e}")
        self._emit_live_figures(getattr(self, "live_sink", None), collection)
        if self.config.report.auto_figures_include_tables and store is not None:
            try:
                generator.add_numeric_summary_tables(collection, store)
            except Exception as e:
                print(f"[AutoFigures] numeric summary tables failed: {e}")
        self._figure_first_flush_warnings()
        n_figures, n_tables, n_charts = (len(collection.figures), len(collection.tables),
                                         len(collection.charts))
        print(f"[AutoFigures] From the figure plan: "
              f"{n_figures} figure(s), {n_tables} table(s), {n_charts} chart(s)")
        if n_figures + n_tables + n_charts == 0:
            n_points = len(store.data_points) if store is not None else 0
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "AutoFigures",
                f"図表の自動生成は実行されましたが、0件でした"
                f"（抽出できた数値データ: {n_points}点、図の候補: {len(ff.candidates)}件）。"
                f"収集ソースに統計・数値情報が少ない可能性があります。")
            return None, None
        return collection, generator

    def _figure_first_rebuild(self, ff, figure_collection, fig_generator=None):
        """The figures and charts from the plan again (a placement
        changed); the tables of ``figure_collection`` are kept."""
        try:
            collection, generator = ff.build_collection(include_tables=False)
        except Exception as e:
            print(f"[FigureFirst] rebuilding the collection failed: {e}")
            return figure_collection
        collection.tables = list(getattr(figure_collection, "tables", None) or [])
        self.charts_html_path = ff.charts_html_path or self.charts_html_path
        try:
            (fig_generator or generator).export_collection(
                collection, self._figures_dir() / "figures_tables.json")
        except Exception as e:
            print(f"[AutoFigures] collection export failed: {e}")
        self._figure_first_flush_warnings()
        return collection

    def _figure_first_sync(self, figure_collection, fig_generator=None):
        """A collection restored from an earlier attempt must agree with
        the registry (a figure demoted after it was exported): rebuilt
        from the plan when it does not."""
        ff = self._planned_figures()
        if ff is None or figure_collection is None:
            return figure_collection
        if ff._session is None:
            session = self.researcher.get_session() if getattr(self, "researcher", None) else None
            locker = self.researcher.get_evidence_locker() if getattr(self, "researcher", None) else None
            ff.bind(session, locker)
        for fig in list(figure_collection.figures) + list(figure_collection.charts):
            entry = ff.registry.get(str(getattr(fig, "plan_id", "") or ""))
            if entry is None or entry.get("placement") != getattr(fig, "placement", None) \
                    or entry.get("number") != getattr(fig, "number", None):
                return self._figure_first_rebuild(ff, figure_collection, fig_generator)
        return figure_collection

    def _figure_first_reconcile(self, chapters, figure_collection, fig_generator=None):
        """After finalization / verification and BEFORE the semantic
        freeze: a figure whose paragraph did not survive in the final
        text moves to the appendix (its number stays, the text is not
        edited); the collection is then built again so the renderers and
        the freeze see the final placement. Returns the collection."""
        ff = self._planned_figures()
        if ff is None:
            return figure_collection
        texts = {str(sid): str(text or "") for sid, text in (chapters or {}).items()
                 if str(sid) in ff.chapters}
        try:
            outcome = ff.reconcile(texts)
        except Exception as e:
            print(f"[FigureFirst] reconcile failed: {e}")
            return figure_collection
        self._figure_first_reconciled = outcome
        if outcome.get("demoted") and figure_collection is not None:
            figure_collection = self._figure_first_rebuild(ff, figure_collection, fig_generator)
        self._figure_first_flush_warnings()
        return figure_collection

    def _figure_first_briefs(self, generator) -> None:
        """V2 / V3 write every chapter again from its sources: the
        chapter's figure brief goes into that prompt too (the chapters
        of the report are keyed by the plan's section ids)."""
        ff = self._planned_figures()
        if ff is None or not hasattr(generator, "figure_briefs"):
            return
        briefs = {}
        for sid in ff.chapters:
            try:
                text = ff.brief(sid)
            except Exception:
                text = ""
            if text:
                briefs[str(sid)] = text
        generator.figure_briefs = briefs

    def _summary_freeze_extras(self, session) -> Optional[Dict[str, Any]]:
        """The executive summary's reader-visible content for the semantic
        freeze: summary, key findings, recommendations and — in a
        figure-first report — the key numbers exactly as they are printed."""
        _exec = (session.section_contents or {}).get("_executive_summary") or {}
        extras = {k: _exec.get(k) for k in
                  ("executive_summary", "key_findings", "recommendations")
                  if _exec.get(k)}
        if _exec.get("key_numbers"):
            from .report import figure_layout
            rows = figure_layout.key_numbers_extras(_exec.get("key_numbers"))
            if rows:
                extras["key_numbers"] = rows
        return extras or None

    def _figure_first_summary(self, session, figure_collection) -> Optional[Dict[str, Any]]:
        """What the result says about the figure plan (None when off)."""
        ff = self.figure_first
        if ff is None:
            return None
        figures_dir = self._figures_dir()
        plan_path, registry_path = figures_dir / FIGURE_PLAN_FILE, figures_dir / FIGURE_REGISTRY_FILE
        claims_path = self._figure_first_ledger_path(session.session_id)
        planned = self._planned_figures() is not None
        demoted = [dict(d, section=sid) for sid, plan in ff.chapters.items()
                   for d in (plan.get("demoted") or [])]
        try:
            calls = int(self.run_token_stats.stage_calls().get("figures", 0))
        except Exception:
            calls = None
        return {
            "enabled": True,
            "planned": planned,
            "error": getattr(self.researcher, "figure_first_error", None),
            "placement": _figure_placement(self.config),
            "body_figures": len(ff.body_ids()) if planned else 0,
            "appendix_figures": sum(1 for r in ff.registry.values()
                                    if r.get("placement") == "appendix") if planned else 0,
            "candidates": len(ff.candidates),
            # the pick calls of THIS run (a revision's kept chapters were
            # picked by the parent run)
            "picks": sum(1 for p in ff.chapters.values()
                         if p.get("llm_called") and not p.get("adopted")),
            "demoted": demoted,
            "skipped_stages": list(ff.skipped_stages),
            "llm_calls_figures": calls,
            "figure_plan": str(plan_path) if plan_path.is_file() else None,
            "figure_registry": str(registry_path) if registry_path.is_file() else None,
            "claims": str(claims_path) if claims_path.is_file() else None,
        }

    # ------------------------------------------------------------------
    # verify-only mode
    # ------------------------------------------------------------------

    def verify_report(
        self,
        *,
        session_path: Optional[str] = None,
        report_path: Optional[str] = None,
        evidence_path: Optional[str] = None,
        query: str = "",
        requirements: str = "",
        progress_callback: Callable[[str, float], None] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """VERIFY-ONLY run: no research loop, no chapter writing.

        The body comes from a saved session of this tool (``session_path``,
        with its evidence JSON) or from an external report file
        (``report_path``: markdown / text / Word, split into chapters by
        its headings; ``evidence_path`` optional). It goes through the
        SAME finalization loop as a live run — claim extraction, judging
        against the evidence, targeted web research for the claims that
        lack support, rewrite / hedge — then the frozen body is rendered
        with the V1 renderer and checked against the saved artifact.
        Returns the same shape as run() plus ``kind="verify"`` and
        ``verify_source``.
        """
        import json as _json
        from types import SimpleNamespace
        from .api.base import TokenUsageStats
        from .evidence.locker import EvidenceLocker as _Locker
        from .report.generator import ReportGenerator
        from .research.researcher import ResearchSession as _Session
        from .utils.concurrency import RunLimits, bind_activity_gauge
        from .utils.progress import ProgressPlan
        from .utils.timing import StageTimer, StageTimings
        from .verification.runtime import VerificationProgress

        if not session_path and not report_path:
            raise ValueError("verify_report needs session_path or report_path")
        ResearchWarnings.reset_if_idle()
        if getattr(self.config.research, "imozuru", False):
            # 芋づる式 belongs to the research stage: say that it did not run
            ResearchWarnings.get_instance().add(
                ResearchWarnings.LOW, "Imozuru",
                "検証のみの実行では skill imozuru は実行しません")
        self.config.enable_verification = True     # this mode IS verification

        # --- run plumbing (as in run(): cancel, one bar, limits, stats) ---
        self.cancel_event = cancel_event or threading.Event()

        def _cancel_checkpoint():
            if self.cancel_event.is_set():
                raise RunCancelled("cancelled by user")
        self._cancel_checkpoint = _cancel_checkpoint
        _user_progress_cb = progress_callback

        def progress_callback(message, percentage, _cb=_user_progress_cb):
            _cancel_checkpoint()
            if _cb:
                _cb(message, percentage)
        self.progress_plan = ProgressPlan([("verification", 85.0),
                                           ("writing", 10.0), ("rendering", 5.0)])
        self.activity_note = ""
        raw_progress = progress_callback
        progress_callback = self.progress_plan.callback(raw_progress)
        quiet_progress = self.progress_plan.callback(_user_progress_cb)
        self.timer = StageTimer()
        self.verification_progress = VerificationProgress()
        self.stage_timings = StageTimings()
        run_limits = RunLimits(self.config.research.parallel_max_workers)
        self.run_limits = run_limits
        self.activity_gauge = bind_activity_gauge()
        run_token_stats = TokenUsageStats()
        self.run_token_stats = run_token_stats
        role_clients = list((getattr(self, "role_llm_clients", None) or {}).values())
        for _client in [self.llm_client, *self.stage_llm_clients.values(), *role_clients]:
            try:
                _client.concurrency_limiter = run_limits
                _client.token_stats = run_token_stats
                _client.cancel_check = _cancel_checkpoint
                self._wire_retry(_client)
            except Exception:
                pass
        self._resuming = False
        self.run_state = None
        # report scale: a verify-only run works on a report that exists.
        # It takes the scale that report was made with — the saved
        # session's recorded run_config; absent, or an external report
        # file = pro — never the recommended settings or this request's:
        # a body budget must not compress a report that was not made
        # under one. No ledger: nothing is researched here.
        from .revision import (inherit_figure_first, inherit_insight,
                               inherit_report_scale, inherit_vlm)
        _recorded = (self._recorded_run_config(session_path) or {}) if session_path else {}
        inherit_report_scale(self.config, _recorded, "add")
        # 考察 / image model: the report's own record (never re-run here)
        inherit_insight(self.config, _recorded, "add")
        inherit_vlm(self.config, _recorded, "add")
        if getattr(self.config.research, "insight", False):
            ResearchWarnings.get_instance().add(
                ResearchWarnings.LOW, "Insight",
                "検証のみの実行では skill insight（考察）は実行しません。保存済みの考察の章は"
                "そのまま載せ、本文の事実確認の対象外のままにします")
        apply_report_scale(self.config)
        self.scale_budget = None
        # figure first: the report's own recorded choice (absent, or an
        # external report file = off). Nothing is researched or planned
        # here — the research loop does not run — so no coordinator.
        inherit_figure_first(self.config, _recorded, "add")
        self.figure_first = None
        # a body written with a figure plan names its figures (図N): the
        # edits keep those references, as they do in the original run
        self._verify_keeps_figure_refs = (
            str(getattr(self.config.report, "figure_first", "")) == "on")
        try:
            self.search_client.concurrency_limiter = run_limits
        except Exception:
            pass
        self.finalization_outcome = None
        self.resume_plan = None
        self.charts_html_path = None
        self.partial_artifacts = {}
        self.partial_session_id = None
        self._announce_and_preflight_delegation(raw_progress)

        # --- the body to verify and its evidence ---------------------------
        output_dir = Path(self.config.report.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        source = "session" if session_path else "report"
        body_source = "session"
        if session_path:
            session = _Session.load(Path(session_path))
            session_dir = Path(session_path).parent
            ev_path = (Path(evidence_path) if evidence_path else
                       session_dir / "evidence" / f"evidence_{session.session_id}.json")
            query = query or session.query
            requirements = requirements or session.requirements
            # a verified run stores the DISPLAY-numbered text ([1]) in the
            # session; the verifier reads [SOURCE N] tags, so the frozen
            # raw chapters of final_body_<id>.json are the body to verify
            final_body = session_dir / f"final_body_{session.session_id}.json"
            if final_body.is_file():
                try:
                    raw = (_json.loads(final_body.read_text(encoding="utf-8"))
                           .get("raw_chapters") or {})
                except Exception:
                    raw = {}
                for sid, text in raw.items():
                    if (sid in session.section_contents and not str(sid).startswith("_")
                            and text and str(text).strip()):
                        session.section_contents[sid]["content"] = str(text)
                        body_source = "final_body_raw"
        else:
            from .report.report_loader import session_from_report
            session = session_from_report(
                report_path, query=query, requirements=requirements,
                language=self.config.research.language)
            query = session.query
            ev_path = Path(evidence_path) if evidence_path else None
        if ev_path is not None and ev_path.is_file():
            evidence_locker = _Locker.load_from_json(ev_path)
            # the loaded run's verification is not this one's
            evidence_locker.drop_verification_records()
            # exports of THIS run go next to its own artifacts
            evidence_locker.output_dir = output_dir / "evidence"
            evidence_locker.output_dir.mkdir(parents=True, exist_ok=True)
        else:
            evidence_locker = _Locker(research_id=session.session_id,
                                      output_dir=output_dir / "evidence")
        chapters_before = {
            sid: sd.get("content", "")
            for sid, sd in session.section_contents.items()
            if not sid.startswith("_") and sd.get("content")}
        if not chapters_before:
            # figure first: researched, not written yet = nothing to verify
            _progress = research_progress(session) if session_path else {}
            if _progress.get("unwritten"):
                raise ValueError(_progress["message"])
            raise ValueError("nothing to verify: the report has no chapter text")
        self.partial_session_id = session.session_id
        # the plan viewer / evidence page / status line read through the
        # researcher: a stand-in that serves the loaded session
        self.researcher = SimpleNamespace(
            get_session=lambda: session,
            get_evidence_locker=lambda: evidence_locker,
            current_activity=None, timings=None, content_extractor=None,
            resume_plan=None)
        self.verify_source = {
            "mode": source, "body": body_source if source == "session" else "report",
            "session_path": session_path,
            "report_path": report_path,
            "evidence_path": str(ev_path) if ev_path else None,
            "chapters": len(chapters_before),
            "evidence_items": len(evidence_locker.get_all_evidence()),
        }
        raw_progress(
            f"検証対象: {len(chapters_before)} 章、根拠 "
            f"{self.verify_source['evidence_items']} 件"
            f"（{'保存済みの調査' if source == 'session' else '外部レポート'}）", 0)
        if source == "report" and not evidence_locker.get_all_evidence():
            # an external report arrives WITHOUT evidence: collect candidate
            # sources per chapter first, so the loop can cite, judge and
            # research instead of only hedging every uncited claim
            raw_progress("外部レポート: 各章の根拠候補を Web から収集しています", 0)
            self.verify_source["seeded_pages"] = self._seed_evidence_for_report(
                session, evidence_locker, query)
            raw_progress(f"根拠候補 {self.verify_source['seeded_pages']} 件を登録しました", 0)

        # --- verification: the same finalization loop as a live run ------
        self.progress_plan.enter("verification")
        self.timer.start("verification")
        try:
            verification_result, verification_html = self.stage_timings.call(
                "verification", self._run_finalization_v1,
                session=session, evidence_locker=evidence_locker,
                query=query, requirements=requirements,
                progress_callback=progress_callback)
        except (RunCancelled, Exception):
            self.timer.stop("verification", interrupted=True)
            raise
        self.timer.stop("verification")
        extras = self._summary_freeze_extras(session)
        output_chapters = {
            sid: sd.get("content", "")
            for sid, sd in session.section_contents.items()
            if not sid.startswith("_") and sd.get("content")}
        semantic_freeze_hash = self._freeze_semantics(
            dict(output_chapters), None, extras=extras)

        # --- deterministic V1 render of the frozen body -------------------
        self.progress_plan.enter("writing")
        quiet_progress("Generating report...", 0)
        generator = ReportGenerator(
            output_dir=output_dir / "reports",
            include_toc=self.config.report.include_toc,
            include_citations=self.config.report.include_citations,
            include_images=self.config.report.include_images,
            language=self.config.research.language)
        self.report_generator = generator
        report_out = self.stage_timings.call(
            "writing", generator.generate_report,
            session=session, evidence_locker=evidence_locker,
            format=self.config.report.format, verification_result=None)
        report_out = Path(report_out)

        # --- artifacts, checks, metadata ----------------------------------
        self.progress_plan.enter("rendering")
        quiet_progress("Saving artifacts...", 0)
        self._annotate_evidence(evidence_locker)
        evidence_json = evidence_locker.export_to_json()
        evidence_csv = None
        if self.config.research.evidence_format in ("csv", "both"):
            try:
                evidence_csv = evidence_locker.export_to_csv()
            except Exception as e:
                print(f"[VerifyOnly] evidence CSV export failed: {e}")
        session_out = output_dir / f"session_{session.session_id}.json"
        session.saved_artifacts = {"session": str(session_out),
                                   "evidence_json": str(evidence_json)}
        session.stage = "verified"
        session.run_config = {**(session.run_config or {}),
                              "verify_only": True, "verify_source": source,
                              "verification_enabled": True}
        try:
            session.save(session_out)
        except Exception as e:
            print(f"[VerifyOnly] session save failed: {e}")
            session.saved_artifacts.pop("session", None)
        final_body_path = None
        if self.finalization_outcome:
            final_body_path = self._save_final_body(
                session, self.finalization_outcome, output_dir)
        semantic_output_hash = self._check_semantics_at_output(
            {sid: sd.get("content", "")
             for sid, sd in session.section_contents.items()
             if not sid.startswith("_") and sd.get("content")},
            None, semantic_freeze_hash, extras=extras)
        semantic_artifact_check = self._check_semantics_in_artifact(
            report_out, evidence_locker=evidence_locker, session=session)
        drift = bool(semantic_freeze_hash and semantic_output_hash
                     and semantic_output_hash != semantic_freeze_hash)
        if hasattr(self.search_client, "close"):
            try:
                self.search_client.close()
            except Exception:
                pass
        performance = self.stage_timings.snapshot()
        performance["token_usage"] = run_token_stats.to_dict()
        performance["max_concurrency_observed"] = run_limits.run_peak
        performance["llm_concurrency"] = self.concurrency_snapshot()
        self._warn_if_llm_serialized(performance["llm_concurrency"])
        performance["llm_routing"] = self.llm_routing_snapshot()
        performance["verify_source"] = dict(self.verify_source)
        performance_path = output_dir / f"performance_{session.session_id}.json"
        performance_path.write_text(
            _json.dumps(performance, ensure_ascii=False, indent=2), encoding="utf-8")
        self.progress_plan.done(_user_progress_cb, "Completed")
        warnings_collector = ResearchWarnings.get_instance()
        outcome = self.finalization_outcome or {}
        return {
            "kind": "verify",
            "verify_source": dict(self.verify_source),
            "session_id": session.session_id,
            "report_path": str(report_out),
            "report_path_original": str(report_out),
            "figures_report_path": None,
            "charts_html": None,
            "evidence_json": str(evidence_json),
            "evidence_csv": str(evidence_csv) if evidence_csv else None,
            "verification_html": str(verification_html) if verification_html else None,
            "session": session,
            "evidence_locker": evidence_locker,
            "verification_result": verification_result,
            "deep_think_results": None,
            "fermi_estimation_results": None,
            "performance": performance,
            "performance_json": str(performance_path),
            "llm_routing": performance["llm_routing"],
            "token_usage": run_token_stats.to_dict(),
            "max_concurrency_observed": run_limits.run_peak,
            "semantic_manifest_hash_at_freeze": semantic_freeze_hash,
            "semantic_manifest_hash_at_output": semantic_output_hash,
            "semantic_artifact_check": semantic_artifact_check,
            "run_status": ("failed_semantic_check"
                           if (semantic_artifact_check == "fail" or drift)
                           else "completed"),
            "status": self._status_axes(
                semantic_artifact_check=semantic_artifact_check,
                semantic_drift=drift),
            "saved_artifacts": {
                **session.saved_artifacts,
                **({"final_body": str(final_body_path)} if final_body_path else {}),
                "report": str(report_out),
                **({"verification_html": str(verification_html)}
                   if verification_html else {})},
            "resume_plan": None,
            "research_plan": self.current_plan(),
            "timings": self._collect_timings(run_token_stats),
            "verification_summary": outcome.get("verification_summary"),
            "verification_cancelled": outcome.get("decision") == "cancelled",
            # verify-only runs apply the fixed-length passes too, so the
            # measured body vs the target is reported here as well
            "length": self._length_summary(session),
            "warnings": warnings_collector.to_dict_list(),
            "warning_count": warnings_collector.count(),
        }

    def _seed_evidence_for_report(self, session, evidence_locker, query: str) -> int:
        """Candidate sources for an external report's chapters (chapter
        title + topic queries, the configured pages per query), fetched
        concurrently and registered as section evidence. Returns the
        number of pages registered. Never raises: a chapter that finds
        nothing simply stays uncited for the loop to research."""
        from .evidence.locker import EvidenceType, SourceType
        from .evidence.source_metadata import extract_source_metadata
        search = getattr(self, "search_client", None)
        plan_obj = getattr(session, "research_plan", None)
        if search is None or plan_obj is None:
            return 0
        rc = self.config.research
        per_query = max(1, int(getattr(rc, "max_pages_per_query", 3) or 3))
        plan: List[tuple] = []
        for item in plan_obj.table_of_contents.get_flat_sections():
            sid = item.section
            if sid not in session.section_contents:
                continue
            for q in dict.fromkeys(q.strip() for q in
                                   (f"{query} {item.title}", item.title) if q.strip()):
                plan.append((sid, q))
        if not plan:
            return 0
        serial = bool(getattr(search, "requires_serial_access", False))

        def _search(entry):
            sid, q = entry
            try:
                return sid, q, list(search.search(q) or [])[:per_query]
            except Exception as e:
                print(f"[VerifyOnly] search failed ({q[:40]}): {e}")
                return sid, q, []

        workers = 1 if serial else effective_workers(
            getattr(rc, "parallel_max_workers", 8), 4, len(plan))
        if workers > 1:
            with ContextThreadPoolExecutor(max_workers=workers) as ex:
                found = list(ex.map(_search, plan))
        else:
            found = [_search(p) for p in plan]
        seen = set()
        targets: List[tuple] = []
        for sid, q, results in found:
            for r in results:
                url = getattr(r, "url", "") or ""
                if url and url not in seen:
                    seen.add(url)
                    targets.append((sid, q, url, getattr(r, "title", "") or ""))

        def _fetch(entry):
            try:
                return entry, search.get_page_content(entry[2])
            except Exception as e:
                print(f"[VerifyOnly] fetch failed ({entry[2][:60]}): {e}")
                return entry, None

        workers = 1 if serial else effective_workers(
            getattr(rc, "parallel_max_workers", 8), 4, len(targets))
        if workers > 1:
            with ContextThreadPoolExecutor(max_workers=workers) as ex:
                pages = list(ex.map(_fetch, targets))
        else:
            pages = [_fetch(t) for t in targets]
        registered = 0
        for (sid, q, url, title), page in pages:
            text = (getattr(page, "text_content", "") or "") if page is not None else ""
            if len(text) < 200 or (getattr(page, "metadata", None) or {}).get("error"):
                continue
            try:
                meta = extract_source_metadata(url, text=text)
                evidence_locker.add_evidence(
                    url=url, title=getattr(page, "title", "") or title or url,
                    content_excerpt=text[:500], extracted_text=text,
                    evidence_type=EvidenceType.WEB_PAGE, search_query=q,
                    section_reference=sid,
                    published_date=meta["published_date"],
                    source_type=SourceType(meta["source_type"]),
                    metadata=getattr(page, "metadata", None) or {})
            except Exception as e:
                print(f"[VerifyOnly] evidence registration failed ({url[:60]}): {e}")
                continue
            sdata = session.section_contents[sid]
            sdata.setdefault("extracted_content", []).append({
                "title": getattr(page, "title", "") or title or url, "url": url,
                "content": text[:2000], "raw_content": text,
                "key_points": [], "relevance_score": 0.5})
            sdata.setdefault("sources", []).append(url)
            registered += 1
        return registered

    def _run_fermi_estimation(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        query: str,
        pre_deep_think_content: Optional[Dict] = None,
    ) -> tuple:
        """Run Fermi estimation and return results + markdown section.

        Unlike _apply_fermi_estimation, this does NOT write to any file.
        Returns the results and a markdown string that can be appended to
        the report content before format conversion.

        Returns:
            Tuple of (result_dicts_list_or_None, fermi_markdown_string)
        """
        import traceback

        try:
            config = EstimationConfig(
                enabled=True,
                target_metrics=self.config.fermi_estimation.target_metrics,
                auto_detect_targets=self.config.fermi_estimation.auto_detect_targets,
                max_tree_depth=self.config.fermi_estimation.max_tree_depth,
                max_leaf_nodes=self.config.fermi_estimation.max_leaf_nodes,
                monte_carlo_iterations=self.config.fermi_estimation.monte_carlo_iterations,
                validate_with_llm=self.config.fermi_estimation.validate_with_llm,
                min_confidence_threshold=self.config.fermi_estimation.min_confidence_threshold,
                write_to_data_store=self.config.fermi_estimation.write_to_data_store,
                include_sensitivity=self.config.fermi_estimation.include_sensitivity,
                enable_sub_decomposition=self.config.fermi_estimation.enable_sub_decomposition,
                sub_decomposition_confidence_threshold=self.config.fermi_estimation.sub_decomposition_confidence_threshold,
                sub_decomposition_max_iterations=self.config.fermi_estimation.sub_decomposition_max_iterations,
                sub_decomposition_min_sensitivity_pct=self.config.fermi_estimation.sub_decomposition_min_sensitivity_pct,
            )

            estimator = FermiEstimator(
                llm_client=self.llm_client,
                config=config,
                language=self.config.research.language,
            )

            # Extract numerical data: the SAME capped, parallel pass the
            # figure stage uses (full evidence text, <= 80 items, one
            # thread pool) — previously one sequential LLM call per
            # evidence item over 3,000-char excerpts, with no cap
            data_store = self._numerical_store_for(session, evidence_locker)

            # Determine target metrics
            target_metrics = config.target_metrics
            if not target_metrics and config.auto_detect_targets:
                detected = estimator.detect_target_metrics(query, data_store)
                target_metrics = [d["metric"] for d in detected[:3]]
                print(f"[FermiEstimation] Auto-detected targets: {target_metrics}")

            if not target_metrics:
                print("[FermiEstimation] No target metrics found. Skipping.")
                return None, ""

            # Build context from pre-DeepThink content if available
            if pre_deep_think_content:
                context_parts = []
                for section_num, section_data in pre_deep_think_content.items():
                    if str(section_num).startswith("_"):
                        continue
                    context_parts.append(section_data.get("content", ""))
                context = "\n\n".join(context_parts)[:5000]
            else:
                context = self._get_content_for_verification(session)[:5000]

            results = estimator.estimate_multiple(
                target_metrics=target_metrics,
                data_store=data_store,
                evidence_locker=evidence_locker,
                context=context,
            )

            if not results:
                return None, ""

            # Build markdown section
            fermi_md = self._build_fermi_markdown(results)
            return [r.to_dict() for r in results], fermi_md

        except Exception as e:
            print(f"[FermiEstimation] Failed: {e}")
            traceback.print_exc()
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM,
                "FermiEstimation",
                f"Fermi estimation failed entirely. "
                f"No quantitative estimation section will be added to the report. Error: {e}",
            )
            return None, ""

    def _build_fermi_markdown(self, results: list) -> str:
        """Build a markdown section from Fermi estimation results."""
        section_lines = ["\n\n---\n"]
        if self.config.research.language == "ja":
            section_lines.append("## フェルミ推定\n")
        else:
            section_lines.append("## Fermi Estimation\n")

        for result in results:
            section_lines.append(result.to_summary(self.config.research.language))
            section_lines.append("")

        return "\n".join(section_lines)

    def _append_text_to_file(self, filepath: Path, text: str) -> None:
        """Atomically append text to a file (for markdown files)."""
        import os
        import tempfile

        try:
            content = filepath.read_text(encoding="utf-8")
            content += text

            fd, tmp_path = tempfile.mkstemp(
                dir=filepath.parent,
                suffix=filepath.suffix,
                prefix=".append_tmp_",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                os.replace(tmp_path, str(filepath))
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except Exception as e:
            print(f"[AppendText] Failed to append to {filepath}: {e}")

    def _apply_fermi_estimation(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        query: str,
        report_path: Path,
        pre_deep_think_content: Optional[Dict] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Run Fermi estimation and append results to the report.

        Args:
            session: Research session
            evidence_locker: Evidence locker with sources
            query: Original research query
            report_path: Path to the generated report file
            pre_deep_think_content: Original section_contents before DeepThink
                processing (if available). Used to avoid bias from DeepThink
                reasoning when building the estimation context.

        Returns:
            List of estimation result dicts, or None if failed
        """
        import traceback

        try:
            config = EstimationConfig(
                enabled=True,
                target_metrics=self.config.fermi_estimation.target_metrics,
                auto_detect_targets=self.config.fermi_estimation.auto_detect_targets,
                max_tree_depth=self.config.fermi_estimation.max_tree_depth,
                max_leaf_nodes=self.config.fermi_estimation.max_leaf_nodes,
                monte_carlo_iterations=self.config.fermi_estimation.monte_carlo_iterations,
                validate_with_llm=self.config.fermi_estimation.validate_with_llm,
                min_confidence_threshold=self.config.fermi_estimation.min_confidence_threshold,
                write_to_data_store=self.config.fermi_estimation.write_to_data_store,
                include_sensitivity=self.config.fermi_estimation.include_sensitivity,
                enable_sub_decomposition=self.config.fermi_estimation.enable_sub_decomposition,
                sub_decomposition_confidence_threshold=self.config.fermi_estimation.sub_decomposition_confidence_threshold,
                sub_decomposition_max_iterations=self.config.fermi_estimation.sub_decomposition_max_iterations,
                sub_decomposition_min_sensitivity_pct=self.config.fermi_estimation.sub_decomposition_min_sensitivity_pct,
            )

            estimator = FermiEstimator(
                llm_client=self.llm_client,
                config=config,
                language=self.config.research.language,
            )

            # Extract numerical data for the estimator
            data_store = NumericalDataStore(research_topic=query)
            extractor = NumericalDataExtractor(
                llm_client=self.llm_client,
                language=self.config.research.language,
            )
            for evidence in evidence_locker.get_all_evidence():
                content = evidence.content_excerpt or ""
                if content:
                    points = extractor.extract_from_content(
                        content=content[:3000],
                        source_url=evidence.url,
                        source_title=evidence.title,
                        evidence_id=evidence.id,
                    )
                    data_store.add_many(points)

            # Determine target metrics
            target_metrics = config.target_metrics
            if not target_metrics and config.auto_detect_targets:
                detected = estimator.detect_target_metrics(query, data_store)
                target_metrics = [d["metric"] for d in detected[:3]]
                print(f"[FermiEstimation] Auto-detected targets: {target_metrics}")

            if not target_metrics:
                print("[FermiEstimation] No target metrics found. Skipping.")
                return None

            # Build context from pre-DeepThink content if available,
            # to avoid bias from DeepThink reasoning.
            if pre_deep_think_content:
                context_parts = []
                for section_num, section_data in pre_deep_think_content.items():
                    if str(section_num).startswith("_"):
                        continue
                    context_parts.append(section_data.get("content", ""))
                context = "\n\n".join(context_parts)[:5000]
            else:
                context = self._get_content_for_verification(session)[:5000]
            results = estimator.estimate_multiple(
                target_metrics=target_metrics,
                data_store=data_store,
                evidence_locker=evidence_locker,
                context=context,
            )

            # Append Fermi estimation section to report
            if results and report_path.exists():
                self._append_fermi_to_report(results, report_path)

            return [r.to_dict() for r in results]

        except Exception as e:
            print(f"[FermiEstimation] Failed: {e}")
            traceback.print_exc()
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM,
                "FermiEstimation",
                f"Fermi estimation failed entirely. "
                f"No quantitative estimation section will be added to the report. Error: {e}",
            )
            return None

    def _append_fermi_to_report(
        self,
        results: list,
        report_path: Path,
    ) -> None:
        """Append Fermi estimation section to the report file.

        Uses atomic write (write to temp file + rename) to prevent data loss
        if the process is interrupted mid-write.
        """
        import tempfile

        try:
            content = report_path.read_text(encoding="utf-8")

            section_lines = ["\n\n---\n"]
            if self.config.research.language == "ja":
                section_lines.append("## フェルミ推定\n")
            else:
                section_lines.append("## Fermi Estimation\n")

            for result in results:
                section_lines.append(result.to_summary(self.config.research.language))
                section_lines.append("")

            content += "\n".join(section_lines)

            # Atomic write: write to temp file in the same directory, then rename.
            # os.replace() is atomic on POSIX and near-atomic on Windows.
            import os
            fd, tmp_path = tempfile.mkstemp(
                dir=report_path.parent,
                suffix=report_path.suffix,
                prefix=".fermi_tmp_",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                os.replace(tmp_path, str(report_path))
            except BaseException:
                # Clean up temp file on failure; original report is untouched.
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

            print(f"[FermiEstimation] Appended estimation section to {report_path}")

        except Exception as e:
            print(f"[FermiEstimation] Failed to append to report: {e}")

    def _append_warnings_to_report(
        self,
        report_path: Path,
        warnings_collector: ResearchWarnings,
    ) -> None:
        """Append a warnings section to the end of the report file.

        Only appends to markdown (.md) files. For other formats the warnings
        are still available via the ``warnings`` key in the result dict.
        """
        try:
            if not report_path.exists():
                return
            suffix = report_path.suffix.lower()
            if suffix != ".md":
                # For non-markdown formats, skip file modification but
                # warnings are still in the result dict.
                return

            language = getattr(self.config.research, "language", "en")
            section_text = warnings_collector.to_report_section(language)
            if not section_text:
                return

            import os
            import tempfile

            content = report_path.read_text(encoding="utf-8")
            content += section_text

            fd, tmp_path = tempfile.mkstemp(
                dir=report_path.parent,
                suffix=report_path.suffix,
                prefix=".warnings_tmp_",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                os.replace(tmp_path, str(report_path))
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

            print(f"[Warnings] Appended {warnings_collector.count()} warning(s) to report")

        except Exception as e:
            print(f"[Warnings] Failed to append warnings to report: {e}")

    def _get_content_for_verification(self, session: ResearchSession) -> str:
        """Extract content from session for verification."""
        content_parts = []

        for section_num, section_data in session.section_contents.items():
            if section_num.startswith("_"):
                continue
            content_parts.append(section_data.get("content", ""))

        return "\n\n".join(content_parts)

    # ------------------------------------------------------------------
    # Live report (progressive writing while research runs)
    # ------------------------------------------------------------------

    def _build_live_sink(self, external_sink, session):
        """Combine the caller's sink (Web UI preview) with the Word COM
        sink when config.report.live_report_word is on. Returns None when
        no live output is wanted."""
        from .report.live_report import CompositeSink, WordComSink
        sinks = []
        if external_sink is not None:
            sinks.append(external_sink)
        if self.config.report.live_report_word:
            out_dir = self.config.report.output_dir / "reports"
            out_dir.mkdir(parents=True, exist_ok=True)
            sinks.append(WordComSink(
                output_path=out_dir / f"report_live_{session.session_id}.docx",
                language=self.config.research.language,
            ))
        if not sinks:
            return None
        return CompositeSink(sinks)

    def _freeze_semantics(self, chapters, figure_collection,
                          extras=None) -> str:
        """Canonical semantic snapshot + hash at FREEZE time.

        ``extras`` carries semantic content stored outside the chapter
        map (V1 executive summary / key findings / recommendations) so
        the freeze covers EVERYTHING the reader will read."""
        from .report.semantic_manifest import (
            build_semantic_manifest, manifest_hash)
        manifest = build_semantic_manifest(chapters, figure_collection,
                                           extras=extras)
        digest = manifest_hash(manifest)
        self.semantic_manifest = manifest
        self.semantic_manifest_hash = digest
        print(f"[Freeze] semantic manifest hash: {digest[:16]}…")
        return digest

    def _check_semantics_at_output(self, chapters, figure_collection,
                                   freeze_hash, extras=None) -> str:
        """Recompute the manifest right before the final output.

        Any difference from the freeze-time hash means semantic content
        was generated or altered AFTER verification — a pipeline defect
        that is reported as a CRITICAL warning."""
        from .report.semantic_manifest import (
            build_semantic_manifest, manifest_hash)
        digest = manifest_hash(
            build_semantic_manifest(chapters, figure_collection,
                                    extras=extras))
        if freeze_hash and digest != freeze_hash:
            print(f"[Freeze] SEMANTIC DRIFT DETECTED: "
                  f"{freeze_hash[:16]}… -> {digest[:16]}…")
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL, "Freeze",
                "最終検証後に意味的内容が変更されました（semantic manifest "
                "hash不一致）。パイプライン不具合の可能性があります。",
            )
        return digest

    def _artifact_allowed_extras(self, evidence_locker=None, session=None) -> list:
        """Deterministic artifact content that is NOT semantic body:
        references (from the locker), the report title, standard section
        headings. Anything else that appears only in the artifact is an
        unverified post-freeze ADDITION and fails the check."""
        extras = list(_report_titles(session)) + list(getattr(self, "_report_titles", None) or [])
        if evidence_locker is not None:
            try:
                for ev in evidence_locker.get_all_evidence():
                    extras.append(getattr(ev, "citation_text", "") or "")
                    extras.append(getattr(ev, "title", "") or "")
                    extras.append(getattr(ev, "url", "") or "")
            except Exception:
                pass
        extras.extend([
            "参考文献", "引用文献", "目次", "References", "Sources",
            "Table of Contents", "図表一覧", "Figures and Tables",
            "用語集", "Glossary",
        ])
        # figure-first layout: the appendix heading, the summary's
        # key-number / key-figure headings, the Word page-top note
        from .report import figure_layout
        for table in (figure_layout.APPENDIX_HEADING, figure_layout.KEY_NUMBERS_HEADING,
                      figure_layout.KEY_FIGURE_HEADING, figure_layout.WORD_PAGE_TOP_NOTE,
                      figure_layout.SOURCE_LABEL):
            extras.extend(table.values())
        for columns in figure_layout.KEY_NUMBERS_COLUMNS.values():
            extras.extend(columns)
        return [e for e in extras if e]

    def _check_semantics_in_artifact(self, report_path,
                                     evidence_locker=None, session=None) -> str:
        """Audit item D: verify the frozen semantics inside the ACTUAL
        saved artifact — TWO-WAY (missing frozen content AND unverified
        post-freeze additions both fail). Re-hashing the in-memory
        object only proves the object didn't change, not that the
        renderer wrote it faithfully.

        Returns "pass", "fail" or "skipped:<reason>". A failure raises a
        CRITICAL warning AND the caller marks the run incomplete — a
        mismatching artifact is never a normal completion.
        """
        from .report.semantic_manifest import (
            addition_floor, extract_artifact_text, verify_frozen_in_artifact)
        manifest = getattr(self, "semantic_manifest", None)
        if not manifest:
            return "skipped:no_manifest"
        artifact_text = extract_artifact_text(report_path)
        if artifact_text is None:
            # unreadable artifact: SKIPPED is reported loudly with a
            # HIGH warning — never disguised as a pass
            print(f"[Freeze] artifact check skipped "
                  f"(unreadable format): {report_path}")
            ResearchWarnings.get_instance().add(
                ResearchWarnings.HIGH, "Freeze",
                f"最終成果物（{Path(report_path).name}）を読み戻せない"
                f"ため、凍結内容との照合を実施できませんでした。"
                f"この照合は未実施であり、成功ではありません。")
            return "skipped:unreadable_format"
        result = verify_frozen_in_artifact(
            manifest, artifact_text,
            allowed_extras=self._artifact_allowed_extras(evidence_locker, session),
            min_addition_chars=addition_floor(report_path))
        if result["ok"]:
            print(f"[Freeze] artifact check passed "
                  f"({result['checked']} fragments verified in "
                  f"{Path(report_path).name})")
            return "pass"
        parts = []
        if result["missing"]:
            parts.append(f"{len(result['missing'])}断片が欠落"
                         f"（例: {result['missing'][0]}…）")
        if result.get("additions"):
            parts.append(f"凍結後の未検証追加 {len(result['additions'])}件"
                         f"（例: {result['additions'][0]}…）")
        if result["checked"] == 0:
            parts.append("照合対象0件（空のmanifest）")
        print(f"[Freeze] ARTIFACT CONTENT MISMATCH: {'; '.join(parts)} "
              f"({report_path})")
        ResearchWarnings.get_instance().add(
            ResearchWarnings.CRITICAL, "Freeze",
            f"保存された成果物と凍結済み内容が一致しません: "
            f"{'; '.join(parts)}。この実行は正常完了ではありません。",
        )
        return "fail"

    @staticmethod
    def _emit_live_figures(live_sink, collection) -> None:
        """Emit generated charts/figures to the live report."""
        if live_sink is None or collection is None:
            return
        try:
            for fig in list(getattr(collection, "charts", []) or []) + \
                    list(getattr(collection, "figures", []) or []):
                path = getattr(fig, "image_path", None)
                if not path:
                    continue
                live_sink.on_figure(
                    getattr(fig, "section_id", "") or "",
                    str(path),
                    getattr(fig, "caption", "") or
                    getattr(fig, "title", "") or "",
                )
        except Exception as e:
            print(f"[LiveReport] figure emit failed: {e}")

    # ------------------------------------------------------------------
    # Finalization (common pipeline for V1 / V2 / V3 / manual mode)
    # ------------------------------------------------------------------

    def _build_finalization_runner(self, session, evidence_locker, query,
                                   requirements="", progress_callback=None,
                                   chapter_citation_callback=None):
        from .report.finalization_runner import FinalizationRunner
        # explicit stage override > role-delegated local client > main
        eval_llm, writing_llm = self._finalization_llms()
        runner = FinalizationRunner(
            evidence_locker=evidence_locker,
            session_contents=session.section_contents,
            research_plan=session.research_plan,
            query=query,
            requirements=requirements,
            language=self.config.research.language,
            llm_client=self.llm_client,
            eval_llm=eval_llm,
            writing_llm=writing_llm,
            search_client=self.search_client,
            report_config=self.config.report,
            research_config=self.config.research,
            output_dir=self.config.report.output_dir,
            session_id=session.session_id,
            progress_callback=progress_callback,
            chapter_citation_callback=chapter_citation_callback,
            verification_progress=getattr(self, "verification_progress",
                                          None),
            # resume support: judgements + the edited body on disk
            cache_path=(Path(self.config.report.output_dir)
                        / f"verification_cache_{session.session_id}.json"),
            draft_path=(Path(self.config.report.output_dir)
                        / f"final_body_draft_{session.session_id}.json"),
            resume=bool(getattr(self, "_resuming", False)),
            checkpoint_fn=self._finalization_checkpoint_fn(),
        )
        # figure first: an edit keeps the 図N references and their paragraphs
        if self._planned_figures() is not None or self._verify_keeps_figure_refs:
            runner.keep_figure_references = True
        scale_budget = getattr(self, "scale_budget", None)
        if scale_budget is not None and scale_budget.settings.timed:
            # report scale "saving": once the time budget is exceeded no
            # further verification research / rewrite round starts (asked
            # between rounds; the verification pass itself always runs)
            def _time_is_up(budget=scale_budget):
                if budget.time_exceeded("verification"):
                    budget.skip_stage("verification_extra_rounds")
                    return True
                return False
            runner.budget.stop_fn = _time_is_up
        return runner

    @staticmethod
    def _reference_citations(evidence_locker) -> List[str]:
        """The References list of the live report: the same entries as the
        saved report — only the cited sources once the body is frozen
        (every collected source otherwise)."""
        return [e.citation_text for e in getattr(
            evidence_locker, "get_reference_evidence",
            evidence_locker.get_all_evidence)()]

    def _length_summary(self, session, gen_result=None) -> Dict[str, Any]:
        """Measured body size vs the length setting (for the result/UI).

        body_chars is the verified body's count when the finalization
        loop ran (the same count every length decision uses), otherwise
        the written chapters counted the same way. References, TOC and
        markup are excluded — the target covers the body only."""
        from .report.finalization import count_body_chars
        rp = self.config.report
        mode = (rp.length_mode or "adaptive").lower()
        outcome = getattr(self, "finalization_outcome", None) or {}
        report = outcome.get("length_report") or {}
        body = report.get("body_chars")
        if body is None:
            texts = []
            # 考察 / 付録E are not body (claim-exempt, outside the length)
            uncounted = self._uncounted_layer_keys(session)
            chapters = outcome.get("raw_chapters") or outcome.get("chapters")
            if chapters:
                texts = [t for k, t in chapters.items() if str(k) not in uncounted
                         and not self._is_image_estimate_key(k)]
            elif gen_result is not None and getattr(gen_result, "chapters", None):
                texts = [getattr(ch, "content", "") or ""
                         for k, ch in gen_result.chapters.items()
                         if str(k) not in uncounted and not self._is_image_estimate_key(k)]
            elif session is not None:
                # V1 without verification: count what the generator
                # RENDERED (the legacy page/character adjustment renders a
                # shrunk copy) and the executive summary it prints as body
                # text — the verified path counts that as chapter 要旨
                rendered = getattr(getattr(self, "report_generator", None),
                                   "last_rendered_session", None)
                if getattr(rendered, "section_contents", None) is None:
                    rendered = session
                texts = [d.get("content", "") or ""
                         for k, d in (rendered.section_contents or {}).items()
                         if not str(k).startswith("_") and isinstance(d, dict)
                         and not self._is_layer_chapter(d)
                         and not self._is_image_estimate_key(k)]
                texts.append(self._executive_summary_markdown(rendered))
            exclude = bool(getattr(rp, "exclude_references_from_count", True))
            body = sum(count_body_chars(t, exclude_references=exclude)
                       for t in texts)
        target = None
        if mode == "fixed":
            target = rp.preferred_body_chars or rp.target_characters
        elif rp.preferred_body_chars:
            target = rp.preferred_body_chars
        summary = {"mode": mode, "body_chars": int(body or 0),
                   "target": int(target) if target else None,
                   "hard_min": rp.hard_min_body_chars,
                   "hard_max": rp.hard_max_body_chars}
        if report.get("mode") == "fixed" and "lower" in report:
            # the band the finalization loop judged (and warned) with
            summary.update(target=report.get("target", summary["target"]),
                           **{k: report[k] for k in
                              ("lower", "upper", "within", "over", "under")
                              if k in report})
        elif mode == "fixed" and target:
            tol = (float(rp.length_tolerance)
                   if rp.length_tolerance is not None else 0.20)
            lower, upper = int(target * (1 - tol)), int(target * (1 + tol))
            summary.update(lower=lower, upper=upper,
                           within=lower <= summary["body_chars"] <= upper,
                           over=summary["body_chars"] > upper,
                           under=summary["body_chars"] < lower)
        return summary

    def _warn_on_finalization_outcome(self, outcome) -> None:
        verdict = outcome["verdict"]
        lr = outcome.get("length_report") or {}
        if lr.get("mode") == "fixed" and lr.get("over"):
            ResearchWarnings.get_instance().add(
                ResearchWarnings.HIGH, "Finalize",
                f"本文が目標字数に収まりませんでした（目標 約{lr['target']:,}字・"
                f"上限目安 {lr['upper']:,}字に対し {lr['body_chars']:,}字）。"
                f"主張と出典を守るため、これ以上の機械的な切り詰めはしていません。",
            )
        elif lr.get("mode") == "fixed" and lr.get("under"):
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM, "Finalize",
                f"本文が目標字数に届きませんでした（目標 約{lr['target']:,}字に対し "
                f"{lr['body_chars']:,}字）。根拠の範囲を超える水増しはしていません。",
            )
        if outcome["decision"] == "cancelled":
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL, "Finalize",
                "検証はユーザーによってキャンセルされました。本文は最後に"
                "検証された状態（または未検証）のままレンダリングされます。",
            )
        if outcome["decision"] == "timeout":
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL, "Finalize",
                "検証がタイムアウトしました（verification_timeout_seconds）。"
                "本文は最後に検証された状態のままレンダリングされます。",
            )
        if outcome["decision"] == "finalize_with_limitations":
            ResearchWarnings.get_instance().add(
                ResearchWarnings.HIGH, "Finalize",
                f"追加調査の上限内で解決できない論点が残ったため、限定表現へ"
                f"変更し「調査上の限界」を本文に記載しました"
                f"（未解決issue: {len(verdict.issues)}件）。",
            )
        if outcome.get("over_hard_max"):
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL, "Finalize",
                f"本文が上限文字数(hard_max_body_chars)を超過したまま圧縮"
                f"できませんでした（{verdict.metrics.actual_body_chars}字）。"
                f"このレポートは正常完了ではありません。",
            )
        if verdict.metrics.verification_failed:
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL, "Finalize",
                "最終本文の検証が実行できませんでした（主張抽出0件または"
                "全チャンク失敗）。本文は未検証のため取り扱いに注意して"
                "ください。",
            )

    def _run_finalization_loop(self, result, session, evidence_locker,
                               query, progress_callback=None,
                               requirements="", extra_chapters=None,
                               render_only=None, citation_exempt=None,
                               claim_exempt=None):
        """Verify and finalize the exact body that will be rendered
        (V2 / V3 chapter form). ``claim_exempt``: program-written layer
        chapters (考察 / 付録E) — render-only, outside claim extraction,
        judging and the body length; their citations are still checked.

        Returns (verdict, verification_html_path). After this returns, the
        chapters inside `result` are FROZEN and already display-numbered:
        no LLM may modify them; only deterministic rendering (markdown
        assembly, DOCX/PDF/HTML conversion) is allowed downstream.
        """
        getattr(self, "_cancel_checkpoint", lambda: None)()

        def chapter_citation_cb(sid, evidence):
            ch = result.chapters.get(sid)
            if ch is not None and evidence.url not in ch.citations:
                ch.citations.append(evidence.url)

        runner = self._build_finalization_runner(
            session, evidence_locker, query, requirements,
            progress_callback, chapter_citation_callback=chapter_citation_cb)
        # (one key, or several: the figure semantics and — figure first —
        # the key numbers the program wrote)
        for key in ([render_only] if isinstance(render_only, str) else (render_only or [])):
            if key:
                runner.render_only_sections.add(key)
        for key in (citation_exempt or []):
            if key:
                runner.citation_exempt_sections.add(key)
        for key in (claim_exempt or []):
            if key:
                runner.render_only_sections.add(key)
                runner.claim_exempt_sections.add(key)
        self.finalization_runner = runner
        self.claim_verifier = runner.claim_verifier

        chapters = {sid: ch.content for sid, ch in result.chapters.items()}
        for key, text in (extra_chapters or {}).items():
            if text and text.strip():
                chapters[key] = text

        outcome = runner.run(chapters)
        self.finalization_outcome = outcome
        self._annotate_evidence(evidence_locker)

        # Freeze: write the verified, display-numbered text back into the
        # generation result (extras become chapters of their own).
        # Render-only sections (figure semantics) are written back TOO:
        # "render-only" means never LLM-edited — the verified figure
        # titles/captions/cells must ship in the artifact even when
        # image insertion later fails, or the artifact check would
        # rightly report the frozen content as missing.
        for sid, text in outcome["chapters"].items():
            if sid in result.chapters:
                result.chapters[sid].content = text
                result.chapters[sid].word_count = len(text)
            else:
                result.chapters[sid] = self._make_extra_chapter(sid, text)

        self._warn_on_finalization_outcome(outcome)
        return outcome["verdict"], outcome["html_path"]

    def _annotate_evidence(self, evidence_locker) -> None:
        """What a reader needs next to each source:
        - its reliability, rated by its domain (no LLM) — it was never
          rated, so every source showed 'unverified' even after a
          verification;
        - how the verification used it (claims it supported / was judged
          against / contradicted), once a verification ran.
        Idempotent; never changes the verification itself."""
        if evidence_locker is None:
            return
        try:
            # by the source's domain only (official / academic / major outlet
            # lists): the page-text heuristics rated a short excerpt of a
            # ministry page 'low'; an unknown domain stays 未評価
            from .evidence.locker import QualityCategory, SourceType
            from .evidence.quality_evaluator import QualityEvaluator
            rater = QualityEvaluator(llm_client=None, language=self.config.research.language)
            for ev in evidence_locker.get_all_evidence():
                if ev.quality_category != QualityCategory.UNVERIFIED or not ev.url:
                    continue
                r = rater.evaluate_url(ev.url)
                ev.quality_category = r.get("quality_category", QualityCategory.UNVERIFIED)
                if ev.source_type == SourceType.UNKNOWN:
                    ev.source_type = r.get("source_type", SourceType.UNKNOWN)
                if not ev.quality_indicators.domain_authority:
                    ev.quality_indicators.domain_authority = float(r.get("domain_authority") or 0.0)
        except Exception as e:
            print(f"[Evidence] source rating skipped: {e}")
        outcome = getattr(self, "finalization_outcome", None) or {}
        support = outcome.get("evidence_support")
        # never keep a record carried over from another run
        evidence_locker.drop_verification_records()
        if support is None:
            return
        for ev in evidence_locker.get_all_evidence():
            s = support.get(str(ev.id)) or {}
            ev.metadata["verification"] = {
                "supported": int(s.get("supported", 0)),
                "judged": int(s.get("judged", 0)),
                "contradicted": int(s.get("contradicted", 0)),
            }

    def _run_finalization_v1(self, session, evidence_locker, query,
                             requirements="", progress_callback=None,
                             figure_collection=None, vlm_appendix: Optional[str] = None):
        """Common finalization for the V1 path: the session sections ARE
        the chapters; the frozen, display-numbered text is written back
        before the deterministic V1 render. Figure semantics join the
        verified body as a render-only section. ``vlm_appendix``: 付録E
        (the image model's estimates), after 付録D — render-only,
        citation-exempt and claim-exempt, written back as a marked entry.
        Marked session entries (考察) are exempted by the runner itself."""
        getattr(self, "_cancel_checkpoint", lambda: None)()
        runner = self._build_finalization_runner(
            session, evidence_locker, query, requirements,
            progress_callback)
        self.finalization_runner = runner
        self.claim_verifier = runner.claim_verifier

        chapters = {
            sid: sdata.get("content", "")
            for sid, sdata in session.section_contents.items()
            if not sid.startswith("_") and sdata.get("content")
        }
        # The executive summary / key findings / recommendations are
        # READER-VISIBLE semantic content: they join the verified body
        # BEFORE the freeze as a render-only, citation-exempt chapter
        # (a digest of already-cited claims carries no [SOURCE] tags).
        exec_md = self._executive_summary_markdown(session)
        if exec_md:
            key = "要旨" if self.config.research.language == "ja" \
                else "Executive Summary"
            chapters[key] = exec_md
            runner.render_only_sections.add(key)
            runner.citation_exempt_sections.add(key)
        if figure_collection is not None:
            from .report.semantic_manifest import figure_semantics_markdown
            key = "付録D" if self.config.research.language == "ja" \
                else "Appendix D"
            fig_md = figure_semantics_markdown(
                figure_collection,
                language=self.config.research.language, section_id=key)
            if fig_md.strip():
                chapters[key] = fig_md
                runner.render_only_sections.add(key)
        vlm_key = None
        if vlm_appendix and vlm_appendix.strip():
            from .vision.estimate_chapter import SECTION_ID
            language = str(self.config.research.language or "ja")
            vlm_key = SECTION_ID["en" if language.lower().startswith("en") else "ja"]
            chapters[vlm_key] = vlm_appendix.strip()
            runner.render_only_sections.add(vlm_key)
            runner.citation_exempt_sections.add(vlm_key)
            runner.claim_exempt_sections.add(vlm_key)
        if not chapters:
            return None, None

        outcome = runner.run(chapters)
        self.finalization_outcome = outcome
        self._annotate_evidence(evidence_locker)

        exec_key = "要旨" if self.config.research.language == "ja" \
            else "Executive Summary"
        for sid, text in outcome["chapters"].items():
            if sid in session.section_contents:
                session.section_contents[sid]["content"] = text
            elif sid != exec_key:
                # verified extra chapters (figure semantics) must ship
                # in the rendered report — a frozen chapter that never
                # reaches the artifact fails the artifact check. The
                # executive summary is the exception: the V1 renderer
                # already renders it from _executive_summary verbatim.
                session.section_contents[sid] = {
                    "title": sid, "content": text,
                    "sources": [], "extracted_content": [],
                    # 付録E stays marked: a later verify-only keeps it
                    # exempt, a resume rebuilds it from the figures
                    **(self._image_estimate_marker() if sid == vlm_key else {}),
                }

        self._warn_on_finalization_outcome(outcome)
        return outcome["verdict"], outcome["html_path"]

    def _executive_summary_markdown(self, session) -> str:
        """The V1 executive summary / key findings / recommendations as
        verifiable markdown (empty string when absent)."""
        data = (session.section_contents or {}).get(
            "_executive_summary") or {}
        summary = str(data.get("executive_summary", "") or "").strip()
        findings = [str(f) for f in (data.get("key_findings") or []) if f]
        recs = [str(r) for r in (data.get("recommendations") or []) if r]
        if not (summary or findings or recs):
            return ""
        ja = self.config.research.language == "ja"
        lines = [f"## {'要旨' if ja else 'Executive Summary'}", ""]
        if summary:
            lines.extend([summary, ""])
        if findings:
            lines.append(f"### {'主要な発見' if ja else 'Key Findings'}")
            lines.extend(f"- {f}" for f in findings)
            lines.append("")
        if recs:
            lines.append(f"### {'提言' if ja else 'Recommendations'}")
            lines.extend(f"- {r}" for r in recs)
        if data.get("key_numbers"):
            # figure first: the key numbers the program wrote (values and
            # sources from the claims ledger) are part of the summary
            from .report import figure_layout
            lines.extend(figure_layout.summary_markdown_lines(
                data, None, None, self.config.research.language))
        return "\n".join(lines).strip()

    def _add_key_numbers_chapter(self, result, session, figure_collection) -> Optional[str]:
        """V2 / V3 of a figure-first run: the summary's key numbers (and
        which figure is the key figure) as the opening chapter "0" of the
        generated report — program-written values with their sources, so
        the chapter is verified as it is (render-only, no citation tags).
        Returns its key, or None when there is nothing to print."""
        ff = self._planned_figures()
        if ff is None or result is None:
            return None
        from .report import figure_layout
        language = self.config.research.language
        lang = "ja" if language == "ja" else "en"
        data = (session.section_contents or {}).get("_executive_summary") or {}
        rows = figure_layout.summary_key_numbers(data)
        fig = figure_layout.summary_key_figure(data, figure_collection, ff.registry)
        if not rows and fig is None:
            return None
        key = "0"
        lines = [f"## {key}. {figure_layout.KEY_NUMBERS_HEADING[lang]}", ""]
        if rows:
            cols = figure_layout.KEY_NUMBERS_COLUMNS[lang]
            lines += ["| " + " | ".join(cols) + " |", "|---|---|---|"]
            for r in rows:
                cells = [str(r[k] or "").replace("|", "／").replace("\n", " ")
                         for k in ("label", "value", "source")]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        if fig is not None:
            number = figure_layout.number_of(fig, ff.registry)
            lines.append(f"{figure_layout.KEY_FIGURE_HEADING[lang]}: 図{number}「{fig.title}」"
                         if lang == "ja" else
                         f"{figure_layout.KEY_FIGURE_HEADING[lang]}: Figure {number} \"{fig.title}\"")
        result.chapters[key] = self._make_extra_chapter(key, "\n".join(lines).strip())
        return key

    def _make_extra_chapter(self, sid, text):
        """Wrap a verified extra section (Fermi / glossary / warnings)
        as a chapter so renderers treat it like any frozen chapter."""
        from .report.v2.generator import ChapterContent
        title = ""
        m = re.match(r"^##\s*(?:[^.\n]*\.\s*)?([^\n]+)", text.strip()) \
            if text else None
        if m:
            title = m.group(1).strip()
        return ChapterContent(
            section_number=sid,
            section_title=title or sid,
            content=text,
            word_count=len(text or ""),
            is_draft=False,
        )

    def _build_extra_chapters(self, generator, result, fermi_markdown,
                               figure_collection=None):
        """Body-bound extras (Fermi / glossary / warnings snapshot /
        FIGURE SEMANTICS) that must be part of the body BEFORE final
        verification.

        The figure-semantics chapter is verified but marked RENDER-ONLY:
        the finalization loop may flag issues on it, but never LLM-edits
        it — rendering always uses the frozen collection, so the verified
        text and the rendered figures cannot diverge.

        Returns (extra_chapters, flags): flags record which extras were
        included; flags["figures_key"] names the render-only section.
        """
        language = self.config.research.language
        ja = language == "ja"
        extras = {}
        flags = {}

        if figure_collection is not None:
            from .report.semantic_manifest import figure_semantics_markdown
            key = "付録D" if ja else "Appendix D"
            fig_md = figure_semantics_markdown(
                figure_collection, language=language, section_id=key)
            if fig_md.strip():
                extras[key] = fig_md
                flags["figures"] = True
                flags["figures_key"] = key

        # 付録E: the image model's estimates (render-only, citation- and
        # claim-exempt: flags["vlm_key"]); only when chart reading is on
        vlm = self._image_estimate_appendix(figure_collection)
        if vlm is not None:
            extras[vlm[0]] = vlm[1]
            flags["vlm_key"] = vlm[0]

        if fermi_markdown and fermi_markdown.strip():
            num = "付録A" if ja else "Appendix A"
            title = "フェルミ推定" if ja else "Fermi Estimation"
            body = re.sub(r"^-{3,}\s*\n##[^\n]*\n", "",
                          fermi_markdown.strip())
            extras[num] = f"## {num}. {title}\n\n{body}"
            flags["fermi"] = True

        if (self.config.report.v2_include_glossary
                and getattr(getattr(result, "context", None),
                            "glossary", None)):
            glossary_md = ""
            build = getattr(generator, "build_glossary_markdown", None)
            if callable(build):
                try:
                    glossary_md = build(result) or ""
                except Exception as e:
                    print(f"[Finalize] glossary build failed: {e}")
            if glossary_md.strip():
                num = "付録B" if ja else "Appendix B"
                extras[num] = glossary_md
                flags["glossary"] = True

        collector = ResearchWarnings.get_instance()
        self._warnings_included_count = collector.count()
        if collector.has_warnings():
            num = "付録C" if ja else "Appendix C"
            extras[num] = collector.to_report_section(language).strip()
            flags["warnings"] = True

        return extras, flags

    def _late_warnings_section(self, collector, language) -> str:
        """Warnings raised AFTER finalization, rendered deterministically.

        The pre-finalization snapshot is already inside the verified body;
        only newer entries are appended here."""
        included = getattr(self, "_warnings_included_count", 0)
        entries = collector.to_dict_list()[included:]
        if not entries:
            return ""
        if language == "ja":
            lines = ["\n\n---\n", "## 処理中の警告（レポート確定後）", ""]
        else:
            lines = ["\n\n---\n", "## Processing Warnings (post-finalization)", ""]
        for w in entries:
            lines.append(f"- [{w.get('severity', '')}] "
                         f"{w.get('source', '')}: {w.get('message', '')}")
        return "\n".join(lines)

    def _parallel_cap(self) -> int:
        """research.parallel_max_workers (8 when no config is attached)."""
        rc = getattr(getattr(self, "config", None), "research", None)
        try:
            return int(getattr(rc, "parallel_max_workers", 8) or 8)
        except Exception:
            return 8

    # ------------------------------------------------------------------
    # stage checkpoints / resume helpers
    # ------------------------------------------------------------------

    def _wire_retry(self, client) -> None:
        """Transient-error retry settings from config.api onto a client
        (DelegatedLLMClient forwards them to its local client)."""
        api = getattr(self.config, "api", None)
        try:
            client.retry_attempts = int(getattr(api, "llm_retry_attempts", 3))
            client.retry_backoff_seconds = float(
                getattr(api, "llm_retry_backoff_seconds", 2.0))
        except Exception:
            pass

    def _skip_stage(self, stage: str, progress_callback=None,
                    require: Optional[str] = None) -> bool:
        """True when this is a resumed run and the stage completed in an
        earlier attempt (and its required artifact still exists)."""
        state = getattr(self, "run_state", None)
        if not getattr(self, "_resuming", False) or state is None or not state.done(stage):
            return False
        if require and not Path(require).is_file():
            return False
        if stage not in state.resumed_from:
            state.resumed_from.append(stage)
        label = {"deep_think": "DeepThink", "evidence_review": "根拠の見直し",
                 "fermi": "フェルミ推定", "figures": "図表生成",
                 "insight": "考察",
                 "verification": "検証"}.get(stage, stage)
        print(f"[Resume] {stage}: completed in an earlier attempt, skipped")
        if progress_callback:
            try:
                progress_callback(f"再開: {label}は前回完了しているため省略します", None)
            except Exception:
                pass
        return True

    def _mark_stage(self, stage: str, **artifacts) -> None:
        """Record a completed stage; the researcher's atomic checkpoint
        persists the session (bodies touched by the stage) alongside."""
        state = getattr(self, "run_state", None)
        if state is None:
            return
        checkpoint = getattr(getattr(self, "researcher", None), "_checkpoint", None)
        # (insight: the check pages it registered must be on disk with the
        # session, or a resume would cite evidence that is not there)
        if callable(checkpoint) and stage in ("deep_think", "evidence_review", "insight"):
            try:
                saved = checkpoint(f"{stage}_done", f"{stage} completed") or {}
            except Exception as e:
                print(f"[Resume] checkpoint after {stage} failed: {e}")
                saved = {}
            if "session" not in saved:
                # the bodies this stage touched are NOT on disk: a resume
                # has to run the stage again
                print(f"[Resume] {stage}: session not saved, stage left open")
                return
        state.mark(stage, **artifacts)

    def _mark_verification_done(self, session, verification_html) -> None:
        """Freeze the verified body on disk. The stage counts as completed
        only when the loop ENDED: a cancelled / timed-out verification is
        resumed from its draft and judgement cache, never restored as the
        final body."""
        outcome = self.finalization_outcome or {}
        final_body = self._save_final_body(session, outcome, self.config.report.output_dir)
        if outcome.get("decision") in ("cancelled", "timeout"):
            print("[Resume] verification did not finish; the stage stays open for a resume")
            return
        self._mark_stage("verification", final_body=final_body,
                         verification_html=verification_html)

    def _finalization_checkpoint_fn(self):
        """Session + evidence to disk while the finalization loop runs
        (the evidence it registers, the section stores it appends to) —
        the researcher's atomic checkpoint when there is one. A resumed
        loop then rebuilds the same [SOURCE N] registry its draft cites."""
        checkpoint = getattr(getattr(self, "researcher", None), "_checkpoint", None)
        if not callable(checkpoint):
            return None
        return lambda: checkpoint("finalization", "finalization evidence / draft")

    def _stage_json_path(self, name: str) -> Path:
        sid = ""
        try:
            sid = self.researcher.get_session().session_id
        except Exception:
            pass
        return Path(self.config.report.output_dir) / f"{name}_{sid or 'run'}.json"

    def _save_stage_json(self, name: str, payload) -> Optional[Path]:
        path = self._stage_json_path(name)
        try:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str),
                           encoding="utf-8")
            os.replace(tmp, path)
            return path
        except Exception as e:
            print(f"[Resume] could not save {name}: {e}")
            return None

    def _load_stage_json(self, name: str):
        state = getattr(self, "run_state", None)
        path = Path(state.artifact(name)) if state and state.artifact(name) \
            else self._stage_json_path(name)
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        except Exception as e:
            print(f"[Resume] could not load {name}: {e}")
            return None

    def _restore_figures(self, collection_path: Path):
        """The figure collection of an earlier attempt + a generator for
        the deterministic insertion (no LLM, no network)."""
        from .report.figure_table_generator import FigureTableCollection
        try:
            data = json.loads(collection_path.read_text(encoding="utf-8"))
            collection = FigureTableCollection.from_dict(data)
        except Exception as e:
            print(f"[Resume] figure collection unreadable ({e}); figures skipped")
            return None, None
        # charts rendered by the spec engine: the chart page link
        charts_html = collection_path.parent / "charts.html"
        if charts_html.is_file():
            self.charts_html_path = charts_html
        figures_dir = collection_path.parent
        generator = FigureTableGenerator(
            llm_client=self.llm_client,
            output_dir=figures_dir,
            language=self.config.research.language,
            max_images_per_section=self.config.report.auto_figures_max_images,
            image_min_score=self.config.report.auto_figures_image_min_score,
            image_chars_per_image=self.config.report.auto_figures_image_chars_per_image,
            proxies=self.config.proxy.get_proxies_dict(),
            verify_ssl=self.config.proxy.verify_ssl,
            chart_library=self.config.report.chart_library,
            max_workers=min(self.config.report.figure_max_workers,
                            self.config.research.parallel_max_workers),
            concurrency_limiter=getattr(self, "run_limits", None),
        )
        print(f"[Resume] figures: {len(collection.figures)} figure(s), "
              f"{len(collection.tables)} table(s), {len(collection.charts)} chart(s) reused")
        # the chart checks of that attempt (contradicted judgments, values not
        # found in their sources) are shown again with the reused charts
        try:
            yld = json.loads((figures_dir / "chart_yield.json").read_text(encoding="utf-8"))
            for message in yld.get("warnings") or []:
                ResearchWarnings.get_instance().add(ResearchWarnings.LOW, "AutoFigures", str(message))
        except Exception:
            pass
        return collection, generator

    def _restore_finalization(self, session, result=None, evidence_locker=None) -> bool:
        """A verification that COMPLETED in an earlier attempt: its frozen
        chapters (final_body_<id>.json) become the body again — no LLM
        call. False when the file is missing, in which case the caller
        verifies normally."""
        state = getattr(self, "run_state", None)
        sid = session.session_id
        out = Path(self.config.report.output_dir)
        path = Path(state.artifact("final_body")) if state and state.artifact("final_body") \
            else out / f"final_body_{sid}.json"
        if not path.is_file():
            if state is not None and "verification" in state.resumed_from:
                state.resumed_from.remove("verification")
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[Resume] final body unreadable ({e}); verifying again")
            if state is not None and "verification" in state.resumed_from:
                state.resumed_from.remove("verification")
            return False
        chapters = {str(k): str(v) for k, v in (data.get("chapters") or {}).items()}
        raw = {str(k): str(v) for k, v in (data.get("raw_chapters") or {}).items()}
        if not chapters:
            if state is not None and "verification" in state.resumed_from:
                state.resumed_from.remove("verification")
            return False
        html = out / f"verification_{sid}.html"
        self._restored_verification_html = html if html.is_file() else None
        self.finalization_outcome = {
            "chapters": chapters, "raw_chapters": raw or dict(chapters),
            "verdict": None, "decision": data.get("decision") or "accept",
            "history": [], "limitations": [],
            "ordered_evidence_ids": list(data.get("ordered_evidence_ids") or []),
            "evidence_support": data.get("evidence_support"),
            "html_path": self._restored_verification_html,
            "verification_summary": None, "restored": True,
            "restored_status": data.get("status") if isinstance(data.get("status"), dict) else None,
        }
        # reference entry n must be the evidence the frozen [n] cites: the
        # locker takes the frozen order (as the runner did before freezing)
        ordered_ids = self.finalization_outcome["ordered_evidence_ids"]
        if evidence_locker is not None and ordered_ids:
            try:
                evidence_locker.reorder(ordered_ids)
                if hasattr(evidence_locker, "set_reference_ids"):
                    evidence_locker.set_reference_ids(ordered_ids)
            except Exception as e:
                print(f"[Resume] evidence reorder failed: {e}")
        exec_key = "要旨" if self.config.research.language == "ja" else "Executive Summary"
        if result is not None:            # V2 / V3 chapter form
            for cid, text in chapters.items():
                if cid in result.chapters:
                    result.chapters[cid].content = text
                    result.chapters[cid].word_count = len(text)
                else:
                    result.chapters[cid] = self._make_extra_chapter(cid, text)
        else:                             # V1: the session sections
            for cid, text in chapters.items():
                if cid in session.section_contents:
                    session.section_contents[cid]["content"] = text
                elif cid != exec_key:
                    session.section_contents[cid] = {
                        "title": cid, "content": text,
                        "sources": [], "extracted_content": [],
                        # 付録E (image estimates): marked again, as written
                        **(self._image_estimate_marker()
                           if self._is_image_estimate_key(cid) else {})}
        print(f"[Resume] verification: frozen body of the earlier attempt "
              f"reused ({len(chapters)} chapter(s), decision={self.finalization_outcome['decision']})")
        return True

    def _resume_plan_for_result(self) -> Optional[Dict[str, Any]]:
        """What a resumed run reused: sections (from the researcher), the
        stages skipped as completed, cached judgements, the edited body."""
        plan = dict(getattr(self, "resume_plan", None) or {})
        state = getattr(self, "run_state", None)
        runner = getattr(self, "finalization_runner", None)
        if state is not None and state.resumed_from:
            plan["stages_skipped"] = list(state.resumed_from)
        if runner is not None:
            if getattr(runner, "cache_entries_loaded", 0):
                plan["verification_cache_entries"] = int(runner.cache_entries_loaded)
            if getattr(runner, "resumed_from_draft", False):
                plan["resumed_from_draft"] = True
        return plan or None

    def _enhance_sections_with_full_evidence(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        query: str,
    ) -> ResearchSession:
        """
        Enhance report sections by reviewing ALL evidence across the entire locker.

        This method:
        1. Reviews all evidence in the locker (not just per-section)
        2. Identifies key numerical data, notable events, and important facts
        3. Re-accesses URLs that contain important data for precise extraction
        4. Regenerates section content with comprehensive evidence integration

        Args:
            session: Research session with section contents
            evidence_locker: Evidence locker with all collected evidence
            query: Original research query

        Returns:
            Enhanced ResearchSession with improved section contents
        """
        try:
            section_keys = []
            for key, data in session.section_contents.items():
                if key.startswith("_"):
                    continue
                content = data.get("content", "")
                if (len(content.strip()) < 200 or data.get("gaps") or data.get("information_gaps")
                        or data.get("confidence", data.get("confidence_level")) == "low"
                        or (data.get("sources") and "[SOURCE " not in content)):
                    section_keys.append(key)
            if not section_keys:
                return session
            all_evidence = evidence_locker.get_all_evidence()
            if not all_evidence:
                print("[Evidence Review] No evidence available for enhancement")
                return session

            print(f"[Evidence Review] Reviewing {len(all_evidence)} evidence items across all sections")

            # Step 1: Build a comprehensive evidence summary
            evidence_summaries = []
            urls_with_key_data = []
            for ev in all_evidence:
                url = getattr(ev, 'url', '')
                title = getattr(ev, 'title', '')
                excerpt = getattr(ev, 'content_excerpt', '')
                section_ref = getattr(ev, 'section_reference', '')
                relevance = getattr(ev, 'relevance_score', 0)
                ev_type = getattr(ev, 'evidence_type', '')

                evidence_summaries.append({
                    "url": url,
                    "title": title,
                    "excerpt": excerpt[:300] if excerpt else "",
                    "section": section_ref,
                    "relevance": relevance,
                    "type": str(ev_type),
                })

                # Identify URLs likely to contain important numerical data
                if excerpt:
                    import re
                    has_numbers = bool(re.search(r'\d+[.,]?\d*\s*[%％億万兆ドル円]', excerpt))
                    has_year_data = bool(re.search(r'(19|20)\d{2}年?', excerpt))
                    if (has_numbers or has_year_data) and relevance and relevance >= 0.5:
                        urls_with_key_data.append({
                            "url": url,
                            "title": title,
                            "reason": "Contains key numerical data/dates",
                        })

            # Step 2: Re-access important URLs for precise data extraction
            re_extracted_data = {}
            if urls_with_key_data:
                targets = [u for u in urls_with_key_data[:5]  # Limit re-access
                           if u["url"] and u["url"].startswith("http")]
                print(f"[Evidence Review] Re-accessing {len(targets)} URLs for precise data")

                def _reaccess(url_info):
                    url = url_info["url"]
                    try:
                        stored = evidence_locker.get_by_url(url)
                        raw_text = getattr(stored, "extracted_text", "") if stored else ""
                        if not raw_text:
                            page = self.search_client.get_page_content(url)
                            raw_text = page.text_content if not page.metadata.get("error") else ""
                        if raw_text and len(raw_text) > 100:
                            print(f"[Evidence Review] Re-extracted data from: {url[:60]}")
                            return {"title": url_info["title"], "content": raw_text[:3000]}
                    except Exception as e:
                        print(f"[Evidence Review] Failed to re-access {url[:60]}: {e}")
                    return None

                # the re-fetches are independent: run them concurrently
                # (serial browsers keep one at a time)
                workers = effective_workers(self._parallel_cap(), 5, len(targets))
                if getattr(getattr(self, "search_client", None),
                           "requires_serial_access", False):
                    workers = 1
                if workers > 1:
                    with ContextThreadPoolExecutor(max_workers=workers) as ex:
                        fetched = list(ex.map(_reaccess, targets))
                else:
                    fetched = [_reaccess(t) for t in targets]
                for url_info, data in zip(targets, fetched):
                    if data:
                        re_extracted_data[url_info["url"]] = data

            # Step 3: Generate comprehensive evidence overview for LLM
            evidence_overview = self._build_evidence_overview(evidence_summaries, re_extracted_data)

            # Step 4: Enhance each section with full evidence context
            if not section_keys:
                print("[Evidence Review] No sections to enhance")
                return session

            # Collect all current section contents for cross-reference
            all_sections_text = ""
            for key in section_keys:
                section_data = session.section_contents[key]
                title = section_data.get("title", key)
                content = section_data.get("content", "")
                all_sections_text += f"\n### Section {key}: {title}\n{content[:500]}...\n"

            # under a writing budget every section has a share of it; the
            # enhancement and the fill for an empty section stay inside it
            budget = self._writing_budget_or_none()
            n_body = max(1, sum(1 for k in session.section_contents
                                if not str(k).startswith("_")))
            section_share = int(budget) // n_body if budget else None
            dt_share = self._deep_think_share()

            def _review_one(section_key):
                """One LLM call per section; reads only shared, frozen
                inputs (overview, re-extracted data, section snapshot)."""
                section_data = session.section_contents[section_key]
                current_content = section_data.get("content", "")
                section_title = section_data.get("title", section_key)
                if current_content and len(current_content) > 200:
                    # Still enhance with key data from re-accessed URLs
                    return "enhanced", current_content, self._enhance_section_content(
                        section_key=section_key,
                        section_title=section_title,
                        current_content=current_content,
                        evidence_overview=evidence_overview,
                        re_extracted_data=re_extracted_data,
                        all_sections_text=all_sections_text,
                        query=query,
                        section_share=section_share,
                    )
                # Generate content for empty/short sections
                return "generated", current_content, self._generate_section_from_evidence(
                    section_key=section_key,
                    section_title=section_title,
                    evidence_overview=evidence_overview,
                    re_extracted_data=re_extracted_data,
                    all_sections_text=all_sections_text,
                    query=query,
                    max_chars=(max(150, int(section_share * (1 - dt_share)))
                               if section_share else None),
                )

            # sections are independent: review them concurrently, apply
            # the results in section order
            workers = effective_workers(self._parallel_cap(), 4, len(section_keys))
            if workers > 1:
                with ContextThreadPoolExecutor(max_workers=workers) as ex:
                    reviewed = list(ex.map(_review_one, section_keys))
            else:
                reviewed = [_review_one(k) for k in section_keys]
            for section_key, (kind, current_content, text) in zip(section_keys, reviewed):
                if kind == "enhanced":
                    if text and len(text) > len(current_content) * 0.8:
                        session.section_contents[section_key]["content"] = text
                        print(f"[Evidence Review] Enhanced section {section_key}: {len(current_content)} -> {len(text)} chars")
                elif text and len(text) > 50:
                    session.section_contents[section_key]["content"] = text
                    print(f"[Evidence Review] Generated content for section {section_key}: {len(text)} chars")

            print("[Evidence Review] Section enhancement complete")
            return session

        except Exception as e:
            print(f"[Evidence Review] Enhancement failed: {e}")
            return session

    def _build_evidence_overview(
        self,
        evidence_summaries: List[Dict[str, Any]],
        re_extracted_data: Dict[str, Dict[str, str]],
    ) -> str:
        """Build a comprehensive evidence overview string for LLM context."""
        parts = []

        # Key evidence items
        parts.append("=== Evidence Overview ===")
        for i, ev in enumerate(evidence_summaries[:30], 1):  # Top 30 evidence items
            parts.append(
                f"[{i}] {ev['title'][:80]} (section: {ev['section']}, relevance: {ev['relevance']:.1f})"
                f"\n    {ev['excerpt'][:200]}"
            )

        # Re-extracted precise data
        if re_extracted_data:
            parts.append("\n=== Re-extracted Key Data ===")
            for url, data in re_extracted_data.items():
                parts.append(f"\nSource: {data['title']}")
                parts.append(f"URL: {url}")
                parts.append(f"Data: {data['content'][:500]}")

        return "\n".join(parts)

    def _enhance_section_content(
        self,
        section_key: str,
        section_title: str,
        current_content: str,
        evidence_overview: str,
        re_extracted_data: Dict[str, Dict[str, str]],
        all_sections_text: str,
        query: str,
        section_share: Optional[int] = None,
    ) -> Optional[str]:
        """Enhance existing section content with full evidence context."""
        try:
            lang = self.config.research.language
            # under a writing budget the enhancement replaces detail, it
            # does not grow the section (the budget was set at drafting):
            # up to 10% more only while the section stays inside its share
            length_rule = ""
            if section_share or self._writing_budget_or_none():
                grown = int(len(current_content) * 1.1)
                if section_share:
                    grown = min(grown, int(section_share))
                cap = max(200, len(current_content), grown)
                length_rule = (
                    f"7. 強化後の本文は{cap:,}字以内に収めること（現在の長さを保ち、"
                    f"重要度の低い記述を具体的なデータに置き換える）\n"
                    if lang == "ja" else
                    f"7. Keep the enhanced text within {cap:,} characters (keep the "
                    f"current length; replace low-value detail with concrete data)\n")
            if lang == "ja":
                prompt = f"""あなたはリサーチレポートのセクション内容を強化するアシスタントです。

【リサーチテーマ】
{query}

【現在のセクション】
セクション {section_key}: {section_title}

【現在の内容】
{current_content[:3000]}

【全エビデンスからの重要データ】
{evidence_overview[:4000]}

【他セクションの概要（重複回避用）】
{all_sections_text[:1500]}

【指示】
上記のエビデンスデータを活用して、このセクションの内容を強化してください。

重要ルール:
1. 具体的な数字、統計データ、年月日は正確に引用すること（要約せず直接使用）
2. 重要な出来事や数値データは具体的に記載すること
3. エビデンスに含まれる特徴的なデータポイントを見逃さないこと
4. 他のセクションと重複しないようにすること
5. 元の内容の構造を維持しつつ、情報を充実させること
6. 推測や仮定は明示すること
{length_rule}
強化した本文のみを出力してください（JSON不要）:"""
            else:
                prompt = f"""You are enhancing a research report section with comprehensive evidence.

[RESEARCH TOPIC]
{query}

[CURRENT SECTION]
Section {section_key}: {section_title}

[CURRENT CONTENT]
{current_content[:3000]}

[KEY DATA FROM ALL EVIDENCE]
{evidence_overview[:4000]}

[OTHER SECTIONS OVERVIEW (for avoiding duplication)]
{all_sections_text[:1500]}

[INSTRUCTIONS]
Enhance this section using the evidence data above.

Key rules:
1. Use exact numbers, statistics, dates from evidence (don't summarize - use directly)
2. Include specific events and data points
3. Don't miss distinctive data points from evidence
4. Avoid duplication with other sections
5. Maintain original structure while enriching content
6. Mark speculation explicitly
{length_rule}
Output only the enhanced text (no JSON):"""

            response = self.llm_client.generate(prompt)
            if response and response.content and len(response.content.strip()) > 50:
                return response.content.strip()
        except Exception as e:
            print(f"[Evidence Review] Section enhancement failed for {section_key}: {e}")
        return None

    def _generate_section_from_evidence(
        self,
        section_key: str,
        section_title: str,
        evidence_overview: str,
        re_extracted_data: Dict[str, Dict[str, str]],
        all_sections_text: str,
        query: str,
        max_chars: Optional[int] = None,
    ) -> Optional[str]:
        """Generate section content from full evidence when content is missing.

        max_chars: the section's share of a writing budget (None = free).
        With it the prompt states the cap and asks for the key points
        rather than "comprehensive, detailed" coverage."""
        try:
            lang = self.config.research.language
            if max_chars:
                detail_ja, cover_ja = "要点を", "重要度の高いものから選んで"
                detail_en, cover_en = "focused", "selectively, most important first"
                length_rule_ja = (f"7. 本文は{int(max_chars):,}字以内に収めること"
                                  f"（重要なデータを優先し、網羅より要点を選ぶ）\n")
                length_rule_en = (f"7. Keep the text within {int(max_chars):,} characters "
                                  f"(prioritise key data over coverage)\n")
            else:
                detail_ja, cover_ja = "詳細な内容を", "網羅的に"
                detail_en, cover_en = "detailed", "comprehensively"
                length_rule_ja = length_rule_en = ""
            if lang == "ja":
                prompt = f"""あなたはリサーチレポートのセクションを執筆するアシスタントです。

【リサーチテーマ】
{query}

【執筆するセクション】
セクション {section_key}: {section_title}

【利用可能なエビデンス（全体）】
{evidence_overview[:5000]}

【他セクションの概要（重複回避用）】
{all_sections_text[:1500]}

【指示】
上記のエビデンスに基づいて、このセクションの{detail_ja}執筆してください。

重要ルール:
1. エビデンスに含まれる具体的な数字、統計データ、年月日を正確に使用すること
2. 重要なデータは要約せず直接引用すること
3. 特徴的な数字や出来事を{cover_ja}取り込むこと
4. 他のセクションと重複する内容は避けること
5. 論理的な構成で記述すること
6. エビデンスにない情報は含めないこと
{length_rule_ja}
本文のみを出力してください（JSON不要、見出し不要）:"""
            else:
                prompt = f"""You are writing a research report section from evidence.

[RESEARCH TOPIC]
{query}

[SECTION TO WRITE]
Section {section_key}: {section_title}

[AVAILABLE EVIDENCE (ALL)]
{evidence_overview[:5000]}

[OTHER SECTIONS (avoid duplication)]
{all_sections_text[:1500]}

[INSTRUCTIONS]
Write {detail_en} content for this section based on the evidence above.

Key rules:
1. Use exact numbers, statistics, dates from evidence
2. Don't summarize key data - use it directly
3. Include distinctive data points {cover_en}
4. Avoid content already covered in other sections
5. Write with logical structure
6. Don't include information not in the evidence
{length_rule_en}
Output only the text (no JSON, no heading):"""

            response = self.llm_client.generate(prompt)
            if response and response.content and len(response.content.strip()) > 50:
                return response.content.strip()
        except Exception as e:
            print(f"[Evidence Review] Section generation failed for {section_key}: {e}")
        return None

    def _generate_figure_collection(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
    ):
        """ALL semantic figure work — BEFORE final verification.

        Numerical extraction, chart analysis, chart rendering and every
        LLM-generated title/caption/insight happen here, so the figure
        semantics can join the finalization body and be VERIFIED before
        the freeze. Returns (collection, generator) or (None, None).

        Uses intelligent chart analysis when enabled:
        1. Extract numerical data from evidence
        2. Calculate derived metrics (CAGR, growth rates)
        3. Analyze data for chart opportunities
        4. Generate charts with insights
        """
        import traceback

        planned = self._planned_figures()
        if planned is not None:
            # figure first: the plan was made before the chapters were
            # written — no extraction, no chart spec, no image selection
            return self._figure_collection_from_plan(planned, session, evidence_locker)

        figures_dir = self.config.report.output_dir / "reports" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        # Get proxy settings
        proxies = None
        if self.config.proxy.is_configured():
            proxies = self.config.proxy.get_proxies_dict()

        # Step 1-3: Extract numerical data and analyze for charts
        numerical_store = None
        chart_recommendations = []
        demoted_tables = []
        quality_rejection_summary = ""

        if self.config.report.numerical_extraction:
            try:
                numerical_store = self._numerical_store_for(
                    session, evidence_locker)

                # Step 2: Calculate derived metrics if enabled
                if self.config.report.derived_metrics and numerical_store:
                    calculator = DerivedMetricsCalculator(numerical_store)
                    derived = calculator.calculate_all(
                        include_shares=bool(getattr(self.config.report,
                                                    "derived_market_shares", False)))
                    numerical_store.add_many(derived)

                    # Fill missing data if enabled
                    if self.config.report.derived_fill_missing:
                        for series in numerical_store.get_time_series():
                            interpolated = calculator.interpolate_missing_years(series)
                            numerical_store.add_many(interpolated)

                # Step 3: Analyze for intelligent charts if enabled (the
                # legacy store-wide scan; the spec engine replaces it)
                if self.config.report.intelligent_charts and numerical_store \
                        and self.config.report.chart_engine != "spec":
                    analyzer = ChartAnalyzer(
                        llm_client=self.llm_client if self.config.report.chart_insights else None,
                        max_workers=min(self.config.report.figure_max_workers,
                                        self.config.research.parallel_max_workers),
                        concurrency_limiter=getattr(self, "run_limits", None),
                        language=self.config.research.language,
                        min_confidence=self.config.report.numerical_min_confidence,
                        use_llm_analysis=self.config.report.chart_insights,
                        fill_missing_data=False,  # Already done above
                        max_charts_per_section=self.config.report.chart_max_per_section,
                    )

                    research_topic = session.query if session else ""
                    chart_recommendations = analyzer.analyze(
                        store=numerical_store,
                        research_topic=research_topic,
                    )
                    # Rejected-but-tabular candidates become tables instead;
                    # the rejection breakdown feeds the zero-figure warning
                    demoted_tables = list(analyzer.demoted_table_candidates)
                    quality_rejection_summary = (
                        analyzer.quality_gate.rejection_summary())
                    if quality_rejection_summary:
                        print(f"[AutoFigures] {quality_rejection_summary}")

                # Save numerical data store
                if numerical_store:
                    store_path = figures_dir / "numerical_data.json"
                    numerical_store.save_to_json(store_path)

            except Exception as e:
                print(f"[AutoFigures] Numerical data extraction/analysis failed: {e}")
                traceback.print_exc()
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM,
                    "AutoFigures",
                    f"Numerical data extraction/analysis failed. "
                    f"Intelligent charts will not be generated; "
                    f"only basic figure/table extraction may still work. Error: {e}",
                )
                # Continue without numerical data — figure/table extraction can still work

        # Step 4: Create figure generator
        generator = FigureTableGenerator(
            llm_client=self.llm_client,
            output_dir=figures_dir,
            language=self.config.research.language,
            max_images_per_section=self.config.report.auto_figures_max_images,
            image_min_score=self.config.report.auto_figures_image_min_score,
            image_chars_per_image=self.config.report.auto_figures_image_chars_per_image,
            proxies=proxies,
            verify_ssl=self.config.proxy.verify_ssl,
            chart_library=self.config.report.chart_library,
            max_workers=min(self.config.report.figure_max_workers,
                                        self.config.research.parallel_max_workers),
                        concurrency_limiter=getattr(self, "run_limits", None),
        )
        # the run's image model (VLM), when a use is active: it may veto an
        # accepted web image and read web charts (付録E); set on the instance
        vlm_use = self._vision_use()
        if vlm_use is not None:
            generator.vlm_use = vlm_use

        # Step 5: Generate figures/tables/charts
        use_spec = (self.config.report.chart_engine == "spec"
                    and numerical_store is not None)
        self.charts_html_path = None
        # report scale "saving", time budget exceeded: the table
        # extraction (LLM) and the Web image collection (downloads) are
        # optional — they are not asked for; charts keep their small cap
        include_images = bool(self.config.report.auto_figures_include_images)
        include_tables = bool(self.config.report.auto_figures_include_tables)
        if include_images and self._scale_time_skip("web_image_collection"):
            include_images = False
        if include_tables and self._scale_time_skip("table_extraction"):
            include_tables = False
        try:
            if use_spec:
                # images / tables as before; charts from the per-chapter
                # SPEC over the certainty-tagged data layer
                collection = generator.generate_from_recommendations(
                    session=session,
                    evidence_locker=evidence_locker,
                    recommendations=[],
                    include_images=include_images,
                    include_tables=include_tables,
                    demoted_tables=[],
                )
                if self.config.report.auto_figures_include_charts:
                    collection.charts.extend(self._spec_charts(
                        session, evidence_locker, numerical_store, figures_dir))
            elif chart_recommendations or demoted_tables:
                collection = generator.generate_from_recommendations(
                    session=session,
                    evidence_locker=evidence_locker,
                    recommendations=chart_recommendations,
                    include_images=include_images,
                    include_tables=include_tables,
                    demoted_tables=demoted_tables,
                )
            else:
                # Fallback to standard generation
                collection = generator.generate_figures_and_tables(
                    session=session,
                    evidence_locker=evidence_locker,
                    include_images=include_images,
                    include_tables=include_tables,
                    include_charts=self.config.report.auto_figures_include_charts,
                )
        except Exception as e:
            print(f"[AutoFigures] Figure/table generation failed: {e}")
            traceback.print_exc()
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM,
                "AutoFigures",
                f"Figure/table/chart generation failed. "
                f"Report will not contain any auto-generated visual elements. Error: {e}",
            )
            return None, None

        # live report: charts/figures become visible as soon as generated
        self._emit_live_figures(getattr(self, "live_sink", None), collection)

        # Guarantee layer: sections whose table extraction came up empty
        # still get a 主要数値一覧 table synthesized from the numerical store
        if self.config.report.auto_figures_include_tables and numerical_store:
            try:
                generator.add_numeric_summary_tables(collection, numerical_store)
            except Exception as e:
                print(f"[AutoFigures] numeric summary tables failed: {e}")

        # Report extraction results
        n_figures = len(collection.figures)
        n_tables = len(collection.tables)
        n_charts = len(collection.charts)
        total = n_figures + n_tables + n_charts

        # Table-zero visibility: tables silently absent (while charts exist)
        # was indistinguishable from "no tables wanted"
        if (self.config.report.auto_figures_include_tables
                and n_tables == 0 and total > 0):
            n_points = len(numerical_store.data_points) if numerical_store else 0
            ResearchWarnings.get_instance().add(
                ResearchWarnings.LOW,
                "AutoFigures",
                f"表は0件でした（図・チャートは{total}件生成）。HTML表の取得・"
                f"LLM表抽出・数値一覧の全てで表になるデータが見つかりません"
                f"でした（数値データ点: {n_points}）。",
            )

        print(f"[AutoFigures] Extraction complete: "
              f"{n_figures} figure(s), {n_tables} table(s), {n_charts} chart(s)")

        if total == 0:
            print("[AutoFigures] No figures, tables, or charts were extracted. "
                  "Skipping insertion into report.")
            n_points = len(numerical_store.data_points) if numerical_store else 0
            detail = f"品質検定の内訳 — {quality_rejection_summary}。" \
                if quality_rejection_summary else \
                "収集ソースに統計・数値情報が少ない可能性があります。"
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM,
                "AutoFigures",
                f"図表の自動生成は実行されましたが、0件でした"
                f"（抽出できた数値データ: {n_points}点、チャート推奨: "
                f"{len(chart_recommendations)}件）。{detail}"
                f"意味のない図（同値の羅列・年同士のプロット等）は品質検定で"
                f"自動的に除外されます。",
            )
            return None, None

        return collection, generator

    def _insert_figures_into_report(
        self,
        report_path: Path,
        collection,
        generator,
    ) -> Optional[Path]:
        """DETERMINISTIC insertion of the frozen figure collection.

        Runs AFTER the freeze: no LLM is involved — the images, captions
        and table cells were generated and verified before finalization;
        this step only places them into the rendered file.
        """
        import traceback

        if collection is None or generator is None:
            return None
        figures_dir = generator.output_dir
        n_items = (len(collection.figures) + len(collection.tables)
                   + len(collection.charts))

        # Step 6: Read the report content (text formats only — .docx/.pdf are
        # binary and their insertion paths below don't need the raw text)
        content = ""
        if report_path.suffix.lower() in ('.md', '.txt', '.html'):
            try:
                content = None
                encodings = ['utf-8', 'utf-8-sig', 'cp932', 'shift_jis', 'latin-1']
                for encoding in encodings:
                    try:
                        with open(report_path, 'r', encoding=encoding) as f:
                            content = f.read()
                        break
                    except UnicodeDecodeError:
                        continue
                if content is None:
                    with open(report_path, 'r', encoding='utf-8', errors='replace') as f:
                        content = f.read()
            except Exception as e:
                print(f"[AutoFigures] Failed to read report file {report_path}: {e}")
                return None

        # Step 7: Insert figures/tables into the report
        try:
            suffix = report_path.suffix.lower()

            if suffix == '.md':
                updated_content = generator.add_figures_to_markdown(content, collection)
                updated_path = report_path.parent / f"{report_path.stem}_with_figures.md"
                with open(updated_path, 'w', encoding='utf-8') as f:
                    f.write(updated_content)
            elif suffix == '.docx':
                planned = self._planned_figures()
                if planned is not None:
                    # numbered figures: placed by the layout module with the
                    # run's placement (page_top: before the paragraph that
                    # names the figure — Word cannot pin a figure to a page)
                    from .report import figure_layout
                    if self._figure_layout_notes is None:
                        self._figure_layout_notes = []
                    updated_path = figure_layout.add_figures_to_docx(
                        report_path, collection, planned.registry,
                        self.config.research.language,
                        figure_placement=_figure_placement(self.config),
                        legacy=generator.add_figures_to_docx,
                        notes=self._figure_layout_notes)
                else:
                    updated_path = generator.add_figures_to_docx(
                        docx_path=report_path,
                        collection=collection,
                    )
                if not updated_path:
                    print(f"[AutoFigures] DOCX insertion failed; the report "
                          f"keeps its original content without figures.")
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.MEDIUM,
                        "AutoFigures",
                        f"{n_items}件の図表を生成しましたが、DOCXへの挿入に失敗"
                        f"しました。図表ファイル自体は {figures_dir} に保存"
                        f"されています。",
                    )
                    return None
            elif suffix == '.pdf':
                # a finished PDF cannot be edited here (the old path rebuilt
                # it from EMPTY text: a file holding only the figures). V1
                # places them while rendering; anything else says so.
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM, "AutoFigures",
                    f"PDF には図表を挿入できませんでした（{n_items}件）。画像ファイルは "
                    f"{figures_dir} に保存されています。")
                return None
            elif suffix == '.html':
                updated_path = generator.add_figures_to_pdf(
                    markdown_content=content,
                    collection=collection,
                    output_path=report_path.parent / f"{report_path.stem}_with_figures.pdf",
                )
                if not updated_path:
                    updated_path = report_path
            else:
                # Fallback: treat as markdown
                updated_content = generator.add_figures_to_markdown(content, collection)
                updated_path = report_path.parent / f"{report_path.stem}_with_figures.md"
                with open(updated_path, 'w', encoding='utf-8') as f:
                    f.write(updated_content)

            print(f"[AutoFigures] Report with figures saved to: {updated_path}")

        except Exception as e:
            print(f"[AutoFigures] Failed to insert figures into report: {e}")
            traceback.print_exc()
            return None

        # Export collection metadata
        try:
            collection_path = figures_dir / "figures_tables.json"
            generator.export_collection(collection, collection_path)
        except Exception as e:
            print(f"[AutoFigures] Failed to export collection metadata: {e}")
            # Non-fatal — the report was already saved

        return updated_path

    def _spec_charts(self, session, evidence_locker, store, figures_dir) -> list:
        """Charts as spec + fixed renderer (chartkit): per chapter, a
        deterministic catalog of certainty-tagged series is built from the
        numerical store, ONE LLM call writes a panel spec for that chapter
        (which series, which form, emphasis, caption, judgment — never a
        number), the spec is validated against the data, and the fixed
        renderers draw PNGs (for MD / DOCX / PDF) and one HTML page
        (Chart.js, for the browser). Returns Figure objects."""
        import re as _re
        from .chartkit import (build_section_catalog, build_messages, panel_semantics,
                               parse_panels, render_html, render_png, validate_panels)
        from .chartkit import forms as chart_forms
        from .chartkit.data_layer import DEFAULT_PRIMARY_DOMAINS, SourcePolicy
        from .chartkit.facts import apply_facts
        from .chartkit.grounding import PROBLEM_TEXT, ground_panel
        from .chartkit.render_png import FONT_STATE
        from .report.figure_table_generator import Figure, FigureType, judgment_label
        from .utils.concurrency import ContextThreadPoolExecutor

        rc, rp = self.config.research, self.config.report
        language = rc.language
        figures_dir = Path(figures_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        max_panels = max(1, int(getattr(rp, "chart_max_per_section", 3) or 3))
        # report-wide cap (0 = unlimited): the charts kept are chosen across
        # chapters below, so every chapter keeps its first chart first
        max_total = max(0, int(getattr(rp, "chart_max_total", 0) or 0))
        # classic keeps the v1.5 look; enhanced = the recommended changes
        style = str(getattr(rp, "chart_style", "enhanced") or "enhanced")
        # the enhanced style's new forms (donut / slope / ridge / line_period /
        # scatter / heatmap / flow / bubble / rank / area / spread); off = the
        # five forms, made exactly as before
        new_forms = style == "enhanced" and bool(getattr(rp, "chart_new_forms", True))
        primary = tuple(DEFAULT_PRIMARY_DOMAINS) + tuple(getattr(rp, "chart_primary_domains", None) or [])
        policy = SourcePolicy.for_style(style, primary)
        llm = self.stage_llm_clients.get("evaluation", self.llm_client)
        cancel = getattr(self, "_cancel_checkpoint", lambda: None)

        plan_items = {}
        try:
            for it in session.research_plan.table_of_contents.get_flat_sections():
                plan_items[str(it.section)] = it
        except Exception:
            plan_items = {}
        sections = [(sid, sd) for sid, sd in (session.section_contents or {}).items()
                    if not str(sid).startswith("_")]

        def _evidence_ids(sid):
            try:
                return [e.id for e in evidence_locker.get_section_evidence(sid)]
            except Exception:
                return []

        # yield: how many points / series / panels survived each step, and
        # why the rest did not (figures/chart_yield.json)
        chart_yield = {"style": style, "new_forms": new_forms,
                       "data_points": len(store.data_points), "chapters": {}}
        claimed_ids: set = set()
        catalogs = {}
        for sid, sd in sections:
            ev_ids = _evidence_ids(sid)
            claimed_ids.update(ev_ids)
            cat = build_section_catalog(store.data_points, sid, ev_ids,
                                        primary_domains=policy,
                                        drop_mixed_periods=(style == "enhanced"),
                                        new_forms=new_forms)
            chart_yield["chapters"][str(sid)] = {"catalog": dict(cat.stats)}
            if new_forms:
                # how many series (ridge / heatmap / rank: sets, scatter: pairs,
                # bubble: pairs with a size series, flow: breakdowns, area: one
                # entity's breakdowns over time, spread: series with a row several
                # sources state) fit each new form, whatever the LLM picks
                chart_yield["chapters"][str(sid)]["candidates"] = \
                    chart_forms.candidate_counts(cat.to_data(extended=True))
            if not cat.is_empty():
                catalogs[sid] = (cat, sd)
        section_ids = {str(sid) for sid, _sd in sections}
        chart_yield["points_without_chapter"] = sum(
            1 for dp in store.data_points
            if str(getattr(dp, "section_id", "") or "") not in section_ids
            and str(getattr(dp, "evidence_id", "") or "") not in claimed_ids)
        print(f"[AutoFigures] chart spec ({style}): {len(catalogs)}/{len(sections)} chapters have "
              f"plottable series; up to {max_panels} panels each"
              + (f", {max_total} in the report" if max_total else ""))
        if not catalogs:
            self._write_chart_yield(figures_dir, chart_yield)
            return []

        def _spec_for(sid):
            cat, sd = catalogs[sid]
            try:
                cancel()
                item = plan_items.get(sid)
                title = sd.get("title") or (getattr(item, "title", "") if item else "") or sid
                goal = (getattr(item, "description", "") if item else "") or \
                    (sd.get("content") or "")[:400]
                msgs = build_messages(f"{sid}. {title}", goal,
                                      cat.catalog_for_prompt(forms=new_forms),
                                      max_panels=max_panels, language=language,
                                      research_topic=getattr(session, "query", "") or "",
                                      style=style, new_forms=new_forms)
                resp = llm.generate(msgs["user"], system_prompt=msgs["system"])
                status: dict = {}
                panels = parse_panels(getattr(resp, "content", "") or "", status)
                safe_sid = _re.sub(r"[^0-9a-z]", "_", str(sid).lower())
                used_ids: set = set()
                for i, p in enumerate(panels):
                    pid = _re.sub(r"[^a-z0-9_]", "_", str(p.get("id") or f"p{i + 1}").lower()).strip("_") or f"p{i + 1}"
                    base_pid, n = pid, 2
                    while pid in used_ids:        # two panels, one PNG path
                        pid = f"{base_pid}_{n}"
                        n += 1
                    used_ids.add(pid)
                    p["id"] = f"s{safe_sid}_{pid}"
                vstats: dict = {}
                valid, rejected = validate_panels(panels, cat.to_data(extended=new_forms),
                                                  max_panels=max_panels, stats=vstats, style=style,
                                                  new_forms=new_forms)
                info = {"parsed": bool(status.get("ok")), "proposed": len(panels),
                        "over_limit": vstats.get("over_limit", 0)}
                return sid, title, valid, [{"id": p.get("id") if p else None, "reason": r,
                                            "form_requested": p.get("form") if p else None}
                                           for p, r in rejected], None, info
            except Exception as e:            # one chapter never breaks the others
                if isinstance(e, RunCancelled):
                    raise
                return sid, sd.get("title") or sid, [], [], f"{type(e).__name__}: {e}", {}

        workers = max(1, min(int(rp.figure_max_workers or 1), int(rc.parallel_max_workers or 1)))
        results = []
        with ContextThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_spec_for, list(catalogs)))

        # report-wide cap: which validated panels are left out (never silently:
        # chart_yield.json records every one of them)
        over_total = self._chart_total_cap(results, max_total)
        if max_total:
            n_valid = sum(len(r[2]) for r in results)
            n_cut = sum(len(v) for v in over_total.values())
            chart_yield["total_cap"] = {
                "max_total": max_total, "validated": n_valid, "kept": n_valid - n_cut,
                "dropped": n_cut,
                "dropped_panels": [{"chapter": str(sid), "id": p.get("id"), "title": p.get("title")}
                                   for sid, ps in over_total.items() for p in ps]}
            if n_cut:
                print(f"[AutoFigures] report-wide chart cap {max_total}: {n_cut} of {n_valid} "
                      f"panel(s) left out: " + "; ".join(
                          f"{sid}:{p.get('id')}" for sid, ps in over_total.items() for p in ps[:3]))

        def _source_text(evidence_id, url):
            ev = None
            try:
                ev = (evidence_locker.get_evidence(evidence_id) if evidence_id else None) \
                    or (evidence_locker.get_by_url(url) if url else None)
            except Exception:
                ev = None
            if ev is None:
                return None
            return (getattr(ev, "extracted_text", "") or "") or (getattr(ev, "content_excerpt", "") or "")

        figures: list = []
        page_panels: list = []
        page_sections: list = []
        no_chart: list = []            # chapters with series but no chart, and why
        ungrounded: list = []          # panels with values the source text does not hold
        conflicts: list = []           # judgments that contradict the data (reported, never rewritten)
        for sid, title, valid, rejected, error, info in results:
            cat, _sd = catalogs[sid]
            y = chart_yield["chapters"].setdefault(str(sid), {})
            y.update({"series": len(cat.series), **info, "valid": len(valid),
                      "rejected": [dict(r) for r in rejected]})
            try:
                (figures_dir / f"chart_data_{sid}.json").write_text(
                    json.dumps(cat.to_data(extended=new_forms), ensure_ascii=False, indent=1),
                    encoding="utf-8")
            except Exception:
                pass
            if error:
                y["error"] = error
                print(f"[AutoFigures] chart spec failed for {sid}: {error}")
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.LOW, "AutoFigures",
                    f"第{sid}章のチャート設計に失敗しました（{error[:160]}）。この章にチャートはありません。")
            if rejected:
                print(f"[AutoFigures] {sid}: {len(rejected)} panel(s) rejected: "
                      + "; ".join(f"{r['id']}: {r['reason']}" for r in rejected[:4]))
            cut = {id(p) for p in over_total.get(sid, [])}
            if cut:
                y["over_total"] = len(cut)
            ids = []
            render_failed = 0
            for panel in [p for p in valid if id(p) not in cut]:
                if panel.get("name_fixes"):
                    print(f"[AutoFigures] {panel['id']}: legend names fixed: "
                          + "; ".join(panel["name_fixes"]))
                try:
                    g = ground_panel(panel, _source_text)
                except Exception as e:
                    g = {"checked": 0, "issues": [], "error": str(e)}
                panel["grounding"] = g
                try:
                    fx = apply_facts(panel, style)
                except Exception as e:
                    fx = {"error": str(e)}
                if g["issues"] and style == "enhanced":
                    panel["caption"] = (str(panel.get("caption") or "").rstrip()
                                        + f"　※{len(g['issues'])}点の値は出典本文で確認できませんでした（要確認）。")
                try:
                    path = render_png(panel, figures_dir / f"chart_{panel['id']}.png", language=language,
                                      style=style, embed_text=False)
                except Exception as e:
                    print(f"[AutoFigures] PNG render failed for {panel.get('id')}: {e}")
                    render_failed += 1
                    continue
                # warnings only for charts that are actually in the report
                if fx.get("conflict"):
                    conflicts.append((sid, panel, fx["conflict"]))
                if g["issues"]:
                    ungrounded.append((sid, panel, g["issues"]))
                src = next((s.get("url") for ser in panel.get("series", [])
                            for s in (ser.get("sources") or []) if s and s.get("url")), None)
                caption = str(panel.get("caption") or "")
                judgment = str(panel.get("judgment") or "")
                figures.append(Figure(
                    figure_id=panel["id"],
                    figure_type=FigureType.CHART,
                    title=str(panel.get("title") or ""),
                    # the caption block printed under the chart: caption text,
                    # then the judgment ONCE (the report renderers put it on
                    # its own line and add 「図N　タイトル」 above the image —
                    # the number is never stored here: this text is frozen)
                    caption=(caption + ("　" + judgment_label(language) + judgment
                                        if judgment else "")).strip(),
                    source_url=src,
                    section_id=sid,
                    image_path=path,
                    alt_text=f"{panel.get('title', '')}: {judgment}",
                    chart_data=panel_semantics(panel),
                ))
                page_panels.append(panel)
                ids.append(panel["id"])
            y.update({"rendered": len(ids), "render_failed": render_failed,
                      "panels": [{"id": p["id"], "form": p.get("form"),
                                  "form_requested": p.get("form_requested"),
                                  "form_rendered": p.get("form_rendered"),
                                  # why the drawn form is not the requested one
                                  # (the validator's word; never an LLM-written key)
                                  "form_reason": p.get("form_reason") if new_forms else None,
                                  # slope: lines between two sources (no up / down colour)
                                  **({"slope_cross_source": sum(
                                      1 for s in p.get("series") or []
                                      if s.get("direction") == "mixed_source")}
                                     if p.get("form") == "slope" else {}),
                                  "name_fixes": p.get("name_fixes") or [],
                                  "grounding": p.get("grounding"),
                                  "over_total": id(p) in cut,
                                  "rendered": p["id"] in ids} for p in valid]})
            if ids:
                page_sections.append({"title": f"{sid}. {title}", "panel_ids": ids})
            elif not error:
                if not info.get("parsed"):
                    why = "チャート設計の応答を JSON として読めませんでした"
                elif not info.get("proposed"):
                    why = "LLM が描く価値のあるパネルなしと判断しました"
                elif valid and len(cut) == len(valid):
                    why = f"レポート全体のチャート上限（{max_total} 件）を超えたため省きました"
                elif render_failed:
                    why = (f"合格した {len(valid)} 件の画像の描画に失敗しました"
                           + (f"（ほか {len(rejected)} 件は検証で不採用）" if rejected else ""))
                elif rejected:
                    why = f"提案 {info['proposed']} 件がすべて検証で不採用（{rejected[0]['reason'][:60]}）"
                else:
                    why = "描画に失敗しました"
                y["no_chart_reason"] = why
                no_chart.append(f"第{sid}章: {why}")
        chart_warnings: list = []      # kept in chart_yield.json: a resumed run shows them again
        if no_chart:
            chart_warnings.append(
                f"数値の系列はあるのにチャートが出なかった章が {len(no_chart)} 件あります（"
                + "／".join(no_chart[:4]) + ("…" if len(no_chart) > 4 else "") + "）。")
        if ungrounded:
            parts = []
            for sid, panel, issues in ungrounded[:4]:
                it = issues[0]
                parts.append(f"「{panel.get('title', '')}」{it.get('label')}={it.get('value')}: "
                             f"{PROBLEM_TEXT.get(it['problem'], it['problem'])}")
            n = sum(len(i) for _s, _p, i in ungrounded)
            chart_warnings.append(
                f"チャートの {n} 点の値が出典本文で確認できませんでした（図は表示しています。"
                f"要確認: " + "／".join(parts) + ("…" if len(ungrounded) > 4 else "") + "）。")
        if conflicts:
            parts = [f"「{p.get('title', '')}」の「{c['judgment'][:40]}」: {c['reason']}"
                     for _s, p, c in conflicts[:3]]
            chart_warnings.append(
                f"データと食い違う可能性のある「見るべき点」が {len(conflicts)} 件あります（文はそのまま"
                f"にしています。要確認: " + "／".join(parts) + ("…" if len(conflicts) > 3 else "") + "）。")
        if FONT_STATE.get("japanese_missing") and language == "ja" and figures:
            chart_warnings.append(
                "日本語フォントが見つからないため、チャート画像の日本語が□で表示される可能性が"
                "あります（fonts-noto-cjk などを導入してください）。")
        for message in chart_warnings:
            ResearchWarnings.get_instance().add(ResearchWarnings.LOW, "AutoFigures", message)
        chart_yield["warnings"] = chart_warnings
        chart_yield["charts"] = len(figures)
        # the forms the report's charts were drawn in (how bar-heavy it is)
        form_counts: dict = {}
        for ch in chart_yield.get("chapters", {}).values():
            for pp in ch.get("panels") or []:
                if pp.get("rendered"):
                    f = pp.get("form_rendered") or pp.get("form") or "?"
                    form_counts[f] = form_counts.get(f, 0) + 1
        chart_yield["form_counts"] = form_counts
        self._write_chart_yield(figures_dir, chart_yield)
        try:
            page = render_html(page_panels, title=f"{getattr(session, 'query', '') or ''} — チャート",
                               subtitle="数値はデータ層から。斜線＝換算・導出・推定・二次。各パネルに出所と見るべき点。",
                               sections=page_sections)
            html_path = figures_dir / "charts.html"
            html_path.write_text(page, encoding="utf-8")
            self.charts_html_path = html_path
        except Exception as e:
            print(f"[AutoFigures] charts.html failed: {e}")
        print(f"[AutoFigures] chart spec: {len(figures)} chart(s) across {len(page_sections)} chapter(s)")
        return figures

    @staticmethod
    def _chart_total_cap(results, max_total: int) -> dict:
        """{chapter: [validated panels over the report-wide cap]}.

        There is no value score per panel; the LLM lists a chapter's panels
        best first. Panels are kept round-robin over the chapters in report
        order — every chapter's 1st panel, then every 2nd, … — so each
        chapter keeps one chart before any chapter gets a second (or a
        third), and earlier chapters win the last places. 0 = no cap."""
        if not max_total:
            return {}
        from .report.v2.generator import _section_sort_key
        queues = sorted(((sid, list(valid)) for sid, _t, valid, _r, _e, _i in results if valid),
                        key=lambda q: _section_sort_key(str(q[0])))
        keep: set = set()
        depth = max((len(v) for _s, v in queues), default=0)
        for d in range(depth):
            for _sid, valid in queues:
                if d < len(valid) and len(keep) < max_total:
                    keep.add(id(valid[d]))
        over = {sid: [p for p in valid if id(p) not in keep] for sid, valid in queues}
        return {sid: ps for sid, ps in over.items() if ps}

    @staticmethod
    def _write_chart_yield(figures_dir: Path, chart_yield: dict) -> None:
        try:
            (Path(figures_dir) / "chart_yield.json").write_text(
                json.dumps(chart_yield, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        except Exception as e:
            print(f"[AutoFigures] chart_yield.json failed: {e}")

    def _numerical_store_for(self, session: ResearchSession,
                             evidence_locker: EvidenceLocker) -> NumericalDataStore:
        """ONE numerical-extraction pass per run: Fermi estimation and the
        figure stage both read it (the locker does not change between
        them), so the LLM extraction never runs twice."""
        planned = getattr(self, "_figure_first_numbers", None)
        if planned is not None:
            # figure first: the pass made before the chapters were written
            # is the run's only one
            return planned
        try:
            key = (id(evidence_locker), len(evidence_locker.get_all_evidence()))
        except Exception:
            key = None
        cached = getattr(self, "_numerical_store_cache", None)
        if key is not None and cached and cached[0] == key:
            return cached[1]
        store = self._extract_numerical_data(session=session,
                                             evidence_locker=evidence_locker)
        if key is not None:
            self._numerical_store_cache = (key, store)
        return store

    def _extract_numerical_data(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
    ) -> NumericalDataStore:
        """
        Extract numerical data from evidence for intelligent chart generation.

        Args:
            session: Research session with content
            evidence_locker: Evidence locker with sources

        Returns:
            NumericalDataStore with extracted data points
        """
        store = NumericalDataStore(
            research_topic=session.query if session else ""
        )

        # Numerical extraction is an evaluation-type task; route it to the
        # 'evaluation' stage LLM when configured (usually a cheaper/faster
        # model) instead of the default writing-grade model
        extraction_llm = self.stage_llm_clients.get("evaluation", self.llm_client)
        extractor = NumericalDataExtractor(
            llm_client=extraction_llm if self.config.report.numerical_llm_extraction else None,
            language=self.config.research.language,
            min_confidence=self.config.report.numerical_min_confidence,
            use_llm=self.config.report.numerical_llm_extraction,
            enable_unit_conversion=self.config.report.enable_unit_conversion,
            enable_pint=self.config.report.enable_pint,
        )

        # Extract from each evidence item.
        #
        # - Use the FULL extracted text when available. content_excerpt is a
        #   500-char summary snippet; feeding only that starved the extractor
        #   of numbers and typically yielded zero chartable data.
        # - Skip items whose text contains no digits (nothing to extract).
        # - Cap the number of items and run extractions in parallel: this was
        #   previously one sequential LLM call per evidence item, which alone
        #   could take hours on a large run.
        import concurrent.futures
        import re as _re

        MAX_NUMERIC_EVIDENCE = 80
        scale_budget = getattr(self, "scale_budget", None)
        if scale_budget is not None and scale_budget.settings.timed:
            # report scale "saving": one LLM call per source read here
            # would outnumber every other stage of the run
            from .report_scale import SAVING_NUMERIC_EVIDENCE
            MAX_NUMERIC_EVIDENCE = SAVING_NUMERIC_EVIDENCE
        if scale_budget is not None and scale_budget.time_exceeded("figures"):
            # report scale "saving", time budget exceeded: only a small
            # number of sources are read for chart numbers
            from .report_scale import TIME_EXCEEDED_NUMERIC_EVIDENCE
            MAX_NUMERIC_EVIDENCE = TIME_EXCEEDED_NUMERIC_EVIDENCE
            scale_budget.skip_stage("chart_number_extraction_beyond_cap")
        EXTRACT_WORKERS = max(1, min(
            self.config.report.figure_max_workers,
            self.config.research.parallel_max_workers))

        candidates = []
        for evidence in evidence_locker.get_all_evidence():
            text = (getattr(evidence, "extracted_text", "") or ""
                    ) or (evidence.content_excerpt or "")
            if not text or not _re.search(r"\d", text):
                continue
            candidates.append((evidence, text))

        skipped_no_digits = (
            len(evidence_locker.get_all_evidence()) - len(candidates))
        if len(candidates) > MAX_NUMERIC_EVIDENCE:
            # Keep the most relevant items when over the cap
            candidates.sort(
                key=lambda ct: getattr(ct[0], "relevance_score", 0.0) or 0.0,
                reverse=True,
            )
            print(f"[AutoFigures] capping numerical extraction to "
                  f"{MAX_NUMERIC_EVIDENCE} of {len(candidates)} evidence items")
            candidates = candidates[:MAX_NUMERIC_EVIDENCE]

        print(f"[AutoFigures] numerical extraction: {len(candidates)} evidence "
              f"items ({skipped_no_digits} skipped: no numbers), "
              f"{EXTRACT_WORKERS} parallel workers")

        def _section_for(evidence) -> str:
            if session and session.section_contents:
                for sec_id, sec_data in session.section_contents.items():
                    if sec_id.startswith("_"):
                        continue
                    if evidence.url in sec_data.get("sources", []):
                        return sec_id
            if getattr(self, "figure_first", None) is not None:
                # figure first: the numbers are read before the chapters
                # are written — a source no chapter lists yet belongs to
                # the chapter it was collected for
                return str(getattr(evidence, "section_reference", "") or "")
            return ""

        def _extract_one(item):
            evidence, text = item
            source_reliability = 0.7
            if hasattr(evidence, 'quality_score') and evidence.quality_score:
                source_reliability = evidence.quality_score
            try:
                return extractor.extract_from_content(
                    content=text,
                    source_url=evidence.url,
                    source_title=evidence.title,
                    evidence_id=evidence.id,
                    section_id=_section_for(evidence),
                    source_reliability=source_reliability,
                    research_topic=session.query if session else "",
                )
            except Exception as e:
                print(f"[AutoFigures] numerical extraction failed for "
                      f"{evidence.url[:60]}: {e}")
                return []

        if candidates:
            workers = min(EXTRACT_WORKERS, len(candidates))
            if workers > 1:
                with ContextThreadPoolExecutor(max_workers=workers) as ex:
                    for i, data_points in enumerate(ex.map(_extract_one, candidates), 1):
                        store.add_many(data_points)
                        if i % 10 == 0 or i == len(candidates):
                            print(f"[AutoFigures] numerical extraction "
                                  f"{i}/{len(candidates)} done "
                                  f"({len(store.data_points)} data points)")
            else:
                for item in candidates:
                    store.add_many(_extract_one(item))

        # Also extract from section contents (may have synthesized data).
        # Off by default: the chapter text repeats the evidence numbers
        # without provenance, so every statistic came back twice
        if getattr(self.config.report, "numerical_extract_from_sections", False) \
                and session and session.section_contents:
            for section_id, section_data in session.section_contents.items():
                if section_id.startswith("_"):
                    continue

                content = section_data.get("content", "")
                if not content:
                    continue

                data_points = extractor.extract_from_content(
                    content=content,
                    section_id=section_id,
                    source_reliability=0.8,  # Higher for synthesized content
                    research_topic=session.query if session else "",
                )

                store.add_many(data_points)

        return store

    def _apply_deep_think(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        progress_callback: Callable[[str, float], None] = None,
    ) -> tuple:
        """
        Apply DeepThink processing to session content.

        Processes each section with DeepThink for enhanced reasoning
        and consistency checking.

        Args:
            session: Research session with content
            evidence_locker: Evidence locker with source texts
            progress_callback: Progress callback function

        Returns:
            Tuple of (updated session, dict of DeepThink results per section)
        """
        if progress_callback:
            progress_callback("DeepThink: Processing sections...", 0)

        # Get source texts from evidence locker
        source_texts = {}
        for evidence in evidence_locker.get_all_evidence():
            # Use evidence id as the key and content_excerpt as the source text
            if evidence.id and evidence.content_excerpt:
                source_texts[evidence.id] = evidence.content_excerpt

        deep_think_results = {}
        targets = [
            (sid, sdata.get("content", ""))
            for sid, sdata in session.section_contents.items()
            if not sid.startswith("_") and sdata.get("content")
        ]

        # Handle empty session gracefully
        if not targets:
            if progress_callback:
                progress_callback("DeepThink: No sections to process", 100)
            return session, deep_think_results

        # Sections run CONCURRENTLY: DeepThink was fully sequential
        # (sections one by one, each with several serial LLM calls),
        # which dominated the runtime. The processor's validator/metrics
        # are stateful, so every worker gets its OWN processor instance.
        from .utils.concurrency import effective_workers
        max_workers = effective_workers(
            self.config.research.parallel_max_workers,
            self.config.deep_think.max_workers, len(targets))
        print(f"[DeepThink] processing {len(targets)} sections with "
              f"{max_workers} parallel worker(s)")

        def _process_one(section_num, content):
            if max_workers > 1:
                processor = DeepThinkProcessor(
                    llm_client=self.llm_client,
                    config=self._thinking_config,
                    language=self.config.research.language,
                )
            else:
                processor = self.deep_think_processor
            return processor.process(content=content,
                                     source_texts=source_texts)

        import concurrent.futures
        completed = 0
        with ContextThreadPoolExecutor(
                max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_one, sid, content): (sid, content)
                for sid, content in targets
            }
            for future in concurrent.futures.as_completed(futures):
                section_num, content = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    print(f"[DeepThink] section {section_num} failed: {e}")
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.MEDIUM, "DeepThink",
                        f"Section {section_num} DeepThink processing "
                        f"failed; the section keeps its original text. "
                        f"Error: {e}",
                    )
                    continue

                # Keep the section's full prose and APPEND DeepThink's
                # synthesized conclusion. Replacing the content wholesale
                # destroyed the section text: processed_content is a short
                # conclusion-only blob (produced by 「最終結論:」-style
                # prompts), which downstream report generation then
                # rendered as fragmentary 結論-labeled chapters.
                conclusion = (result.processed_content or "").strip()
                appended = self._fit_deep_think_conclusion(
                    conclusion, len(targets))
                if appended and appended not in content:
                    session.section_contents[section_num]["content"] = (
                        content.rstrip() + "\n\n" + appended
                    )
                session.section_contents[section_num]["deep_think_conclusion"] = conclusion

                # Store result metrics
                deep_think_results[section_num] = {
                    "is_valid": result.is_valid,
                    "confidence": result.overall_confidence,
                    "metrics": result.metrics_summary,
                    "consistency": result.consistency_result.to_dict() if result.consistency_result else None,
                }

                # Add DeepThink info to section data
                session.section_contents[section_num]["deep_think"] = deep_think_results[section_num]

                completed += 1
                self.activity_note = f"{completed}/{len(targets)} 章"
                if progress_callback:
                    progress = completed / len(targets) * 100
                    progress_callback(
                        f"DeepThink: {completed}/{len(targets)} sections done",
                        progress)

        if progress_callback:
            avg_confidence = sum(r["confidence"] for r in deep_think_results.values()) / len(deep_think_results) if deep_think_results else 0
            progress_callback(f"DeepThink: Complete (avg confidence: {avg_confidence:.2f})", 100)

        return session, deep_think_results

    # part of each section's share kept for the DeepThink conclusion: the
    # research-stage writer drafts to the rest (Researcher.deep_think_share)
    DEEP_THINK_SHARE = 0.2

    def _deep_think_share(self) -> float:
        dt = getattr(getattr(self, "config", None), "deep_think", None)
        return self.DEEP_THINK_SHARE if getattr(dt, "enabled", False) else 0.0

    def _writing_budget_or_none(self) -> Optional[int]:
        """config.report.writing_budget_chars() in the run language, or
        None when there is no config (a length lookup must never abort the
        step that asked for it)."""
        cfg = getattr(self, "config", None)
        rp = getattr(cfg, "report", None)
        if rp is None or not hasattr(rp, "writing_budget_chars"):
            return None
        lang = getattr(getattr(cfg, "research", None), "language", "ja")
        return rp.writing_budget_chars(lang)

    # one sentence. A '.' does not end it when it is a decimal point
    # (12.75, ３．５), inside a token (U.S, e.g, example.com), before a
    # lowercase word, a digit or punctuation ('No. 1', 'approx. 32%',
    # 'Corp. and'), or after a common abbreviation ('Dr. Smith'). A run
    # of terminators ('...', '?!', '！？') ends one sentence together, so
    # no character is ever dropped.
    _ABBREVIATIONS = (
        "Mr", "Mrs", "Ms", "Dr", "St", "vs", "No", "Fig", "approx", "Inc",
        "Corp", "Ltd", "Co", "etc", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul",
        "Aug", "Sep", "Sept", "Oct", "Nov", "Dec",
        r"e\.g", r"i\.e", r"U\.S", r"U\.K", r"U\.N")
    _SENTENCE_RE = re.compile(
        r"(?:[^。．.!?！？\n]"
        r"|(?<=\d)[.．](?=\d)"
        # inside a token (U.S, e.g, example.com, Inc.'s, (etc.)) — not
        # before a citation or a closing double quote, where it does end
        r"|\.(?![\s\[\"”」』]|$)"
        # a list number at the start of a line ('1. Demand…')
        r"|(?:(?<=^\d)|(?<=\n\d)|(?<=^\d\d)|(?<=\n\d\d))\.(?=[ \t])"
        # before a lowercase word / number ('No. 1', 'approx. 32%') —
        # but not before a list marker ('point. b) next', '… 2) next')
        r"|\.(?=[ \t]+[a-z0-9(%,;:])(?![ \t]+(?:[a-z]|\d{1,2})\))"
        r"|(?:" + "|".join(f"(?<=\\b{a})" for a in _ABBREVIATIONS)
        + r")\.(?=[ \t])"
        # a '?' inside a URL (?q=…) is not a question mark
        r"|\?(?=[A-Za-z0-9=&%/#_-])"
        # a closing quote joins only an ASCII sentence end ('…grew." Then'),
        # never 。 — after 。 a quote opens the next sentence
        r")+[。．.!?！？]*(?:(?<=[.!?])[\"”]+)?\s*")
    # citation markers written after the period ("grew. [1] Next",
    # "grew.[SOURCE 2] Next")
    _LEADING_CITES_RE = re.compile(
        r"^(?:\s*\[(?:SOURCE\s*)?\d+(?:\s*[,，、]\s*\d+)*\])+\s*")
    # Japanese quotes / brackets: a 。 or ？ inside them does not end the
    # sentence (ASCII '(' is not tracked: smileys, intervals, typos)
    # quotes / brackets: a 。 or ？ inside them does not end the sentence
    # around them (ASCII '(' is not tracked: smileys, intervals, typos)
    _OPENERS, _CLOSERS = "「『（“", "」』）”"
    _MAX_QUOTED = 300            # merging stops here whatever the brackets
    _BARE_LIST_NUMBER = re.compile(r"^\s*[0-9０-９]{1,2}[.．]\s*$")
    _QUOTED_END = re.compile(r"[?!？！.][\"”]\s*$")

    @classmethod
    def _split_sentences(cls, text: str) -> List[str]:
        """Whole sentences; trailing citation markers stay with the
        sentence they belong to.

        - A 。 or ？ inside 「」『』（）“” does not end the sentence around
          it (ASCII '"' is not tracked: inch marks and stray quotes) — only while a closer that is
          not matched by a later opener is still ahead, so a stray
          opener never swallows the text; merging also stops at a line
          break or after _MAX_QUOTED chars.
        - A quoted question / exclamation followed by lowercase text
          continues the sentence ('"is it growing?" he asked.').
        - A bare list number ('4.', '１．') joins the item that follows."""
        pieces = cls._SENTENCE_RE.findall(text)
        # net closers still ahead of each piece (closers minus openers):
        # an opener is only "open" while that many closers remain
        ahead = [0] * (len(pieces) + 1)
        for k in range(len(pieces) - 1, -1, -1):
            p = pieces[k]
            ahead[k] = max(0, ahead[k + 1] + sum(p.count(c) for c in cls._CLOSERS)
                           - sum(p.count(c) for c in cls._OPENERS))
        out: List[str] = []
        depth, carry = 0, ""
        for k, piece in enumerate(pieces):
            if depth > ahead[k]:
                depth = ahead[k]
            lead = cls._LEADING_CITES_RE.match(piece)
            if lead and out:
                out[-1] = out[-1].rstrip() + " " + lead.group(0).strip() + " "
                piece = piece[lead.end():]
            if not piece.strip():
                continue
            if carry:
                piece, carry = carry + piece, ""
            if cls._BARE_LIST_NUMBER.match(piece):
                carry = piece
                continue
            open_now = depth > 0
            if out and ((open_now and len(out[-1]) < cls._MAX_QUOTED
                         and not out[-1].endswith("\n"))
                        or (cls._QUOTED_END.search(out[-1])
                            and piece[:1].islower() and piece[:1].isascii())):
                out[-1] += piece
            else:
                out.append(piece)
                depth = 0
            depth = max(0, depth + sum(piece.count(c) for c in cls._OPENERS)
                        - sum(piece.count(c) for c in cls._CLOSERS))
        if carry:
            out.append(carry)
        return out

    def _fit_deep_think_conclusion(self, conclusion: str,
                                   n_sections: int) -> str:
        """The part of a DeepThink conclusion that joins the section body.

        Under a writing budget the appended conclusion gets the part of
        the section's share the research-stage writer kept free for it
        (DEEP_THINK_SHARE), as whole sentences only — nothing if not even
        one sentence fits. A decimal point is not a sentence end, so a
        figure such as 12.75 is never cut to "12.". Without a budget the
        conclusion is appended whole, as before.
        """
        if not conclusion:
            return ""
        budget = self._writing_budget_or_none()
        if not budget:
            return conclusion
        share = int(budget) // max(1, n_sections)
        cap = max(80, int(share * self.DEEP_THINK_SHARE))
        if len(conclusion) <= cap:
            return conclusion
        kept = ""
        for sent in self._split_sentences(conclusion):
            if len(kept) + len(sent) > cap:
                break
            kept += sent
        return kept.strip()

    def _note_length_shortfall(
        self,
        session: ResearchSession,
        progress_callback: Callable[[str, float], None] = None,
    ) -> None:
        """Measure a target_pages/target_characters shortfall WITHOUT
        searching.

        A character count is never a reason to hit the web: additional
        research happens ONLY for open critical requirements through the
        Coverage Ledger in the finalization loop. Here the shortfall is
        just measured and surfaced — the finalization loop may still
        deepen sections FROM EXISTING EVIDENCE (rewrite), and an
        unresolvable shortfall ends as an explicit limitation, never as
        padding or an automatic search.
        """
        target_pages = self.config.report.target_pages
        target_characters = self.config.report.target_characters
        if target_pages is None and target_characters is None:
            return

        length_target = LengthTarget(
            target_pages=target_pages,
            target_characters=target_characters,
        )
        controller = ContentLengthController(
            target=length_target,
            format_type=self.config.report.format.value,
            language=self.config.research.language,
        )
        expansion_req = controller.get_expansion_requirement(
            session.section_contents)
        if not expansion_req.needs_expansion:
            return

        message = (
            f"本文は{expansion_req.current_characters:,}字で目標"
            f"{expansion_req.target_characters:,}字に達していません。"
            f"文字数のみを理由とした追加Web検索は行いません（既存エビデンス"
            f"からの詳述、または調査上の限界として明示されます）。")
        print(f"[Length] {message}")
        if progress_callback:
            progress_callback(message, None)     # a note: no progress change
        ResearchWarnings.get_instance().add(
            ResearchWarnings.LOW, "Length", message)

    def quick_research(
        self,
        query: str,
        max_results: int = 5,
    ) -> Dict[str, Any]:
        """
        Perform a quick research without full report generation.

        Useful for quick fact-checking or getting a brief overview.

        Args:
            query: The research query
            max_results: Maximum search results to process

        Returns:
            Dictionary with quick research results
        """
        # Search
        results = self.search_client.search(query, max_results=max_results)

        # Extract content from top results
        extracted = []
        for result in results[:3]:
            try:
                page = self.search_client.get_page_content(result.url)
                extracted.append({
                    "url": result.url,
                    "title": result.title,
                    "snippet": result.snippet,
                    "content": page.text_content[:2000],
                })
            except Exception:
                extracted.append({
                    "url": result.url,
                    "title": result.title,
                    "snippet": result.snippet,
                    "content": "",
                })

        # Quick synthesis
        synthesis_prompt = f"""Based on the following search results for "{query}":

{chr(10).join(f"[{i+1}] {e['title']}: {e['snippet']}" for i, e in enumerate(extracted))}

Provide a brief summary (2-3 paragraphs) of the key findings.
Note any conflicting information or areas requiring more research."""

        response = self.llm_client.generate(synthesis_prompt)

        return {
            "query": query,
            "results_count": len(results),
            "sources": [{"url": e["url"], "title": e["title"]} for e in extracted],
            "summary": response.content,
        }


def build_imozuru_tracer(llm, search, out_dir, *, max_rounds: int = 3,
                         max_sources: int = 12, max_seconds: int = 600,
                         chunks_per_section: int = 2, cancel_check=None,
                         progress=None):
    """The 芋づる式 (imozuru) tracer of one run. The module is imported
    here, so a run with the option off never loads it."""
    from .research.imozuru import ImozuruLimits, ImozuruTracer
    limits = ImozuruLimits(max_rounds=max_rounds, max_sources=max_sources,
                           max_seconds=max_seconds,
                           chunks_per_section=chunks_per_section)
    return ImozuruTracer(llm, search, Path(out_dir), limits,
                         cancel_check=cancel_check, progress=progress)


# Convenience function for programmatic usage
def run_research(
    query: str,
    provider: str = "openai",
    api_key: str = None,
    model: str = None,
    search_method: str = "duckduckgo",
    iterations: int = 3,
    parallel_max_workers: int = 8,
    output_format: str = "markdown",
    output_dir: str = "./output",
    requirements: str = "",
    additional_documents: List[str] = None,
    enable_verification: bool = True,
    verbose: bool = False,
    target_pages: int = None,
    target_characters: int = None,
    extended_mode: bool = False,
    crawl_max_pages: int = 10,
    crawl_max_depth: int = 2,
    crawl_max_sites: int = 3,
    http_proxy: str = None,
    https_proxy: str = None,
    verify_ssl: bool = True,
    # DeepThink parameters
    deep_think: bool = False,
    deep_think_level: float = 0.5,
    reasoning_iterations: int = 3,
    consistency_threshold: float = 0.3,
    consistency_mode: str = "warn",
    # Multilingual parameters
    multilingual: bool = False,
    search_languages: List[str] = None,
    results_per_language: int = 10,
    translate_results: bool = True,
    # Enhanced synthesis
    use_enhanced_synthesis: bool = True,
    # Search depth parameters
    max_queries_per_iteration: int = 3,
    max_pages_per_query: int = 3,
    # Content filtering parameters
    content_filter_mode: str = "moderate",
    custom_blocked_domains: List[str] = None,
    custom_whitelisted_domains: List[str] = None,
    # Fast crawl mode parameters
    crawl_mode: str = "standard",
    fast_crawl_workers: int = 10,
    fast_crawl_batch_size: int = 5,
    # AI crawl mode parameters
    ai_crawl_max_total_pages: int = 15,
    ai_crawl_max_depth: int = 3,
    ai_crawl_site_depth: int = 2,
    ai_crawl_max_llm_calls: int = 25,
    ai_crawl_max_pages_per_domain: int = 5,
    ai_crawl_politeness_delay: float = 1.0,
    # Information source mode
    source_mode: str = "web",
    # 芋づる式 (imozuru) pre-pass: off by default
    imozuru: bool = False,
    imozuru_max_rounds: int = 3,
    imozuru_max_sources: int = 12,
    imozuru_chunks_per_section: int = 2,
    imozuru_max_seconds: int = 600,
    # report scale: saving / neutral / pro (default)
    report_scale: str = "pro",
    scale_body_chars: Optional[int] = None,
    scale_time_budget_minutes: Optional[int] = None,
    # Evidence importance / gap-fill parameters
    importance_threshold: float = 0.6,
    min_high_importance_sources: int = 2,
    max_gap_fill_rounds: int = 1,
    # Auto figure/table generation parameters
    auto_figures: bool = False,
    auto_figures_include_images: bool = True,
    auto_figures_include_tables: bool = True,
    auto_figures_include_charts: bool = True,
    auto_figures_max_images: Optional[int] = None,
    # Format strictness
    strict_format: bool = False,
    # Fermi estimation parameters
    fermi_estimation: bool = False,
    fermi_target_metrics: List[str] = None,
    fermi_auto_detect: bool = True,
    fermi_max_tree_depth: int = 4,
    fermi_max_leaf_nodes: int = 10,
    fermi_monte_carlo: int = 1000,
    fermi_validate: bool = True,
    fermi_include_sensitivity: bool = True,
    fermi_enable_sub_decomposition: bool = True,
    fermi_sub_decomposition_max_iterations: int = 3,
    fermi_sub_decomposition_confidence_threshold: float = 0.65,
    fermi_sub_decomposition_min_sensitivity_pct: float = 10.0,
    # V2 report generation parameters
    # Progress / cancellation (forwarded to DeepResearchTool.run —
    # previously progress_callback fell into **kwargs and was dropped)
    progress_callback: Callable[[str, float], None] = None,
    cancel_event: Optional[threading.Event] = None,
    # LLM sampling / rendering knobs (GUI-forwarded; None = config default)
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    search_region: Optional[str] = None,
    include_images: Optional[bool] = None,
    include_citations: Optional[bool] = None,
    include_toc: Optional[bool] = None,
    report_generator_version: str = "v1",
    v2_writing_style: str = "business",
    v2_target_audience: str = "business",
    v2_technical_level: int = 3,
    v2_enable_consistency_check: bool = True,
    v2_enable_two_phase: bool = True,
    v2_include_glossary: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function to run research with simple parameters.

    Args:
        query: Research query/topic
        provider: LLM provider ('openai' or 'anthropic')
        api_key: API key (optional, uses env var if not provided)
        model: Model name (optional, uses default)
        search_method: Search method ('duckduckgo' or 'selenium')
        iterations: Research iterations per section
        parallel_max_workers: App-wide limit on simultaneous LLM/network
            operations (default 8, allowed 1-16; invalid values raise)
        output_format: Report format ('markdown', 'docx', 'pdf', 'html')
        output_dir: Output directory
        requirements: Research requirements
        additional_documents: List of additional document paths
        enable_verification: Enable hallucination verification
        verbose: Verbose output
        target_pages: Target page count for output (approximate)
        target_characters: Target character count for output
        extended_mode: Enable extended mode (deep site crawling)
        crawl_max_pages: Max pages to crawl per site in extended mode
        crawl_max_depth: Max link depth from seed URL
        crawl_max_sites: Max sites to crawl per search
        http_proxy: HTTP proxy URL (e.g., "http://proxy.example.com:8080")
        https_proxy: HTTPS proxy URL
        verify_ssl: Verify SSL certificates (set False for self-signed certs)
        deep_think: Enable DeepThink reasoning enhancement
        deep_think_level: Reasoning depth (0.0=conservative, 1.0=exploratory)
        reasoning_iterations: Number of reasoning iterations
        consistency_threshold: Threshold for consistency check
        consistency_mode: How to handle consistency issues ('warn', 'revise', 'strict')
        multilingual: Enable multilingual search mode
        search_languages: List of language codes to search (e.g., ['ja', 'en', 'zh'])
        results_per_language: Number of results per language
        translate_results: Whether to translate results to output language
        use_enhanced_synthesis: Use multi-pass content generation for better quality
            (Note: This operates at the research/synthesis layer. When using V2 reports
            with v2_enable_two_phase=True, both can be active simultaneously —
            enhanced_synthesis improves information gathering quality, while two_phase
            improves report writing quality. They are complementary, not redundant.)
        max_queries_per_iteration: Max queries to execute per research iteration (default: 3)
        max_pages_per_query: Max pages to process per search query (default: 3)
        content_filter_mode: Content filter strictness ('strict', 'moderate', 'minimal', 'none')
        custom_blocked_domains: List of domains to block (ads, spam, etc.)
        custom_whitelisted_domains: List of domains to always allow
        crawl_mode: Crawl mode ('standard', 'fast_batch', 'fast_parallel',
            'aicrawl', 'ai_crawl_selenium')
        fast_crawl_workers: Max parallel workers for fast crawl mode
        fast_crawl_batch_size: Pages per batch in batch evaluation mode
        ai_crawl_max_total_pages: aicrawl - max pages fetched per section
        ai_crawl_max_depth: aicrawl - max link depth from search-result seeds
        ai_crawl_site_depth: aicrawl - max layers followed within one site
        ai_crawl_max_llm_calls: aicrawl - LLM decision call budget per section
        ai_crawl_max_pages_per_domain: aicrawl - max pages fetched per domain
        ai_crawl_politeness_delay: aicrawl - min seconds between same-domain fetches
        source_mode: Information sources: 'web' (default), 'local' (local
            documents only; requires additional_documents), 'hybrid' (both)
        imozuru: Run the 芋づる式 (imozuru) pre-pass after the plan: follow
            original texts from lead to lead, save them under
            output_dir/imozuru_<session_id>/ and use them as section
            evidence (default False; needs the built-in researcher and a
            source mode with Web search, else it is skipped with a warning).
            The result then carries its summary under "imozuru"
        imozuru_max_rounds: imozuru - chaining rounds (default 3, 1-4)
        imozuru_max_sources: imozuru - most originals saved (default 12, 1-30)
        imozuru_chunks_per_section: imozuru - chunks of the originals handed
            to each section (default 2, 1-6)
        imozuru_max_seconds: imozuru - wall-clock budget (default 600, 30-3600)
        report_scale: 'pro' (default: the classic run) | 'neutral' (body
            budgeted at scale_body_chars, evidence quota per section) |
            'saving' (neutral plus a time budget). Built-in engine only.
            The result then carries the budget ledger under "scale"
        scale_body_chars: body budget of neutral / saving (default 30000)
        scale_time_budget_minutes: time budget of saving (default 40)
        importance_threshold: min importance score to count as high-importance
        min_high_importance_sources: below this, gap-fill re-search triggers
        max_gap_fill_rounds: max gap-fill re-search rounds per section
        auto_figures: Auto-generate figures/tables and embed in report
        auto_figures_include_images: Include images from web sources
        auto_figures_include_tables: Include extracted tables
        auto_figures_include_charts: Include generated charts
        auto_figures_max_images: Max images per section
        strict_format: If True, raise error instead of falling back to markdown
                      when DOCX generation fails (default: False)
        fermi_estimation: Enable Fermi estimation for quantitative metrics
        fermi_target_metrics: List of target metrics to estimate (empty = auto-detect)
        fermi_auto_detect: Auto-detect target metrics from research content
        fermi_max_tree_depth: Max depth for decomposition tree (1-6)
        fermi_max_leaf_nodes: Max leaf nodes in decomposition tree (2-20)
        fermi_monte_carlo: Number of Monte Carlo simulation iterations
        fermi_validate: Validate estimation results with LLM
        fermi_include_sensitivity: Include sensitivity analysis
        fermi_enable_sub_decomposition: Enable sub-decomposition for low-confidence leaves
        fermi_sub_decomposition_max_iterations: Max sub-decomposition iterations (0-10)
        fermi_sub_decomposition_confidence_threshold: Confidence threshold for sub-decomposition
        fermi_sub_decomposition_min_sensitivity_pct: Min sensitivity % to trigger sub-decomposition
        report_generator_version: Report generator version ('v1' or 'v2')
        v2_writing_style: V2 writing style ('formal', 'business', 'technical', 'executive', 'casual')
        v2_target_audience: V2 target audience ('expert', 'business', 'engineer', 'general', 'student')
        v2_technical_level: V2 technical level (1-5, 5 = most technical)
        v2_enable_consistency_check: V2 cross-chapter consistency check
        v2_enable_two_phase: V2 two-phase generation (draft + refinement)
        v2_include_glossary: V2 append glossary at end of report
        **kwargs: Additional configuration options

    Returns:
        Dictionary with research results

    Example:
        result = run_research(
            "Climate change impacts on agriculture",
            provider="anthropic",
            iterations=5,
            output_format="docx",
            target_pages=10,  # Target ~10 pages
        )
        print(f"Report: {result['report_path']}")

        # With fast crawl mode (batch evaluation)
        result = run_research(
            "AI trends 2024",
            crawl_mode="fast_batch",  # Parallel crawl + batch LLM
            fast_crawl_workers=15,
            fast_crawl_batch_size=5,
        )

        # With fast crawl mode (parallel evaluation)
        result = run_research(
            "Market analysis",
            crawl_mode="fast_parallel",  # Parallel crawl + parallel LLM
        )

        # With DeepThink for enhanced reasoning
        result = run_research(
            "Complex scientific topic",
            deep_think=True,
            deep_think_level=0.7,
            consistency_mode="revise",
        )

        # With multilingual search
        result = run_research(
            "量子コンピュータの現状",
            multilingual=True,
            search_languages=["ja", "en", "zh", "de"],
            results_per_language=10,
        )
    """
    from .config import create_config

    # Determine API key parameter
    api_key_param = {}
    if api_key:
        if provider == "openai":
            api_key_param["openai_api_key"] = api_key
        else:
            api_key_param["anthropic_api_key"] = api_key

    config = create_config(
        provider=provider,
        model=model,
        search_method=search_method,
        research_iterations=iterations,
        parallel_max_workers=parallel_max_workers,
        output_format=output_format,
        output_dir=output_dir,
        additional_documents=additional_documents,
        enable_verification=enable_verification,
        verbose=verbose,
        target_pages=target_pages,
        target_characters=target_characters,
        extended_mode=extended_mode,
        crawl_max_pages=crawl_max_pages,
        crawl_max_depth=crawl_max_depth,
        crawl_max_sites=crawl_max_sites,
        http_proxy=http_proxy,
        https_proxy=https_proxy,
        verify_ssl=verify_ssl,
        deep_think=deep_think,
        deep_think_level=deep_think_level,
        reasoning_iterations=reasoning_iterations,
        consistency_threshold=consistency_threshold,
        consistency_mode=consistency_mode,
        multilingual=multilingual,
        search_languages=search_languages,
        results_per_language=results_per_language,
        translate_results=translate_results,
        use_enhanced_synthesis=use_enhanced_synthesis,
        max_queries_per_iteration=max_queries_per_iteration,
        max_pages_per_query=max_pages_per_query,
        content_filter_mode=content_filter_mode,
        custom_blocked_domains=custom_blocked_domains,
        custom_whitelisted_domains=custom_whitelisted_domains,
        crawl_mode=crawl_mode,
        fast_crawl_workers=fast_crawl_workers,
        fast_crawl_batch_size=fast_crawl_batch_size,
        ai_crawl_max_total_pages=ai_crawl_max_total_pages,
        ai_crawl_max_depth=ai_crawl_max_depth,
        ai_crawl_site_depth=ai_crawl_site_depth,
        ai_crawl_max_llm_calls=ai_crawl_max_llm_calls,
        ai_crawl_max_pages_per_domain=ai_crawl_max_pages_per_domain,
        ai_crawl_politeness_delay=ai_crawl_politeness_delay,
        source_mode=source_mode,
        imozuru=imozuru,
        imozuru_max_rounds=imozuru_max_rounds,
        imozuru_max_sources=imozuru_max_sources,
        imozuru_chunks_per_section=imozuru_chunks_per_section,
        imozuru_max_seconds=imozuru_max_seconds,
        report_scale=report_scale,
        scale_body_chars=scale_body_chars,
        scale_time_budget_minutes=scale_time_budget_minutes,
        importance_threshold=importance_threshold,
        min_high_importance_sources=min_high_importance_sources,
        max_gap_fill_rounds=max_gap_fill_rounds,
        auto_figures=auto_figures,
        auto_figures_include_images=auto_figures_include_images,
        auto_figures_include_tables=auto_figures_include_tables,
        auto_figures_include_charts=auto_figures_include_charts,
        auto_figures_max_images=auto_figures_max_images,
        strict_format=strict_format,
        fermi_estimation=fermi_estimation,
        fermi_target_metrics=fermi_target_metrics,
        fermi_auto_detect=fermi_auto_detect,
        fermi_max_tree_depth=fermi_max_tree_depth,
        fermi_max_leaf_nodes=fermi_max_leaf_nodes,
        fermi_monte_carlo=fermi_monte_carlo,
        fermi_validate=fermi_validate,
        fermi_include_sensitivity=fermi_include_sensitivity,
        fermi_enable_sub_decomposition=fermi_enable_sub_decomposition,
        fermi_sub_decomposition_max_iterations=fermi_sub_decomposition_max_iterations,
        fermi_sub_decomposition_confidence_threshold=fermi_sub_decomposition_confidence_threshold,
        fermi_sub_decomposition_min_sensitivity_pct=fermi_sub_decomposition_min_sensitivity_pct,
        report_generator_version=report_generator_version,
        v2_writing_style=v2_writing_style,
        v2_target_audience=v2_target_audience,
        v2_technical_level=v2_technical_level,
        v2_enable_consistency_check=v2_enable_consistency_check,
        v2_enable_two_phase=v2_enable_two_phase,
        v2_include_glossary=v2_include_glossary,
        **api_key_param,
        **{k: val for k, val in {
            "temperature": temperature, "max_tokens": max_tokens,
            "search_region": search_region,
            "include_images": include_images,
            "include_citations": include_citations,
            "include_toc": include_toc,
        }.items() if val is not None},
        **kwargs,
    )

    # Reset token stats before running
    reset_token_stats()

    tool = DeepResearchTool(config)

    def _verbose_progress(message: str, percentage: float):
        if verbose and percentage >= 0:
            print(f"[{percentage:5.1f}%] {message}")

    result = tool.run(
        query=query,
        requirements=requirements,
        progress_callback=(progress_callback
                           or (_verbose_progress if verbose else None)),
        cancel_event=cancel_event,
    )

    # Display token usage summary if verbose
    if verbose:
        token_stats = get_token_stats()
        language = config.research.language if hasattr(config.research, 'language') else "en"
        print("\n" + token_stats.get_summary(language))

    # Display warning summary
    warning_count = result.get("warning_count", 0)
    if warning_count > 0:
        language = config.research.language if hasattr(config.research, 'language') else "en"
        if language == "ja":
            print(f"\n[注意] 処理中に {warning_count} 件のフォールバック警告が発生しました。"
                  f"レポート末尾の「処理中の警告・注意事項」セクションを確認してください。")
        else:
            print(f"\n[NOTICE] {warning_count} fallback warning(s) occurred during processing. "
                  f"Check the 'Processing Warnings' section at the end of the report.")

    return result


def diagnose_session(result: Dict[str, Any]) -> str:
    """
    Diagnose the research session to identify content issues.

    Args:
        result: The result dictionary from run_research()

    Returns:
        Diagnostic report as a string
    """
    lines = ["=" * 50, "Research Session Diagnostic Report", "=" * 50, ""]

    session = result.get("session")
    if not session:
        lines.append("ERROR: No session object in result")
        return "\n".join(lines)

    # Check research plan
    lines.append(f"Session ID: {session.session_id}")
    lines.append(f"State: {session.state}")
    lines.append(f"Query: {session.query}")
    lines.append("")

    if session.research_plan:
        plan = session.research_plan
        lines.append(f"Research Plan: {plan.title}")
        lines.append(f"  - Sections: {len(plan.table_of_contents.items)}")
        lines.append(f"  - Search Queries: {len(plan.search_queries)}")
        lines.append("")

        # List sections
        lines.append("Table of Contents:")
        for item in plan.table_of_contents.items:
            lines.append(f"  [{item.section}] {item.title}")
            for sub in item.subsections:
                lines.append(f"    [{sub.section}] {sub.title}")
        lines.append("")
    else:
        lines.append("WARNING: No research plan created")
        lines.append("")

    # Check section contents
    lines.append("Section Contents:")
    if session.section_contents:
        for section_key, content_data in session.section_contents.items():
            if section_key.startswith("_"):
                lines.append(f"  [{section_key}]: (metadata)")
                continue

            content = content_data.get("content", "")
            content_len = len(content) if content else 0
            sources_count = len(content_data.get("sources", []))
            confidence = content_data.get("confidence", "unknown")

            status = "OK" if content_len > 100 else "SHORT" if content_len > 0 else "EMPTY"
            if not content_len and section_key in (getattr(session, "researched_sections", None) or []):
                # figure first: its sources are collected, its text is not written yet
                status = "RESEARCHED, NOT WRITTEN YET"
            lines.append(f"  [{section_key}] {content_data.get('title', 'Unknown')}")
            lines.append(f"      Content: {content_len} chars ({status})")
            lines.append(f"      Sources: {sources_count}")
            lines.append(f"      Confidence: {confidence}")

            if content_len > 0 and content_len <= 200:
                lines.append(f"      Preview: {content[:100]}...")
    else:
        lines.append("  WARNING: No section contents found!")

    lines.append("")
    lines.append("=" * 50)

    return "\n".join(lines)


# Manual search mode convenience function
def run_manual_research(
    evidence_file: str,
    topic: str,
    provider: str = "openai",
    api_key: str = None,
    model: str = None,
    output_format: str = "docx",
    output_dir: str = "./output",
    requirements: str = "",
    enable_verification: bool = True,
    verbose: bool = False,
    target_pages: int = None,
    target_characters: int = None,
    # Manual mode specific parameters
    auto_toc: bool = True,
    manual_toc: ManualTableOfContents = None,
    manual_toc_sections: List[str] = None,
    column_mapping: Dict[str, str] = None,
    file_encoding: str = "utf-8",
    # DeepThink parameters
    deep_think: bool = False,
    deep_think_level: float = 0.5,
    reasoning_iterations: int = 3,
    consistency_threshold: float = 0.3,
    consistency_mode: str = "warn",
    # Enhanced synthesis
    use_enhanced_synthesis: bool = True,
    # Format strictness
    strict_format: bool = False,
    **kwargs
) -> Dict[str, Any]:
    """
    Run research using pre-collected evidence from CSV/XLSX file.

    This is the "manual search mode" that uses evidence you've already
    collected instead of conducting web searches.

    Args:
        evidence_file: Path to CSV or XLSX file containing evidence
        topic: Research topic/title
        provider: LLM provider ('openai' or 'anthropic')
        api_key: API key (optional, uses env var if not provided)
        model: Model name (optional, uses default)
        output_format: Report format ('markdown', 'docx', 'pdf', 'html')
        output_dir: Output directory
        requirements: Research requirements
        enable_verification: Enable hallucination verification
        verbose: Verbose output
        target_pages: Target page count for output
        target_characters: Target character count for output
        auto_toc: Auto-generate table of contents from evidence (default: True)
        manual_toc: Manual table of contents object (for complex structures)
        manual_toc_sections: Simple list of section titles (alternative to manual_toc)
        column_mapping: Custom column name mapping for evidence file
        file_encoding: Encoding for CSV files
        deep_think: Enable DeepThink reasoning enhancement
        deep_think_level: Reasoning depth (0.0-1.0)
        reasoning_iterations: Number of reasoning iterations
        consistency_threshold: Threshold for consistency check
        consistency_mode: How to handle consistency issues
        use_enhanced_synthesis: Use multi-pass content generation
        **kwargs: Additional configuration options

    Returns:
        Dictionary with research results including report_path

    Example:
        # Basic usage with auto-generated TOC
        result = run_manual_research(
            evidence_file="collected_data.csv",
            topic="Market Analysis 2024",
            output_format="docx",
        )

        # With manual section list
        result = run_manual_research(
            evidence_file="research_data.xlsx",
            topic="Technology Trends Report",
            auto_toc=False,
            manual_toc_sections=[
                "Executive Summary",
                "Market Overview",
                "Technology Trends",
                "Competitive Analysis",
                "Recommendations",
            ],
        )

        # With detailed manual TOC
        from deep_research_tool import ManualTableOfContents

        toc = ManualTableOfContents(
            title="Comprehensive Analysis Report",
            sections=[
                {"section": "1", "title": "Introduction", "description": "Background"},
                {"section": "2", "title": "Methodology", "description": "Research approach"},
                {"section": "3", "title": "Findings", "subsections": [
                    {"section": "3.1", "title": "Key Finding 1"},
                    {"section": "3.2", "title": "Key Finding 2"},
                ]},
                {"section": "4", "title": "Conclusion"},
            ]
        )
        result = run_manual_research(
            evidence_file="data.csv",
            topic="Analysis Report",
            auto_toc=False,
            manual_toc=toc,
        )

        # With custom column mapping
        result = run_manual_research(
            evidence_file="custom_format.csv",
            topic="Research Report",
            column_mapping={
                "title": "Source Name",
                "content": "Description",
                "url": "Link",
            },
        )

    Expected CSV/XLSX columns (flexible, case-insensitive):
        - No. / ID: Evidence number/ID
        - Title: Source title
        - Contents / Content: Main content
        - URL: Source URL
        - Author: Author name
        - Date: Publication date
        - Others / Notes: Additional notes
        - Section: Section reference (optional, for pre-categorized evidence)
    """
    from .config import create_config

    # Determine API key parameter
    api_key_param = {}
    if api_key:
        if provider == "openai":
            api_key_param["openai_api_key"] = api_key
        else:
            api_key_param["anthropic_api_key"] = api_key

    # Create config
    config = create_config(
        provider=provider,
        model=model,
        output_format=output_format,
        output_dir=output_dir,
        enable_verification=enable_verification,
        verbose=verbose,
        target_pages=target_pages,
        target_characters=target_characters,
        deep_think=deep_think,
        deep_think_level=deep_think_level,
        reasoning_iterations=reasoning_iterations,
        consistency_threshold=consistency_threshold,
        consistency_mode=consistency_mode,
        use_enhanced_synthesis=use_enhanced_synthesis,
        strict_format=strict_format,
        **api_key_param,
        **kwargs,
    )
    if getattr(config.research, "insight", False):
        # 考察 (skill insight) belongs to the built-in research pipeline
        ResearchWarnings.get_instance().add(
            ResearchWarnings.LOW, "Insight",
            "手動調査モードでは skill insight（考察）は実行しません")

    # Reset token stats
    reset_token_stats()

    # Create LLM client
    llm_client = get_client(
        provider=config.api.provider.value,
        api_key=config.api.get_active_api_key(),
        model=config.api.get_active_model(),
    )

    # Create manual researcher
    researcher = ManualResearcher(
        llm_client=llm_client,
        language=config.research.language,
        output_dir=config.report.output_dir,
        progress_callback=lambda msg, pct: print(f"[{pct:5.1f}%] {msg}") if verbose and pct >= 0 else None,
        use_enhanced_synthesis=use_enhanced_synthesis,
    )

    # Load evidence from file
    if verbose:
        print(f"Loading evidence from: {evidence_file}")

    researcher.load_evidence_from_file(
        file_path=evidence_file,
        column_mapping=column_mapping,
        encoding=file_encoding,
    )

    evidence_count = len(researcher.get_evidence_locker().get_all_evidence())
    if verbose:
        print(f"Loaded {evidence_count} evidence items")

    # Handle manual TOC options
    toc_to_use = None
    if not auto_toc:
        if manual_toc:
            toc_to_use = manual_toc
        elif manual_toc_sections:
            toc_to_use = ManualTableOfContents.from_list(topic, manual_toc_sections)
        else:
            raise ValueError(
                "When auto_toc=False, you must provide either "
                "manual_toc or manual_toc_sections"
            )

    # Conduct research
    session = researcher.conduct_research(
        topic=topic,
        requirements=requirements,
        auto_toc=auto_toc,
        manual_toc=toc_to_use,
    )

    evidence_locker = researcher.get_evidence_locker()

    # Apply DeepThink if enabled
    deep_think_results = None
    if config.deep_think.enabled:
        from .thinking import DeepThinkProcessor, DeepThinkConfig as ThinkingConfig
        from .thinking.reasoning_chain import ConsistencyMode

        mode_map = {
            "warn": ConsistencyMode.WARN,
            "revise": ConsistencyMode.REVISE,
            "strict": ConsistencyMode.STRICT,
        }

        thinking_config = ThinkingConfig(
            enabled=True,
            level=config.deep_think.level,
            reasoning_iterations=config.deep_think.reasoning_iterations,
            consistency_threshold=config.deep_think.consistency_threshold,
            consistency_mode=mode_map.get(config.deep_think.consistency_mode, ConsistencyMode.WARN),
            fidelity_threshold=config.deep_think.fidelity_threshold,
        )

        processor = DeepThinkProcessor(
            llm_client=llm_client,
            config=thinking_config,
            language=config.research.language,
        )

        # Get source texts
        source_texts = {
            e.id: e.content_excerpt
            for e in evidence_locker.get_all_evidence()
            if e.id and e.content_excerpt
        }

        # Process sections
        deep_think_results = {}
        for section_num, section_data in session.section_contents.items():
            if section_num.startswith("_"):
                continue

            content = section_data.get("content", "")
            if not content:
                continue

            result = processor.process(content=content, source_texts=source_texts)
            session.section_contents[section_num]["content"] = result.processed_content
            deep_think_results[section_num] = {
                "is_valid": result.is_valid,
                "confidence": result.overall_confidence,
            }

    # Evidence export happens AFTER finalization (below), so exports
    # include everything referenced by the finalized report.
    evidence_json = None
    evidence_csv = None

    # Verification: manual mode runs the SAME finalization pipeline as
    # run() (common chapter form -> verify -> decide -> act -> freeze).
    # There is no search client, so unresolved evidence problems end in
    # FINALIZE_WITH_LIMITATIONS instead of research rounds.
    verification_html = None
    verification_result = None

    def _manual_extra_chapter(sid, text):
        from .report.v2.generator import ChapterContent
        m = re.match(r"^##\s*(?:[^.\n]*\.\s*)?([^\n]+)",
                     (text or "").strip())
        return ChapterContent(
            section_number=sid,
            section_title=(m.group(1).strip() if m else sid),
            content=text,
            word_count=len(text or ""),
            is_draft=False,
        )

    def _finalize_manual(chapters, chapter_citation_callback=None,
                         figure_collection=None, exec_md=""):
        from .report.finalization_runner import FinalizationRunner
        from .report.semantic_manifest import figure_semantics_markdown
        runner = FinalizationRunner(
            evidence_locker=evidence_locker,
            session_contents=session.section_contents,
            research_plan=session.research_plan,
            query=topic,
            requirements=requirements,
            language=config.research.language,
            llm_client=llm_client,
            search_client=None,
            report_config=config.report,
            research_config=config.research,
            output_dir=config.report.output_dir,
            session_id=session.session_id,
            chapter_citation_callback=chapter_citation_callback,
        )
        if exec_md:
            # V1 executive summary: verified with the body, rendered from
            # _executive_summary (never written back), as in run()
            key = "要旨" if config.research.language == "ja" \
                else "Executive Summary"
            chapters[key] = exec_md
            runner.render_only_sections.add(key)
            runner.citation_exempt_sections.add(key)
        if figure_collection is not None:
            key = "付録D" if config.research.language == "ja" \
                else "Appendix D"
            fig_md = figure_semantics_markdown(
                figure_collection, language=config.research.language,
                section_id=key)
            if fig_md.strip():
                chapters[key] = fig_md
                runner.render_only_sections.add(key)
        return runner.run(chapters)

    # Generate report
    generator, version_tag = _create_report_generator(
        config=config,
        llm_client=llm_client,
        output_dir=config.report.output_dir / "reports",
    )

    # ALL semantic figure work happens BEFORE finalization (same as run())
    figure_collection = None
    if config.report.auto_figures:
        try:
            fig_generator = FigureTableGenerator(
                llm_client=llm_client,
                output_dir=config.report.output_dir / "reports" / "figures",
                language=config.research.language,
                proxies=config.proxy.get_proxies_dict(),
                verify_ssl=config.proxy.verify_ssl,
                max_workers=min(
                    config.report.figure_max_workers,
                    config.research.parallel_max_workers),
            )
            figure_collection = fig_generator.generate_figures_and_tables(
                session=session,
                evidence_locker=evidence_locker,
            )
        except Exception as e:
            if verbose:
                print(f"[AutoFigures] Failed: {e}. Continuing without figures.")
            figure_collection = None

    if version_tag == "v3":
        # V3: DOCX-native generation flow
        result = generator.generate_report(
            research_topic=topic,
            research_plan=session.research_plan,
            section_contents=session.section_contents,
        )

        if enable_verification:
            def _cb(sid, evidence):
                ch = result.chapters.get(sid)
                if ch is not None and evidence.url not in ch.citations:
                    ch.citations.append(evidence.url)
            chapters = {sid: ch.content
                        for sid, ch in result.chapters.items()}
            outcome = _finalize_manual(chapters, _cb,
                                       figure_collection=figure_collection)
            for sid, text in outcome["chapters"].items():
                if sid in result.chapters:
                    result.chapters[sid].content = text
                    result.chapters[sid].word_count = len(text)
                else:
                    # verified extras (figure semantics) must ship in
                    # the artifact — they become chapters of their own
                    result.chapters[sid] = _manual_extra_chapter(sid, text)
            verification_result = outcome["verdict"]
            verification_html = outcome["html_path"]

        # Warnings text: with a FROZEN body nothing is appended after
        # the freeze — post-freeze warnings stay in the run metadata
        warnings_text = ""
        warnings_collector = ResearchWarnings.get_instance()
        if warnings_collector.has_warnings() and not (
                enable_verification and verification_result is not None):
            warnings_text = warnings_collector.to_report_section(
                config.research.language
            )

        output_dir = config.report.output_dir / "reports"
        report_path = generator.generate_and_save(
            result=result,
            output_dir=output_dir,
            filename=f"report_{session.session_id}",
            evidence_locker=evidence_locker,
            figure_collection=figure_collection,
            include_glossary=config.report.v2_include_glossary,
            warnings_text=warnings_text,
        )
    elif version_tag == "v2":
        # V2: Use new generation flow with consistency features
        result = generator.generate_report(
            research_topic=topic,
            research_plan=session.research_plan,
            section_contents=session.section_contents,
        )

        if enable_verification:
            def _cb(sid, evidence):
                ch = result.chapters.get(sid)
                if ch is not None and evidence.url not in ch.citations:
                    ch.citations.append(evidence.url)
            chapters = {sid: ch.content
                        for sid, ch in result.chapters.items()}
            outcome = _finalize_manual(chapters, _cb,
                                       figure_collection=figure_collection)
            for sid, text in outcome["chapters"].items():
                if sid in result.chapters:
                    result.chapters[sid].content = text
                    result.chapters[sid].word_count = len(text)
                else:
                    result.chapters[sid] = _manual_extra_chapter(sid, text)
            verification_result = outcome["verdict"]
            verification_html = outcome["html_path"]

        # Generate final document (deterministic rendering of the
        # frozen chapters)
        final_doc = generator.generate_final_document(
            result,
            include_glossary=config.report.v2_include_glossary,
            evidence_locker=evidence_locker,
        )
        # Save to file in the configured format
        output_dir = config.report.output_dir / "reports"
        report_path = generator.save_report(
            markdown_content=final_doc,
            output_dir=output_dir,
            filename=f"report_{session.session_id}",
            format=config.report.format,
            strict_format=config.report.strict_format,
        )
    else:
        # V1: common finalization on the session sections, then the
        # deterministic V1 render (no post-verification length edits)
        if enable_verification:
            chapters = {
                sid: sdata.get("content", "")
                for sid, sdata in session.section_contents.items()
                if not sid.startswith("_") and sdata.get("content")
            }
            exec_key = ("要旨" if config.research.language == "ja"
                        else "Executive Summary")
            from types import SimpleNamespace as _NS
            exec_md = DeepResearchTool._executive_summary_markdown(
                _NS(config=config), session)
            if chapters:
                outcome = _finalize_manual(
                    chapters, figure_collection=figure_collection,
                    exec_md=exec_md)
                for sid, text in outcome["chapters"].items():
                    if sid == exec_key:
                        continue      # rendered from _executive_summary
                    if sid in session.section_contents:
                        session.section_contents[sid]["content"] = text
                    else:
                        # verified extras (figure semantics) must reach
                        # the rendered report
                        session.section_contents[sid] = {
                            "title": sid, "content": text,
                            "sources": [], "extracted_content": [],
                        }
                verification_result = outcome["verdict"]
                verification_html = outcome["html_path"]

        # PDF / HTML place the figures under their chapters while rendering
        # (the same as run())
        fmt_value = str(getattr(config.report.format, "value", config.report.format)).lower()
        if figure_collection is not None and fmt_value in ("pdf", "html"):
            generator.figure_collection = figure_collection
        report_path = generator.generate_report(
            session=session,
            evidence_locker=evidence_locker,
            format=config.report.format,
            verification_result=None,
            target_pages=None if enable_verification else target_pages,
            target_characters=(None if enable_verification
                               else target_characters),
        )

    # Semantic freeze + artifact check: the manual path honors the SAME
    # finalization invariant as run() — the saved artifact must contain
    # exactly the frozen semantic content (two-way check).
    semantic_freeze_hash = None
    semantic_artifact_check = None
    run_status = "completed"
    if enable_verification and verification_result is not None:
        from .report.semantic_manifest import (
            build_semantic_manifest, check_artifact, manifest_hash)
        if version_tag == "v1":
            chapters_now = {
                sid: sd.get("content", "")
                for sid, sd in session.section_contents.items()
                if not sid.startswith("_") and sd.get("content")}
        else:
            chapters_now = {sid: ch.content
                            for sid, ch in result.chapters.items()}
        manifest_extras = None
        if version_tag == "v1":
            # the executive summary the V1 renderer prints (as in run())
            _exec = session.section_contents.get("_executive_summary") or {}
            manifest_extras = {k: _exec.get(k) for k in (
                "executive_summary", "key_findings", "recommendations")
                if _exec.get(k)} or None
        manifest = build_semantic_manifest(chapters_now, figure_collection,
                                           extras=manifest_extras)
        semantic_freeze_hash = manifest_hash(manifest)
        check = check_artifact(manifest, report_path,
                               evidence_locker=evidence_locker,
                               extra_allowed=_report_titles(session) + (
                                   [getattr(getattr(result, "context", None), "report_title", "") or ""]
                                   if version_tag != "v1" else []))
        semantic_artifact_check = check["status"]
        if check["status"] == "fail":
            run_status = "failed_semantic_check"
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL, "Freeze",
                f"保存された成果物と凍結済み内容が一致しません"
                f"（欠落{len(check['missing'])}件 / 追加"
                f"{len(check.get('additions', []))}件）。"
                f"この実行は正常完了ではありません。")
        elif check["status"].startswith("skipped"):
            ResearchWarnings.get_instance().add(
                ResearchWarnings.HIGH, "Freeze",
                "最終成果物を読み戻せないため凍結内容との照合を実施でき"
                "ませんでした（未実施であり、成功ではありません）。")

    # Export evidence AFTER finalization: exports and the references
    # registry include everything the finalized report cites
    evidence_json = evidence_locker.export_to_json()
    evidence_csv = evidence_locker.export_to_csv()

    # Get token stats
    token_stats = get_token_stats()

    if verbose:
        print(f"\nReport generated: {report_path}")
        print(token_stats.get_summary(config.research.language))

    return {
        "session_id": session.session_id,
        "report_path": str(report_path),
        "evidence_json": str(evidence_json),
        "evidence_csv": str(evidence_csv) if evidence_csv else None,
        "verification_html": str(verification_html) if verification_html else None,
        "session": session,
        "evidence_locker": evidence_locker,
        "verification_result": verification_result,
        "deep_think_results": deep_think_results,
        "token_usage": token_stats.to_dict(),
        "evidence_count": evidence_count,
        "semantic_manifest_hash_at_freeze": semantic_freeze_hash,
        "semantic_artifact_check": semantic_artifact_check,
        "run_status": run_status,
    }


def regenerate_from_session(
    session_path,
    output_format: str = "markdown",
    mode: str = "full",
    output_dir=None,
    language: str = None,
) -> Dict[str, Any]:
    """Re-output a FINISHED research without searching again.

    Uses the frozen, verified body (``final_body_<session>.json``) when it
    exists — never the stale pre-finalization session text — and renders
    it with the deterministic V1 renderer in the requested format.

    mode:
      full     the complete verified report in another format
      summary  a short digest: executive summary, key findings,
               recommendations and one paragraph per chapter (built
               deterministically from the saved data — no LLM, no web)

    Returns {"report_path", "source", "mode", "format", "chapters"}.
    """
    from .research.researcher import ResearchSession
    from .evidence.locker import EvidenceLocker
    from .report.generator import ReportGenerator, ReportFormat

    session_path = Path(session_path)
    session = ResearchSession.load(session_path)
    session_dir = session_path.parent
    lang = language or (session.run_config or {}).get("language") or "ja"

    final_body = session_dir / f"final_body_{session.session_id}.json"
    source = "session"
    chapters: Dict[str, str] = {}
    # status axes travel WITH the body: a final body frozen after a
    # cancelled / timed-out verification is re-output as exactly that,
    # never relabelled "verified"; a session-only re-output is unverified
    status = {"process": "completed", "verification": "skipped",
              "quality": "unverified"}
    decision = None
    ordered_ids: List[str] = []
    if final_body.is_file():
        try:
            data = json.loads(final_body.read_text(encoding="utf-8"))
            chapters = {str(k): str(v) for k, v in
                        (data.get("chapters") or {}).items()}
            ordered_ids = [str(i) for i in (data.get("ordered_evidence_ids") or [])]
            source = "final_body"
            if isinstance(data.get("status"), dict) and data["status"]:
                status = dict(data["status"])
            decision = data.get("decision")
        except Exception:
            chapters = {}
    if not chapters:
        chapters = {sid: (sd.get("content") or "")
                    for sid, sd in session.section_contents.items()
                    if not sid.startswith("_") and sd.get("content")}
    # figure first: a run that stopped during its research has chapters
    # with sources and NO text. Nothing written = there is no report to
    # output (said plainly, never an output of empty chapters); partly
    # written = the written chapters, with a note naming the others.
    progress = research_progress(session)
    if progress["unwritten"] and not chapters:
        raise ValueError(progress["message"])

    evidence_path = session_dir / "evidence" / f"evidence_{session.session_id}.json"
    locker = EvidenceLocker.load_from_json(evidence_path) \
        if evidence_path.exists() else EvidenceLocker(
            research_id=session.session_id, output_dir=session_dir / "evidence")
    if source == "final_body" and ordered_ids:
        # the frozen [n] numbering: entry n is the n-th cited source, and
        # only cited sources are listed (as in the original output)
        try:
            locker.reorder(ordered_ids)
            locker.set_reference_ids(ordered_ids)
        except Exception as e:
            print(f"[Regenerate] evidence reorder failed: {e}")

    # render copy: chapters come from the frozen body; nothing is re-cut
    render_session = ResearchSession.load(session_path)
    for sid, text in chapters.items():
        entry = dict(render_session.section_contents.get(sid) or {})
        entry.setdefault("title", sid)
        entry["content"] = text
        render_session.section_contents[sid] = entry
    if progress["unwritten"]:
        # figure first, partly written: a chapter without text says so in
        # the report itself (never an empty chapter), and the status says
        # that the output holds only part of the chapters
        notice = ("（この章は本文がまだ書かれていません。「中断箇所から再開」すると執筆されます。）"
                  if lang == "ja" else
                  "(This chapter has not been written yet. Resume the run to write it.)")
        for sid in list(progress["researched"]) + list(progress["pending"]):
            if sid in chapters:
                continue
            entry = dict(render_session.section_contents.get(sid) or {})
            entry.setdefault("title", sid)
            entry["content"] = notice
            render_session.section_contents[sid] = entry
        status = dict(status, process="partial")

    if mode == "summary":
        exec_data = session.section_contents.get("_executive_summary") or {}
        lines = []
        ja = lang == "ja"
        if exec_data.get("executive_summary"):
            lines += [f"## {'要旨' if ja else 'Executive Summary'}", "",
                      str(exec_data["executive_summary"]), ""]
        if exec_data.get("key_findings"):
            lines += [f"### {'主要な発見' if ja else 'Key Findings'}"]
            lines += [f"- {f}" for f in exec_data["key_findings"]] + [""]
        if exec_data.get("recommendations"):
            lines += [f"### {'提言' if ja else 'Recommendations'}"]
            lines += [f"- {r}" for r in exec_data["recommendations"]] + [""]
        lines += [f"## {'章別要約' if ja else 'Chapter Summaries'}", ""]
        # numeric chapter ids first (natural order), then named extras
        # (要旨 / 付録 …) — mixed str/int keys must never raise
        for sid in sorted(chapters, key=lambda k: [(0, int(t)) if t.isdigit() else (1, t)
                                                    for t in re.split(r"[.]", k)]):
            sd = session.section_contents.get(sid) or {}
            title = sd.get("title", sid)
            summary = (sd.get("summary") or "").strip()
            if not summary:
                body = re.sub(r"^#.*$", "", chapters[sid], flags=re.M).strip()
                summary = body.split("\n\n")[0][:400] if body else ""
            lines += [f"### {sid}. {title}", "", summary, ""]
        digest = "\n".join(lines).strip()
        render_session.section_contents = {
            "1": {"title": "要約" if ja else "Summary", "content": digest,
                  "sources": [], "extracted_content": []},
        }
        if "_executive_summary" in session.section_contents:
            render_session.section_contents["_executive_summary"] = \
                session.section_contents["_executive_summary"]

    out_dir = Path(output_dir) if output_dir else session_dir / "reports"
    generator = ReportGenerator(output_dir=out_dir, language=lang)
    suffix = "summary" if mode == "summary" else "reoutput"
    render_session.session_id = f"{session.session_id}_{suffix}"
    report_path = generator.generate_report(
        session=render_session, evidence_locker=locker,
        format=ReportFormat(output_format), verification_result=None,
        target_pages=None, target_characters=None,
    )
    return {"report_path": str(report_path), "source": source,
            "mode": mode, "format": output_format,
            "chapters": sorted(chapters), "status": status,
            "decision": decision,
            **({"unwritten_sections": list(progress["researched"]),
                "note": progress["message"]} if progress["unwritten"] else {})}


# Export for notebook/script usage
__all__ = [
    "DeepResearchTool",
    "run_research",
    "run_manual_research",
    "regenerate_from_session",
    "diagnose_session",
    "Config",
    "LLMProvider",
    "SearchMethod",
    "ReportFormat",
    "ReportFormatError",
    "ManualTableOfContents",
]

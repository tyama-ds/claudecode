"""
Configuration management for Deep Research Tool.

Supports both environment variables and direct parameter passing.
"""

import os
from enum import Enum
from typing import Any, Optional, List, Dict
from dataclasses import dataclass, field
from pathlib import Path

from .report_scale import normalize_scale


# Locale (country/region) map for region-first "local information" search.
# Keys are lowercase ISO-3166-ish region codes the user selects; each entry
# carries the DuckDuckGo region (kl), the locale's primary language, display
# names and the country TLD used to boost genuinely local sources.
REGION_LOCALE_MAP: Dict[str, Dict[str, str]] = {
    "jp": {"kl": "jp-jp", "language": "ja", "lang_name": "Japanese",
           "name": "Japan", "native": "日本", "tld": ".jp"},
    "us": {"kl": "us-en", "language": "en", "lang_name": "English",
           "name": "United States", "native": "米国", "tld": ".us"},
    "uk": {"kl": "uk-en", "language": "en", "lang_name": "English",
           "name": "United Kingdom", "native": "英国", "tld": ".uk"},
    "au": {"kl": "au-en", "language": "en", "lang_name": "English",
           "name": "Australia", "native": "豪州", "tld": ".au"},
    "ca": {"kl": "ca-en", "language": "en", "lang_name": "English",
           "name": "Canada", "native": "カナダ", "tld": ".ca"},
    "sg": {"kl": "sg-en", "language": "en", "lang_name": "English",
           "name": "Singapore", "native": "シンガポール", "tld": ".sg"},
    "in": {"kl": "in-en", "language": "en", "lang_name": "English",
           "name": "India", "native": "インド", "tld": ".in"},
    "de": {"kl": "de-de", "language": "de", "lang_name": "German",
           "name": "Germany", "native": "ドイツ", "tld": ".de"},
    "fr": {"kl": "fr-fr", "language": "fr", "lang_name": "French",
           "name": "France", "native": "フランス", "tld": ".fr"},
    "es": {"kl": "es-es", "language": "es", "lang_name": "Spanish",
           "name": "Spain", "native": "スペイン", "tld": ".es"},
    "it": {"kl": "it-it", "language": "it", "lang_name": "Italian",
           "name": "Italy", "native": "イタリア", "tld": ".it"},
    "nl": {"kl": "nl-nl", "language": "nl", "lang_name": "Dutch",
           "name": "Netherlands", "native": "オランダ", "tld": ".nl"},
    "pl": {"kl": "pl-pl", "language": "pl", "lang_name": "Polish",
           "name": "Poland", "native": "ポーランド", "tld": ".pl"},
    "ru": {"kl": "ru-ru", "language": "ru", "lang_name": "Russian",
           "name": "Russia", "native": "ロシア", "tld": ".ru"},
    "tr": {"kl": "tr-tr", "language": "tr", "lang_name": "Turkish",
           "name": "Turkey", "native": "トルコ", "tld": ".tr"},
    "cn": {"kl": "cn-zh", "language": "zh", "lang_name": "Simplified Chinese",
           "name": "China", "native": "中国", "tld": ".cn"},
    "tw": {"kl": "tw-tzh", "language": "zh", "lang_name": "Traditional Chinese",
           "name": "Taiwan", "native": "台湾", "tld": ".tw"},
    "hk": {"kl": "hk-tzh", "language": "zh", "lang_name": "Traditional Chinese",
           "name": "Hong Kong", "native": "香港", "tld": ".hk"},
    "kr": {"kl": "kr-kr", "language": "ko", "lang_name": "Korean",
           "name": "South Korea", "native": "韓国", "tld": ".kr"},
    "th": {"kl": "th-th", "language": "th", "lang_name": "Thai",
           "name": "Thailand", "native": "タイ", "tld": ".th"},
    "vn": {"kl": "vn-vi", "language": "vi", "lang_name": "Vietnamese",
           "name": "Vietnam", "native": "ベトナム", "tld": ".vn"},
    "id": {"kl": "id-id", "language": "id", "lang_name": "Indonesian",
           "name": "Indonesia", "native": "インドネシア", "tld": ".id"},
    "my": {"kl": "my-ms", "language": "ms", "lang_name": "Malay",
           "name": "Malaysia", "native": "マレーシア", "tld": ".my"},
    "br": {"kl": "br-pt", "language": "pt", "lang_name": "Portuguese",
           "name": "Brazil", "native": "ブラジル", "tld": ".br"},
    "mx": {"kl": "mx-es", "language": "es", "lang_name": "Spanish",
           "name": "Mexico", "native": "メキシコ", "tld": ".mx"},
    "sa": {"kl": "xa-ar", "language": "ar", "lang_name": "Arabic",
           "name": "Saudi Arabia", "native": "サウジアラビア", "tld": ".sa"},
    "ae": {"kl": "xa-ar", "language": "ar", "lang_name": "Arabic",
           "name": "UAE", "native": "アラブ首長国連邦", "tld": ".ae"},
}


# Language to region mapping for multilingual search
LANGUAGE_REGION_MAP: Dict[str, Dict[str, str]] = {
    "ja": {"region": "jp-jp", "name": "Japanese", "native": "日本語"},
    "en": {"region": "us-en", "name": "English", "native": "English"},
    "zh": {"region": "cn-zh", "name": "Chinese", "native": "中文"},
    "ko": {"region": "kr-kr", "name": "Korean", "native": "한국어"},
    "de": {"region": "de-de", "name": "German", "native": "Deutsch"},
    "fr": {"region": "fr-fr", "name": "French", "native": "Français"},
    "es": {"region": "es-es", "name": "Spanish", "native": "Español"},
    "pt": {"region": "br-pt", "name": "Portuguese", "native": "Português"},
    "ru": {"region": "ru-ru", "name": "Russian", "native": "Русский"},
    "it": {"region": "it-it", "name": "Italian", "native": "Italiano"},
    "nl": {"region": "nl-nl", "name": "Dutch", "native": "Nederlands"},
    "pl": {"region": "pl-pl", "name": "Polish", "native": "Polski"},
    "ar": {"region": "xa-ar", "name": "Arabic", "native": "العربية"},
    "hi": {"region": "in-en", "name": "Hindi", "native": "हिन्दी"},
    "th": {"region": "th-th", "name": "Thai", "native": "ไทย"},
    "vi": {"region": "vn-vi", "name": "Vietnamese", "native": "Tiếng Việt"},
}


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LOCAL = "local"


class LocalLLMBackend(str, Enum):
    """Supported local LLM backends."""
    OLLAMA = "ollama"
    VLLM = "vllm"
    OPENAI_COMPATIBLE = "openai_compatible"


class SearchMethod(str, Enum):
    """Supported web search methods."""
    DUCKDUCKGO = "duckduckgo"
    SELENIUM = "selenium"


class ReportFormat(str, Enum):
    """Supported report output formats."""
    DOCX = "docx"
    PDF = "pdf"
    MARKDOWN = "markdown"
    HTML = "html"


class ReportGeneratorVersion(str, Enum):
    """Report generator version selection."""
    V1 = "v1"  # Original report generator
    V2 = "v2"  # Enhanced with consistency features
    V3 = "v3"  # DOCX-native generator (python-docx direct API)


@dataclass
class ProxyConfig:
    """Configuration for HTTP proxy settings."""

    # Proxy URL (e.g., "http://proxy.example.com:8080")
    http_proxy: Optional[str] = None
    https_proxy: Optional[str] = None

    # Authentication (if required)
    proxy_username: Optional[str] = None
    proxy_password: Optional[str] = None

    # SSL verification
    verify_ssl: bool = True

    def __post_init__(self):
        """Load proxy settings from environment if not provided."""
        if self.http_proxy is None:
            self.http_proxy = os.getenv("HTTP_PROXY") or os.getenv("http_proxy")
        if self.https_proxy is None:
            self.https_proxy = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")

    def get_proxies_dict(self) -> Optional[dict]:
        """Get proxies dict for requests library."""
        if not self.http_proxy and not self.https_proxy:
            return None

        proxies = {}
        if self.http_proxy:
            proxies["http"] = self._add_auth_to_url(self.http_proxy)
        if self.https_proxy:
            proxies["https"] = self._add_auth_to_url(self.https_proxy)

        return proxies if proxies else None

    def _add_auth_to_url(self, url: str) -> str:
        """Add authentication to proxy URL if credentials provided."""
        if not self.proxy_username or not self.proxy_password:
            return url

        from urllib.parse import urlparse, urlunparse

        parsed = urlparse(url)
        netloc = f"{self.proxy_username}:{self.proxy_password}@{parsed.hostname}"
        if parsed.port:
            netloc += f":{parsed.port}"

        return urlunparse((parsed.scheme, netloc, parsed.path,
                          parsed.params, parsed.query, parsed.fragment))

    def is_configured(self) -> bool:
        """Check if any proxy is configured."""
        return bool(self.http_proxy or self.https_proxy)


@dataclass
class APIConfig:
    """Configuration for LLM API access."""

    provider: LLMProvider = LLMProvider.OPENAI

    # API Keys - can be set directly or via environment variables
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None

    # Custom API endpoints (None = official endpoint). Needed when requests
    # must go through a corporate API gateway / OpenAI-compatible server.
    openai_base_url: Optional[str] = None  # e.g., "https://gateway.example.com/v1"
    anthropic_base_url: Optional[str] = None

    # Model settings (updated with GPT-5 series)
    openai_model: str = "gpt-5-mini"
    anthropic_model: str = "claude-3-5-sonnet-20241022"

    # Local LLM settings
    local_model: str = "llama3.1:8b"
    # True when the user set local_model themselves (⚙設定 / --local-model /
    # run_research(local_model=) / provider=local + model); a delegated
    # local client then uses it even if it equals the default tag
    local_model_explicit: bool = False
    local_backend: LocalLLMBackend = LocalLLMBackend.OLLAMA
    local_base_url: Optional[str] = None  # e.g., "http://localhost:11434"
    local_api_key: Optional[str] = None  # Optional auth for local servers
    # Local LLM stream idle timeout (seconds) and per-client concurrency cap
    # (small local servers often handle only 1-2 parallel requests);
    # None = client defaults (600 seconds without data; 1 request at a time)
    local_timeout: Optional[int] = None
    local_concurrency: Optional[int] = None
    # Thinking mode of a local model (Qwen3 and similar): None = send
    # nothing (the server / model default — a model without thinking
    # support rejects the setting, so it is only sent when chosen),
    # True / False = turn it on / off. Ollama gets a top-level "think";
    # an OpenAI-compatible server gets chat_template_kwargs.enable_thinking
    local_think: Optional[bool] = None
    # Context window for an Ollama model (options.num_ctx); None = the
    # server default (Ollama may silently cut a long prompt to it)
    local_num_ctx: Optional[int] = None
    # Image-reading model (VLM) on a LOCAL server: measured by the benchmark
    # (vlm-bench) and used only where ReportConfig.vlm_image_check /
    # vlm_chart_read say so. Empty = no VLM. The API key is local_api_key;
    # the client is always provider "local" (never a cloud service).
    vlm_model: str = ""                  # empty = no VLM
    vlm_base_url: Optional[str] = None   # None -> local_base_url
    vlm_backend: Optional[str] = None    # None -> local_backend
    vlm_timeout: int = 180               # seconds per image request (10-600)

    # Transient network failures (dropped connection, timeout) of an LLM
    # request are retried with exponential backoff instead of ending the
    # run: attempts after the first try (0 = no retry) and the base delay
    llm_retry_attempts: int = 3
    llm_retry_backoff_seconds: float = 2.0

    # API parameters
    temperature: float = 0.7
    max_tokens: int = 4096
    max_tokens_limit: int = 200_000  # Upper bound for auto-retry on truncation

    # Per-stage LLM overrides. Keys: planning / crawling / evaluation / writing.
    # Values: {"provider": ..., "model": ..., "api_key": optional,
    #          "base_url": optional, "backend": optional}
    stage_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Available models for reference
    OPENAI_MODELS: tuple = (
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-thinking",
        "gpt-5-thinking-mini",
        "gpt-5-nano",
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
        "gpt-4",
        "gpt-3.5-turbo",
    )
    ANTHROPIC_MODELS: tuple = (
        "claude-3-5-sonnet-20241022",
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
        "claude-3-haiku-20240307",
    )
    LOCAL_MODELS: tuple = (
        # Llama models (Ollama)
        "llama3.1:8b",
        "llama3.1:70b",
        "llama3.2:3b",
        "llama2:7b",
        "codellama:7b",
        # GPT-OSS models (vLLM)
        "gpt-oss-20b",
        "gpt-oss-120b",
        # Other local models
        "mistral:7b",
        "mixtral:8x7b",
        "phi3:mini",
        "qwen2:7b",
        "gemma2:9b",
    )

    def __post_init__(self):
        """Load API keys from environment if not provided."""
        if self.openai_api_key is None:
            self.openai_api_key = os.getenv("OPENAI_API_KEY")
        if self.anthropic_api_key is None:
            self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        if self.openai_base_url is None:
            self.openai_base_url = os.getenv("OPENAI_BASE_URL")
        if self.anthropic_base_url is None:
            self.anthropic_base_url = os.getenv("ANTHROPIC_BASE_URL")
        if self.local_base_url is None:
            self.local_base_url = os.getenv("LOCAL_LLM_BASE_URL")
        if self.local_api_key is None:
            self.local_api_key = os.getenv("LOCAL_LLM_API_KEY")

    def get_active_api_key(self) -> Optional[str]:
        """Get the API key for the active provider."""
        if self.provider == LLMProvider.OPENAI:
            return self.openai_api_key
        elif self.provider == LLMProvider.LOCAL:
            return self.local_api_key
        return self.anthropic_api_key

    def get_active_model(self) -> str:
        """Get the model name for the active provider."""
        if self.provider == LLMProvider.OPENAI:
            return self.openai_model
        elif self.provider == LLMProvider.LOCAL:
            return self.local_model
        return self.anthropic_model

    def get_active_base_url(self) -> Optional[str]:
        """Get the custom API endpoint for the active provider (None = official)."""
        if self.provider == LLMProvider.OPENAI:
            return self.openai_base_url
        elif self.provider == LLMProvider.LOCAL:
            return self.local_base_url
        return self.anthropic_base_url

    def get_base_url_for(self, provider: str) -> Optional[str]:
        """Get the configured base URL for a provider name string."""
        return {
            "openai": self.openai_base_url,
            "anthropic": self.anthropic_base_url,
            "local": self.local_base_url,
        }.get(provider)


@dataclass
class SearchConfig:
    """Configuration for web search."""

    method: SearchMethod = SearchMethod.DUCKDUCKGO

    # DuckDuckGo settings
    max_results: int = 10
    region: str = "wt-wt"  # Worldwide
    safe_search: str = "moderate"

    # Selenium settings
    headless: bool = True
    browser: str = "chrome"  # chrome / edge / firefox
    page_load_timeout: int = 30
    implicit_wait: int = 10
    # Path to a local WebDriver executable (chromedriver / msedgedriver /
    # geckodriver). When None, webdriver-manager tries to download one, which
    # fails in offline / proxy-restricted environments. Falls back to the
    # SELENIUM_DRIVER_PATH environment variable.
    driver_path: Optional[str] = None

    def __post_init__(self):
        if self.driver_path is None:
            self.driver_path = os.getenv("SELENIUM_DRIVER_PATH")

    # Content extraction settings
    extract_images: bool = True
    max_images_per_page: int = 5

    # Query simplification retry settings
    query_simplify_min_results: int = 3      # Trigger simplification when results <= this
    query_simplify_max_retries: int = 3      # Max simplification levels (1-3)

    # WAF / anti-bot mitigation for page fetching (duckduckgo/requests path):
    # reused Session with browser-like headers, backoff retry on 429/5xx,
    # per-domain delay, and soft-block detection with one re-fetch.
    waf_mitigation: bool = True
    per_domain_delay: float = 1.0            # base seconds between same-domain fetches (0=off)


@dataclass
class MultilingualSearchConfig:
    """Configuration for multilingual search mode."""

    # Main toggle
    enabled: bool = False

    # Languages to search in (ISO 639-1 codes)
    search_languages: List[str] = field(default_factory=lambda: ["ja", "en"])

    # REGION-FIRST mode (locale search): when non-empty, searches run per
    # REGION (REGION_LOCALE_MAP keys, e.g. ["de", "th"]) instead of per
    # language — each region uses its DuckDuckGo locale (kl), queries are
    # LOCALIZED (local terminology / institution names, not just
    # translated) and genuinely local sources (country TLD) are boosted.
    search_regions: List[str] = field(default_factory=list)
    localize_queries: bool = True       # 現地化 (vs plain translation)
    prefer_local_sources: bool = True   # boost country-TLD domains
    local_source_boost: float = 0.3     # score bonus for local domains

    def get_region_info(self, region: str) -> Dict[str, str]:
        return REGION_LOCALE_MAP.get(region, {})

    # Results per language
    results_per_language: int = 10

    # Query translation method: "llm" (use LLM), "none" (search as-is)
    query_translation: str = "llm"

    # Whether to translate extracted content to output language
    translate_results: bool = True

    # Language weights for relevance scoring (higher = more important)
    language_weights: Dict[str, float] = field(default_factory=lambda: {
        "ja": 1.0, "en": 1.0, "zh": 0.9, "ko": 0.9,
        "de": 0.8, "fr": 0.8, "es": 0.8, "ru": 0.8
    })

    # Deduplication threshold (0.0-1.0, higher = stricter)
    dedup_threshold: float = 0.85

    # Maximum concurrent language searches
    max_concurrent_searches: int = 3

    # Include language statistics in report
    include_language_stats: bool = True

    def get_language_weight(self, lang: str) -> float:
        """Get weight for a language, defaulting to 0.5 for unknown."""
        return self.language_weights.get(lang, 0.5)

    def get_region_for_language(self, lang: str) -> str:
        """Get search region for a language code."""
        if lang in LANGUAGE_REGION_MAP:
            return LANGUAGE_REGION_MAP[lang]["region"]
        return "wt-wt"  # Default to worldwide


@dataclass
class DeepThinkConfig:
    """Configuration for DeepThink reasoning enhancement."""

    # Main toggle
    enabled: bool = False

    # Reasoning depth (0.0 = conservative, 1.0 = exploratory)
    level: float = 0.5

    # Number of reasoning iterations
    reasoning_iterations: int = 3

    # Consistency checking
    consistency_threshold: float = 0.3
    consistency_mode: str = "warn"  # warn, revise, strict

    # Quality thresholds
    fidelity_threshold: float = 0.7

    # Sections processed concurrently (each worker gets its OWN processor
    # instance — the processor's validator/metrics are not thread-safe).
    # DeepThink was previously fully sequential: sections one by one,
    # each with several serial LLM calls.
    max_workers: int = 4

    # Hidden parameters (internal use)
    _expansion_tolerance: float = 0.2
    _deviation_weights: tuple = (0.4, 0.4, 0.2)  # semantic, logical, contradiction


@dataclass
class FermiEstimationConfig:
    """Configuration for Fermi estimation module."""

    # Main toggle
    enabled: bool = False

    # Target metrics (empty = auto-detect)
    target_metrics: List[str] = field(default_factory=list)
    auto_detect_targets: bool = True

    # Decomposition settings
    max_tree_depth: int = 4
    max_leaf_nodes: int = 10

    # Calculation settings
    monte_carlo_iterations: int = 1000

    # Validation settings
    validate_with_llm: bool = True
    min_confidence_threshold: float = 0.3

    # Output settings
    write_to_data_store: bool = True
    include_sensitivity: bool = True

    # Sub-decomposition settings
    enable_sub_decomposition: bool = True
    sub_decomposition_confidence_threshold: float = 0.65
    sub_decomposition_max_iterations: int = 3
    sub_decomposition_min_sensitivity_pct: float = 10.0


class ContentFilterMode(str, Enum):
    """Content filter strictness modes."""
    STRICT = "strict"      # Aggressive filtering (removes most ads/spam)
    MODERATE = "moderate"  # Balanced filtering (default)
    MINIMAL = "minimal"    # Light filtering (only obvious ads)
    NONE = "none"          # No filtering


class ResearchSourceMode(str, Enum):
    """Which information sources the research uses."""
    WEB = "web"            # Web search/crawl only (default)
    LOCAL = "local"        # Local documents only (no web access)
    HYBRID = "hybrid"      # Local documents + web
    URLS = "urls"          # pages named by the user only (no web search)
    URLS_WEB = "urls_web"  # named pages first, web search for the rest

    @property
    def uses_web_search(self) -> bool:
        return self in (ResearchSourceMode.WEB, ResearchSourceMode.HYBRID,
                        ResearchSourceMode.URLS_WEB)

    @property
    def uses_local_store(self) -> bool:
        """Documents (files or fetched URL pages) are retrieved from the
        local document store."""
        return self in (ResearchSourceMode.LOCAL, ResearchSourceMode.HYBRID,
                        ResearchSourceMode.URLS, ResearchSourceMode.URLS_WEB)

    @property
    def uses_url_sources(self) -> bool:
        return self in (ResearchSourceMode.URLS, ResearchSourceMode.URLS_WEB)

    @property
    def uses_local_files(self) -> bool:
        return self in (ResearchSourceMode.LOCAL, ResearchSourceMode.HYBRID)


class CrawlMode(str, Enum):
    """Crawl and evaluation mode for performance optimization."""
    STANDARD = "standard"          # Original sequential mode
    FAST_BATCH = "fast_batch"      # Fast parallel crawl + batch LLM evaluation
    FAST_PARALLEL = "fast_parallel"  # Fast parallel crawl + parallel LLM evaluation
    AI_CRAWL = "aicrawl"           # LLM-driven crawl (LLM decides which links to follow)
    AI_CRAWL_SELENIUM = "ai_crawl_selenium"  # LLM-driven crawl fetching pages via Selenium browser


@dataclass
class ResearchConfig:
    """Configuration for research process."""

    # Application-wide parallelism knob: the maximum number of
    # SIMULTANEOUS leaf operations (LLM calls, HTTP fetches) in one
    # research run. Default 8 (recommended, not a minimum); allowed
    # 1..16 with a hard cap of 16. Stage-specific caps (deep_think
    # max_workers, figure_max_workers, fast_crawl_workers, ...) remain
    # as per-stage CEILINGS: every stage uses
    # min(parallel_max_workers, stage_cap, task_count), and a shared
    # ConcurrencyLimiter enforces the run-wide and process-wide totals.
    parallel_max_workers: int = 8
    # Sections (chapters) researched CONCURRENTLY in the research loop
    # (each section keeps its own inner search/fetch/extract pools and is
    # checkpointed as it completes). 1 = the classic sequential loop;
    # bounded by parallel_max_workers and the section count. AI-crawl
    # modes and serial (Selenium) search clients always run one at a time.
    research_section_workers: int = 2

    # Research loop settings
    min_iterations: int = 3
    max_iterations: int = 10

    # Search depth settings
    max_queries_per_iteration: int = 3  # Max queries to execute per iteration
    max_pages_per_query: int = 3        # Max pages to process per query

    # Content settings
    max_content_length: int = 50000
    language: str = "ja"  # Default to Japanese
    # Page extraction (one LLM call per chunk of a fetched page):
    # output cap of each chunk call (None = the client's default) and the
    # most chunks one page is read in (1..8; the most relevant are kept)
    extraction_max_tokens: Optional[int] = None
    extraction_max_chunks: int = 8

    # Evidence settings
    save_evidence: bool = True
    evidence_format: str = "json"

    # Plan review: pause after the research plan (title / ToC / queries) is
    # generated so the user can inspect or revise it. Research starts
    # automatically when there is no response within the timeout.
    plan_review: bool = True
    plan_review_timeout: int = 60  # seconds

    # --- Finalization loop control (backward compatible additions) ---
    # UNSET semantics: None means "the user did not set this" and the
    # verification profile preset applies. A non-None value is an
    # EXPLICIT override of the profile — overrides are never inferred by
    # diffing a value against some default (a user explicitly choosing
    # the default value is still an explicit choice).
    max_final_research_rounds: Optional[int] = None
    max_final_revision_rounds: Optional[int] = None
    max_no_improvement_rounds: Optional[int] = None
    min_score_improvement: float = 0.03
    min_new_independent_sources: int = 1
    min_claim_support_score: Optional[float] = None
    required_critical_coverage: Optional[float] = None

    # --- Verification profile (fast / balanced / strict / custom) ---
    # Resolved by verification.profiles.resolve_verification_settings —
    # the ONE backend path shared by GUI, Web UI and CLI. All the
    # override fields below default to None (UNSET): only explicitly
    # provided values override the profile preset.
    verification_profile: str = "balanced"
    verification_max_workers: Optional[int] = None
    verification_batch_size: Optional[int] = None
    verification_cache_enabled: Optional[bool] = None
    verification_timeout_seconds: Optional[int] = None   # 0 = no timeout
    verification_minor_claim_sample_rate: Optional[float] = None

    # Extended mode settings (deep site crawling)
    extended_mode: bool = False
    crawl_max_pages: int = 10  # Max pages to crawl per site
    crawl_max_depth: int = 2   # Max link depth from seed URL
    crawl_max_sites: int = 3   # Max sites to crawl per search
    crawl_relevance_threshold: float = 0.3  # Min relevance to include page

    # Enhanced synthesis settings
    use_enhanced_synthesis: bool = True  # Use multi-pass content generation

    # Content filtering settings (ads, spam, low-quality content)
    content_filter_mode: ContentFilterMode = ContentFilterMode.MODERATE
    custom_blocked_domains: List[str] = field(default_factory=list)
    custom_whitelisted_domains: List[str] = field(default_factory=list)

    # Fast crawl mode settings
    crawl_mode: CrawlMode = CrawlMode.STANDARD  # standard, fast_batch, fast_parallel, aicrawl
    fast_crawl_workers: int = 10   # Max parallel workers for fetching
    fast_crawl_batch_size: int = 5  # Pages per batch in batch evaluation mode

    # AI crawl mode settings (LLM-driven crawling)
    ai_crawl_max_total_pages: int = 15   # Fetch budget per section
    ai_crawl_max_depth: int = 3          # Max link depth from search-result seeds
    ai_crawl_site_depth: int = 2         # Max layers followed within one site (domain)
    ai_crawl_max_llm_calls: int = 25     # LLM decision call budget per section
    ai_crawl_max_pages_per_domain: int = 5  # Cap of fetched pages per domain
    ai_crawl_politeness_delay: float = 1.0  # Min seconds between same-domain fetches

    # Information source mode (web / local documents / hybrid / named URLs)
    source_mode: ResearchSourceMode = ResearchSourceMode.WEB
    # --- 指定 URL (source_mode urls / urls_web) ---
    # pages named by the user; fetched at the start and registered in the
    # local document store (the same path as 手元の資料)
    source_urls: List[str] = field(default_factory=list)
    # 1 = also read same-site pages the named pages link to (0 = named only)
    url_crawl_depth: int = 0
    # total pages read through links (hard cap 100)
    url_max_pages: int = 30
    # urls_web: search these hosts first (site:host query) before the open web
    preferred_domains: List[str] = field(default_factory=list)

    # --- 芋づる式 (imozuru): optional pre-pass that follows original texts ---
    # Off by default; when off nothing of it runs. Runs once after the plan
    # and before the section loop (built-in researcher + Web search only);
    # the saved originals become documents of the local store.
    imozuru: bool = False
    imozuru_max_rounds: int = 3            # chaining rounds (1-4)
    imozuru_max_sources: int = 12          # saved originals / page fetches (1-30)
    imozuru_chunks_per_section: int = 2    # chunks handed to each section (1-6)
    imozuru_max_seconds: int = 600         # wall-clock budget of the pre-pass (30-3600)

    # --- 考察 (skill insight): calculations + other-field hypotheses chapter ---
    # Off by default in every scale; when off nothing of it runs. Built-in
    # research engine only. Not the same as ReportConfig.chart_insights.
    insight: bool = False
    insight_max_lenses: int = 6       # 0-6 lens calls (0 = calculation layer only)
    insight_max_checks: int = 5       # 0-8 hypotheses checked = searches = judge calls (0 = no lens calls either)
    insight_max_seconds: int = 600    # 60-3600 wall clock of the stage

    # Evidence importance / gap-fill settings
    importance_threshold: float = 0.6      # Min score to count as high-importance
    min_high_importance_sources: int = 2   # Below this, gap-fill re-search triggers
    max_gap_fill_rounds: int = 1           # Max re-search rounds per section

    # --- Report scale (built-in research engine only; see report_scale.py) ---
    # pro:       the classic run (no body budget) — the default
    # neutral:   body budgeted at scale_body_chars, flat 5-6 section plan,
    #            evidence quota per section, no padding, no time limit
    # saving:    neutral plus the time budget scale_time_budget_minutes,
    #            measured from the run start and checked between steps
    report_scale: str = "pro"
    scale_body_chars: int = 30000          # body budget (1,000-200,000)
    scale_time_budget_minutes: int = 40    # saving only (5-1,440)
    # the evidence model: a section's evidence quota is
    # ceil(share / (chars per evidence x relevance x compression))
    scale_chars_per_evidence: int = 200
    scale_relevance_rate: float = 0.7
    scale_compression_rate: float = 0.8

    # --- Adaptive coverage (requirement/claim-granular gap control) ---
    # When True (default), the final research loop keeps a Coverage
    # Ledger: requirements decomposed from the plan/user requirements
    # carry per-requirement states (open / supported / conflicted /
    # unavailable_after_search / not_applicable / budget_exhausted),
    # research targets ONLY gap requirements, stopping uses measured
    # stall detection, and searches run intent-diversified through the
    # EXISTING search clients with internal RRF merging. Off = the
    # pre-1.2 behavior, unchanged.
    adaptive_coverage: bool = True

    # --- Fetch / extraction reuse (local disk cache under the output dir) ---
    # Pages are keyed by normalized URL, extractions by content hash +
    # section context + model + prompt version. refresh_fetched=True (or a
    # topic demanding recency) bypasses cached pages and re-fetches.
    cache_reuse: bool = True
    cache_max_age_hours: int = 72
    refresh_fetched: bool = False
    # cache location (None = <output_dir>/.cache; the Web UI points every
    # job at ONE shared cache under the server's base output directory)
    cache_dir: Optional[str] = None
    # gap searches allowed per requirement before it is closed as
    # unavailable_after_search
    requirement_max_search_attempts: int = 2
    # consecutive no-progress rounds (measured deltas) before stopping
    max_stall_rounds: int = 2

    # --- Audit log (local JSONL; secrets masked, nothing transmitted) ---
    audit_log_enabled: bool = True

    # --- Local LLM role routing (feature flag, default OFF) ---
    # off:    the selected provider handles everything (current behavior)
    # verify: the Local LLM handles the FINAL-BODY VERIFICATION calls
    #         (claim extraction + judging in the finalization runner)
    # draft:  the Local LLM handles the POST-VERIFICATION REWRITE calls
    #         (sentence patches / section edits in the finalization runner)
    # all:    the Local LLM handles both roles
    # The research-stage clients (page extraction, source evaluation,
    # section synthesis, executive summary) are NEVER replaced by this
    # flag; use an explicit stage override for that.
    # Requires local_base_url to be configured explicitly by the user
    # (config, Web UI, or the LOCAL_LLM_BASE_URL environment variable);
    # the tool never auto-points this at an external service. The server
    # is checked once before the run starts.
    local_llm_role: str = "off"
    # When a delegated local call fails (connection refused, inactivity
    # timeout, server error), continue that role on the MAIN provider for
    # the rest of the run (recorded as a HIGH warning and in the result)
    # instead of aborting the whole run. False = stop with an error that
    # names the role and the setting.
    local_llm_fallback: bool = True

    # --- Research engine (who performs the research stage) ---
    # builtin (default): this tool's own loop. gpt-researcher /
    # open-deep-research: an external engine in its own Python
    # environment whose report + sources are ingested into the same
    # session / evidence structures; the stages after the research loop
    # are unchanged. mock-*: deterministic mocks (developer toggle / tests).
    research_engine: str = "builtin"
    # interpreter per external engine ({engine_id: path}); unset = the
    # DRT_ENGINE_PYTHON_<ID> variable, then <repo>/engines_venv/<id>
    engine_python: Dict[str, str] = field(default_factory=dict)
    # embedding model for engines that need one (None = provider default:
    # OpenAI text-embedding-3-small / Ollama nomic-embed-text)
    engine_embedding_model: Optional[str] = None
    # engine-specific options (free-form; see the engine's options_schema)
    engine_options: Dict[str, Any] = field(default_factory=dict)
    # hard time limit for one engine run (the engine is cancelled after it)
    engine_max_time_seconds: int = 1800
    # SearXNG base URL; when set, external engines search through it
    # instead of the tool's DuckDuckGo / Selenium client
    searx_url: Optional[str] = None


@dataclass
class ReportConfig:
    """Configuration for report generation."""

    format: ReportFormat = ReportFormat.MARKDOWN

    # Format strictness: if True, never fall back to markdown when DOCX/PDF/HTML fails.
    # Raises ReportFormatError instead.
    strict_format: bool = False

    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("./output"))
    include_images: bool = True
    include_citations: bool = True
    include_toc: bool = True

    # Output length control
    target_pages: Optional[int] = None  # Target page count (approximate)
    target_characters: Optional[int] = None  # Target character count

    # Evidence locker settings
    export_evidence_csv: bool = True
    export_evidence_json: bool = True

    # Report generator version
    generator_version: ReportGeneratorVersion = ReportGeneratorVersion.V1

    # V2-specific settings (consistency features)
    v2_writing_style: str = "business"  # formal, business, technical, executive, casual
    v2_target_audience: str = "business"  # expert, business, engineer, general, student
    v2_technical_level: int = 3  # 1-5 (1=basic, 5=advanced)
    v2_enable_consistency_check: bool = True
    v2_enable_two_phase: bool = True
    v2_include_glossary: bool = True
    v2_enable_polish: bool = True  # Final naturalness polish pass over all chapters

    # Chart rendering library ("matplotlib" or "seaborn")
    chart_library: str = "matplotlib"

    # Live report: progressively write the report into a visible
    # Microsoft Word window while research runs (Windows + Word + pywin32;
    # silently disabled elsewhere). The Web UI live preview is always
    # available regardless of this flag.
    live_report_word: bool = False

    # Auto figure/table generation settings
    auto_figures: bool = False  # Auto-generate figures/tables during run_research
    # Parallel workers for the figure stage (per-section image/table
    # extraction, numerical extraction, LLM chart judging)
    figure_max_workers: int = 8
    # Image-reading model (APIConfig.vlm_model) in the figure stage:
    # "off" (default) | "auto" (only with a passing benchmark profile) | "on"
    vlm_image_check: str = "off"   # off | auto | on   (web-image veto)
    vlm_chart_read: str = "off"    # off | auto | on   (付録E estimates)
    vlm_max_images: int = 12       # VLM requests per run, both uses together (1-50)

    # --- Adaptive length control (finalization pipeline) ---
    # 'adaptive': length is a range derived from unique information units;
    # 'fixed': legacy fixed-quota behavior driven by preferred_body_chars
    length_mode: str = "adaptive"
    preferred_body_chars: Optional[int] = None   # soft wish, never a hard gate
    hard_min_body_chars: Optional[int] = None    # absolute only when user-set
    hard_max_body_chars: Optional[int] = None    # absolute only when user-set
    length_tolerance: float = 0.20               # +/- band around recommendations
    exclude_references_from_count: bool = True   # count body w/o refs/TOC/markup

    def writing_target_chars(self, language: str = "ja") -> Optional[int]:
        """The body size the drafts should land NEAR, or None.

        A fixed-mode target or an explicit target_characters (the smaller
        wins), else target_pages (1,500 chars/page in Japanese, 2,500
        otherwise — the Researcher's long-standing rate). A user-set hard
        ceiling only clamps it (to 90%, so drafts land under the ceiling);
        it never raises it and is not a target by itself.
        """
        candidates = []
        if self.target_characters:
            candidates.append(int(self.target_characters))
        if (self.length_mode or "").lower() == "fixed" and self.preferred_body_chars:
            candidates.append(int(self.preferred_body_chars))
        target = min(candidates) if candidates else None
        if target is None and self.target_pages:
            target = int(self.target_pages) * (1500 if language == "ja" else 2500)
        ceiling = self.writing_ceiling_chars()
        if target and ceiling:
            target = min(target, ceiling)
        return target

    def writing_ceiling_chars(self) -> Optional[int]:
        """An upper bound for drafts from the user-set hard ceiling (90%
        of it, so drafts land under it), or None. A bound, not a size to
        fill: on its own it caps sections but never asks for more text."""
        if self.hard_max_body_chars:
            return max(1, int(self.hard_max_body_chars * 0.9))
        return None

    def writing_budget_chars(self, language: str = "ja") -> Optional[int]:
        """The most body text any WRITING step may produce, or None (free).

        The target when there is one, else the ceiling. Without this the
        research-stage writer (which produces the V1 body) never saw the
        「要約」 preset's 4,000 and wrote ~3,000 chars per section
        regardless. Steps that only cap (enhancement, the DeepThink
        appendix, evidence-review fills) use this; the research-stage
        writer gets the target and the ceiling separately so a ceiling
        alone is never turned into a size to fill.
        """
        return self.writing_target_chars(language) or self.writing_ceiling_chars()
    auto_figures_include_images: bool = True  # Include images from web sources
    auto_figures_include_tables: bool = True  # Include extracted tables
    auto_figures_include_charts: bool = True  # Include generated charts
    # Upper bound of web images per section. None = the bound follows the
    # section's body length (see auto_figures_image_chars_per_image);
    # a number caps it.
    auto_figures_max_images: Optional[int] = None
    # One web image allowed per this many body characters of a section
    # (at least 1). An upper bound, never a target.
    auto_figures_image_chars_per_image: int = 1000
    # Minimum text relevance (0-1) between a web image's context
    # (caption / alt / referring paragraph) and a section to paste it
    auto_figures_image_min_score: float = 0.25

    # Numerical data extraction settings (for intelligent chart generation)
    numerical_extraction: bool = True  # Extract numerical data during research
    numerical_llm_extraction: bool = True  # Use LLM for extraction (vs pattern-only)
    numerical_min_confidence: float = 0.5  # Minimum confidence for data points

    # Unit conversion settings
    enable_unit_conversion: bool = True  # Enable SI prefix normalization and unit conversion
    enable_pint: bool = True  # Enable pint for dimensional analysis (requires: pip install pint)

    # Derived metrics settings
    derived_metrics: bool = True  # Calculate derived metrics (CAGR, growth rates)
    # Interpolated years and N×N "market shares" are FABRICATED values (no
    # source): off by default; CAGR / YoY stay on, tagged 導出 in charts
    derived_fill_missing: bool = False  # Fill missing data points (interpolation)
    derived_market_shares: bool = False  # Generate part/total share points
    # Re-extracting numbers from the LLM-written chapter text duplicates
    # the evidence numbers without provenance: off by default
    numerical_extract_from_sections: bool = False

    # Intelligent chart analysis settings
    intelligent_charts: bool = True  # Use ChartAnalyzer for smart chart recommendations
    chart_insights: bool = True  # Generate insights for charts
    # Maximum charts per chapter (v1.13.0: default 6 -> 3)
    chart_max_per_section: int = 3
    # Maximum spec charts in the whole report (v1.13.0; 0 = unlimited,
    # allowed 0..CHART_MAX_TOTAL_LIMIT); enforced by the report pipeline
    # on top of the per-chapter cap
    chart_max_total: int = 12
    # "spec": the LLM writes a chart SPEC per chapter (which series, which
    # form, emphasis, caption, judgment) over a deterministic data layer
    # with certainty tags; fixed renderers draw it (Chart.js HTML page +
    # matplotlib PNGs). "legacy": the old store-wide ChartAnalyzer scan.
    chart_engine: str = "spec"
    # sources whose numbers count as 公表 (primary) in charts; others are 二次
    chart_primary_domains: List[str] = field(default_factory=list)
    # How spec charts are made and shown (both keep "numbers only from the
    # data layer"; both get the same correctness fixes):
    # "enhanced" — the recommended changes (default since v1.13.0): values
    #   checked against the source text shown on the chart, research firms /
    #   PR wires are 二次 and actual beats forecast, the judgment and caption
    #   carry facts computed from the data, PNGs drawn at their printed size
    #   with number formats, automatic hbar for many labels and a layout QA
    #   pass
    # "classic"  — the v1.5 look and making as they are (the default up to
    #   v1.12; kept for users who choose it)
    chart_style: str = "enhanced"
    # The enhanced style's new chart forms (donut, slope, ridge bands,
    # lines over half-year / quarter / month labels). The program decides
    # which data fits which form; False draws the five forms only, exactly
    # as before. No effect on "classic". Set here or with
    # --no-chart-new-forms (the Web UI always uses the default)
    chart_new_forms: bool = True

    # --- Figure first (see figure_first.py) ---
    # The figures of a report are planned BEFORE its chapters are written:
    # the program lists and scores the charts the data allows, one LLM
    # call per chapter picks from that list, and the writer explains each
    # figure (図N) in the text.
    # "auto" (default): on for report_scale saving / neutral, off for pro
    # "on" / "off": as said, whatever the scale
    # Always off when figures are not generated (auto_figures off), with
    # chart_engine "legacy" and with an external research engine
    # (see resolve_figure_first).
    figure_first: str = "auto"
    # Where numbered figures go: "inline" (after the paragraph that names
    # them) or "page_top" (top of the page in the PDF; in Word right
    # before that paragraph). Only a figure-first report has numbered
    # figures; HTML and Markdown are always inline.
    figure_placement: str = "inline"


@dataclass
class Config:
    """Main configuration class combining all settings."""

    api: APIConfig = field(default_factory=APIConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    proxy: ProxyConfig = field(default_factory=ProxyConfig)
    deep_think: DeepThinkConfig = field(default_factory=DeepThinkConfig)
    fermi_estimation: FermiEstimationConfig = field(default_factory=FermiEstimationConfig)
    multilingual: MultilingualSearchConfig = field(default_factory=MultilingualSearchConfig)

    # Additional document settings
    additional_documents: List[Path] = field(default_factory=list)
    process_additional_documents: bool = False

    # Verification settings
    enable_verification: bool = True
    # NOTE: verification_strictness applies ONLY to the standalone
    # `deep-research verify` command (legacy Verifier). The research
    # pipeline's finalization verification is controlled by
    # research.verification_profile instead.
    verification_strictness: str = "medium"  # low, medium, high

    # Logging
    verbose: bool = False
    log_file: Optional[Path] = None

    def __post_init__(self):
        """Ensure output directory exists."""
        self.report.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Config":
        """Create configuration from environment variables."""
        config = cls()

        # Override with environment variables if present
        if os.getenv("LLM_PROVIDER"):
            config.api.provider = LLMProvider(os.getenv("LLM_PROVIDER"))

        if os.getenv("SEARCH_METHOD"):
            config.search.method = SearchMethod(os.getenv("SEARCH_METHOD"))

        if os.getenv("REPORT_FORMAT"):
            config.report.format = ReportFormat(os.getenv("REPORT_FORMAT"))

        if os.getenv("RESEARCH_ITERATIONS"):
            config.research.min_iterations = int(os.getenv("RESEARCH_ITERATIONS"))

        if os.getenv("OUTPUT_DIR"):
            config.report.output_dir = Path(os.getenv("OUTPUT_DIR"))

        return config

    def validate(self) -> List[str]:
        """Validate configuration and return list of errors."""
        errors = []

        # Check API key availability
        if self.api.provider == LLMProvider.OPENAI and not self.api.openai_api_key:
            errors.append("OpenAI API key not configured")

        if self.api.provider == LLMProvider.ANTHROPIC and not self.api.anthropic_api_key:
            errors.append("Anthropic API key not configured")

        # Validate research iterations
        if self.research.min_iterations < 1:
            errors.append("Minimum research iterations must be at least 1")

        if self.research.max_iterations < self.research.min_iterations:
            errors.append("Maximum iterations must be >= minimum iterations")

        # Validate additional documents
        for doc in self.additional_documents:
            if not doc.exists():
                errors.append(f"Additional document not found: {doc}")

        # --- Report scale ---
        errors.extend(_report_scale_errors(self.research))

        # --- 考察 (skill insight) / image-reading model (VLM) ---
        errors.extend(_insight_vlm_errors(self))

        # --- Figure first / figure placement ---
        for name, check in (("figure_first", normalize_figure_first),
                            ("figure_placement", normalize_figure_placement)):
            try:
                check(getattr(self.report, name, None))
            except ValueError as e:
                errors.append(str(e))

        # --- Length control validation (finalization pipeline) ---
        rp = self.report
        if (rp.length_mode or "").lower() not in ("adaptive", "fixed"):
            errors.append(
                f"length_mode must be 'adaptive' or 'fixed' "
                f"(got {rp.length_mode!r})")
        for name in ("preferred_body_chars", "hard_min_body_chars",
                     "hard_max_body_chars", "target_characters"):
            value = getattr(rp, name)
            if value is not None and value < 0:
                errors.append(f"{name} must be >= 0 (got {value})")
        if (rp.hard_min_body_chars is not None
                and rp.hard_max_body_chars is not None
                and rp.hard_min_body_chars > rp.hard_max_body_chars):
            errors.append(
                f"hard_min_body_chars ({rp.hard_min_body_chars}) must be "
                f"<= hard_max_body_chars ({rp.hard_max_body_chars})")
        if not (0 <= rp.length_tolerance < 1):
            errors.append(
                f"length_tolerance must satisfy 0 <= value < 1 "
                f"(got {rp.length_tolerance})")
        if ((rp.length_mode or "").lower() == "fixed"
                and not (rp.preferred_body_chars or rp.target_characters)):
            errors.append(
                "length_mode='fixed' requires preferred_body_chars or "
                "target_characters to be set")
        # chart caps (create_config validates too; this catches a
        # ReportConfig built or changed directly)
        try:
            _chart_max_total(rp.chart_max_total)
        except ValueError as e:
            errors.append(str(e))

        # local LLM speed settings and page extraction (create_config
        # validates too; this catches a config built or changed directly)
        for check in (lambda: _local_think(self.api.local_think),
                      lambda: _positive_int_or_none("local_num_ctx", self.api.local_num_ctx),
                      lambda: _positive_int_or_none("extraction_max_tokens",
                                                    self.research.extraction_max_tokens),
                      lambda: _extraction_max_chunks(self.research.extraction_max_chunks)):
            try:
                check()
            except ValueError as e:
                errors.append(str(e))

        # --- Finalization loop validation (None = UNSET, profile applies) ---
        rc = self.research
        for name in ("max_final_research_rounds", "max_final_revision_rounds",
                     "max_no_improvement_rounds",
                     "min_new_independent_sources"):
            value = getattr(rc, name)
            if value is not None and value < 0:
                errors.append(f"{name} must be >= 0 (got {value})")
        for name in ("min_claim_support_score", "required_critical_coverage"):
            value = getattr(rc, name)
            if value is not None and not (0 <= value <= 1):
                errors.append(f"{name} must be between 0 and 1 (got {value})")
        if rc.min_score_improvement < 0:
            errors.append(
                f"min_score_improvement must be >= 0 "
                f"(got {rc.min_score_improvement})")

        # --- Verification profile validation (single backend resolver) ---
        try:
            from .verification.profiles import settings_from_research_config
            settings_from_research_config(rc)
        except ValueError as e:
            errors.append(str(e))

        # --- Adaptive coverage / audit / Local LLM role validation ---
        if rc.requirement_max_search_attempts < 1:
            errors.append(
                f"requirement_max_search_attempts must be >= 1 "
                f"(got {rc.requirement_max_search_attempts})")
        if rc.max_stall_rounds < 1:
            errors.append(
                f"max_stall_rounds must be >= 1 "
                f"(got {rc.max_stall_rounds})")
        if rc.local_llm_role not in ("off", "verify", "draft", "all"):
            errors.append(
                f"local_llm_role must be one of off/verify/draft/all "
                f"(got {rc.local_llm_role!r})")
        if rc.local_llm_role != "off" and not (
                self.api.local_base_url
                or os.getenv("LOCAL_LLM_BASE_URL")):
            errors.append(
                "local_llm_role requires local_base_url (or the "
                "LOCAL_LLM_BASE_URL environment variable) to be set "
                "explicitly — the tool never picks a URL by itself")

        # --- Parallelism validation (strict, no clamping) ---
        try:
            from .utils.concurrency import validate_parallel_max_workers
            validate_parallel_max_workers(rc.parallel_max_workers)
        except ValueError as e:
            errors.append(str(e))

        # --- Region (locale) search validation ---
        unknown_regions = [r for r in self.multilingual.search_regions
                           if r not in REGION_LOCALE_MAP]
        if unknown_regions:
            errors.append(
                f"Unknown search_regions: {unknown_regions}. "
                f"Valid codes: {sorted(REGION_LOCALE_MAP)}")

        return errors


# figure first: the setting's values and where a numbered figure may go
FIGURE_FIRST_VALUES = ("auto", "on", "off")
DEFAULT_FIGURE_FIRST = "auto"
FIGURE_PLACEMENTS = ("inline", "page_top")
DEFAULT_FIGURE_PLACEMENT = "inline"


def normalize_figure_first(value) -> str:
    """'auto' | 'on' | 'off' in lower case (None / "" = 'auto'; True /
    False = 'on' / 'off'). Raises ValueError for anything else."""
    if isinstance(value, bool):
        return "on" if value else "off"
    name = str(value if value is not None else "").strip().lower() or DEFAULT_FIGURE_FIRST
    if name not in FIGURE_FIRST_VALUES:
        raise ValueError(
            f"figure_first must be 'auto', 'on' or 'off' (got {value!r})")
    return name


def figure_first_or_default(value, default: str = DEFAULT_FIGURE_FIRST) -> str:
    """``normalize_figure_first`` for values read back from records:
    anything that is not a value of the setting is ``default``."""
    try:
        return normalize_figure_first(value)
    except ValueError:
        return default


def normalize_figure_placement(value) -> str:
    """'inline' | 'page_top' in lower case (None / "" = 'inline').
    Raises ValueError for anything else."""
    name = str(value if value is not None else "").strip().lower() or DEFAULT_FIGURE_PLACEMENT
    if isinstance(value, bool) or name not in FIGURE_PLACEMENTS:
        raise ValueError(
            f"figure_placement must be 'inline' or 'page_top' (got {value!r})")
    return name


def figure_placement_or_default(value, default: str = DEFAULT_FIGURE_PLACEMENT) -> str:
    """``normalize_figure_placement`` for values read back from records."""
    try:
        return normalize_figure_placement(value)
    except ValueError:
        return default


def figure_first_off_reason(config) -> Optional[str]:
    """Why a run with this config does NOT plan its figures first (None
    when it does). The reasons, in the order they are checked:

    - "setting": figure_first is "off"
    - "engine": an external research engine does the research (the plan
      is made inside the built-in research loop)
    - "no_figures": auto_figures is off (the report has no figure stage)
    - "chart_engine": chart_engine is "legacy" (the candidates come from
      the spec engine's data layer)
    - "scale": figure_first is "auto" and the report scale is pro
    """
    from .report_scale import ScaleSettings
    rp = getattr(config, "report", None)
    rc = getattr(config, "research", None)
    setting = figure_first_or_default(getattr(rp, "figure_first", None))
    if setting == "off":
        return "setting"
    if str(getattr(rc, "research_engine", "builtin") or "builtin") != "builtin":
        return "engine"
    if not bool(getattr(rp, "auto_figures", False)):
        return "no_figures"
    if str(getattr(rp, "chart_engine", "spec") or "spec") != "spec":
        return "chart_engine"
    if setting == "auto" and not ScaleSettings.from_config(config).active:
        return "scale"
    return None


def resolve_figure_first(config) -> bool:
    """True when a run with this config plans its figures before writing:
    "on", or "auto" with report scale saving / neutral — and never with
    an external research engine, without the figure stage or with the
    legacy chart engine (see figure_first_off_reason)."""
    return figure_first_off_reason(config) is None


CHART_STYLES = ("classic", "enhanced")
# the chart style used when none is chosen (v1.13.0: classic -> enhanced)
DEFAULT_CHART_STYLE = "enhanced"
# chart caps: per chapter (default) and for the whole report (default and
# allowed maximum; 0 = unlimited)
DEFAULT_CHART_MAX_PER_SECTION = 3
DEFAULT_CHART_MAX_TOTAL = 12
CHART_MAX_TOTAL_LIMIT = 60


def _chart_style(value) -> str:
    """'enhanced' (default; also for an empty value) or 'classic';
    anything else is an error."""
    v = str(value or DEFAULT_CHART_STYLE).strip().lower()
    if v not in CHART_STYLES:
        raise ValueError(f"chart_style must be one of {CHART_STYLES}: {value!r}")
    return v


def _chart_max_total(value) -> int:
    """The report-wide chart cap: an integer 0..CHART_MAX_TOTAL_LIMIT
    (0 = unlimited). None, bool, float and other non-integers are
    errors, never silently rounded or clamped (None would read as 0 =
    unlimited downstream)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("chart_max_total must be an integer between 0 and "
                         f"{CHART_MAX_TOTAL_LIMIT} (got {value!r})")
    if not 0 <= value <= CHART_MAX_TOTAL_LIMIT:
        raise ValueError("chart_max_total must be between 0 and "
                         f"{CHART_MAX_TOTAL_LIMIT} (got {value}; 0 = unlimited)")
    return value


EXTRACTION_MAX_CHUNKS_LIMIT = 8
DEFAULT_EXTRACTION_MAX_CHUNKS = 8


def _local_think(value) -> Optional[bool]:
    """Thinking mode of a local model: None (send nothing), True or False.
    Strings and numbers are errors, never read as a truth value."""
    if value is None or isinstance(value, bool):
        return value
    raise ValueError(f"local_think must be True, False or None (got {value!r})")


# --- 考察 (skill insight) and the image-reading model (VLM) ----------------
# name: (default, low, high, what it is in Japanese)
INSIGHT_BOUNDS = {
    "insight_max_lenses": (6, 0, 6, "考察の視点の数"),
    "insight_max_checks": (5, 0, 8, "考察で確かめる仮説の数"),
    "insight_max_seconds": (600, 60, 3600, "考察の制限時間・秒"),
}
VLM_MODES = ("off", "auto", "on")
DEFAULT_VLM_MODE = "off"
DEFAULT_VLM_MAX_IMAGES = 12
DEFAULT_VLM_TIMEOUT = 180
VLM_MAX_IMAGES_BOUNDS = (1, 50)
VLM_TIMEOUT_BOUNDS = (10, 600)
# a model name as a local server knows it (Ollama tag, HF id, file name);
# the Web UI applies the same rule
# (never a leading "." or "/" and never "..": the name is only sent to the
# model server, and is no path even where another module files it by name)
VLM_MODEL_PATTERN = r"^(?![./])(?!.*\.\.)[A-Za-z0-9._:/@+-]{1,100}$"
_VLM_MODE_LABELS = {"vlm_image_check": "Web 画像の選別", "vlm_chart_read": "グラフの値の読み取り"}


def _flag(name: str, value) -> bool:
    """A switch: True / False (None = False; 0 / 1 accepted)."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if value in (0, 1) and not isinstance(value, float):
        return bool(value)
    raise ValueError(f"{name} は true か false で指定してください（指定値: {value!r}）")


def _bounded_int(name: str, value, default: int, low: int, high: int, what: str) -> int:
    """An integer within [low, high] (None = default; numeric strings and
    whole floats are accepted; bool is refused)."""
    if value is None or value == "":
        return default
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{name}（{what}）は {low}〜{high} の整数で指定してください（指定値: {value!r}）")
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}（{what}）は {low}〜{high} の整数で指定してください（指定値: {value!r}）")
    if not low <= value <= high:
        raise ValueError(f"{name}（{what}）は {low}〜{high} の整数で指定してください（指定値: {value}）")
    return value


def normalize_vlm_mode(value, name: str = "vlm_image_check") -> str:
    """'off' | 'auto' | 'on' (None / '' = 'off'). Raises ValueError."""
    v = str(value).strip().lower() if isinstance(value, str) else (
        DEFAULT_VLM_MODE if value is None else None)
    if v == "":
        v = DEFAULT_VLM_MODE
    if v not in VLM_MODES:
        what = _VLM_MODE_LABELS.get(name, "画像モデルの使い方")
        raise ValueError(f"{name}（{what}）は off・auto・on のどれかで指定してください（指定値: {value!r}）")
    return v


def normalize_vlm_model(value) -> str:
    """The image model's name ('' = no VLM). Raises ValueError for a name
    a local server cannot have (spaces, quotes, path separators other than
    '/', over 100 characters)."""
    import re
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"vlm_model（画像を読むモデル）は文字列で指定してください（指定値: {value!r}）")
    v = value.strip()
    if v and not re.match(VLM_MODEL_PATTERN, v):
        raise ValueError("vlm_model（画像を読むモデル）は英数字と . _ : / @ + - だけで、"
                         "先頭の . / と .. を含まない 100 文字以内で指定してください"
                         f"（指定値: {value!r}）")
    return v


def normalize_vlm_base_url(value) -> Optional[str]:
    """The image model's server URL (None / '' = the local LLM's URL).
    Only http:// and https:// are accepted."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"vlm_base_url（画像モデルのサーバーURL）は文字列で指定してください（指定値: {value!r}）")
    v = value.strip()
    if not v:
        return None
    if not v.lower().startswith(("http://", "https://")):
        raise ValueError("vlm_base_url（画像モデルのサーバーURL）は http:// または https:// で"
                         f"始めてください（指定値: {value!r}）")
    return v


def normalize_vlm_backend(value) -> Optional[str]:
    """None / '' = the local LLM's backend; else one of LocalLLMBackend."""
    if value is None:
        return None
    if isinstance(value, LocalLLMBackend):
        return value.value
    v = str(value).strip().lower()
    if not v:
        return None
    allowed = [b.value for b in LocalLLMBackend]
    if v not in allowed:
        raise ValueError(f"vlm_backend（画像モデルのバックエンド）は {'・'.join(allowed)} の"
                         f"どれかで指定してください（指定値: {value!r}）")
    return v


def _insight_vlm_errors(config) -> List[str]:
    """Problems with the insight / VLM fields of a Config (Config.validate)."""
    errors: List[str] = []
    rc, rp, api = (getattr(config, "research", None), getattr(config, "report", None),
                   getattr(config, "api", None))
    if rc is not None:
        if not isinstance(getattr(rc, "insight", False), bool):
            errors.append(f"insight は true か false で指定してください（指定値: {rc.insight!r}）")
        for name, (_default, low, high, what) in INSIGHT_BOUNDS.items():
            value = getattr(rc, name, _default)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                errors.append(f"{name}（{what}）は {low}〜{high} の整数で指定してください（指定値: {value!r}）")
    if rp is not None:
        for name in ("vlm_image_check", "vlm_chart_read"):
            try:
                normalize_vlm_mode(getattr(rp, name, DEFAULT_VLM_MODE), name)
            except ValueError as e:
                errors.append(str(e))
        value = getattr(rp, "vlm_max_images", DEFAULT_VLM_MAX_IMAGES)
        low, high = VLM_MAX_IMAGES_BOUNDS
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            errors.append(f"vlm_max_images（画像を読ませる最大枚数）は {low}〜{high} の整数で"
                          f"指定してください（指定値: {value!r}）")
    if api is not None:
        for check, value in ((normalize_vlm_model, getattr(api, "vlm_model", "")),
                             (normalize_vlm_base_url, getattr(api, "vlm_base_url", None)),
                             (normalize_vlm_backend, getattr(api, "vlm_backend", None))):
            try:
                check(value)
            except ValueError as e:
                errors.append(str(e))
        value = getattr(api, "vlm_timeout", DEFAULT_VLM_TIMEOUT)
        low, high = VLM_TIMEOUT_BOUNDS
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            errors.append(f"vlm_timeout（画像1枚の待ち時間・秒）は {low}〜{high} の整数で"
                          f"指定してください（指定値: {value!r}）")
    return errors


# bounds of the report-scale settings: (low, high)
REPORT_SCALE_BOUNDS = {
    "scale_body_chars": (1000, 200000),
    "scale_time_budget_minutes": (5, 1440),
    "scale_chars_per_evidence": (50, 2000),
}


def _report_scale_errors(rc) -> List[str]:
    """Problems with the report-scale fields of a ResearchConfig."""
    errors = []
    scale = getattr(rc, "report_scale", "pro")
    try:
        normalize_scale(scale)          # the old names (full / timesaver) pass
    except ValueError:
        errors.append(
            f"report_scale must be 'saving', 'neutral' or 'pro' (got {scale!r})")
    for name, (low, high) in REPORT_SCALE_BOUNDS.items():
        value = getattr(rc, name, None)
        if isinstance(value, bool) or not isinstance(value, int) \
                or not low <= value <= high:
            errors.append(f"{name} must be an integer between {low} and {high} "
                          f"(got {value!r})")
    for name in ("scale_relevance_rate", "scale_compression_rate"):
        value = getattr(rc, name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not 0 < value <= 1:
            errors.append(f"{name} must satisfy 0 < value <= 1 (got {value!r})")
    return errors


def _scale_int(name: str, value, default: int) -> int:
    """An integer report-scale setting within its bounds (None = default;
    numeric strings and whole floats are accepted)."""
    if value is None or value == "":
        return default
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{name} must be an integer (got {value!r})")
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer (got {value!r})")
    low, high = REPORT_SCALE_BOUNDS[name]
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high} (got {value})")
    return value


def _scale_rate(name: str, value, default: float) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number (got {value!r})")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number (got {value!r})")
    if not 0 < value <= 1:
        raise ValueError(f"{name} must satisfy 0 < value <= 1 (got {value})")
    return value


def _positive_int_or_none(name: str, value) -> Optional[int]:
    """A positive integer, or None (= the default). bool, float and other
    non-integers are errors, never silently rounded."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a positive integer (got {value!r})")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer (got {value})")
    return value


def _extraction_max_chunks(value) -> int:
    """Chunks read per page: an integer 1..EXTRACTION_MAX_CHUNKS_LIMIT."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("extraction_max_chunks must be an integer between 1 and "
                         f"{EXTRACTION_MAX_CHUNKS_LIMIT} (got {value!r})")
    if not 1 <= value <= EXTRACTION_MAX_CHUNKS_LIMIT:
        raise ValueError("extraction_max_chunks must be between 1 and "
                         f"{EXTRACTION_MAX_CHUNKS_LIMIT} (got {value})")
    return value


def create_config(
    provider: str = "openai",
    openai_api_key: Optional[str] = None,
    anthropic_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    anthropic_base_url: Optional[str] = None,
    local_base_url: Optional[str] = None,
    local_api_key: Optional[str] = None,
    local_backend: str = "ollama",
    local_timeout: Optional[int] = None,
    local_concurrency: Optional[int] = None,
    local_think: Optional[bool] = None,
    local_num_ctx: Optional[int] = None,
    local_model: Optional[str] = None,
    local_llm_fallback: bool = True,
    llm_retry_attempts: int = 3,
    llm_retry_backoff_seconds: float = 2.0,
    # LLM sampling knobs (GUI "Temperature" / "Max Tokens"); None = default
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    # report rendering toggles (GUI "Images" / "Citations" / "TOC")
    include_images: Optional[bool] = None,
    include_citations: Optional[bool] = None,
    include_toc: Optional[bool] = None,
    model: Optional[str] = None,
    search_method: str = "duckduckgo",
    search_region: str = "wt-wt",
    safe_search: str = "moderate",
    implicit_wait: int = 10,
    driver_path: Optional[str] = None,
    waf_mitigation: bool = True,
    per_domain_delay: float = 1.0,
    parallel_max_workers: int = 8,
    research_section_workers: int = 2,
    research_iterations: int = 3,
    output_format: str = "markdown",
    output_dir: str = "./output",
    additional_documents: Optional[List[str]] = None,
    enable_verification: bool = True,
    verbose: bool = False,
    log_file: Optional[str] = None,
    target_pages: Optional[int] = None,
    target_characters: Optional[int] = None,
    extended_mode: bool = False,
    crawl_max_pages: int = 10,
    crawl_max_depth: int = 2,
    crawl_max_sites: int = 3,
    http_proxy: Optional[str] = None,
    https_proxy: Optional[str] = None,
    proxy_username: Optional[str] = None,
    proxy_password: Optional[str] = None,
    verify_ssl: bool = True,
    # DeepThink parameters
    deep_think: bool = False,
    deep_think_level: float = 0.5,
    deep_think_max_workers: int = 4,
    reasoning_iterations: int = 3,
    consistency_threshold: float = 0.3,
    consistency_mode: str = "warn",
    fidelity_threshold: float = 0.7,
    # Multilingual search parameters
    multilingual: bool = False,
    search_languages: Optional[List[str]] = None,
    search_regions: Optional[List[str]] = None,
    localize_queries: bool = True,
    prefer_local_sources: bool = True,
    results_per_language: int = 10,
    query_translation: str = "llm",
    translate_results: bool = True,
    # Enhanced synthesis
    use_enhanced_synthesis: bool = True,
    # Research content settings
    max_content_length: int = 50000,
    extraction_max_tokens: Optional[int] = None,
    extraction_max_chunks: int = DEFAULT_EXTRACTION_MAX_CHUNKS,
    save_evidence: bool = True,
    evidence_format: str = "json",
    plan_review: bool = True,
    plan_review_timeout: int = 60,
    # Search depth parameters
    max_queries_per_iteration: int = 3,
    max_pages_per_query: int = 3,
    # Content filtering parameters
    content_filter_mode: str = "moderate",
    custom_blocked_domains: Optional[List[str]] = None,
    custom_whitelisted_domains: Optional[List[str]] = None,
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
    # Information source mode (web / local / hybrid / urls / urls_web)
    source_mode: str = "web",
    source_urls: Optional[List[str]] = None,
    url_crawl_depth: int = 0,
    url_max_pages: int = 30,
    preferred_domains: Optional[List[str]] = None,
    # 芋づる式 (imozuru) pre-pass: off by default
    imozuru: bool = False,
    imozuru_max_rounds: int = 3,
    imozuru_max_sources: int = 12,
    imozuru_chunks_per_section: int = 2,
    imozuru_max_seconds: int = 600,
    # 考察 (skill insight): off by default (None = off)
    insight: Optional[bool] = False,
    insight_max_lenses: int = 6,
    insight_max_checks: int = 5,
    insight_max_seconds: int = 600,
    # image-reading model (VLM) on a local server: off by default
    vlm_model: Optional[str] = "",
    vlm_base_url: Optional[str] = None,
    vlm_backend: Optional[str] = None,
    vlm_timeout: Optional[int] = 180,
    vlm_image_check: Optional[str] = "off",
    vlm_chart_read: Optional[str] = "off",
    vlm_max_images: Optional[int] = 12,
    # Evidence importance / gap-fill parameters
    importance_threshold: float = 0.6,
    min_high_importance_sources: int = 2,
    max_gap_fill_rounds: int = 1,
    # Report scale (built-in research engine only)
    report_scale: str = "pro",
    scale_body_chars: Optional[int] = None,
    scale_time_budget_minutes: Optional[int] = None,
    scale_chars_per_evidence: Optional[int] = None,
    scale_relevance_rate: Optional[float] = None,
    scale_compression_rate: Optional[float] = None,
    # Report generator version parameters
    report_generator_version: str = "v1",
    v2_writing_style: str = "business",
    v2_target_audience: str = "business",
    v2_technical_level: int = 3,
    v2_enable_consistency_check: bool = True,
    v2_enable_two_phase: bool = True,
    v2_include_glossary: bool = True,
    v2_enable_polish: bool = True,
    # Chart library parameter
    chart_library: str = "matplotlib",
    # Per-stage LLM overrides
    stage_llm: Optional[Dict[str, Dict[str, Any]]] = None,
    # Live report parameters
    live_report_word: bool = False,
    # Auto figure/table generation parameters
    auto_figures: bool = False,
    figure_max_workers: int = 8,
    length_mode: str = "adaptive",
    preferred_body_chars: Optional[int] = None,
    hard_min_body_chars: Optional[int] = None,
    hard_max_body_chars: Optional[int] = None,
    length_tolerance: float = 0.20,
    exclude_references_from_count: bool = True,
    # None = UNSET: the verification profile preset applies. Only values
    # the caller explicitly passes act as profile overrides.
    max_final_research_rounds: Optional[int] = None,
    max_final_revision_rounds: Optional[int] = None,
    max_no_improvement_rounds: Optional[int] = None,
    min_score_improvement: float = 0.03,
    min_new_independent_sources: int = 1,
    min_claim_support_score: Optional[float] = None,
    required_critical_coverage: Optional[float] = None,
    verification_profile: str = "balanced",
    verification_max_workers: Optional[int] = None,
    verification_batch_size: Optional[int] = None,
    verification_cache_enabled: Optional[bool] = None,
    verification_timeout_seconds: Optional[int] = None,
    verification_minor_claim_sample_rate: Optional[float] = None,
    # Adaptive coverage / audit log / Local LLM role routing
    adaptive_coverage: bool = True,
    cache_reuse: bool = True,
    cache_max_age_hours: int = 72,
    refresh_fetched: bool = False,
    cache_dir: Optional[str] = None,
    requirement_max_search_attempts: int = 2,
    max_stall_rounds: int = 2,
    audit_log_enabled: bool = True,
    local_llm_role: str = "off",
    # Research engine (builtin / gpt-researcher / open-deep-research / mock-*)
    research_engine: str = "builtin",
    engine_python: Optional[Dict[str, str]] = None,
    engine_embedding_model: Optional[str] = None,
    engine_options: Optional[Dict[str, Any]] = None,
    engine_max_time_seconds: int = 1800,
    searx_url: Optional[str] = None,
    auto_figures_include_images: bool = True,
    auto_figures_include_tables: bool = True,
    auto_figures_include_charts: bool = True,
    auto_figures_max_images: Optional[int] = None,
    # Numerical data extraction parameters
    numerical_extraction: bool = True,
    numerical_llm_extraction: bool = True,
    numerical_min_confidence: float = 0.5,
    # Unit conversion parameters
    enable_unit_conversion: bool = True,
    enable_pint: bool = True,
    # Derived metrics parameters
    derived_metrics: bool = True,
    derived_fill_missing: bool = False,
    derived_market_shares: bool = False,
    numerical_extract_from_sections: bool = False,
    # Intelligent chart analysis parameters
    intelligent_charts: bool = True,
    chart_insights: bool = True,
    chart_max_per_section: int = DEFAULT_CHART_MAX_PER_SECTION,
    chart_max_total: Optional[int] = DEFAULT_CHART_MAX_TOTAL,
    chart_engine: str = "spec",
    chart_primary_domains: Optional[List[str]] = None,
    chart_style: str = DEFAULT_CHART_STYLE,
    chart_new_forms: bool = True,
    # Figure first: auto | on | off; where numbered figures go
    figure_first: Optional[str] = DEFAULT_FIGURE_FIRST,
    figure_placement: Optional[str] = DEFAULT_FIGURE_PLACEMENT,
    # Format strictness
    strict_format: bool = False,
    # Fermi estimation parameters
    fermi_estimation: bool = False,
    fermi_target_metrics: Optional[List[str]] = None,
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
    **kwargs
) -> Config:
    """
    Factory function to create a Config object with common settings.

    Args:
        provider: LLM provider ('openai' or 'anthropic')
        openai_api_key: OpenAI API key (optional, uses env var if not provided)
        anthropic_api_key: Anthropic API key (optional, uses env var if not provided)
        openai_base_url: Custom OpenAI API endpoint (optional; falls back to
            OPENAI_BASE_URL env var, then the official endpoint). Use for
            corporate gateways / OpenAI-compatible APIs
        anthropic_base_url: Custom Anthropic API endpoint (optional; falls back
            to ANTHROPIC_BASE_URL env var, then the official endpoint)
        local_base_url: Local LLM server URL for provider='local' (optional;
            falls back to LOCAL_LLM_BASE_URL env var, then the backend default,
            e.g. http://localhost:11434 for Ollama)
        local_api_key: Auth token for the local LLM server (optional; falls
            back to the LOCAL_LLM_API_KEY env var). Most local servers need
            no key; corporate LLM gateways often do
        local_backend: Local LLM backend type ('ollama', 'vllm', or
            'openai_compatible')
        local_think: Thinking mode of the local model — None (default:
            nothing is sent), True or False. Ollama receives a top-level
            "think"; an OpenAI-compatible server receives
            chat_template_kwargs={"enable_thinking": ...}. A <think> block
            left in a reply is removed before it is used
        local_num_ctx: Context window for an Ollama model (options.num_ctx),
            a positive integer; None (default) = the server default.
            Not sent to OpenAI-compatible servers
        model: Model name to use (optional, uses default for provider)
        search_method: Web search method ('duckduckgo' or 'selenium')
        browser: Selenium browser via kwargs ('chrome', 'edge', or 'firefox';
            used by selenium search and the ai_crawl_selenium crawl mode)
        search_region: DuckDuckGo search region (e.g., 'wt-wt' worldwide, 'jp-jp' Japan)
        safe_search: DuckDuckGo safe search level ('off', 'moderate', 'strict')
        implicit_wait: Selenium implicit wait time in seconds
        driver_path: Path to a local WebDriver executable (chromedriver /
            msedgedriver / geckodriver). Required in offline or
            proxy-restricted environments where webdriver-manager cannot
            download drivers. Falls back to SELENIUM_DRIVER_PATH env var
        waf_mitigation: Enable WAF/anti-bot mitigations for the requests-based
            page fetch (browser-like headers, reused session, backoff retry on
            429/5xx honouring Retry-After, per-domain delay, soft-block
            detection with one re-fetch). Default True
        per_domain_delay: Base seconds between fetches to the same domain
            (jittered ±50%) to avoid WAF rate-limit triggers; 0 disables it
        parallel_max_workers: Application-wide limit on simultaneous LLM /
            network operations per research run (default 8, allowed 1..16,
            hard cap 16). Stage caps stay as ceilings; invalid values
            (bool, float, 0, negative, >16, non-numeric) raise ValueError
        research_section_workers: Sections researched concurrently in
            the research loop (default 2, allowed 1..8; 1 = sequential).
            Bounded by parallel_max_workers; AI-crawl modes and serial
            search clients stay sequential
        research_iterations: Number of research iterations
        output_format: Report format ('docx', 'pdf', or 'markdown')
        output_dir: Output directory path
        additional_documents: List of additional document paths
        enable_verification: Enable hallucination verification
        verbose: Enable verbose logging
        log_file: Path to log file (optional, logs to file if specified)
        target_pages: Target page count for output (approximate)
        target_characters: Target character count for output
        extended_mode: Enable extended mode (deep site crawling)
        crawl_max_pages: Max pages to crawl per site in extended mode
        crawl_max_depth: Max link depth from seed URL in extended mode
        crawl_max_sites: Max sites to crawl per search in extended mode
        http_proxy: HTTP proxy URL (e.g., "http://proxy.example.com:8080")
        https_proxy: HTTPS proxy URL
        proxy_username: Proxy authentication username
        proxy_password: Proxy authentication password
        verify_ssl: Verify SSL certificates (set False for self-signed certs)
        deep_think: Enable DeepThink reasoning enhancement
        deep_think_level: Reasoning depth level (0.0-1.0, 0=conservative, 1=exploratory)
        deep_think_max_workers: Sections processed concurrently by
            DeepThink (default 4; each section runs its own processor so
            LLM calls overlap instead of running strictly one by one)
        reasoning_iterations: Number of reasoning iterations for DeepThink
        consistency_threshold: Threshold for consistency check (0.0-1.0)
        consistency_mode: How to handle consistency issues ('warn', 'revise', 'strict')
        fidelity_threshold: Minimum source fidelity score (0.0-1.0)
        multilingual: Enable multilingual search mode
        search_languages: List of language codes to search (e.g., ['ja', 'en', 'zh'])
        search_regions: REGION-FIRST locale search: list of region codes
            (REGION_LOCALE_MAP keys, e.g. ['de', 'th', 'us']). Each region
            searches with its DuckDuckGo locale, localized queries and a
            local-source (country TLD) boost. Setting this enables the
            multilingual machinery even when `multilingual` is False and
            takes precedence over search_languages
        localize_queries: In region mode, generate LOCALIZED queries
            (local terminology, institution names, local program names)
            instead of plain translations (default True)
        prefer_local_sources: Boost results on the region's country TLD
            so genuinely local sources rank higher (default True)
        results_per_language: Number of results per language
        query_translation: Query translation method ('llm' or 'none')
        translate_results: Whether to translate results to output language
        use_enhanced_synthesis: Use multi-pass content generation for better quality
        max_content_length: Maximum content length for extraction truncation (default: 50000)
        extraction_max_tokens: Output cap (max_tokens) of each page-chunk
            extraction call, a positive integer; None (default) = the
            client's default
        extraction_max_chunks: Most chunks one page is extracted from
            (1-8, default 8); the chunks most relevant to the section are
            kept
        save_evidence: Whether to save evidence exports (default: True)
        evidence_format: Evidence export format: 'json', 'csv', or 'both' (default: 'json')
        plan_review: Pause after the research plan (title / ToC / queries) is
            generated so the user can inspect or revise it before research
            starts. Console runs prompt on stdin; the Web UI shows a review
            panel. Auto-continues after plan_review_timeout with no response.
            Non-interactive console sessions skip the pause entirely
        plan_review_timeout: Seconds to wait for plan review input before
            starting research automatically (default: 60)
        max_queries_per_iteration: Max queries to execute per research iteration (default: 3)
        max_pages_per_query: Max pages to process per search query (default: 3)
        content_filter_mode: Content filter strictness ('strict', 'moderate', 'minimal', 'none')
        custom_blocked_domains: List of domains to block in addition to defaults
        custom_whitelisted_domains: List of domains to always allow
        crawl_mode: Crawl mode ('standard', 'fast_batch', 'fast_parallel',
            'aicrawl', 'ai_crawl_selenium')
        fast_crawl_workers: Max parallel workers for fast crawl mode
        fast_crawl_batch_size: Pages per batch in batch evaluation mode
        ai_crawl_max_total_pages: aicrawl mode - max pages fetched per section
        ai_crawl_max_depth: aicrawl mode - max link depth from search-result seeds
        ai_crawl_site_depth: aicrawl mode - max layers followed within one site
        ai_crawl_max_llm_calls: aicrawl mode - LLM decision call budget per section
        ai_crawl_max_pages_per_domain: aicrawl mode - max pages fetched per domain
        ai_crawl_politeness_delay: aicrawl mode - min seconds between same-domain fetches
        source_mode: Information sources to use: 'web' (web only, default),
            'local' (local documents only; requires additional_documents),
            'hybrid' (local documents + web)
        imozuru: Run the 芋づる式 (imozuru) pre-pass after the plan: follow
            original texts from lead to lead, save them under
            output_dir/imozuru_<session_id>/ and hand them to the sections
            as evidence (default False = nothing of it runs). Only with the
            built-in researcher and a source mode that searches the Web
            ('web', 'hybrid', 'urls_web'); otherwise it is skipped with a
            warning
        imozuru_max_rounds: imozuru - chaining rounds (default 3, 1-4)
        imozuru_max_sources: imozuru - most originals fetched and saved
            (default 12, 1-30)
        imozuru_chunks_per_section: imozuru - chunks of the saved originals
            handed to each section (default 2, 1-6)
        imozuru_max_seconds: imozuru - wall-clock budget in seconds
            (default 600, 30-3600)
        insight: Add the 考察 chapter (skill insight): the program checks
            and computes over the collected numbers, LLM lenses propose
            hypotheses from other fields and the top ones are checked by
            one search each (default False = nothing of it runs). Built-in
            research engine only. Not the same as chart_insights
        insight_max_lenses: insight - lens calls (default 6, 0-6; 0 = the
            calculation layer only)
        insight_max_checks: insight - hypotheses checked, i.e. searches and
            judge calls (default 5, 0-8; 0 = no lens calls either)
        insight_max_seconds: insight - wall clock of the stage in seconds
            (default 600, 60-3600)
        vlm_model: Image-reading model (VLM) on the LOCAL server ('' = no
            VLM, the default). Only used where vlm_image_check /
            vlm_chart_read say so
        vlm_base_url: The VLM's server (None = local_base_url); http/https
        vlm_backend: The VLM's backend (None = local_backend)
        vlm_timeout: Seconds per image request (default 180, 10-600)
        vlm_image_check: Web-image veto by the VLM: 'off' (default) |
            'auto' (only with a passing benchmark profile) | 'on'
        vlm_chart_read: Chart reading into 付録E (estimates, never facts):
            'off' (default) | 'auto' | 'on'
        vlm_max_images: VLM requests per run, both uses together
            (default 12, 1-50)
        importance_threshold: min importance score (0-1) to count a source as
            high-importance for the research purpose
        min_high_importance_sources: sections with fewer high-importance sources
            trigger gap-fill re-search
        max_gap_fill_rounds: max gap-fill re-search rounds per section
        report_scale: 'pro' (default: the classic run) | 'neutral' (body
            budgeted at scale_body_chars, flat 5-6 section plan, evidence
            quota per section, no padding) | 'saving' (neutral plus the
            time budget). Built-in research engine only; ignored with an
            external engine. The old names 'full' / 'timesaver' are
            accepted and mean 'pro' / 'saving'
        scale_body_chars: body budget of neutral / saving
            (default 30000, 1000-200000)
        scale_time_budget_minutes: time budget of saving, measured from
            the run start and checked between steps (default 40, 5-1440)
        scale_chars_per_evidence / scale_relevance_rate /
            scale_compression_rate: the evidence model of the quota
            (defaults 200 / 0.7 / 0.8)
        report_generator_version: Report generator version ('v1' or 'v2')
        v2_writing_style: V2 writing style ('formal', 'business', 'technical', 'executive', 'casual')
        v2_target_audience: V2 target audience ('expert', 'business', 'engineer', 'general', 'student')
        v2_technical_level: V2 technical level (1-5, 1=basic, 5=advanced)
        v2_enable_consistency_check: Enable V2 consistency checking
        v2_enable_two_phase: Enable V2 two-phase generation (draft + refinement)
        v2_include_glossary: Include glossary section in V2 reports
        v2_enable_polish: Enable final naturalness polish pass over all V2 chapters
        chart_library: Chart rendering library ('matplotlib' or 'seaborn';
            falls back to matplotlib when seaborn is not installed)
        stage_llm: Per-stage LLM overrides. Keys: 'planning' (research plan /
            queries), 'crawling' (crawl decisions), 'evaluation' (importance /
            quality / consistency scoring), 'writing' (prose generation).
            Values: {'provider': ..., 'model': ..., 'api_key': optional}.
            Stages without an override use the default provider/model.
            Example: {"planning": {"provider": "openai", "model": "gpt-5-mini"},
                      "writing": {"provider": "anthropic",
                                  "model": "claude-3-5-sonnet-20241022"}}
        live_report_word: Progressively write the report into a visible
            Microsoft Word window while research runs (Windows + Word +
            pywin32 required; disabled gracefully elsewhere). Drafts are
            watermarked and replaced by the verified final body
        auto_figures: Auto-generate figures/tables during run_research
        length_mode: 'adaptive' (length as an information-driven range,
            default) or 'fixed' (legacy fixed-quota behavior)
        preferred_body_chars: soft target for total body characters (never a
            hard gate); None = no fixed quota
        hard_min_body_chars / hard_max_body_chars: absolute limits, enforced
            only when explicitly set by the user (None = unconstrained)
        length_tolerance: +/- band around recommended lengths (default 0.20)
        exclude_references_from_count: count body chars without markdown
            syntax, TOC and reference sections (default True)
        max_final_research_rounds: additional research rounds in the final
            verification loop (default 2)
        max_final_revision_rounds: rewrite/compress rounds in the final loop
        max_no_improvement_rounds: stop after this many stagnant rounds
        min_score_improvement: minimum claim-support-score gain to count as
            improvement (default 0.03)
        min_new_independent_sources: research must add at least this many new
            independent sources to count as progress
        min_claim_support_score: acceptance threshold for the weighted claim
            support score (default 0.85)
        required_critical_coverage: required coverage of critical questions
            for acceptance (default 1.0)
        verification_profile: 'fast' | 'balanced' (default) | 'strict' |
            'custom' — how thoroughly the final verification runs. fast:
            no research/revision rounds, minor claims sampled (critical/
            important always verified). balanced: 1/1 rounds, all claims.
            strict: legacy-equivalent 2/2 rounds, thresholds never
            relaxed. custom: explicit knobs, validated with hard bounds
        verification_max_workers: parallel workers inside verification
            (also bounded by parallel_max_workers and the run limiter)
        verification_batch_size: claims judged per LLM request (1-32)
        verification_cache_enabled: same-run cache for unchanged
            sections/claims/coverage windows (default True)
        verification_timeout_seconds: overall verification timeout
            (0 = none); on expiry the run exits at a safe boundary
        verification_minor_claim_sample_rate: fraction of MINOR claims
            verified (critical/important are always verified)
        figure_max_workers: Parallel workers for the figure stage
            (per-section image/table extraction, numerical extraction,
            LLM chart judging). Default 8
        auto_figures_include_images: Include images from web sources in auto figures
        auto_figures_include_tables: Include extracted tables in auto figures
        auto_figures_include_charts: Include generated charts in auto figures
        auto_figures_max_images: Maximum images per section in auto figures
        numerical_extraction: Extract numerical data during research for intelligent charts
        numerical_llm_extraction: Use LLM for numerical extraction (vs pattern-only)
        numerical_min_confidence: Minimum confidence threshold for numerical data points
        enable_unit_conversion: Enable SI prefix normalization and unit conversion tables
        enable_pint: Enable pint library for dimensional analysis (requires: pip install pint)
        derived_metrics: Calculate derived metrics (CAGR, growth rates, etc.)
        derived_fill_missing: Fill missing data points via interpolation
        intelligent_charts: Use ChartAnalyzer for smart chart recommendations
        chart_insights: Generate insights and messages for charts
        chart_max_per_section: Maximum charts per chapter (default 3)
        chart_max_total: Maximum spec charts in the whole report (default
            12, allowed 0..60, 0 = unlimited; None = the default). Values
            outside the range, bool and float raise ValueError
        chart_style: How spec charts are made: "enhanced" (default since
            v1.13.0: source-checked values on the chart, data-derived
            judgment / caption, print-size PNGs with layout QA) or
            "classic" (the v1.5 look)
        chart_new_forms: Let the enhanced style draw its new chart forms
            (donut, slope, ridge, line_period) where the data fits them
            (default True; False = the five forms only; no effect on
            "classic")
        figure_first: Plan the figures before the chapters are written:
            "auto" (default: on for report_scale saving / neutral, off for
            pro) | "on" | "off". Off whatever the value when figures are
            not generated, with chart_engine "legacy" and with an external
            research engine. Any other value raises ValueError
        figure_placement: Where numbered figures go: "inline" (default) |
            "page_top" (PDF: top of the page; Word: before the paragraph
            that names the figure). Any other value raises ValueError
        **kwargs: Additional keyword arguments

    Returns:
        Configured Config object
    """
    if stage_llm:
        from .api.stage_router import LLM_STAGES
        unknown_stages = set(stage_llm) - set(LLM_STAGES)
        if unknown_stages:
            raise ValueError(
                f"Unknown LLM stages: {sorted(unknown_stages)}. "
                f"Valid stages: {list(LLM_STAGES)}"
            )

    # --- research engine: validated here so a bad selection fails before
    # anything (clients, caches) is built; the engine's availability is
    # checked again when the run starts (its environment may change)
    from .engines import known_engine_ids
    research_engine = str(research_engine or "builtin").strip() or "builtin"
    if research_engine not in known_engine_ids(include_mocks=True):
        raise ValueError(
            f"Unknown research_engine: {research_engine!r}. "
            f"Valid engines: {known_engine_ids(include_mocks=False)} (and mock-*)")
    if engine_python is not None and not isinstance(engine_python, dict):
        raise ValueError("engine_python must be a {engine_id: python_path} mapping")
    if engine_options is not None and not isinstance(engine_options, dict):
        raise ValueError("engine_options must be a mapping")
    try:
        engine_max_time_seconds = int(engine_max_time_seconds)
    except (TypeError, ValueError):
        raise ValueError("engine_max_time_seconds must be an integer "
                         f"(got {engine_max_time_seconds!r})")
    if not 60 <= engine_max_time_seconds <= 86400:
        raise ValueError("engine_max_time_seconds must be between 60 and 86400 "
                         f"(got {engine_max_time_seconds})")
    if research_engine != "builtin" and str(source_mode) not in ("web", "urls", "urls_web"):
        raise ValueError(
            f"research_engine={research_engine!r} supports source_mode 'web', 'urls' or "
            f"'urls_web' only (got {source_mode!r}); external engines do not read local files")
    # --- named URLs (source_mode urls / urls_web) ---
    from .research.url_sources import normalize_domains, normalize_urls
    source_urls = normalize_urls(source_urls)
    preferred_domains = normalize_domains(preferred_domains)
    if str(source_mode) in ("urls", "urls_web") and not source_urls:
        raise ValueError(
            f"source_mode={source_mode!r} requires source_urls (at least one http(s) URL)")
    try:
        url_crawl_depth = 0 if url_crawl_depth is None else int(url_crawl_depth)
        url_max_pages = 30 if url_max_pages is None else int(url_max_pages)
    except (TypeError, ValueError):
        raise ValueError("url_crawl_depth and url_max_pages must be integers")
    if url_crawl_depth not in (0, 1):
        raise ValueError(f"url_crawl_depth must be 0 or 1 (got {url_crawl_depth})")
    if not 1 <= url_max_pages <= 100:
        raise ValueError(f"url_max_pages must be between 1 and 100 (got {url_max_pages})")
    # --- 芋づる式 (imozuru): the bounds are validated even when the option
    # is off, so a saved setting cannot become invalid by switching it on
    if not isinstance(imozuru, bool):
        if imozuru is None:
            imozuru = False
        elif imozuru in (0, 1):
            imozuru = bool(imozuru)
        else:
            raise ValueError(f"imozuru must be a boolean (got {imozuru!r})")
    # --- report scale: validated whatever the scale, like the imozuru bounds
    # (the old names "full" / "timesaver" are accepted and stored as
    # "pro" / "saving")
    try:
        report_scale = normalize_scale(report_scale)
    except ValueError:
        raise ValueError(
            f"report_scale must be 'saving', 'neutral' or 'pro' (got {report_scale!r})")
    _scale_values = {
        "scale_body_chars": _scale_int("scale_body_chars", scale_body_chars, 30000),
        "scale_time_budget_minutes": _scale_int(
            "scale_time_budget_minutes", scale_time_budget_minutes, 40),
        "scale_chars_per_evidence": _scale_int(
            "scale_chars_per_evidence", scale_chars_per_evidence, 200),
        "scale_relevance_rate": _scale_rate(
            "scale_relevance_rate", scale_relevance_rate, 0.7),
        "scale_compression_rate": _scale_rate(
            "scale_compression_rate", scale_compression_rate, 0.8),
    }
    _imozuru_bounds = {
        "imozuru_max_rounds": (imozuru_max_rounds, 3, 1, 4),
        "imozuru_max_sources": (imozuru_max_sources, 12, 1, 30),
        "imozuru_chunks_per_section": (imozuru_chunks_per_section, 2, 1, 6),
        "imozuru_max_seconds": (imozuru_max_seconds, 600, 30, 3600),
    }
    _imozuru_values: Dict[str, int] = {}
    for _name, (_value, _default, _low, _high) in _imozuru_bounds.items():
        if _value is None:
            _value = _default
        if isinstance(_value, bool) or (isinstance(_value, float) and not _value.is_integer()):
            raise ValueError(f"{_name} must be an integer (got {_value!r})")
        try:
            _value = int(_value)
        except (TypeError, ValueError):
            raise ValueError(f"{_name} must be an integer (got {_value!r})")
        if not _low <= _value <= _high:
            raise ValueError(
                f"{_name} must be between {_low} and {_high} (got {_value})")
        _imozuru_values[_name] = _value
    # --- 考察 (skill insight) / VLM: validated even when off, like imozuru
    insight = _flag("insight", insight)
    _insight_values: Dict[str, int] = {}
    for _name, _value in (("insight_max_lenses", insight_max_lenses),
                          ("insight_max_checks", insight_max_checks),
                          ("insight_max_seconds", insight_max_seconds)):
        _default, _low, _high, _what = INSIGHT_BOUNDS[_name]
        _insight_values[_name] = _bounded_int(_name, _value, _default, _low, _high, _what)
    vlm_model = normalize_vlm_model(vlm_model)
    vlm_base_url = normalize_vlm_base_url(vlm_base_url)
    vlm_backend = normalize_vlm_backend(vlm_backend)
    vlm_timeout = _bounded_int("vlm_timeout", vlm_timeout, DEFAULT_VLM_TIMEOUT,
                               *VLM_TIMEOUT_BOUNDS, "画像1枚の待ち時間・秒")
    vlm_image_check = normalize_vlm_mode(vlm_image_check, "vlm_image_check")
    vlm_chart_read = normalize_vlm_mode(vlm_chart_read, "vlm_chart_read")
    vlm_max_images = _bounded_int("vlm_max_images", vlm_max_images, DEFAULT_VLM_MAX_IMAGES,
                                  *VLM_MAX_IMAGES_BOUNDS, "画像を読ませる最大枚数")

    api_config = APIConfig(
        provider=LLMProvider(provider),
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key,
        openai_base_url=openai_base_url,
        anthropic_base_url=anthropic_base_url,
        local_base_url=local_base_url,
        local_api_key=local_api_key,
        local_backend=LocalLLMBackend(local_backend),
        local_timeout=local_timeout,
        local_concurrency=local_concurrency,
        local_think=_local_think(local_think),
        local_num_ctx=_positive_int_or_none("local_num_ctx", local_num_ctx),
        vlm_model=vlm_model,
        vlm_base_url=vlm_base_url,
        vlm_backend=vlm_backend,
        vlm_timeout=vlm_timeout,
        llm_retry_attempts=llm_retry_attempts,          # validated below
        llm_retry_backoff_seconds=llm_retry_backoff_seconds,
        **({"temperature": float(temperature)} if temperature is not None else {}),
        **({"max_tokens": int(max_tokens)} if max_tokens is not None else {}),
        stage_overrides=dict(stage_llm) if stage_llm else {},
    )

    # model name on the local server for delegated roles / local stage
    # overrides; for provider='local' the main ``model`` below still wins
    if local_model:
        api_config.local_model = local_model
        api_config.local_model_explicit = True

    if model:
        if provider == "openai":
            api_config.openai_model = model
        elif provider == "local":
            api_config.local_model = model
            api_config.local_model_explicit = True
        else:
            api_config.anthropic_model = model

    search_config = SearchConfig(
        method=SearchMethod(search_method),
        headless=kwargs.get("headless", True),
        max_results=kwargs.get("max_results", 10),
        browser=kwargs.get("browser", "chrome"),
        region=search_region,
        safe_search=safe_search,
        implicit_wait=implicit_wait,
        driver_path=driver_path,
        waf_mitigation=waf_mitigation,
        per_domain_delay=per_domain_delay,
    )

    # Strict validation: bool/float/0/negative/>16/non-numeric are
    # rejected with a clear error — NEVER silently clamped.
    from .utils.concurrency import validate_parallel_max_workers
    parallel_max_workers = validate_parallel_max_workers(parallel_max_workers)
    if isinstance(research_section_workers, bool) or \
            not isinstance(research_section_workers, int) or \
            not 1 <= research_section_workers <= 8:
        raise ValueError("research_section_workers must be an integer "
                         f"between 1 and 8 (got {research_section_workers!r})")
    if isinstance(llm_retry_attempts, bool) or \
            not isinstance(llm_retry_attempts, int) or \
            not 0 <= llm_retry_attempts <= 10:
        raise ValueError("llm_retry_attempts must be an integer between 0 and 10 "
                         f"(got {llm_retry_attempts!r})")
    if isinstance(llm_retry_backoff_seconds, bool) or \
            not isinstance(llm_retry_backoff_seconds, (int, float)) or \
            not 0.0 <= float(llm_retry_backoff_seconds) < float("inf"):
        raise ValueError("llm_retry_backoff_seconds must be a non-negative number "
                         f"(got {llm_retry_backoff_seconds!r})")
    api_config.llm_retry_backoff_seconds = float(llm_retry_backoff_seconds)

    research_config = ResearchConfig(
        parallel_max_workers=parallel_max_workers,
        research_section_workers=research_section_workers,
        min_iterations=research_iterations,
        max_iterations=kwargs.get("max_iterations", research_iterations + 5),
        max_queries_per_iteration=max_queries_per_iteration,
        max_pages_per_query=max_pages_per_query,
        max_content_length=max_content_length,
        extraction_max_tokens=_positive_int_or_none(
            "extraction_max_tokens", extraction_max_tokens),
        extraction_max_chunks=_extraction_max_chunks(
            DEFAULT_EXTRACTION_MAX_CHUNKS if extraction_max_chunks is None
            else extraction_max_chunks),
        language=kwargs.get("language", "ja"),
        save_evidence=save_evidence,
        evidence_format=evidence_format,
        plan_review=plan_review,
        plan_review_timeout=plan_review_timeout,
        max_final_research_rounds=max_final_research_rounds,
        max_final_revision_rounds=max_final_revision_rounds,
        max_no_improvement_rounds=max_no_improvement_rounds,
        min_score_improvement=min_score_improvement,
        min_new_independent_sources=min_new_independent_sources,
        min_claim_support_score=min_claim_support_score,
        required_critical_coverage=required_critical_coverage,
        verification_profile=verification_profile,
        verification_max_workers=verification_max_workers,
        verification_batch_size=verification_batch_size,
        verification_cache_enabled=verification_cache_enabled,
        verification_timeout_seconds=verification_timeout_seconds,
        verification_minor_claim_sample_rate=verification_minor_claim_sample_rate,
        extended_mode=extended_mode,
        crawl_max_pages=crawl_max_pages,
        crawl_max_depth=crawl_max_depth,
        crawl_max_sites=crawl_max_sites,
        use_enhanced_synthesis=use_enhanced_synthesis,
        content_filter_mode=ContentFilterMode(content_filter_mode),
        custom_blocked_domains=custom_blocked_domains if custom_blocked_domains else [],
        custom_whitelisted_domains=custom_whitelisted_domains if custom_whitelisted_domains else [],
        crawl_mode=CrawlMode(crawl_mode),
        fast_crawl_workers=fast_crawl_workers,
        fast_crawl_batch_size=fast_crawl_batch_size,
        ai_crawl_max_total_pages=ai_crawl_max_total_pages,
        ai_crawl_max_depth=ai_crawl_max_depth,
        ai_crawl_site_depth=ai_crawl_site_depth,
        ai_crawl_max_llm_calls=ai_crawl_max_llm_calls,
        ai_crawl_max_pages_per_domain=ai_crawl_max_pages_per_domain,
        ai_crawl_politeness_delay=ai_crawl_politeness_delay,
        source_mode=ResearchSourceMode(source_mode),
        source_urls=list(source_urls),
        url_crawl_depth=url_crawl_depth,
        url_max_pages=url_max_pages,
        preferred_domains=list(preferred_domains),
        imozuru=imozuru,
        **_imozuru_values,
        insight=insight,
        **_insight_values,
        importance_threshold=importance_threshold,
        min_high_importance_sources=min_high_importance_sources,
        max_gap_fill_rounds=max_gap_fill_rounds,
        report_scale=report_scale,
        **_scale_values,
        adaptive_coverage=adaptive_coverage,
        cache_reuse=cache_reuse,
        cache_max_age_hours=cache_max_age_hours,
        refresh_fetched=refresh_fetched,
        cache_dir=cache_dir,
        requirement_max_search_attempts=requirement_max_search_attempts,
        max_stall_rounds=max_stall_rounds,
        audit_log_enabled=audit_log_enabled,
        local_llm_role=local_llm_role,
        local_llm_fallback=bool(local_llm_fallback),
        research_engine=research_engine,
        engine_python={str(k): str(v) for k, v in (engine_python or {}).items() if v},
        engine_embedding_model=(engine_embedding_model or None),
        engine_options=dict(engine_options or {}),
        engine_max_time_seconds=engine_max_time_seconds,
        searx_url=(str(searx_url).strip() or None) if searx_url else None,
    )

    report_config = ReportConfig(
        format=ReportFormat(output_format),
        strict_format=strict_format,
        output_dir=Path(output_dir),
        target_pages=target_pages,
        target_characters=target_characters,
        generator_version=ReportGeneratorVersion(report_generator_version),
        v2_writing_style=v2_writing_style,
        v2_target_audience=v2_target_audience,
        v2_technical_level=v2_technical_level,
        v2_enable_consistency_check=v2_enable_consistency_check,
        v2_enable_two_phase=v2_enable_two_phase,
        v2_include_glossary=v2_include_glossary,
        v2_enable_polish=v2_enable_polish,
        chart_library=chart_library,
        live_report_word=live_report_word,
        auto_figures=auto_figures,
        figure_max_workers=figure_max_workers,
        vlm_image_check=vlm_image_check,
        vlm_chart_read=vlm_chart_read,
        vlm_max_images=vlm_max_images,
        length_mode=length_mode,
        preferred_body_chars=preferred_body_chars,
        hard_min_body_chars=hard_min_body_chars,
        hard_max_body_chars=hard_max_body_chars,
        length_tolerance=length_tolerance,
        exclude_references_from_count=exclude_references_from_count,
        **({"include_images": bool(include_images)} if include_images is not None else {}),
        **({"include_citations": bool(include_citations)} if include_citations is not None else {}),
        **({"include_toc": bool(include_toc)} if include_toc is not None else {}),
        auto_figures_include_images=auto_figures_include_images,
        auto_figures_include_tables=auto_figures_include_tables,
        auto_figures_include_charts=auto_figures_include_charts,
        auto_figures_max_images=auto_figures_max_images,
        numerical_extraction=numerical_extraction,
        numerical_llm_extraction=numerical_llm_extraction,
        numerical_min_confidence=numerical_min_confidence,
        enable_unit_conversion=enable_unit_conversion,
        enable_pint=enable_pint,
        derived_metrics=derived_metrics,
        derived_fill_missing=derived_fill_missing,
        derived_market_shares=derived_market_shares,
        numerical_extract_from_sections=numerical_extract_from_sections,
        intelligent_charts=intelligent_charts,
        chart_insights=chart_insights,
        chart_max_per_section=chart_max_per_section,
        chart_max_total=_chart_max_total(
            DEFAULT_CHART_MAX_TOTAL if chart_max_total is None else chart_max_total),
        chart_engine=chart_engine,
        chart_primary_domains=list(chart_primary_domains or []),
        chart_style=_chart_style(chart_style),
        chart_new_forms=bool(chart_new_forms),
        figure_first=normalize_figure_first(figure_first),
        figure_placement=normalize_figure_placement(figure_placement),
    )

    proxy_config = ProxyConfig(
        http_proxy=http_proxy,
        https_proxy=https_proxy,
        proxy_username=proxy_username,
        proxy_password=proxy_password,
        verify_ssl=verify_ssl,
    )

    deep_think_config = DeepThinkConfig(
        enabled=deep_think,
        level=deep_think_level,
        max_workers=max(1, deep_think_max_workers),
        reasoning_iterations=reasoning_iterations,
        consistency_threshold=consistency_threshold,
        consistency_mode=consistency_mode,
        fidelity_threshold=fidelity_threshold,
        _expansion_tolerance=kwargs.get("_expansion_tolerance", 0.2),
        _deviation_weights=kwargs.get("_deviation_weights", (0.4, 0.4, 0.2)),
    )

    multilingual_config = MultilingualSearchConfig(
        # region-first locale search implies multilingual machinery even
        # when the plain multilingual toggle is off
        enabled=multilingual or bool(search_regions),
        search_languages=search_languages if search_languages else ["ja", "en"],
        search_regions=[r.lower() for r in (search_regions or [])],
        localize_queries=localize_queries,
        prefer_local_sources=prefer_local_sources,
        results_per_language=results_per_language,
        query_translation=query_translation,
        translate_results=translate_results,
        dedup_threshold=kwargs.get("dedup_threshold", 0.85),
        max_concurrent_searches=kwargs.get("max_concurrent_searches", 3),
        include_language_stats=kwargs.get("include_language_stats", True),
    )

    docs = []
    if additional_documents:
        docs = [Path(doc) for doc in additional_documents]

    # Validate kwargs: warn about unrecognized keys to catch typos
    _KNOWN_KWARGS = {
        "headless", "max_results", "max_iterations", "language", "browser",
        "_expansion_tolerance", "_deviation_weights",
        "dedup_threshold", "max_concurrent_searches", "include_language_stats",
    }
    _unknown_kwargs = set(kwargs.keys()) - _KNOWN_KWARGS
    if _unknown_kwargs:
        import warnings
        warnings.warn(
            f"create_config() received unrecognized keyword arguments: "
            f"{sorted(_unknown_kwargs)}. These will be ignored. "
            f"Check for typos or use explicit parameters instead.",
            stacklevel=2,
        )

    fermi_config = FermiEstimationConfig(
        enabled=fermi_estimation,
        target_metrics=fermi_target_metrics or [],
        auto_detect_targets=fermi_auto_detect,
        max_tree_depth=fermi_max_tree_depth,
        max_leaf_nodes=fermi_max_leaf_nodes,
        monte_carlo_iterations=fermi_monte_carlo,
        validate_with_llm=fermi_validate,
        include_sensitivity=fermi_include_sensitivity,
        enable_sub_decomposition=fermi_enable_sub_decomposition,
        sub_decomposition_max_iterations=fermi_sub_decomposition_max_iterations,
        sub_decomposition_confidence_threshold=fermi_sub_decomposition_confidence_threshold,
        sub_decomposition_min_sensitivity_pct=fermi_sub_decomposition_min_sensitivity_pct,
    )

    return Config(
        api=api_config,
        search=search_config,
        research=research_config,
        report=report_config,
        proxy=proxy_config,
        deep_think=deep_think_config,
        fermi_estimation=fermi_config,
        multilingual=multilingual_config,
        additional_documents=docs,
        process_additional_documents=bool(additional_documents),
        enable_verification=enable_verification,
        verbose=verbose,
        log_file=Path(log_file) if log_file else None,
    )

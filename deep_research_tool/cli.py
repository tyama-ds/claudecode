"""
Command Line Interface for Deep Research Tool.
"""

import sys
from pathlib import Path
from typing import Optional, List

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .config import (
    CHART_MAX_TOTAL_LIMIT, CHART_STYLES, DEFAULT_CHART_MAX_TOTAL, DEFAULT_CHART_STYLE,
    Config, LLMProvider, SearchMethod, ReportFormat, create_config,
)
from .main import DeepResearchTool
from .report_scale import SCALE_ALIASES, scale_or_default


console = Console()


class ReportScaleChoice(click.Choice):
    """--report-scale: saving | neutral | pro. The names the scales had
    before (timesaver / full) are still accepted and mapped."""

    def __init__(self):
        super().__init__(["saving", "neutral", "pro"])

    def convert(self, value, param, ctx):
        name = str(value).strip().lower()
        return super().convert(SCALE_ALIASES.get(name, name), param, ctx)


def print_banner():
    """Print welcome banner."""
    banner = f"""
╔══════════════════════════════════════════════════════════════╗
║                   Deep Research Tool                          ║
║           Automated Research with AI Assistance               ║
║{('v' + __version__).center(62)}║
╚══════════════════════════════════════════════════════════════╝
"""
    console.print(banner, style="bold blue")


def print_config_summary(config: Config):
    """Print configuration summary."""
    table = Table(title="Configuration", show_header=False)
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("LLM Provider", config.api.provider.value)
    table.add_row("Model", config.api.get_active_model())
    table.add_row("Search Method", config.search.method.value)
    table.add_row("Research Iterations", str(config.research.min_iterations))
    table.add_row("Output Format", config.report.format.value)
    table.add_row("Output Directory", str(config.report.output_dir))

    # Show output length targets if set
    if config.report.target_pages:
        table.add_row("Target Pages", str(config.report.target_pages))
    if config.report.target_characters:
        table.add_row("Target Characters", f"{config.report.target_characters:,}")

    # chart settings only matter when figures are generated
    if config.report.auto_figures:
        rp = config.report
        total = rp.chart_max_total or "unlimited"
        charts = f"{rp.chart_style}, max {rp.chart_max_per_section}/chapter, {total} in total"
        if rp.chart_style == "enhanced":            # the new forms exist for this style only
            charts += f", new forms {'on' if getattr(rp, 'chart_new_forms', True) else 'off'}"
        table.add_row("Charts", charts)

    # 芋づる式 (imozuru): listed only when switched on
    rc = config.research
    if getattr(rc, "imozuru", False):
        table.add_row(
            "Imozuru",
            f"on (max {rc.imozuru_max_rounds} rounds, {rc.imozuru_max_sources} sources, "
            f"{rc.imozuru_chunks_per_section} chunks/section, {rc.imozuru_max_seconds}s)")

    # 考察 (skill insight): listed only when switched on, with the limits the
    # run will use (saving tightens them)
    if getattr(rc, "insight", False):
        lenses, checks = int(rc.insight_max_lenses), int(rc.insight_max_checks)
        if scale_or_default(getattr(rc, "report_scale", "pro")) == "saving" \
                and getattr(rc, "research_engine", "builtin") == "builtin":
            from .report_scale import SAVING_INSIGHT_LIMITS
            lenses = min(lenses, SAVING_INSIGHT_LIMITS["insight_max_lenses"])
            checks = min(checks, SAVING_INSIGHT_LIMITS["insight_max_checks"])
        detail = f"オン（視点 最大{lenses}・確認 最大{checks}）"
        if getattr(rc, "research_engine", "builtin") != "builtin":
            detail += "　※外部の調査エンジンでは実行しません"
        table.add_row("考察", detail)

    # image-reading model (VLM): listed only when a use is switched on
    api, rp_ = config.api, config.report
    image_check = getattr(rp_, "vlm_image_check", "off")
    chart_read = getattr(rp_, "vlm_chart_read", "off")
    if getattr(api, "vlm_model", "") and (image_check != "off" or chart_read != "off"):
        table.add_row("VLM", f"{api.vlm_model}／Web画像の選別 {image_check}／"
                             f"グラフの読み取り {chart_read}")

    # report scale: listed only when not pro (the classic run)
    scale = scale_or_default(getattr(rc, "report_scale", "pro"))
    if scale != "pro":
        detail = f"{scale} (body about {rc.scale_body_chars:,} chars"
        if scale == "saving":
            detail += f", time budget {rc.scale_time_budget_minutes} min"
        if getattr(rc, "research_engine", "builtin") != "builtin":
            detail += "; ignored: built-in research engine only"
        table.add_row("Report Scale", detail + ")")

    # figure first: listed when the setting is not the default, or when
    # the run plans its figures first
    from .config import figure_first_off_reason, figure_first_or_default
    setting = figure_first_or_default(getattr(config.report, "figure_first", None))
    reason = figure_first_off_reason(config)
    if reason is None or setting != "auto":
        detail = f"{setting} -> {'on' if reason is None else 'off'}"
        if reason is None:
            detail += f" (figures {getattr(config.report, 'figure_placement', 'inline')})"
        elif reason != "setting":
            detail += " (" + {
                "engine": "built-in research engine only",
                "no_figures": "the figure stage is off",
                "chart_engine": "needs chart engine 'spec'",
                "scale": "report scale pro",
            }.get(reason, reason) + ")"
        table.add_row("Figure First", detail)

    console.print(table)
    console.print()


@click.group()
@click.version_option(version=__version__)
def cli():
    """Deep Research Tool - Automated research with AI assistance."""
    pass


def _vlm_model_option(ctx, param, value):
    """--vlm-model (research): a name a local server can have (the config's
    rule); None = not given."""
    from .config import normalize_vlm_model
    if value is None:
        return None
    try:
        return normalize_vlm_model(value) or None
    except ValueError as e:
        raise click.BadParameter(str(e))


def _vlm_model_name(ctx, param, value):
    """--vlm-model (vlm-bench): the same rule, and a name is required."""
    name = _vlm_model_option(ctx, param, value)
    if not name:
        raise click.BadParameter("画像を読むモデルの名前を指定してください")
    return name


def _vlm_url(ctx, param, value):
    """--vlm-base-url: http:// or https:// only (None = not given)."""
    from .config import normalize_vlm_base_url
    try:
        return normalize_vlm_base_url(value)
    except ValueError as e:
        raise click.BadParameter(str(e))


@cli.command()
@click.argument("query")
@click.option(
    "--provider", "-p",
    type=click.Choice(["openai", "anthropic", "local"]),
    default="openai",
    help="LLM provider to use"
)
@click.option(
    "--model", "-m",
    default=None,
    help="Model name (e.g., gpt-4o-mini, claude-3-5-sonnet)"
)
@click.option(
    "--search", "-s",
    type=click.Choice(["duckduckgo", "selenium"]),
    default="duckduckgo",
    help="Web search method"
)
@click.option(
    "--iterations", "-i",
    type=int,
    default=3,
    help="Number of research iterations per section"
)
@click.option(
    "--parallel-max-workers",
    type=int,
    default=8,
    help="App-wide limit on simultaneous LLM/network operations "
         "(1-16, default 8; stage caps still apply on top)"
)
@click.option(
    "--output-format", "-f",
    type=click.Choice(["markdown", "docx", "pdf", "html"]),
    default="markdown",
    help="Output report format"
)
@click.option(
    "--output-dir", "-o",
    type=click.Path(),
    default="./output",
    help="Output directory"
)
@click.option(
    "--requirements", "-r",
    default="",
    help="Additional research requirements"
)
@click.option(
    "--documents", "-d",
    multiple=True,
    type=click.Path(exists=True),
    help="Additional documents to include (PDF, DOCX, etc.)"
)
@click.option(
    "--verify/--no-verify",
    default=True,
    help="Enable/disable verification"
)
@click.option(
    "--target-pages",
    type=int,
    default=None,
    help="Target page count for output (approximate, e.g., 10 for ~10 pages)"
)
@click.option(
    "--target-characters",
    type=int,
    default=None,
    help="Target character count for output"
)
@click.option(
    "--length-mode",
    type=click.Choice(["adaptive", "fixed"]),
    default="adaptive",
    help="Length control: adaptive range from information units (default) or fixed quota"
)
@click.option(
    "--preferred-body-chars",
    type=int,
    default=None,
    help="Soft preferred body length in characters (never a hard gate)"
)
@click.option(
    "--hard-min-body-chars",
    type=int,
    default=None,
    help="Absolute minimum body characters (enforced only when set)"
)
@click.option(
    "--hard-max-body-chars",
    type=int,
    default=None,
    help="Absolute maximum body characters (enforced only when set)"
)
@click.option(
    "--report-version",
    type=click.Choice(["v1", "v2", "v3"]),
    default="v1",
    help="Report generator version (all versions run the finalization pipeline)"
)
@click.option(
    "--length-tolerance",
    type=float,
    default=0.20,
    help="+/- band around recommended lengths (0 <= value < 1, default 0.20)"
)
@click.option(
    "--max-final-research-rounds",
    type=int,
    default=None,
    help="Additional research rounds in the final loop (unset: profile preset)"
)
@click.option(
    "--max-final-revision-rounds",
    type=int,
    default=None,
    help="Rewrite/compress rounds in the final loop (unset: profile preset)"
)
@click.option(
    "--max-no-improvement-rounds",
    type=int,
    default=None,
    help="Stop the final loop after this many stagnant rounds (unset: profile preset)"
)
@click.option(
    "--min-score-improvement",
    type=float,
    default=0.03,
    help="Minimum claim-support-score gain that counts as progress (default: 0.03)"
)
@click.option(
    "--min-new-independent-sources",
    type=int,
    default=1,
    help="New independent sources a research round must add to count as progress"
)
@click.option(
    "--min-claim-support-score",
    type=float,
    default=None,
    help="Acceptance threshold for the claim support score (unset: profile preset)"
)
@click.option(
    "--required-critical-coverage",
    type=float,
    default=None,
    help="Required critical-question coverage (unset: profile preset)"
)
@click.option(
    "--verification-profile",
    type=click.Choice(["fast", "balanced", "strict", "custom"]),
    default="balanced",
    help="Verification mode: fast (no research/revision rounds, minor "
         "claims sampled), balanced (recommended default), strict "
         "(legacy-equivalent thoroughness), custom (explicit knobs)"
)
@click.option(
    "--verification-max-workers",
    type=int,
    default=None,
    help="Parallel workers inside verification (1-16; unset: profile preset)"
)
@click.option(
    "--verification-batch-size",
    type=int,
    default=None,
    help="Claims judged per LLM request (1-32; unset: profile preset)"
)
@click.option(
    "--verification-cache/--no-verification-cache",
    "verification_cache",
    default=None,
    help="Same-run cache: unchanged sections/claims are not re-verified (unset: profile preset)"
)
@click.option(
    "--verification-timeout-seconds",
    type=int,
    default=None,
    help="Overall verification timeout in seconds (0 = none; unset: profile preset)"
)
@click.option(
    "--verification-minor-sample-rate",
    type=float,
    default=None,
    help="Fraction of MINOR claims verified (unset: profile preset)"
)
@click.option(
    "--adaptive-coverage/--no-adaptive-coverage",
    "adaptive_coverage",
    default=True,
    help="Requirement-granular coverage ledger + gap-only re-research "
         "in the final loop (default: on)"
)
@click.option(
    "--requirement-max-search-attempts",
    type=int,
    default=2,
    help="Gap searches per requirement before it is closed as "
         "unavailable_after_search (default: 2)"
)
@click.option(
    "--max-stall-rounds",
    type=int,
    default=2,
    help="Consecutive no-progress rounds before research stops (default: 2)"
)
@click.option(
    "--audit-log/--no-audit-log",
    "audit_log",
    default=True,
    help="Write a local JSONL audit trail of the run (secrets masked)"
)
@click.option(
    "--local-llm-role",
    type=click.Choice(["off", "verify", "draft", "all"]),
    default="off",
    help="Route verification/draft LLM calls to the configured local "
         "LLM server (requires --local-base-url or LOCAL_LLM_BASE_URL)"
)
@click.option(
    "--extended-mode",
    is_flag=True,
    default=False,
    help="Enable extended mode (deep site crawling for more comprehensive results)"
)
@click.option(
    "--crawl-max-pages",
    type=int,
    default=10,
    help="Max pages to crawl per site in extended mode (default: 10)"
)
@click.option(
    "--crawl-max-depth",
    type=int,
    default=2,
    help="Max link depth from seed URL in extended mode (default: 2)"
)
@click.option(
    "--crawl-max-sites",
    type=int,
    default=3,
    help="Max sites to crawl per search in extended mode (default: 3)"
)
@click.option(
    "--browser",
    type=click.Choice(["chrome", "edge", "firefox"]),
    default="chrome",
    help="Browser for Selenium (selenium search / ai_crawl_selenium mode)"
)
@click.option(
    "--http-proxy",
    default=None,
    help="HTTP proxy URL (default: HTTP_PROXY env var)"
)
@click.option(
    "--https-proxy",
    default=None,
    help="HTTPS proxy URL (default: HTTPS_PROXY env var)"
)
@click.option(
    "--no-verify-ssl",
    is_flag=True,
    default=False,
    help="Disable SSL certificate verification (self-signed proxy certs)"
)
@click.option(
    "--source-mode",
    type=click.Choice(["web", "local", "hybrid"]),
    default="web",
    help="Information sources: web (default), local (documents only, "
         "requires --documents), or hybrid (documents + web)"
)
@click.option(
    "--region",
    "regions",
    multiple=True,
    help="Locale (region) search: collect LOCAL information from these "
         "regions (e.g. --region de --region th). Queries are localized "
         "into the local language/terminology and local sources are "
         "prioritized. See REGION_LOCALE_MAP for valid codes"
)
@click.option(
    "--crawl-mode",
    type=click.Choice([
        "standard", "fast_batch", "fast_parallel", "aicrawl", "ai_crawl_selenium",
    ]),
    default="standard",
    help="Crawl mode. aicrawl: LLM reads each page and decides which links "
         "to follow. ai_crawl_selenium: same, fetching pages via Selenium "
         "browser (for JavaScript-rendered sites)"
)
@click.option(
    "--ai-crawl-max-pages",
    type=int,
    default=15,
    help="aicrawl mode: max pages fetched per section (default: 15)"
)
@click.option(
    "--ai-crawl-site-depth",
    type=int,
    default=2,
    help="aicrawl mode: max layers followed within one site (default: 2)"
)
@click.option(
    "--gap-fill-rounds",
    type=int,
    default=1,
    help="Max re-search rounds per section when high-importance information "
         "is insufficient (default: 1, 0 to disable)"
)
@click.option(
    "--auto-figures/--no-auto-figures",
    default=False,
    help="Auto-generate figures/tables and embed in report"
)
@click.option(
    "--imozuru/--no-imozuru",
    default=False,
    help="芋づる式 (imozuru): after the plan, follow original texts from lead "
         "to lead, save them under <output>/imozuru_<session>/ and use them "
         "as evidence (off by default; needs a source mode with Web search)"
)
@click.option(
    "--imozuru-max-rounds",
    type=click.IntRange(1, 4),
    default=3,
    help="imozuru: chaining rounds (default: 3)"
)
@click.option(
    "--imozuru-max-sources",
    type=click.IntRange(1, 30),
    default=12,
    help="imozuru: most originals fetched and saved (default: 12)"
)
@click.option(
    "--imozuru-chunks-per-section",
    type=click.IntRange(1, 6),
    default=2,
    help="imozuru: chunks of the saved originals handed to each section (default: 2)"
)
@click.option(
    "--imozuru-max-seconds",
    type=click.IntRange(30, 3600),
    default=600,
    help="imozuru: wall-clock budget in seconds (default: 600)"
)
@click.option(
    "--insight/--no-insight",
    default=None,
    help="考察 (skill insight): add a chapter that checks and computes over "
         "the collected numbers and states hypotheses from other fields, "
         "each top one checked by one search (off by default; built-in "
         "research engine only)"
)
@click.option(
    "--insight-max-lenses",
    type=click.IntRange(0, 6),
    default=6,
    help="insight: lens (viewpoint) LLM calls, 0 = the calculation layer only "
         "(default: 6; saving: at most 3)"
)
@click.option(
    "--insight-max-checks",
    type=click.IntRange(0, 8),
    default=5,
    help="insight: hypotheses checked = searches = judge calls, 0 = no lens "
         "calls either (default: 5; saving: at most 3)"
)
@click.option(
    "--insight-max-seconds",
    type=click.IntRange(60, 3600),
    default=600,
    help="insight: wall-clock budget of the stage in seconds "
         "(default: 600; saving: at most 240)"
)
@click.option(
    "--vlm-model",
    default=None,
    callback=_vlm_model_option,
    help="Image-reading model (VLM) on the LOCAL server, e.g. qwen2.5vl:7b "
         "(default: none). Used only with --vlm-image-check / --vlm-chart-read; "
         "measure it first with `deep-research vlm-bench`"
)
@click.option(
    "--vlm-base-url",
    default=None,
    callback=_vlm_url,
    help="The VLM's server URL (default: the local LLM server URL)"
)
@click.option(
    "--vlm-image-check",
    type=click.Choice(["off", "auto", "on"]),
    default="off",
    help="Drop web images the VLM sees as logos / banners: off (default), "
         "auto (only with a passing benchmark) or on"
)
@click.option(
    "--vlm-chart-read",
    type=click.Choice(["off", "auto", "on"]),
    default="off",
    help="Read web chart images into 付録E as estimates (never facts): off "
         "(default), auto (only with a passing benchmark) or on"
)
@click.option(
    "--vlm-max-images",
    type=click.IntRange(1, 50),
    default=12,
    help="VLM requests per run, both uses together (default: 12; saving: at most 6)"
)
@click.option(
    "--report-scale",
    type=ReportScaleChoice(),
    default="pro",
    help="Report scale: saving (body about --scale-body-chars plus the "
         "--scale-time-budget), neutral (body about --scale-body-chars, "
         "research until the evidence runs out) or pro (default; the classic "
         "long run). Built-in research engine only"
)
@click.option(
    "--scale-body-chars",
    type=click.IntRange(1000, 200000),
    default=30000,
    help="report scale saving / neutral: body budget in characters (default: 30000)"
)
@click.option(
    "--scale-time-budget",
    type=click.IntRange(5, 1440),
    default=40,
    help="report scale saving: time budget in minutes, measured from the "
         "start and checked between steps (default: 40)"
)
@click.option(
    "--figure-first",
    type=click.Choice(["auto", "on", "off"], case_sensitive=False),
    default="auto",
    help="Plan the figures before the chapters are written, so the text "
         "explains each figure (図N): auto (default; on for report scale "
         "saving / neutral, off for pro), on or off. Needs the figure "
         "stage; built-in research engine only"
)
@click.option(
    "--figure-placement",
    type=click.Choice(["inline", "page_top"], case_sensitive=False),
    default="inline",
    help="Where the numbered figures of a figure-first report go: inline "
         "(default; after the paragraph that names the figure) or page_top "
         "(PDF: top of the page; Word: before that paragraph)"
)
@click.option(
    "--live-word",
    is_flag=True,
    default=False,
    help="Write the report progressively into a visible Microsoft Word "
         "window while research runs (Windows + Word + pywin32; drafts "
         "are watermarked and replaced by the verified final body)"
)
@click.option(
    "--chart-library",
    type=click.Choice(["matplotlib", "seaborn"]),
    default="matplotlib",
    help="Chart rendering library (seaborn falls back to matplotlib if not installed)"
)
@click.option(
    "--chart-style",
    type=click.Choice(list(CHART_STYLES)),
    default=DEFAULT_CHART_STYLE,
    show_default=True,
    help="How --auto-figures charts are drawn: enhanced (print-size PNGs, "
         "number formats, notes computed from the data) or classic (the "
         "v1.5 look)"
)
@click.option(
    "--chart-new-forms/--no-chart-new-forms",
    default=True,
    show_default=True,
    help="Let the enhanced style draw its new chart forms (donut, slope, "
         "ridge bands, half-year / quarter / month lines) where the data "
         "fits them; off = the five forms only (no effect on classic)"
)
@click.option(
    "--chart-max-total",
    type=click.IntRange(0, CHART_MAX_TOTAL_LIMIT),
    default=DEFAULT_CHART_MAX_TOTAL,
    show_default=True,
    help="Maximum charts in the whole report (0 = unlimited; the per-chapter "
         "limit still applies)"
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Verbose output"
)
@click.option(
    "--openai-key",
    envvar="OPENAI_API_KEY",
    help="OpenAI API key"
)
@click.option(
    "--anthropic-key",
    envvar="ANTHROPIC_API_KEY",
    help="Anthropic API key"
)
@click.option(
    "--local-base-url",
    envvar="LOCAL_LLM_BASE_URL",
    default=None,
    help="Local LLM server URL (user-provided local/LAN endpoint only; "
         "never auto-set to an external service)"
)
@click.option(
    "--local-api-key",
    envvar="LOCAL_LLM_API_KEY",
    default=None,
    help="Optional auth token for the local LLM server"
)
@click.option(
    "--local-backend",
    type=click.Choice(["ollama", "vllm", "openai_compatible"]),
    default="ollama",
    help="Local LLM backend type"
)
@click.option(
    "--local-timeout",
    type=click.IntRange(1, 3600),
    default=None,
    help="Local LLM timeout without receiving data, in seconds (default: 600)"
)
@click.option(
    "--local-concurrency",
    type=click.IntRange(1, 16),
    default=None,
    help="Max simultaneous requests per local LLM client (default: 1)"
)
@click.option(
    "--local-think",
    type=click.Choice(["on", "off"]),
    default=None,
    help="Thinking mode of the local model (Qwen3 etc.): on / off. "
         "Default: send nothing (server/model default)"
)
@click.option(
    "--local-num-ctx",
    type=click.IntRange(min=1),
    default=None,
    help="Context window for an Ollama model (options.num_ctx). "
         "Default: server default"
)
@click.option(
    "--extraction-max-tokens",
    type=click.IntRange(min=1),
    default=None,
    help="Output cap of each page-chunk extraction call. "
         "Default: the client's default"
)
@click.option(
    "--extraction-max-chunks",
    type=click.IntRange(1, 8),
    default=None,
    help="Most chunks one page is extracted from, 1-8 (default: 8)"
)
@click.option(
    "--local-model",
    default=None,
    help="Model name on the local LLM server used by --local-llm-role "
         "delegation (default: the backend's default model)"
)
@click.option(
    "--local-llm-fallback/--no-local-llm-fallback",
    default=True,
    help="When a delegated local LLM call fails, continue that role on the "
         "main provider (default) instead of aborting the run"
)
def research(
    query: str,
    provider: str,
    model: Optional[str],
    search: str,
    iterations: int,
    parallel_max_workers: int,
    output_format: str,
    output_dir: str,
    requirements: str,
    documents: tuple,
    verify: bool,
    target_pages: Optional[int],
    target_characters: Optional[int],
    length_mode: str,
    preferred_body_chars: Optional[int],
    hard_min_body_chars: Optional[int],
    hard_max_body_chars: Optional[int],
    report_version: str,
    length_tolerance: float,
    max_final_research_rounds: Optional[int],
    max_final_revision_rounds: Optional[int],
    max_no_improvement_rounds: Optional[int],
    min_score_improvement: float,
    min_new_independent_sources: int,
    min_claim_support_score: Optional[float],
    required_critical_coverage: Optional[float],
    verification_profile: str,
    verification_max_workers: Optional[int],
    verification_batch_size: Optional[int],
    verification_cache: Optional[bool],
    verification_timeout_seconds: Optional[int],
    verification_minor_sample_rate: Optional[float],
    adaptive_coverage: bool,
    requirement_max_search_attempts: int,
    max_stall_rounds: int,
    audit_log: bool,
    local_llm_role: str,
    extended_mode: bool,
    crawl_max_pages: int,
    crawl_max_depth: int,
    crawl_max_sites: int,
    browser: str,
    http_proxy: Optional[str],
    https_proxy: Optional[str],
    no_verify_ssl: bool,
    source_mode: str,
    regions: tuple,
    crawl_mode: str,
    ai_crawl_max_pages: int,
    ai_crawl_site_depth: int,
    gap_fill_rounds: int,
    auto_figures: bool,
    imozuru: bool,
    imozuru_max_rounds: int,
    imozuru_max_sources: int,
    imozuru_chunks_per_section: int,
    imozuru_max_seconds: int,
    insight: Optional[bool],
    insight_max_lenses: int,
    insight_max_checks: int,
    insight_max_seconds: int,
    vlm_model: Optional[str],
    vlm_base_url: Optional[str],
    vlm_image_check: str,
    vlm_chart_read: str,
    vlm_max_images: int,
    report_scale: str,
    scale_body_chars: int,
    scale_time_budget: int,
    figure_first: str,
    figure_placement: str,
    live_word: bool,
    chart_library: str,
    chart_style: str,
    chart_new_forms: bool,
    chart_max_total: int,
    verbose: bool,
    openai_key: Optional[str],
    local_base_url: Optional[str],
    local_api_key: Optional[str],
    local_backend: str,
    local_timeout: Optional[int],
    local_concurrency: Optional[int],
    local_think: Optional[str],
    local_num_ctx: Optional[int],
    extraction_max_tokens: Optional[int],
    extraction_max_chunks: Optional[int],
    local_model: Optional[str],
    local_llm_fallback: bool,
    anthropic_key: Optional[str],
):
    """
    Conduct research on a given query.

    QUERY is the research topic or question to investigate.

    Example:
        deep-research research "AI trends in healthcare 2024"
        deep-research research "AI trends" --auto-figures
    """
    print_banner()

    # Create configuration
    config = create_config(
        provider=provider,
        openai_api_key=openai_key,
        anthropic_api_key=anthropic_key,
        local_base_url=local_base_url,
        local_api_key=local_api_key,
        local_backend=local_backend,
        local_timeout=local_timeout,
        local_concurrency=local_concurrency,
        local_think=None if local_think is None else local_think == "on",
        local_num_ctx=local_num_ctx,
        extraction_max_tokens=extraction_max_tokens,
        extraction_max_chunks=extraction_max_chunks,
        local_model=local_model,
        local_llm_fallback=local_llm_fallback,
        model=model,
        search_method=search,
        research_iterations=iterations,
        parallel_max_workers=parallel_max_workers,
        output_format=output_format,
        output_dir=output_dir,
        additional_documents=list(documents) if documents else None,
        enable_verification=verify,
        verbose=verbose,
        target_pages=target_pages,
        target_characters=target_characters,
        length_mode=length_mode,
        preferred_body_chars=preferred_body_chars,
        hard_min_body_chars=hard_min_body_chars,
        hard_max_body_chars=hard_max_body_chars,
        report_generator_version=report_version,
        length_tolerance=length_tolerance,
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
        verification_cache_enabled=verification_cache,
        verification_timeout_seconds=verification_timeout_seconds,
        verification_minor_claim_sample_rate=verification_minor_sample_rate,
        adaptive_coverage=adaptive_coverage,
        requirement_max_search_attempts=requirement_max_search_attempts,
        max_stall_rounds=max_stall_rounds,
        audit_log_enabled=audit_log,
        local_llm_role=local_llm_role,
        extended_mode=extended_mode,
        crawl_max_pages=crawl_max_pages,
        crawl_max_depth=crawl_max_depth,
        crawl_max_sites=crawl_max_sites,
        browser=browser,
        http_proxy=http_proxy,
        https_proxy=https_proxy,
        verify_ssl=not no_verify_ssl,
        source_mode=source_mode,
        search_regions=list(regions) if regions else None,
        crawl_mode=crawl_mode,
        ai_crawl_max_total_pages=ai_crawl_max_pages,
        ai_crawl_site_depth=ai_crawl_site_depth,
        max_gap_fill_rounds=gap_fill_rounds,
        auto_figures=auto_figures,
        imozuru=imozuru,
        imozuru_max_rounds=imozuru_max_rounds,
        imozuru_max_sources=imozuru_max_sources,
        imozuru_chunks_per_section=imozuru_chunks_per_section,
        imozuru_max_seconds=imozuru_max_seconds,
        insight=insight,
        insight_max_lenses=insight_max_lenses,
        insight_max_checks=insight_max_checks,
        insight_max_seconds=insight_max_seconds,
        vlm_model=vlm_model or "",
        vlm_base_url=vlm_base_url,
        vlm_image_check=vlm_image_check,
        vlm_chart_read=vlm_chart_read,
        vlm_max_images=vlm_max_images,
        report_scale=report_scale,
        scale_body_chars=scale_body_chars,
        scale_time_budget_minutes=scale_time_budget,
        figure_first=figure_first.lower(),
        figure_placement=figure_placement.lower(),
        live_report_word=live_word,
        chart_library=chart_library,
        chart_style=chart_style,
        chart_new_forms=chart_new_forms,
        chart_max_total=chart_max_total,
    )

    # Validate config
    errors = config.validate()
    if errors:
        console.print("[red]Configuration errors:[/red]")
        for error in errors:
            console.print(f"  - {error}", style="red")
        sys.exit(1)

    print_config_summary(config)

    # Confirm before starting
    if not click.confirm("Start research with these settings?"):
        console.print("Cancelled.", style="yellow")
        return

    try:
        # Initialize tool
        tool = DeepResearchTool(config)

        # Progress callback
        def progress_callback(message: str, percentage: float):
            if percentage >= 0:
                console.print(f"[{percentage:5.1f}%] {message}")
            else:
                console.print(f"[ERROR] {message}", style="red")

        # Conduct research
        console.print("\n[bold green]Starting research...[/bold green]\n")

        result = tool.run(
            query=query,
            requirements=requirements,
            progress_callback=progress_callback,
        )

        # Print results summary
        console.print("\n")
        figures_line = ""
        if result.get('figures_report_path'):
            figures_line = f"\nReport (with figures): {result['figures_report_path']}"
        console.print(Panel(
            f"[bold green]Research completed![/bold green]\n\n"
            f"Session ID: {result['session_id']}\n"
            f"Report: {result['report_path']}"
            f"{figures_line}\n"
            f"Evidence: {result.get('evidence_json', 'N/A')}\n"
            f"Verification: {result.get('verification_html', 'N/A')}",
            title="Results",
        ))

    except KeyboardInterrupt:
        console.print("\n[yellow]Research interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        if verbose:
            import traceback
            console.print(traceback.format_exc())
        sys.exit(1)


@cli.command()
@click.argument("session_path", type=click.Path(exists=True))
@click.option(
    "--output-format", "-f",
    type=click.Choice(["markdown", "docx", "pdf", "html"]),
    default=None,
    help="Output report format (default: use original)"
)
@click.option(
    "--target-pages",
    type=int,
    default=None,
    help="Target page count for output (approximate)"
)
@click.option(
    "--target-characters",
    type=int,
    default=None,
    help="Target character count for output"
)
@click.option(
    "--length-mode",
    type=click.Choice(["adaptive", "fixed"]),
    default="adaptive",
    help="Length control: adaptive range from information units (default) or fixed quota"
)
@click.option(
    "--preferred-body-chars",
    type=int,
    default=None,
    help="Soft preferred body length in characters (never a hard gate)"
)
@click.option(
    "--hard-min-body-chars",
    type=int,
    default=None,
    help="Absolute minimum body characters (enforced only when set)"
)
@click.option(
    "--hard-max-body-chars",
    type=int,
    default=None,
    help="Absolute maximum body characters (enforced only when set)"
)
@click.option(
    "--verify/--no-verify",
    "verify",
    default=True,
    help="Run the report body through the SAME finalization pipeline as "
         "a live research run (requires an LLM API key via environment). "
         "With --no-verify (or no key), the body is rendered UNVERIFIED "
         "with an explicit warning."
)
@click.option(
    "--provider", "-p",
    type=click.Choice(["openai", "anthropic", "local"]),
    default="openai",
    help="LLM provider for --verify"
)
def report(
    session_path: str,
    output_format: Optional[str],
    target_pages: Optional[int],
    target_characters: Optional[int],
    length_mode: str,
    preferred_body_chars: Optional[int],
    hard_min_body_chars: Optional[int],
    hard_max_body_chars: Optional[int],
    verify: bool,
    provider: str,
):
    """
    Generate a report from a saved research session.

    SESSION_PATH is the path to the session JSON file.

    Examples:
        deep-research report session.json --output-format pdf
        deep-research report session.json --target-pages 10
        deep-research report session.json --target-characters 25000
        deep-research report session.json --length-mode fixed --preferred-body-chars 20000
    """
    print_banner()

    finalized = False
    try:
        from .research.researcher import ResearchSession
        from .evidence.locker import EvidenceLocker
        from .report.generator import ReportGenerator, ReportFormat

        # Validate length options (same rules as config validation)
        for name, value in (
            ("--preferred-body-chars", preferred_body_chars),
            ("--hard-min-body-chars", hard_min_body_chars),
            ("--hard-max-body-chars", hard_max_body_chars),
        ):
            if value is not None and value < 0:
                console.print(f"[red]Error: {name} must be >= 0[/red]")
                sys.exit(1)
        if (hard_min_body_chars is not None and hard_max_body_chars is not None
                and hard_min_body_chars > hard_max_body_chars):
            console.print("[red]Error: --hard-min-body-chars must be <= "
                          "--hard-max-body-chars[/red]")
            sys.exit(1)
        if length_mode == "fixed" and not (preferred_body_chars
                                           or target_characters):
            console.print("[red]Error: --length-mode fixed requires "
                          "--preferred-body-chars or --target-characters[/red]")
            sys.exit(1)

        # In fixed mode the preferred length acts as the render target;
        # in adaptive mode it stays a soft preference (no re-cutting of
        # an already finalized body)
        if length_mode == "fixed" and preferred_body_chars \
                and not target_characters:
            target_characters = preferred_body_chars

        # Load session
        session = ResearchSession.load(Path(session_path))
        console.print(f"Loaded session: {session.session_id}")

        # Try to load evidence
        session_dir = Path(session_path).parent
        evidence_path = session_dir / "evidence" / f"evidence_{session.session_id}.json"

        if evidence_path.exists():
            evidence_locker = EvidenceLocker.load_from_json(evidence_path)
        else:
            evidence_locker = EvidenceLocker(research_id=session.session_id)
            console.print("[yellow]Warning: Evidence file not found[/yellow]")

        # Determine format
        if output_format:
            fmt = ReportFormat(output_format)
        else:
            fmt = ReportFormat.MARKDOWN

        # Verification: the CLI report path goes through the SAME
        # FinalizationRunner as a live run (no search client). Without an
        # API key the body renders UNVERIFIED with an explicit warning.
        import os as _os
        env_keys = {"openai": "OPENAI_API_KEY",
                    "anthropic": "ANTHROPIC_API_KEY",
                    "local": "LOCAL_LLM_BASE_URL"}
        has_credentials = bool(_os.getenv(env_keys.get(provider, "")))
        if verify and has_credentials:
            from .api import get_client
            from .config import create_config as _cc
            from .report.finalization_runner import FinalizationRunner

            _config = _cc(provider=provider,
                          output_dir=str(session_dir),
                          length_mode=length_mode,
                          preferred_body_chars=preferred_body_chars,
                          hard_min_body_chars=hard_min_body_chars,
                          hard_max_body_chars=hard_max_body_chars,
                          target_characters=target_characters)
            runner = FinalizationRunner(
                evidence_locker=evidence_locker,
                session_contents=session.section_contents,
                research_plan=session.research_plan,
                query=session.query or session_path,
                requirements=session.requirements or "",
                language=_config.research.language,
                llm_client=get_client(provider=provider),
                search_client=None,
                report_config=_config.report,
                research_config=_config.research,
                output_dir=session_dir,
                session_id=session.session_id,
            )
            chapters = {
                sid: sdata.get("content", "")
                for sid, sdata in session.section_contents.items()
                if not sid.startswith("_") and sdata.get("content")
            }
            if chapters:
                console.print("[bold]Running finalization "
                              "(verify -> decide -> freeze)...[/bold]")
                outcome = runner.run(chapters)
                for sid, text in outcome["chapters"].items():
                    if sid in session.section_contents:
                        session.section_contents[sid]["content"] = text
                finalized = True
                console.print(f"Finalization decision: "
                              f"{outcome['decision']}")
        elif verify:
            console.print(
                "[yellow]⚠ 検証をスキップしました（LLM APIキーが環境変数に"
                "ありません）。本文は未検証のままレンダリングされます。"
                "--no-verify で明示的に無効化できます。[/yellow]")

        # Generate report
        generator = ReportGenerator(output_dir=session_dir / "reports")

        # Show current length info before adjustment
        length_info = generator.get_length_info(session, fmt)
        console.print(f"Current content: {length_info.total_characters:,} characters (~{length_info.estimated_pages:.1f} pages)")

        # Hard bounds (absolute only because the user set them explicitly)
        if hard_max_body_chars and \
                length_info.total_characters > hard_max_body_chars:
            target_characters = min(
                target_characters or hard_max_body_chars,
                hard_max_body_chars)
            console.print(
                f"[yellow]Content exceeds hard max "
                f"({hard_max_body_chars:,} chars); compressing to fit[/yellow]")
        if hard_min_body_chars and \
                length_info.total_characters < hard_min_body_chars:
            console.print(
                f"[yellow]Warning: content "
                f"({length_info.total_characters:,} chars) is below the "
                f"hard minimum ({hard_min_body_chars:,}). Padding is never "
                f"applied — run more research to add evidence.[/yellow]")

        if finalized and (target_pages or target_characters):
            # the body is FROZEN: the legacy length adjustment must never
            # rewrite a verified body — targets are dropped at render time
            console.print(
                "[yellow]検証済み本文は凍結されているため、"
                "target_pages/target_charactersによるレンダリング時の"
                "本文調整は行いません。[/yellow]")
        elif target_pages or target_characters:
            target_desc = f"{target_pages} pages" if target_pages else f"{target_characters:,} characters"
            console.print(f"Target: {target_desc}")

        report_path = generator.generate_report(
            session=session,
            evidence_locker=evidence_locker,
            format=fmt,
            target_pages=None if finalized else target_pages,
            target_characters=None if finalized else target_characters,
        )

        # Semantic freeze + artifact check (same invariant as run())
        if finalized:
            from .report.semantic_manifest import (
                build_semantic_manifest, check_artifact)
            manifest = build_semantic_manifest({
                sid: sdata.get("content", "")
                for sid, sdata in session.section_contents.items()
                if not sid.startswith("_") and sdata.get("content")})
            from .main import _report_titles
            check = check_artifact(manifest, report_path,
                                   evidence_locker=evidence_locker,
                                   extra_allowed=_report_titles(session))
            if check["status"] == "fail":
                console.print(
                    f"[red]ARTIFACT CHECK FAILED: 欠落"
                    f"{len(check['missing'])}件 / 凍結後の追加"
                    f"{len(check.get('additions', []))}件。"
                    f"このレポートは正常完了ではありません。[/red]")
                sys.exit(2)
            elif check["status"].startswith("skipped"):
                console.print(
                    "[yellow]成果物の読み戻しができず、凍結内容との照合は"
                    "未実施です（成功ではありません）。[/yellow]")
            else:
                console.print(
                    f"[green]Artifact check passed "
                    f"({check['checked']} fragments).[/green]")

        console.print(f"\n[green]Report generated: {report_path}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--evidence", "-e",
    type=click.Path(exists=True),
    help="Path to evidence JSON file"
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Output path for verification report"
)
@click.option(
    "--strictness", "-s",
    type=click.Choice(["low", "medium", "high"]),
    default="medium",
    help="Verification strictness level"
)
@click.option(
    "--provider", "-p",
    type=click.Choice(["openai", "anthropic"]),
    default="openai",
    help="LLM provider for verification"
)
def verify(
    input_path: str,
    evidence: Optional[str],
    output: Optional[str],
    strictness: str,
    provider: str,
):
    """
    Verify a research report for potential hallucinations.

    INPUT_PATH can be either a session JSON file or a report file (markdown, docx, etc.).

    If a session JSON is provided, the report content and evidence are loaded from
    the session automatically. If a report file is provided, the evidence must be
    specified separately with --evidence.

    Examples:
        deep-research verify ./output/session_abc123.json
        deep-research verify ./output/session_abc123.json --strictness high
        deep-research verify ./report.md --evidence ./evidence.json
    """
    print_banner()

    try:
        from .api import get_client
        from .evidence.locker import EvidenceLocker
        from .verification.verifier import Verifier

        input_path = Path(input_path)

        # Determine if input is a session JSON or a report file
        if input_path.suffix == ".json" and "session" in input_path.stem:
            # Load from session
            from .research.researcher import ResearchSession

            session = ResearchSession.load(input_path)
            console.print(f"Loaded session: {session.session_id}")

            # Extract content from session
            content_parts = []
            for section_num, section_data in session.section_contents.items():
                if section_num.startswith("_"):
                    continue
                content_parts.append(section_data.get("content", ""))
            content = "\n\n".join(content_parts)

            doc_title = session.research_plan.title if session.research_plan else session.query

            # Try to load evidence from session directory
            if evidence:
                evidence_locker = EvidenceLocker.load_from_json(Path(evidence))
            else:
                session_dir = input_path.parent
                evidence_path = session_dir / "evidence" / f"evidence_{session.session_id}.json"
                if evidence_path.exists():
                    evidence_locker = EvidenceLocker.load_from_json(evidence_path)
                    console.print(f"Loaded evidence: {len(evidence_locker.get_all_evidence())} items")
                else:
                    evidence_locker = EvidenceLocker()
                    console.print("[yellow]Warning: Evidence file not found[/yellow]")
        else:
            # Load report file directly
            with open(input_path, "r", encoding="utf-8") as f:
                content = f.read()
            doc_title = input_path.stem

            # Load or create evidence locker
            if evidence:
                evidence_locker = EvidenceLocker.load_from_json(Path(evidence))
            else:
                evidence_locker = EvidenceLocker()

        console.print(f"Content length: {len(content):,} characters")

        # Initialize verifier
        llm_client = get_client(provider)
        verifier = Verifier(llm_client)

        console.print("\n[bold]Running verification...[/bold]\n")

        # Run verification
        result = verifier.verify_content(
            content=content,
            evidence_locker=evidence_locker,
            document_title=doc_title,
            strictness=strictness,
        )

        # Print summary
        table = Table(title="Verification Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Total Claims", str(result.total_claims))
        table.add_row("Reliability Score", f"{result.overall_reliability_score:.1%}")
        table.add_row("High Confidence", str(result.high_confidence_count))
        table.add_row("Medium Confidence", str(result.medium_confidence_count))
        table.add_row("Low Confidence", str(result.low_confidence_count))
        table.add_row("Unsupported", str(result.unsupported_count))
        table.add_row("Hallucination Risks", str(result.hallucination_risk_count))

        console.print(table)

        # Generate HTML report
        if output:
            output_path = Path(output)
        else:
            output_path = input_path.parent / f"{input_path.stem}_verification.html"

        verifier.generate_verification_report_html(result, output_path)
        console.print(f"\n[green]Verification report: {output_path}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command("add-figures")
@click.argument("session_path", type=click.Path(exists=True))
@click.option(
    "--report", "-r",
    type=click.Path(exists=True),
    help="Path to report file (auto-detected if not specified)"
)
@click.option(
    "--output-dir", "-o",
    type=click.Path(),
    default=None,
    help="Output directory for figures"
)
@click.option(
    "--include-images/--no-images",
    default=True,
    help="Include images from web sources"
)
@click.option(
    "--include-tables/--no-tables",
    default=True,
    help="Include extracted tables"
)
@click.option(
    "--include-charts/--no-charts",
    default=True,
    help="Include generated charts"
)
@click.option(
    "--provider", "-p",
    type=click.Choice(["openai", "anthropic"]),
    default=None,
    help="LLM provider for content analysis (optional)"
)
@click.option(
    "--max-images",
    type=int,
    default=None,
    help="Maximum images per section (default: 1 per 1,000 body characters)"
)
def add_figures(
    session_path: str,
    report: Optional[str],
    output_dir: Optional[str],
    include_images: bool,
    include_tables: bool,
    include_charts: bool,
    provider: Optional[str],
    max_images: Optional[int],
):
    """
    Add figures and tables to an existing report.

    SESSION_PATH is the path to the session JSON file.

    This command extracts figures from referenced web sources and
    creates tables/charts from numerical data in the content.

    Examples:
        deep-research add-figures session.json
        deep-research add-figures session.json --include-charts
        deep-research add-figures session.json --provider openai
    """
    print_banner()

    try:
        from .research.researcher import ResearchSession
        from .evidence.locker import EvidenceLocker
        from .report.figure_table_generator import (
            FigureTableGenerator,
            add_figures_to_report,
        )

        # Load session
        session_path = Path(session_path)
        session = ResearchSession.load(session_path)
        console.print(f"Loaded session: {session.session_id}")

        # Find report file if not specified
        session_dir = session_path.parent
        if report:
            report_path = Path(report)
        else:
            # Look for report in common locations
            possible_reports = [
                session_dir / "reports" / f"research_report_{session.session_id}.md",
                session_dir / f"research_report_{session.session_id}.md",
                session_dir / "reports" / f"research_report_{session.session_id}.html",
            ]
            report_path = None
            for p in possible_reports:
                if p.exists():
                    report_path = p
                    break

            if not report_path:
                console.print("[red]Error: Could not find report file. Please specify with --report[/red]")
                sys.exit(1)

        console.print(f"Report file: {report_path}")

        # Load evidence
        evidence_path = session_dir / "evidence" / f"evidence_{session.session_id}.json"
        if evidence_path.exists():
            evidence_locker = EvidenceLocker.load_from_json(evidence_path)
            console.print(f"Loaded evidence: {len(evidence_locker.get_all_evidence())} items")
        else:
            evidence_locker = EvidenceLocker(research_id=session.session_id)
            console.print("[yellow]Warning: Evidence file not found[/yellow]")

        # Create LLM client if provider specified
        llm_client = None
        if provider:
            from .api import get_client
            llm_client = get_client(provider)
            console.print(f"Using {provider} for content analysis")

        # Set output directory
        if output_dir:
            figures_dir = Path(output_dir)
        else:
            figures_dir = report_path.parent / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        console.print(f"\n[bold]Generating figures and tables...[/bold]")
        console.print(f"  - Images: {'Yes' if include_images else 'No'}")
        console.print(f"  - Tables: {'Yes' if include_tables else 'No'}")
        console.print(f"  - Charts: {'Yes' if include_charts else 'No'}")
        console.print(f"  - Max images per section: {max_images if max_images is not None else '1 per 1,000 characters'}")
        console.print()

        # Create generator
        generator = FigureTableGenerator(
            llm_client=llm_client,
            output_dir=figures_dir,
            language="ja",
            max_images_per_section=max_images,
        )

        # Generate figures and tables
        collection = generator.generate_figures_and_tables(
            session=session,
            evidence_locker=evidence_locker,
            include_images=include_images,
            include_tables=include_tables,
            include_charts=include_charts,
        )

        # Show summary
        table = Table(title="Generated Content")
        table.add_column("Type", style="cyan")
        table.add_column("Count", style="green")

        table.add_row("Figures (Images)", str(len(collection.figures)))
        table.add_row("Tables", str(len(collection.tables)))
        table.add_row("Charts", str(len(collection.charts)))

        console.print(table)

        # Add to report if markdown
        if report_path.suffix == '.md':
            with open(report_path, 'r', encoding='utf-8') as f:
                content = f.read()

            updated_content = generator.add_figures_to_markdown(content, collection)

            output_path = report_path.parent / f"{report_path.stem}_with_figures.md"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(updated_content)

            console.print(f"\n[green]Updated report: {output_path}[/green]")
        else:
            console.print(f"\n[yellow]Note: Automatic insertion only supported for Markdown.[/yellow]")
            console.print(f"Figures saved to: {figures_dir}")

        # Export collection metadata
        collection_path = figures_dir / "figures_tables.json"
        generator.export_collection(collection, collection_path)
        console.print(f"Collection metadata: {collection_path}")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        import traceback
        console.print(traceback.format_exc())
        sys.exit(1)


@cli.command("vlm-bench")
@click.option(
    "--vlm-model", required=True, callback=_vlm_model_name,
    help="Image-reading model (VLM) on the local server, e.g. qwen2.5vl:7b"
)
@click.option(
    "--vlm-base-url", envvar="LOCAL_LLM_BASE_URL", default=None, callback=_vlm_url,
    help="The VLM's server URL (default: env LOCAL_LLM_BASE_URL)"
)
@click.option(
    "--backend",
    type=click.Choice(["ollama", "openai", "openai_compatible", "vllm"]),
    default=None,
    help="Server API: ollama or openai (= OpenAI-compatible /v1). "
         "Default: detected from the URL / model"
)
@click.option(
    "--local-api-key", envvar="LOCAL_LLM_API_KEY", default=None,
    help="Optional auth token for the local server (default: env LOCAL_LLM_API_KEY)"
)
@click.option(
    "--set", "set_name",
    type=click.Choice(["quick", "full"]),
    default="full",
    help="Benchmark set: quick (14 images) or full (25 images; grade A needs it). "
         "Default: full"
)
@click.option(
    "--images", "images_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Also measure a folder of your own labelled images (DIR/labels.json)"
)
@click.option(
    "--past-runs", "past_runs_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Also measure the web images of past runs under DIR "
         "(weak labels: reported separately, never graded)"
)
@click.option(
    "--timeout",
    type=click.IntRange(10, 600),
    default=180,
    help="Seconds per image request (default: 180)"
)
@click.option(
    "--seed", type=int, default=None,
    help="Seed of the synthetic images (default: the benchmark's own)"
)
@click.option(
    "--keep-images", is_flag=True, default=False,
    help="Keep the synthetic images instead of deleting them"
)
@click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Print the result as JSON"
)
def vlm_bench(vlm_model: str, vlm_base_url: Optional[str], backend: Optional[str],
              local_api_key: Optional[str], set_name: str, images_dir: Optional[Path],
              past_runs_dir: Optional[Path], timeout: int, seed: Optional[int],
              keep_images: bool, as_json: bool):
    """
    Measure how well a local image-reading model (VLM) reads images.

    The tool draws test images itself (charts, tables, diagrams, logos,
    banners, numbers), asks the model about each and grades the answers.
    The result is saved as a profile that the 'auto' settings of
    --vlm-image-check / --vlm-chart-read use. Values read from images are
    never treated as facts.

    \b
    Example:
        deep-research vlm-bench --vlm-model qwen2.5vl:7b
        deep-research vlm-bench --vlm-model qwen2.5vl:7b --set quick --json
    """
    try:
        from .vision.cli import bench_command
    except ImportError as e:
        console.print(f"[red]画像モデルの性能測定を読み込めませんでした: {e}[/red]")
        sys.exit(1)
    code = bench_command(
        vlm_model=vlm_model,
        vlm_base_url=vlm_base_url,
        backend="openai_compatible" if backend == "openai" else backend,
        api_key=local_api_key,
        set_name=set_name,
        images_dir=images_dir,
        past_runs_dir=past_runs_dir,
        timeout=timeout,
        seed=seed,
        keep_images=keep_images,
        as_json=as_json,
    )
    sys.exit(int(code or 0))


@cli.command()
def info():
    """Display information about the tool and configuration."""
    print_banner()

    # Check dependencies
    console.print("[bold]Checking dependencies...[/bold]\n")

    deps = [
        ("openai", "OpenAI API"),
        ("anthropic", "Anthropic API"),
        ("duckduckgo_search", "DuckDuckGo Search"),
        ("selenium", "Selenium"),
        ("docx", "python-docx"),
        ("pypdf", "PyPDF"),
        ("fitz", "PyMuPDF"),
        ("reportlab", "ReportLab"),
        ("matplotlib", "Matplotlib (Charts)"),
        ("bs4", "BeautifulSoup"),
        ("rich", "Rich"),
        ("click", "Click"),
    ]

    table = Table(title="Dependencies")
    table.add_column("Package", style="cyan")
    table.add_column("Description")
    table.add_column("Status", style="green")

    for module, desc in deps:
        try:
            __import__(module)
            status = "[green]Installed[/green]"
        except ImportError:
            status = "[red]Not installed[/red]"

        table.add_row(module, desc, status)

    console.print(table)

    # Check API keys
    console.print("\n[bold]API Keys:[/bold]")
    import os
    if os.getenv("OPENAI_API_KEY"):
        console.print("  OPENAI_API_KEY: [green]Set[/green]")
    else:
        console.print("  OPENAI_API_KEY: [yellow]Not set[/yellow]")

    if os.getenv("ANTHROPIC_API_KEY"):
        console.print("  ANTHROPIC_API_KEY: [green]Set[/green]")
    else:
        console.print("  ANTHROPIC_API_KEY: [yellow]Not set[/yellow]")


@cli.command()
@click.option("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
@click.option("--port", type=int, default=8765, help="Port (default: 8765)")
@click.option(
    "--output-dir", default="./output",
    help="Output directory served for report downloads (default: ./output)"
)
@click.option("--open/--no-open", "open_browser", default=False,
              help="Open the default browser on the UI")
def webui(host: str, port: int, output_dir: str, open_browser: bool):
    """Launch the browser-based Web UI.

    Example:
        deep-research webui
        deep-research webui --port 8080 --open
    """
    from .webui.server import run_server
    run_server(host=host, port=port, output_dir=output_dir,
               open_browser=open_browser)


@cli.command()
@click.option("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
@click.option("--port", type=int, default=8765, help="Port (default: 8765)")
@click.option(
    "--output-dir", default="./output",
    help="Output directory served for report downloads (default: ./output)"
)
@click.option("--fermi", "fermi", is_flag=True, default=False,
              help="Open the UI on the フェルミ推定 panel")
def gui(host: str, port: int, output_dir: str, fermi: bool):
    """Launch the GUI (the HTML/JS Web UI in your browser; no Tkinter).

    Example:
        deep-research gui
        deep-research gui --fermi
    """
    from .webui.server import run_server
    run_server(host=host, port=port, output_dir=output_dir,
               open_browser=True, fragment="fermi" if fermi else "")


def main():
    """Main entry point."""
    from .utils.helpers import ensure_utf8_output
    ensure_utf8_output()
    cli()


if __name__ == "__main__":
    main()

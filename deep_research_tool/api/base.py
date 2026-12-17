"""
Base class for LLM API clients.
"""

import threading
from contextlib import contextmanager
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable
from enum import Enum
from datetime import datetime


class MessageRole(str, Enum):
    """Message roles for chat completion."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class Message:
    """A single message in a conversation."""
    role: MessageRole
    content: str


@dataclass
class TokenUsage:
    """Token usage for a single API call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "model": self.model,
            "timestamp": self.timestamp,
        }


@dataclass
class TokenUsageStats:
    """Aggregated token usage statistics.

    Thread-safe: parallel workers (DeepThink sections, chunk extraction,
    figure judging, several Web UI jobs) all record usage concurrently,
    so every mutation happens under a lock.
    """
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_calls: int = 0
    calls_by_model: Dict[str, int] = field(default_factory=dict)
    tokens_by_model: Dict[str, int] = field(default_factory=dict)
    history: List[TokenUsage] = field(default_factory=list)
    # calls per LLM stage label (utils.timing.llm_stage; "other" = no
    # label). Read by the budget file only: not part of to_dict().
    calls_by_stage: Dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock,
                                  repr=False, compare=False)

    def add_usage(self, usage: TokenUsage) -> None:
        """Add a usage record to the statistics (thread-safe)."""
        with self._lock:
            self.total_prompt_tokens += usage.prompt_tokens
            self.total_completion_tokens += usage.completion_tokens
            self.total_tokens += usage.total_tokens
            self.total_calls += 1

            # Track by model
            model = usage.model or "unknown"
            self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1
            self.tokens_by_model[model] = self.tokens_by_model.get(model, 0) + usage.total_tokens

            # Keep history
            self.history.append(usage)

            from ..utils.timing import current_llm_stage
            stage = current_llm_stage() or "other"
            self.calls_by_stage[stage] = self.calls_by_stage.get(stage, 0) + 1

    def stage_calls(self) -> Dict[str, int]:
        """LLM calls per stage label (a copy; thread-safe)."""
        with self._lock:
            return dict(self.calls_by_stage)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
            "calls_by_model": self.calls_by_model,
            "tokens_by_model": self.tokens_by_model,
        }

    def get_summary(self, language: str = "en") -> str:
        """Get a human-readable summary of token usage."""
        if language == "ja":
            lines = [
                "=== トークン使用量 ===",
                f"総トークン数: {self.total_tokens:,}",
                f"  - 入力: {self.total_prompt_tokens:,}",
                f"  - 出力: {self.total_completion_tokens:,}",
                f"API呼び出し回数: {self.total_calls}",
            ]
            if self.tokens_by_model:
                lines.append("モデル別:")
                for model, tokens in sorted(self.tokens_by_model.items(),
                                            key=lambda x: x[1], reverse=True):
                    calls = self.calls_by_model.get(model, 0)
                    lines.append(f"  {model}: {tokens:,} tokens ({calls} calls)")
        else:
            lines = [
                "=== Token Usage ===",
                f"Total tokens: {self.total_tokens:,}",
                f"  - Input: {self.total_prompt_tokens:,}",
                f"  - Output: {self.total_completion_tokens:,}",
                f"API calls: {self.total_calls}",
            ]
            if self.tokens_by_model:
                lines.append("By model:")
                for model, tokens in sorted(self.tokens_by_model.items(),
                                            key=lambda x: x[1], reverse=True):
                    calls = self.calls_by_model.get(model, 0)
                    lines.append(f"  {model}: {tokens:,} tokens ({calls} calls)")

        return "\n".join(lines)

    def reset(self) -> None:
        """Reset all statistics (thread-safe)."""
        with self._lock:
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0
            self.total_tokens = 0
            self.total_calls = 0
            self.calls_by_model.clear()
            self.tokens_by_model.clear()
            self.history.clear()
            self.calls_by_stage.clear()


# Global token usage tracker (process-wide aggregate).
#
# Per-run isolation: each research run can attach its OWN
# TokenUsageStats to its LLM clients (client.token_stats). Clients then
# record into BOTH the run-local stats and this global aggregate, so:
# - parallel Web UI jobs never mix their per-job numbers, and
# - one job calling reset_token_stats() only clears the global
#   aggregate, never another job's run-local statistics.
_global_token_stats = TokenUsageStats()


def get_token_stats() -> TokenUsageStats:
    """Get the global token usage statistics."""
    return _global_token_stats


def reset_token_stats() -> None:
    """Reset the global token usage statistics."""
    _global_token_stats.reset()


def record_usage(client, token_usage: TokenUsage) -> None:
    """Record usage into the client's run-local stats (if attached) and
    the process-wide aggregate."""
    run_stats = getattr(client, "token_stats", None)
    if run_stats is not None:
        run_stats.add_usage(token_usage)
    _global_token_stats.add_usage(token_usage)


@dataclass
class LLMResponse:
    """Response from LLM API."""
    content: str
    model: str
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: Optional[str] = None
    raw_response: Optional[Any] = None

    @property
    def total_tokens(self) -> int:
        """Get total tokens used."""
        return self.usage.get("total_tokens", 0)


class BaseLLMClient(ABC):
    """Abstract base class for LLM API clients."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        max_tokens_limit: int = 200_000,
    ):
        """
        Initialize the LLM client.

        Args:
            api_key: API key for the provider
            model: Model name to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response (default: 8192)
            max_tokens_limit: Upper bound for auto-retry on truncation (default: 200000)
        """
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_tokens_limit = max_tokens_limit
        self._client = None
        # Optional run-scoped concurrency limiter (utils.concurrency
        # RunLimits), attached by DeepResearchTool.run(). A permit is
        # taken ONLY around the leaf HTTP/SDK call.
        self.concurrency_limiter = None
        # Optional run-local TokenUsageStats (per-job isolation)
        self.token_stats = None

    @contextmanager
    def _leaf_permit(self):
        """Composed run+process permit around one leaf API call."""
        from ..utils.concurrency import maybe_permit, track_activity
        check = getattr(self, 'cancel_check', lambda: None)
        check()
        with maybe_permit(self.concurrency_limiter):
            check()
            # measured in-flight LLM requests (the UI shows 設定 vs 実測)
            with track_activity("llm"):
                yield

    # --- transient failures ------------------------------------------------
    # One retry policy for the hosted providers: the SDK clients are
    # created with max_retries=0 (their own 2 retries used to multiply
    # ours), and connection errors, timeouts, rate limits (429) and
    # server errors (5xx) are retried HERE with backoff (run-scoped
    # settings from config.api), the cancel check honoured around the
    # wait, the concurrency permit released while waiting.
    retry_attempts: int = 3
    retry_backoff_seconds: float = 2.0
    _TRANSIENT_NAMES = (
        "APIConnectionError", "APITimeoutError", "ConnectionError",
        "ConnectTimeout", "ReadTimeout", "Timeout", "ChunkedEncodingError",
        "RemoteProtocolError", "ReadError", "WriteError", "ConnectError",
        "ServerDisconnectedError", "IncompleteRead", "RemoteDisconnected",
        "RateLimitError", "InternalServerError", "ServiceUnavailableError",
    )
    _TRANSIENT_STATUS = (408, 409, 429)

    @classmethod
    def is_transient_error(cls, exc: BaseException) -> bool:
        """A failure worth retrying: network-level, a rate limit or a
        server-side 5xx — never an auth, validation or quota refusal
        (4xx other than 408/409/429)."""
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            return status in cls._TRANSIENT_STATUS or status >= 500
        for klass in type(exc).__mro__:
            if klass.__name__ in cls._TRANSIENT_NAMES:
                return True
        return isinstance(exc, (ConnectionError, TimeoutError))

    def _leaf_call(self, fn, *, label: str = "LLM request"):
        """fn() under one leaf concurrency permit, retried on transient
        errors; the permit is taken per attempt so a backoff wait never
        holds a slot other workers (or other jobs) could use."""
        def attempt():
            with self._leaf_permit():
                return fn()
        return self._call_with_retry(attempt, label=label)

    def _call_with_retry(self, fn, *, label: str = "LLM request"):
        """fn() with bounded retries on transient network errors."""
        import random
        import time as _time
        attempts = max(0, int(getattr(self, "retry_attempts", 3) or 0))
        backoff = float(getattr(self, "retry_backoff_seconds", 2.0) or 0.0)
        check = getattr(self, "cancel_check", lambda: None)
        last: Optional[BaseException] = None
        for attempt in range(attempts + 1):
            try:
                return fn()
            except Exception as e:                       # noqa: BLE001
                if not BaseLLMClient.is_transient_error(e) or attempt >= attempts:
                    raise
                last = e
                check()                                  # no wait after a cancel
                delay = backoff * (2 ** attempt) + random.uniform(0, 0.5)
                print(f"[LLM] {label} failed ({type(e).__name__}); "
                      f"retry {attempt + 1}/{attempts} in {delay:.1f}s")
                _time.sleep(delay)
                check()                                  # a cancel ends the wait
        raise last  # pragma: no cover (loop always returns or raises)

    def _record_usage(self, token_usage) -> None:
        """Record usage into run-local (if attached) + global stats."""
        record_usage(self, token_usage)

    def _sanitize_error(self, exc) -> str:
        """Error text with the API key scrubbed — keys never reach logs."""
        text = str(exc)
        if self.api_key:
            text = text.replace(self.api_key, "***")
        return text

    @abstractmethod
    def _initialize_client(self) -> None:
        """Initialize the underlying API client."""
        pass

    @abstractmethod
    def chat(
        self,
        messages: List[Message],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Send a chat completion request.

        Args:
            messages: List of conversation messages
            system_prompt: Optional system prompt
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse with the model's response
        """
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate text from a single prompt.

        Args:
            prompt: The input prompt
            system_prompt: Optional system prompt
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse with the model's response
        """
        pass

    def generate_with_images(
        self,
        prompt: str,
        images: List[bytes],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 600,
    ) -> LLMResponse:
        """Answer ``prompt`` about one or more images (encoded image bytes).

        Only the local client implements it (an image-reading model on a
        local server). Every other client refuses: images are never sent
        to a cloud service by this tool."""
        raise NotImplementedError("この接続先は画像を扱えません")

    def analyze_research_query(self, query: str, context: str = "") -> LLMResponse:
        """
        Analyze a research query and generate structured research plan.

        Args:
            query: The research query/topic
            context: Additional context or requirements

        Returns:
            LLMResponse with analysis and plan
        """
        system_prompt = """You are a research analyst assistant. Your task is to analyze research queries
and create structured research plans. For each query, you should:
1. Identify the main research topic and subtopics
2. Generate a table of contents for the final report
3. Create a list of search queries to gather information
4. Identify key terms and concepts to investigate

Respond in a structured JSON format."""

        prompt = f"""Research Query: {query}

Additional Context: {context if context else "None provided"}

Please analyze this research query and provide:
1. A structured table of contents for the research report
2. A list of search queries (in order of priority)
3. Key terms and concepts to investigate
4. Potential sources of information to explore

Respond in JSON format with the following structure:
{{
    "title": "Report title",
    "table_of_contents": [
        {{"section": "1", "title": "Section title", "subsections": []}},
        ...
    ],
    "search_queries": ["query1", "query2", ...],
    "key_terms": ["term1", "term2", ...],
    "suggested_sources": ["source1", "source2", ...]
}}"""

        return self.generate(prompt, system_prompt=system_prompt)

    def synthesize_information(
        self,
        section_title: str,
        gathered_info: List[Dict[str, Any]],
        requirements: str = ""
    ) -> LLMResponse:
        """
        Synthesize gathered information into coherent content.

        Args:
            section_title: Title of the section being written
            gathered_info: List of information items with sources
            requirements: Original research requirements

        Returns:
            LLMResponse with synthesized content
        """
        system_prompt = """You are a research writer. Your task is to synthesize information from multiple sources
into coherent, well-structured content. Always:
1. Clearly distinguish between factual information (with citations) and analysis/interpretation
2. Use [SOURCE: X] notation for direct citations
3. Use [ANALYSIS] notation for your interpretations or inferences
4. Maintain academic writing standards"""

        info_text = "\n\n".join([
            f"Source {i+1} ({item.get('url', 'Unknown source')}):\n{item.get('content', '')}"
            for i, item in enumerate(gathered_info)
        ])

        prompt = f"""Section Title: {section_title}

Research Requirements: {requirements if requirements else "General research"}

Gathered Information:
{info_text}

Please synthesize this information into a coherent section for the research report.
- Clearly cite sources using [SOURCE: N] notation
- Mark your own analysis/interpretation with [ANALYSIS] notation
- Identify any gaps in the information that need further research"""

        return self.generate(prompt, system_prompt=system_prompt)

    def generate_search_queries(
        self,
        topic: str,
        existing_info: str = "",
        gaps: List[str] = None
    ) -> LLMResponse:
        """
        Generate additional search queries based on research progress.

        Args:
            topic: The research topic
            existing_info: Summary of already gathered information
            gaps: Identified information gaps

        Returns:
            LLMResponse with new search queries
        """
        system_prompt = """You are a research assistant specializing in query generation.
Generate specific, targeted search queries that will help fill information gaps
and deepen understanding of the research topic."""

        gaps_text = "\n".join(gaps) if gaps else "Not yet identified"

        prompt = f"""Research Topic: {topic}

Information Already Gathered:
{existing_info if existing_info else "Initial research phase"}

Identified Information Gaps:
{gaps_text}

Generate 5-10 specific search queries that will help:
1. Fill the identified gaps
2. Find supporting evidence
3. Explore different perspectives
4. Verify existing information

Return as a JSON array of search queries."""

        return self.generate(prompt, system_prompt=system_prompt)

    def verify_information(
        self,
        content: str,
        sources: List[Dict[str, Any]]
    ) -> LLMResponse:
        """
        Verify information for potential hallucinations.

        Args:
            content: The content to verify
            sources: Source information for reference

        Returns:
            LLMResponse with verification results
        """
        system_prompt = """You are a fact-checking assistant. Your task is to identify:
1. Claims that are well-supported by the provided sources
2. Claims that may be inaccurate or unsupported
3. Potential hallucinations or unsupported inferences
4. Areas requiring additional verification

Be thorough and skeptical. Rate confidence levels for each claim."""

        sources_text = "\n".join([
            f"Source {i+1}: {s.get('url', 'Unknown')}\n{s.get('content', '')[:500]}..."
            for i, s in enumerate(sources)
        ])

        prompt = f"""Content to Verify:
{content}

Available Sources:
{sources_text}

Please verify this content and provide:
1. A list of claims with confidence ratings (HIGH/MEDIUM/LOW/UNSUPPORTED)
2. Potential hallucinations or unsupported statements
3. Recommendations for additional verification

Return in JSON format:
{{
    "verified_claims": [{{"claim": "...", "confidence": "HIGH/MEDIUM/LOW", "source_reference": "..."}}],
    "potential_hallucinations": [{{"statement": "...", "reason": "..."}}],
    "verification_recommendations": ["..."]
}}"""

        return self.generate(prompt, system_prompt=system_prompt)

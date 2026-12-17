"""
Local LLM Client - Support for local LLM servers (Ollama, vLLM, etc.)

Supports:
- Ollama (for Llama models)
- vLLM (for gpt-oss-20b, gpt-oss-120b)
- Any OpenAI-compatible API endpoint
"""

import os
import json
import math
import re
import threading
import time
from typing import Optional, List, Dict, Any

from .base import (
    BaseLLMClient,
    LLMResponse,
    Message,
    MessageRole,
    TokenUsage,
    get_token_stats,
)


class LocalLLMBackend:
    """Supported local LLM backends."""
    OLLAMA = "ollama"
    VLLM = "vllm"
    OPENAI_COMPATIBLE = "openai_compatible"


# Default models for each backend
DEFAULT_MODELS = {
    LocalLLMBackend.OLLAMA: "llama3.1:8b",
    LocalLLMBackend.VLLM: "gpt-oss-20b",
    LocalLLMBackend.OPENAI_COMPATIBLE: "gpt-oss-20b",
}

# Default endpoints for each backend
DEFAULT_ENDPOINTS = {
    LocalLLMBackend.OLLAMA: "http://localhost:11434",
    LocalLLMBackend.VLLM: "http://localhost:8000",
    LocalLLMBackend.OPENAI_COMPATIBLE: "http://localhost:8000",
}

# Known model mappings
KNOWN_MODELS = {
    # Llama models (Ollama)
    "llama": "llama3.1:8b",
    "llama2": "llama2:7b",
    "llama3": "llama3.1:8b",
    "llama3.1": "llama3.1:8b",
    "llama3.1:8b": "llama3.1:8b",
    "llama3.1:70b": "llama3.1:70b",
    "llama3.2": "llama3.2:3b",
    "codellama": "codellama:7b",

    # GPT-OSS models (vLLM or OpenAI-compatible)
    "gpt-oss-20b": "gpt-oss-20b",
    "gpt-oss-120b": "gpt-oss-120b",

    # Other common local models
    "mistral": "mistral:7b",
    "mixtral": "mixtral:8x7b",
    "phi": "phi3:mini",
    "qwen": "qwen2:7b",
    "gemma": "gemma2:9b",
}


class LocalLLMClient(BaseLLMClient):
    """
    Client for local LLM servers.

    Supports Ollama, vLLM, and any OpenAI-compatible API endpoint.

    Example usage:
        # Using Ollama with Llama
        client = LocalLLMClient(
            model="llama3.1:8b",
            backend="ollama",
            base_url="http://localhost:11434",
        )

        # Using vLLM with gpt-oss-20b
        client = LocalLLMClient(
            model="gpt-oss-20b",
            backend="vllm",
            base_url="http://localhost:8000",
        )
    """

    def __init__(
        self,
        model: str = None,
        backend: str = None,
        base_url: str = None,
        api_key: str = None,  # Some local servers may require auth
        temperature: float = 0.7,
        max_tokens: int = 8192,
        max_tokens_limit: int = 200_000,
        timeout: float = 600,
        http_proxy: str = None,
        https_proxy: str = None,
        verify_ssl: bool = True,
        max_concurrency: int = 1,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
    ):
        """
        Initialize LocalLLMClient.

        Args:
            model: Model name (e.g., "llama3.1:8b", "gpt-oss-20b")
            backend: Backend type ("ollama", "vllm", "openai_compatible")
            base_url: Base URL of the local LLM server
            api_key: Optional API key for authentication
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            max_tokens_limit: Retained for compatibility; incomplete generations
                are not automatically repeated by this client.
            timeout: Maximum read inactivity in seconds, including first-token
                wait. Streaming generations may take longer in total.
            http_proxy: HTTP proxy URL
            https_proxy: HTTPS proxy URL
            verify_ssl: Verify SSL certificates
            think: Thinking mode of the model. None (default) sends nothing
                (a model without thinking support rejects the setting);
                True / False is sent as Ollama's top-level "think" or as
                chat_template_kwargs.enable_thinking on an
                OpenAI-compatible server
            num_ctx: Context window for Ollama's native API
                (options.num_ctx); None (default) sends nothing
        """
        if think is not None and not isinstance(think, bool):
            raise ValueError("Local LLM think must be True, False or None")
        if num_ctx is not None and (isinstance(num_ctx, bool) or not isinstance(num_ctx, int)
                                    or num_ctx < 1):
            raise ValueError("Local LLM num_ctx must be a positive integer")
        self.think = think
        self.num_ctx = num_ctx
        # Detect backend from model name if not specified
        if backend is None:
            backend = self._detect_backend(model)

        self.backend = backend

        # Resolve model name
        if model:
            self.model = KNOWN_MODELS.get(model.lower(), model)
        else:
            self.model = DEFAULT_MODELS.get(backend, "llama3.1:8b")

        # Set base URL
        if base_url:
            self.base_url = base_url.rstrip("/")
        else:
            self.base_url = os.getenv(
                "LOCAL_LLM_BASE_URL",
                DEFAULT_ENDPOINTS.get(backend, "http://localhost:8000")
            )

        self._warn_ollama_v1_settings()
        self.api_key = api_key or os.getenv("LOCAL_LLM_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_tokens_limit = max_tokens_limit
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("Local LLM timeout must be a positive finite number")
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Local LLM timeout must be a positive finite number")
        self._http_proxy = http_proxy
        self._https_proxy = https_proxy
        self._verify_ssl = verify_ssl

        self._client = None
        # base-class attributes (this __init__ does not chain to super)
        self.concurrency_limiter = None
        self.token_stats = None
        # Serialize local inference by default; explicit larger caps are honored.
        # acquired IN ADDITION to the app-wide leaf permit around each
        # request (a llama.cpp box may only handle 1-2 parallel calls)
        if max_concurrency is not None and (
                isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int)
                or max_concurrency < 1):
            raise ValueError("Local LLM concurrency must be a positive integer")
        self._local_sem = (threading.BoundedSemaphore(max_concurrency)
                           if max_concurrency is not None else None)
        # configured per-client cap (None = no client-side cap); shown in
        # the UI next to the measured in-flight count
        self.max_concurrency = max_concurrency
        # requests.Session is NOT documented as thread-safe for concurrent
        # use; parallel workers each get a thread-local Session built with
        # the same proxies/verify/header configuration
        self._thread_local = threading.local()
        self._initialize_client()

    def _detect_backend(self, model: str) -> str:
        """Detect backend from model name."""
        if model is None:
            return LocalLLMBackend.OLLAMA

        model_lower = model.lower()

        # Llama models typically use Ollama
        if any(x in model_lower for x in ["llama", "mistral", "mixtral", "phi", "qwen", "gemma", "codellama"]):
            return LocalLLMBackend.OLLAMA

        # GPT-OSS models typically use vLLM
        if "gpt-oss" in model_lower:
            return LocalLLMBackend.VLLM

        # Default to OpenAI-compatible
        return LocalLLMBackend.OPENAI_COMPATIBLE

    def _build_session(self):
        """Build one configured requests.Session (proxies/TLS/auth)."""
        import requests
        session = requests.Session()

        # Set up proxies if provided
        if self._http_proxy or self._https_proxy:
            session.proxies = {}
            if self._http_proxy:
                session.proxies["http"] = self._http_proxy
            if self._https_proxy:
                session.proxies["https"] = self._https_proxy

        session.verify = self._verify_ssl

        # Set up headers
        session.headers.update({
            "Content-Type": "application/json",
        })
        if self.api_key:
            session.headers["Authorization"] = f"Bearer {self.api_key}"
        return session

    @property
    def _session(self):
        """Thread-local Session: safe under parallel workers.

        requests.Session is not guaranteed thread-safe for concurrent
        requests, so each worker thread lazily gets its own Session with
        identical configuration.
        """
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = self._build_session()
            self._thread_local.session = session
        return session

    def _initialize_client(self) -> None:
        """Initialize the HTTP client (validates that requests exists)."""
        try:
            import requests  # noqa: F401
        except ImportError:
            raise ImportError("requests library is required for LocalLLMClient")
        # Build the calling thread's session eagerly so configuration
        # errors surface at construction time
        _ = self._session

    # HTTP statuses retried with exponential backoff + jitter
    _RETRY_STATUSES = {429, 502, 503, 504}
    _MAX_RETRIES = 3

    @staticmethod
    def _connection_never_established(exc) -> bool:
        """True when the TCP connection was refused / could not be made
        (urllib3 NewConnectionError, ConnectionRefusedError) anywhere in
        the exception chain — the request never reached the server."""
        seen = set()
        stack = [exc]
        while stack:
            e = stack.pop()
            if e is None or id(e) in seen:
                continue
            seen.add(id(e))
            if isinstance(e, ConnectionRefusedError) or \
                    type(e).__name__ in ("NewConnectionError", "ConnectionRefusedError"):
                return True
            text = str(e)
            if "NewConnectionError" in text or "Connection refused" in text:
                return True
            stack.append(getattr(e, "__cause__", None))
            stack.append(getattr(e, "__context__", None))
            stack.extend(a for a in getattr(e, "args", ()) if isinstance(a, BaseException))
        return False

    def _post_with_retry(self, url: str, payload: dict):
        """Consume one completion while holding its inference permits.

        Only connection-establishment timeouts and explicit transient HTTP
        responses are retried. After a read timeout/disconnect the server may
        still be generating, so resending the request could duplicate work.
        """
        import random
        import requests

        from contextlib import nullcontext
        last_error = None
        for attempt in range(self._MAX_RETRIES + 1):
            response = None
            try:
                # per-client cap (small local servers) + app-wide permit
                with (self._local_sem or nullcontext()):
                    with self._leaf_permit():
                        try:
                            response = self._session.post(
                                url, json=payload, stream=True,
                                timeout=(min(10.0, self.timeout), self.timeout))
                            if response.status_code in self._RETRY_STATUSES:
                                last_error = RuntimeError(
                                    f"HTTP {response.status_code} from local LLM server")
                            else:
                                response.raise_for_status()
                                return self._read_completion(response)
                        finally:
                            if response is not None:
                                response.close()
            except requests.ConnectTimeout as e:
                if response is not None:
                    raise RuntimeError(
                        "Local LLM response was interrupted; request was not retried. "
                        f"Details: {self._sanitize_error(e)}") from e
                # No connection was established, so there is no generation to
                # duplicate. Do not apply this retry to general ConnectionError.
                last_error = e
            except requests.ReadTimeout as e:
                raise RuntimeError(
                    f"Local LLM read inactivity exceeded {self.timeout:g}s. "
                    "The server may still be generating; request was not retried. "
                    "Check model load/queue status or increase local_timeout. "
                    f"Details: {self._sanitize_error(e)}") from e
            except requests.ConnectionError as e:
                # Only a connection that was NEVER established (refused /
                # no route: urllib3 NewConnectionError, e.g. the local
                # server is restarting) is retried — the server never saw
                # the request, so nothing can be duplicated. A drop after
                # the connect (reset / disconnect, with or without a
                # response) is ambiguous and is not retried.
                if response is None and self._connection_never_established(e):
                    last_error = e
                else:
                    raise RuntimeError(
                        "Local LLM request or response failed; request was not retried. "
                        f"Details: {self._sanitize_error(e)}") from e
            except requests.RequestException as e:
                raise RuntimeError(
                    "Local LLM request or response failed; request was not retried. "
                    f"Details: {self._sanitize_error(e)}") from e
            if attempt < self._MAX_RETRIES:
                getattr(self, "cancel_check", lambda: None)()
                delay = (2 ** attempt) * 0.8 + random.uniform(0, 0.4)
                time.sleep(delay)
        raise RuntimeError(
            f"local LLM request failed after {self._MAX_RETRIES + 1} "
            f"attempts: {self._sanitize_error(last_error)}")

    def _read_completion(self, response) -> dict:
        """Return a normal completion envelope from JSON, SSE, or NDJSON."""
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type == "application/json" or content_type.endswith("+json"):
            # Some compatible servers ignore stream=True. A complete normal
            # response is acceptable, but a truncated JSON body is never used.
            data = response.json()
            getattr(self, "cancel_check", lambda: None)()
            self._validate_completion(data)
            return data
        if self._use_openai_routing():
            return self._read_openai_stream(response)
        return self._read_ollama_stream(response)

    def _response_lines(self, response):
        # Decode each full line as UTF-8 instead of requests' text/* fallback
        # encoding; SSE and NDJSON can contain Japanese text and split bytes.
        for raw in response.iter_lines(chunk_size=128, decode_unicode=False):
            getattr(self, "cancel_check", lambda: None)()
            yield raw.decode("utf-8") if isinstance(raw, bytes) else raw
        getattr(self, "cancel_check", lambda: None)()

    @staticmethod
    def _event_json(payload: str) -> dict:
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, TypeError) as e:
            raise RuntimeError("Invalid JSON in local LLM stream; partial output discarded") from e
        if not isinstance(data, dict):
            raise RuntimeError("Invalid local LLM response object; partial output discarded")
        if data.get("error"):
            raise RuntimeError(f"Local LLM server error: {data['error']}")
        return data

    def _sse_payloads(self, response):
        lines = []
        first_line = True
        for line in self._response_lines(response):
            if first_line:
                line = line.lstrip("\ufeff")
                first_line = False
            if not line:
                if lines:
                    yield "\n".join(lines)
                    lines = []
                continue
            # SSE comments/heartbeats and event/id/retry fields have no token
            # data. Join multiple data: fields in the same event per SSE rules.
            if line.startswith("data:"):
                value = line[5:]
                lines.append(value[1:] if value.startswith(" ") else value)
            elif line == "data":
                lines.append("")
        if lines:
            yield "\n".join(lines)

    def _read_openai_stream(self, response) -> dict:
        content = []
        finish_reason = None
        completed = False
        envelope = {"model": self.model}
        for payload in self._sse_payloads(response):
            if payload.strip() == "[DONE]":
                completed = True
                break
            data = self._event_json(payload)
            for key in ("id", "created", "model", "system_fingerprint"):
                if key in data:
                    envelope[key] = data[key]
            if data.get("usage") is not None:
                if not isinstance(data["usage"], dict):
                    raise RuntimeError("Invalid usage in local LLM stream")
                envelope["usage"] = data["usage"]
            choices = data.get("choices", [])
            if not isinstance(choices, list):
                raise RuntimeError("Invalid choices in local LLM stream")
            for choice in choices:
                if not isinstance(choice, dict):
                    raise RuntimeError("Invalid choice in local LLM stream")
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    raise RuntimeError("Invalid delta in local LLM stream")
                token = delta.get("content")
                if token is not None:
                    if not isinstance(token, str):
                        raise RuntimeError("Invalid text in local LLM stream")
                    content.append(token)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
        if not completed or not finish_reason:
            raise RuntimeError(
                "Incomplete local LLM stream (missing completion marker or finish reason); "
                "partial output discarded and request was not retried")
        envelope["choices"] = [{
            "index": 0, "message": {"role": "assistant", "content": "".join(content)},
            "finish_reason": finish_reason,
        }]
        return envelope

    def _read_ollama_stream(self, response) -> dict:
        content = []
        for line in self._response_lines(response):
            if not line.strip():
                continue
            data = self._event_json(line)
            message = data.get("message") or {}
            if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
                raise RuntimeError("Invalid message in local LLM stream")
            content.append(message.get("content", ""))
            if data.get("done") is True:
                data["message"] = {**message, "role": "assistant", "content": "".join(content)}
                return data
        raise RuntimeError(
            "Incomplete local LLM stream (missing done=true); "
            "partial output discarded and request was not retried")

    def _validate_completion(self, data: dict) -> None:
        if not isinstance(data, dict):
            raise RuntimeError("Invalid local LLM completion object")
        if data.get("error"):
            raise RuntimeError(f"Local LLM server error: {data['error']}")
        if self._use_openai_routing():
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise RuntimeError("Incomplete local LLM JSON response: missing choices")
            message = choices[0].get("message")
            if (not isinstance(message, dict) or not isinstance(message.get("content"), str)
                    or not choices[0].get("finish_reason")):
                raise RuntimeError("Incomplete local LLM JSON response: missing message or finish reason")
        else:
            message = data.get("message")
            if (data.get("done") is not True or not isinstance(message, dict)
                    or not isinstance(message.get("content"), str)):
                raise RuntimeError("Incomplete local LLM JSON response: missing message or done=true")

    def _base_has_version_segment(self) -> bool:
        """Whether base_url already ends with a REST version segment (/v1, /v2...)."""
        import re
        return bool(re.search(r"/v\d+$", self.base_url))

    def _warn_ollama_v1_settings(self) -> None:
        """think / num_ctx with an Ollama server reached through /v1: the
        OpenAI-compatible route cannot carry num_ctx, and think goes out as
        chat_template_kwargs (which Ollama's /v1 may ignore). Said once."""
        if self.backend != LocalLLMBackend.OLLAMA or not self._base_has_version_segment():
            return
        if self.num_ctx is not None:
            print("[LocalLLM] 注意: local_num_ctx は Ollama のネイティブ API にだけ送られます。"
                  f"サーバーURL が {self.base_url} のように /v1 で終わるため送信されません"
                  "（URL から /v1 を外すと有効になります）。")
        if self.think is not None:
            print("[LocalLLM] 注意: サーバーURL が /v1 で終わるため、local_think は OpenAI 互換の形式"
                  "（chat_template_kwargs.enable_thinking）で送ります。Ollama で確実に切り替えるには"
                  " URL から /v1 を外してください。")

    def _use_openai_routing(self) -> bool:
        """Whether to use the OpenAI-compatible /chat/completions endpoint.

        vLLM / openai_compatible always use it. Ollama normally uses its
        native /api/* endpoints, but when the user points base_url at a
        versioned REST path (e.g. http://host/v1) they mean an
        OpenAI-compatible server (this also matches Ollama's own OpenAI
        compatibility layer), so route accordingly.
        """
        if self.backend != LocalLLMBackend.OLLAMA:
            return True
        return self._base_has_version_segment()

    def _get_api_url(self, endpoint: str) -> str:
        """Get the full API URL based on backend type.

        Handles a base_url that already includes the version segment so we
        never emit a doubled path like `/v1/v1/chat/completions`.
        """
        import re
        base = self.base_url.rstrip("/")

        if self._use_openai_routing():
            # OpenAI-compatible: <base>/v1/chat/completions, but if the base
            # already ends with /v1 (or /vN) just append chat/completions so
            # http://host/v1 -> http://host/v1/chat/completions (not /v1/v1/...)
            if self._base_has_version_segment():
                return f"{base}/chat/completions"
            return f"{base}/v1/chat/completions"

        # Ollama native API uses /api/chat and /api/generate. Strip an
        # accidental trailing /vN so http://host/v1 still resolves correctly.
        base = re.sub(r"/v\d+$", "", base)
        if endpoint == "chat":
            return f"{base}/api/chat"
        return f"{base}/api/generate"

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
            **kwargs: Additional parameters

        Returns:
            LLMResponse with the model's response
        """
        # Build message list
        api_messages = []

        if system_prompt:
            api_messages.append({
                "role": "system",
                "content": system_prompt,
            })

        for msg in messages:
            api_messages.append({
                "role": msg.role.value if isinstance(msg.role, MessageRole) else msg.role,
                "content": msg.content,
            })

        return self._send_chat_request(api_messages, **kwargs)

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
            **kwargs: Additional parameters

        Returns:
            LLMResponse with the model's response
        """
        messages = [Message(role=MessageRole.USER, content=prompt)]
        return self.chat(messages, system_prompt=system_prompt, **kwargs)

    @staticmethod
    def _image_mime(data: bytes) -> str:
        """Media type of encoded image bytes (by signature; PNG otherwise)."""
        if data[:3] == b"\xff\xd8\xff":
            return "image/jpeg"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return "image/gif"
        return "image/png"

    def generate_with_images(
        self,
        prompt: str,
        images: List[bytes],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 600,
    ) -> LLMResponse:
        """Ask an image-reading model (VLM) on the local server about images.

        The images travel inside the user message, in the format of the
        endpoint the client routes to:
        - Ollama native /api/chat: ``{"role": "user", "content": prompt,
          "images": [base64, ...]}``;
        - OpenAI-compatible /chat/completions: ``content`` is a list of a
          text part and ``image_url`` parts holding data URLs.
        The request goes through ``_send_chat_request`` like any text
        request, so usage recording, the LLM stage label, the concurrency
        limiter, retries and the cancel check all apply. The payload's
        top-level keys are those of a text request."""
        import base64

        if isinstance(images, (bytes, bytearray)):
            images = [images]
        blobs = [bytes(b) for b in (images or []) if isinstance(b, (bytes, bytearray)) and b]
        if not blobs or len(blobs) != len(images):
            raise ValueError("画像のデータがありません")
        encoded = [(self._image_mime(b), base64.b64encode(b).decode("ascii")) for b in blobs]

        api_messages: List[Dict[str, Any]] = []
        if system_prompt:
            api_messages.append({"role": "system", "content": system_prompt})
        if self._use_openai_routing():
            parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            parts.extend({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                         for mime, b64 in encoded)
            api_messages.append({"role": "user", "content": parts})
        else:
            api_messages.append({"role": "user", "content": prompt,
                                 "images": [b64 for _mime, b64 in encoded]})
        return self._send_chat_request(api_messages, temperature=temperature,
                                       max_tokens=max_tokens)

    _THINK_LEAD = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL | re.IGNORECASE)

    @classmethod
    def _strip_think(cls, content: str) -> str:
        """The reply without a thinking-model's <think>...</think> block
        (it would break the JSON parsing downstream).

        Only a block at the START of the reply is the model's thinking;
        an answer that merely mentions the tags further on is returned as
        written. Also covered: a reply that starts inside the block (the
        chat template opened <think>, so only </think> is in the text —
        taken as thinking unless the text before it already looks like the
        answer: JSON or a code fence) and a leading block that never
        closes (generation stopped while thinking: the answer was never
        written, so nothing is left)."""
        if not isinstance(content, str) or "think>" not in content.lower():
            return content
        text, n, changed = content, 1, False
        while n:                                   # several leading blocks
            text, n = cls._THINK_LEAD.subn("", text, count=1)
            changed = changed or bool(n)
        lower = text.lower()
        if lower.lstrip().startswith("<think>"):
            return ""                              # never closed: no answer
        close = lower.find("</think>")
        if close != -1 and "<think>" not in lower[:close] \
                and not lower.lstrip().startswith(("{", "[", "```")):
            text, changed = text[close + len("</think>"):], True
        if not changed:
            return content                         # tags only inside the answer
        return text.strip()

    def _send_chat_request(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """Send chat request to the local LLM server."""

        # Route by the same rule used for URL building so the payload format
        # (Ollama-native vs OpenAI-compatible) always matches the endpoint.
        if self._use_openai_routing():
            return self._send_openai_compatible_request(messages, **kwargs)
        else:
            return self._send_ollama_request(messages, **kwargs)

    def _send_ollama_request(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """Send request to Ollama server."""
        url = self._get_api_url("chat")

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
            }
        }
        # only when set: a model without thinking support rejects "think"
        if self.think is not None:
            payload["think"] = self.think
        if self.num_ctx is not None:
            payload["options"]["num_ctx"] = self.num_ctx

        try:
            data = self._post_with_retry(url, payload)

            # Extract response
            content = self._strip_think(data.get("message", {}).get("content", ""))

            # Ollama provides eval_count and prompt_eval_count
            prompt_tokens = data.get("prompt_eval_count", 0)
            completion_tokens = data.get("eval_count", 0)
            total_tokens = prompt_tokens + completion_tokens

            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }

            # Record token usage
            token_usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                model=self.model,
            )
            self._record_usage(token_usage)

            return LLMResponse(
                content=content,
                model=self.model,
                usage=usage,
                finish_reason=data.get("done_reason", "stop"),
                raw_response=data,
            )

        except Exception as e:
            # Keep the run's cancellation exception type: job runners use it
            # to distinguish an intentional stop from a transport failure.
            getattr(self, "cancel_check", lambda: None)()
            raise RuntimeError(f"Ollama API error: {self._sanitize_error(e)}")

    def _send_openai_compatible_request(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """Send request to OpenAI-compatible server (vLLM, etc.)."""
        url = self._get_api_url("chat")

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        # only when set: chat templates without the flag may reject it
        if self.think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.think}

        # Add optional parameters
        if "top_p" in kwargs:
            payload["top_p"] = kwargs["top_p"]
        if "frequency_penalty" in kwargs:
            payload["frequency_penalty"] = kwargs["frequency_penalty"]
        if "presence_penalty" in kwargs:
            payload["presence_penalty"] = kwargs["presence_penalty"]

        try:
            data = self._post_with_retry(url, payload)

            # Extract response (OpenAI format)
            choice = data.get("choices", [{}])[0]
            content = self._strip_think(choice.get("message", {}).get("content", ""))

            # Extract usage
            usage_data = data.get("usage", {})
            prompt_tokens = usage_data.get("prompt_tokens", 0)
            completion_tokens = usage_data.get("completion_tokens", 0)
            total_tokens = usage_data.get("total_tokens", prompt_tokens + completion_tokens)

            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }

            # Record token usage
            token_usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                model=data.get("model", self.model),
            )
            self._record_usage(token_usage)

            return LLMResponse(
                content=content,
                model=data.get("model", self.model),
                usage=usage,
                finish_reason=choice.get("finish_reason", "stop"),
                raw_response=data,
            )

        except Exception as e:
            getattr(self, "cancel_check", lambda: None)()
            raise RuntimeError(f"Local LLM API error: {self._sanitize_error(e)}")

    def _models_url(self) -> str:
        """Build the model-list URL, mirroring _get_api_url version handling."""
        import re
        base = self.base_url.rstrip("/")
        if self._use_openai_routing():
            if self._base_has_version_segment():
                return f"{base}/models"
            return f"{base}/v1/models"
        base = re.sub(r"/v\d+$", "", base)
        return f"{base}/api/tags"

    def list_models(self) -> List[str]:
        """
        List available models on the local server.

        Returns:
            List of model names
        """
        url = self._models_url()
        openai_style = self._use_openai_routing()

        try:
            response = self._session.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()

            if openai_style:
                models = [m.get("id", "") for m in data.get("data", [])]
            else:
                models = [m.get("name", "") for m in data.get("models", [])]

            return models

        except Exception as e:
            print(f"Failed to list models: {e}")
            return []

    def is_available(self) -> bool:
        """
        Check if the local LLM server is available.

        Returns:
            True if server is reachable
        """
        try:
            response = self._session.get(self._models_url(), timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def generate_with_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate JSON response (for structured output).

        Args:
            prompt: The input prompt
            system_prompt: Optional system prompt
            **kwargs: Additional parameters

        Returns:
            LLMResponse with JSON content
        """
        # Add JSON instruction to system prompt
        json_system = (system_prompt or "") + "\n\nRespond ONLY with valid JSON, no other text."

        response = self.generate(prompt, system_prompt=json_system, **kwargs)

        # Try to extract JSON from response
        content = response.content.strip()

        # Handle markdown code blocks
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first and last lines (code block markers)
            content = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        # Validate JSON
        try:
            json.loads(content)
            response.content = content
        except json.JSONDecodeError:
            # Try to find JSON in the response
            start = content.find("{")
            end = content.rfind("}") + 1
            if start != -1 and end > start:
                response.content = content[start:end]

        return response

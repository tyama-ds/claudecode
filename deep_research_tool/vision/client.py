"""
The image-reading model (VLM) client: one image per request.

``make_vision_client(api_config)`` builds a LOCAL client from the
``vlm_*`` settings. It is never wrapped in ``DelegatedLLMClient`` (whose
attribute routing would send any public call to the fallback main
model) and there is no fallback to the text model: a failed request comes
back as ``VisionReply.error`` and the caller keeps its own decision.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any, List, Optional

# encoded images larger than this are not decoded at all
MAX_IMAGE_BYTES = 25 * 1024 * 1024
# nor images with more pixels than this (decompression bombs)
MAX_IMAGE_PIXELS = 50_000_000


@dataclass
class VisionReply:
    text: str
    seconds: float
    error: Optional[str] = None


def _is_cancellation(exc: BaseException) -> bool:
    """A run / verification cancel must propagate, never become a reply."""
    try:
        from ..utils.cancellation import RunCancelled
        if isinstance(exc, RunCancelled):
            return True
    except Exception:
        pass
    try:
        from ..verification.runtime import VerificationCancelled
        if isinstance(exc, VerificationCancelled):
            return True
    except Exception:
        pass
    return False


def prepare_image(data: bytes, max_side: int = 1024) -> Optional[bytes]:
    """The image as PNG bytes with its longer side at most ``max_side``
    pixels, or None when it cannot be decoded (or PIL is missing).

    Transparency is flattened on white (a transparent logo would otherwise
    reach the model as black on black); palette, grey, CMYK and 16-bit
    images become RGB; an animation gives its first frame. PNG, JPEG,
    WebP and GIF are read."""
    if not isinstance(data, (bytes, bytearray)) or not data or len(data) > MAX_IMAGE_BYTES:
        return None
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(bytes(data))) as im:
            w, h = im.size
            if w < 1 or h < 1 or w * h > MAX_IMAGE_PIXELS:
                return None
            try:
                im.seek(0)
            except EOFError:
                pass
            im.load()
            if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                out = canvas
            elif im.mode == "RGB":
                out = im.copy()
            elif im.mode.startswith("I;16") or im.mode in ("I", "F"):
                out = im.convert("I").point(lambda v: v * (1 / 256)).convert("L").convert("RGB") \
                    if im.mode != "F" else im.convert("L").convert("RGB")
            else:
                out = im.convert("RGB")
        side = max(16, int(max_side or 1024))
        if max(out.size) > side:
            out.thumbnail((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="PNG", optimize=False)
        return buf.getvalue()
    except Exception:
        # DecompressionBombError, truncated files, unknown formats ...
        return None


class VisionClient:
    """Sends one image and one prompt; never raises on a failed request.

    ``llm`` is the underlying local client (exposed for wiring: stage
    labels, the run's concurrency limiter, the cancel check). A
    ``DelegatedLLMClient`` handed in is unwrapped to its local client so
    that no request can reach the fallback model."""

    def __init__(self, llm, max_side: int = 1024):
        try:
            from ..api.delegation import DelegatedLLMClient
            if isinstance(llm, DelegatedLLMClient):
                llm = llm.delegate
        except Exception:
            pass
        self.llm = llm
        self.max_side = max_side
        # notes about the setup (model-name aliasing); shown by the callers
        self.warnings: List[str] = []

    @property
    def model(self) -> str:
        return str(getattr(self.llm, "model", "") or "")

    @property
    def base_url(self) -> str:
        return str(getattr(self.llm, "base_url", "") or "")

    def ask(self, prompt: str, image: bytes, system: Optional[str] = None,
            max_tokens: int = 600) -> VisionReply:
        t0 = time.monotonic()
        data = prepare_image(image, self.max_side)
        if data is None:
            return VisionReply("", round(time.monotonic() - t0, 3), error="画像を読み込めません")
        try:
            response = self.llm.generate_with_images(
                prompt, [data], system_prompt=system, temperature=0.0, max_tokens=max_tokens)
            text = getattr(response, "content", response)
            if not isinstance(text, str):
                text = "" if text is None else str(text)
            return VisionReply(text, round(time.monotonic() - t0, 3))
        except Exception as e:                      # noqa: BLE001 - reported, never raised
            if _is_cancellation(e):
                raise
            if isinstance(e, NotImplementedError):
                msg = str(e) or "この接続先は画像を扱えません"
            elif isinstance(e, AttributeError) and "generate_with_images" in str(e):
                msg = "この接続先は画像を扱えません"
            else:
                msg = f"{type(e).__name__}: {e}"
            return VisionReply("", round(time.monotonic() - t0, 3), error=msg[:500])


def _value(obj: Any, name: str, default: Any = None) -> Any:
    value = getattr(obj, name, default)
    return getattr(value, "value", value)       # enums (LocalLLMBackend) -> str


def alias_warning(requested: str, built: str) -> Optional[str]:
    """The note shown when the local client replaced the model name
    (KNOWN_MODELS maps a bare "qwen" to the text-only "qwen2:7b")."""
    if not requested or built == requested:
        return None
    return (f"画像モデル名「{requested}」はクライアントで「{built}」に置き換えられました。"
            "画像を読めるモデルの正確な名前（例: qwen2.5vl:7b のようにタグまで）を指定してください。")


def build_vision_client(model: str, *, base_url: Optional[str] = None,
                        backend: Optional[str] = None, timeout: Optional[float] = 180,
                        api_key: Optional[str] = None, http_proxy: Optional[str] = None,
                        https_proxy: Optional[str] = None, verify_ssl: bool = True,
                        max_side: int = 1024) -> VisionClient:
    """A VisionClient on a fresh LOCAL client (one request at a time).
    Raises ValueError / ImportError when the client cannot be built."""
    from ..api import get_client
    model = (model or "").strip()
    if not model:
        raise ValueError("画像モデル（vlm_model）が指定されていません")
    llm = get_client(provider="local", model=model, base_url=base_url or None,
                     backend=backend or None, local_timeout=timeout, local_concurrency=1,
                     api_key=api_key or None, http_proxy=http_proxy or None,
                     https_proxy=https_proxy or None, verify_ssl=verify_ssl is not False)
    client = VisionClient(llm, max_side=max_side)
    note = alias_warning(model, client.model)
    if note:
        client.warnings.append(note)
    return client


def make_vision_client(api_config, proxy=None) -> Optional[VisionClient]:
    """The VisionClient of a run, or None when ``vlm_model`` is empty or the
    client cannot be built (the run then goes on without the VLM; the
    reason is printed).

    ``api_config`` is an ``APIConfig`` (a whole config with ``.api`` is
    accepted too). The client is always ``provider="local"``: base URL
    ``vlm_base_url`` or ``local_base_url``, backend ``vlm_backend`` or
    ``local_backend``, timeout ``vlm_timeout``, key ``local_api_key``,
    concurrency 1. ``proxy`` (a ``ProxyConfig``; default: the config's
    own, if a whole config was given) supplies proxies and TLS checking."""
    api = getattr(api_config, "api", api_config)
    if proxy is None:
        proxy = getattr(api_config, "proxy", None)
    model = str(_value(api, "vlm_model", "") or "").strip()
    if not model:
        return None
    try:
        client = build_vision_client(
            model,
            base_url=_value(api, "vlm_base_url") or _value(api, "local_base_url"),
            backend=_value(api, "vlm_backend") or _value(api, "local_backend"),
            timeout=_value(api, "vlm_timeout", 180) or 180,
            api_key=_value(api, "local_api_key"),
            http_proxy=_value(proxy, "http_proxy") if proxy is not None else None,
            https_proxy=_value(proxy, "https_proxy") if proxy is not None else None,
            verify_ssl=_value(proxy, "verify_ssl", True) if proxy is not None else True,
        )
    except Exception as e:                          # noqa: BLE001 - the VLM is optional
        print(f"[VLM] 画像モデルのクライアントを作れません（画像モデルは使いません）: {e}")
        return None
    for note in client.warnings:
        print(f"[VLM] 注意: {note}")
    return client

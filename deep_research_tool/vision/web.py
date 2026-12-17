"""
Web endpoint handlers of the VLM benchmark (``webui/server.py`` only routes
to them).

- ``start_bench(params)``: POST /api/vlm-bench. Synthetic sets only: no
  path field is read, unknown keys are ignored. The URL rules follow
  /api/llm-parallel-test (a server URL is required; http/https only).
  One background slot: 409 while a bench runs.
- ``bench_status(model, base_url)``: GET /api/vlm-bench[?model=&base_url=].

Results are saved to ``profiles_dir()`` (outside every job folder), so a
later Web job finds the profile of its model and server.
"""

from __future__ import annotations

import re
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

MODEL_PATTERN = r"^[A-Za-z0-9._:/@+-]{1,100}$"
BACKENDS = {"ollama": "ollama", "vllm": "vllm", "openai_compatible": "openai_compatible",
            "openai": "openai_compatible"}
# a whole full set takes minutes; a stuck server must not hold the slot forever
MAX_RUN_SECONDS = 3600

_LOCK = threading.Lock()
_JOB: Dict[str, Any] = {"state": "idle", "progress": "", "result": None, "error": None,
                        "model": None, "base_url_hash": None, "set": None,
                        "started": None, "finished": None}
_THREAD: Optional[threading.Thread] = None


def _model_ok(value: Any) -> Optional[str]:
    try:
        from ..config import VLM_MODEL_PATTERN as pattern
    except Exception:
        pattern = MODEL_PATTERN
    v = value.strip() if isinstance(value, str) else ""
    return v if v and re.match(pattern, v) else None


def _url_ok(value: Any) -> Optional[str]:
    v = value.strip() if isinstance(value, str) else ""
    if not v or len(v) > 500 or any(c.isspace() for c in v):
        return None
    try:
        parsed = urlparse(v)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    return v


def _build_client(model: str, base_url: str, backend: Optional[str], timeout: float,
                  api_key: Optional[str]):
    """The VisionClient of a Web bench (replaced by a fake in tests)."""
    from .client import build_vision_client
    return build_vision_client(model, base_url=base_url, backend=backend, timeout=timeout,
                               api_key=api_key)


def _snapshot() -> Dict[str, Any]:
    with _LOCK:
        return dict(_JOB)


def _run(client, model: str, set_name: str, seed: int, backend: Optional[str]) -> None:
    from .bench import make_result, render_report, run_bench, summary_text
    from .profile import save_profile
    from .synth import make_set
    try:
        notes: list = []
        with tempfile.TemporaryDirectory(prefix="vlm_bench_") as tmp:
            items = make_set(set_name, seed, Path(tmp), notes)
            with _LOCK:
                _JOB["progress"] = f"0/{len(items)}"

            def progress(done: int, total: int, _item_id: str) -> None:
                with _LOCK:
                    _JOB["progress"] = f"{done}/{total}"

            run = run_bench(client, items, progress=progress,
                            deadline=time.monotonic() + MAX_RUN_SECONDS)
        if run.get("unreachable"):
            first = next((e for r in run["per_image"] for e in r.get("errors") or []), "")
            raise ConnectionError("画像モデルのサーバーに接続できません。サーバーの起動と URL を"
                                  f"確かめてください。詳細: {first[:200]}")
        llm = getattr(client, "llm", None)
        result = make_result(run, model=model, base_url=str(getattr(client, "base_url", "") or ""),
                             backend=str(getattr(llm, "backend", "") or backend or ""),
                             set_name=set_name, seed=seed,
                             client_model=str(getattr(client, "model", "") or "") or None, notes=notes,
                             warnings=list(getattr(client, "warnings", []) or []))
        save_profile(result)
        with _LOCK:
            _JOB.update(state="done", finished=datetime.now().replace(microsecond=0).isoformat(),
                        result={"grade": result["grade"], "summary": summary_text(result),
                                "markdown": render_report(result)}, error=None)
    except Exception as e:                      # noqa: BLE001 - shown in the status
        with _LOCK:
            _JOB.update(state="error", finished=datetime.now().replace(microsecond=0).isoformat(),
                        error=str(e)[:500], result=None)


def start_bench(params: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
    """Start a benchmark in the background. Reads only vlm_model,
    vlm_base_url (else local_base_url), vlm_backend (else local_backend),
    local_api_key, vlm_timeout and set ("quick" | "full"). Returns
    (payload, http status): 200 started, 400 bad input, 409 busy."""
    global _THREAD
    params = params if isinstance(params, dict) else {}
    model = _model_ok(params.get("vlm_model"))
    if model is None:
        return ({"error": "画像を読むモデル（VLM）の名前を、英数字と . _ : / @ + - の 100 文字以内で"
                          "入力してください", "field": "vlm_model"}, 400)
    raw_url = params.get("vlm_base_url") or params.get("local_base_url")
    if not raw_url:
        return ({"error": "画像モデル（またはローカルLLM）のサーバーURLを設定してください",
                 "field": "vlm_base_url"}, 400)
    base_url = _url_ok(raw_url)
    if base_url is None:
        field = "vlm_base_url" if params.get("vlm_base_url") else "local_base_url"
        return ({"error": "サーバーURL は http:// または https:// で始まる URL で指定してください",
                 "field": field}, 400)
    raw_backend = params.get("vlm_backend") or params.get("local_backend")
    backend = None
    if raw_backend:
        backend = BACKENDS.get(str(raw_backend).strip().lower())
        if backend is None:
            return ({"error": "接続方式は ollama / vllm / openai_compatible のどれかです",
                     "field": "local_backend"}, 400)
    try:
        timeout = float(params.get("vlm_timeout") or 180)
    except (TypeError, ValueError):
        timeout = 180.0
    timeout = max(10.0, min(timeout, 600.0))
    set_name = params.get("set") or "quick"
    if set_name not in ("quick", "full"):
        return ({"error": "set は quick か full で指定してください", "field": "set"}, 400)
    api_key = params.get("local_api_key") if isinstance(params.get("local_api_key"), str) else None

    from .cli import default_seed
    from .profile import base_url_hash
    from .synth import SET_COUNTS
    with _LOCK:
        if _JOB["state"] == "running":
            return ({"error": "画像モデルの性能を測っている途中です。終わってから実行してください",
                     "state": "running", "progress": _JOB["progress"]}, 409)
        try:
            client = _build_client(model, base_url, backend, timeout, api_key or None)
        except Exception as e:                  # noqa: BLE001 - reported
            return ({"error": f"クライアントを作成できません: {e}", "field": "vlm_model"}, 400)
        seed = default_seed()
        n = sum(SET_COUNTS[set_name].values())
        _JOB.update(state="running", progress=f"0/{n}", result=None, error=None, model=model,
                    base_url_hash=base_url_hash(base_url), set=set_name,
                    started=datetime.now().replace(microsecond=0).isoformat(), finished=None)
        _THREAD = threading.Thread(target=_run, args=(client, model, set_name, seed, backend),
                                   name="vlm-bench", daemon=True)
        _THREAD.start()
    return ({"state": "running", "progress": f"0/{n}", "model": model, "set": set_name,
             "warnings": list(getattr(client, "warnings", []) or [])}, 200)


def bench_status(model: Optional[str] = None, base_url: Optional[str] = None
                 ) -> Tuple[Dict[str, Any], int]:
    """{"state": "idle|running|done|error", "progress": "8/14",
    "result": {"grade", "summary", "markdown"} | None,
    "profile": {"grade", "created", "set", "n_images"} | None} and 200.
    ``profile`` is the saved profile of ``model`` on ``base_url`` (both
    needed); ``result`` is the last finished Web bench."""
    from .profile import load_profile
    job = _snapshot()
    payload: Dict[str, Any] = {
        "state": job["state"], "progress": job["progress"],
        "result": job["result"] if job["state"] == "done" else None,
        "profile": None,
    }
    if job["state"] != "idle":
        payload["model"] = job["model"]
        payload["set"] = job["set"]
    if job["state"] == "error":
        payload["error"] = job["error"]
    m, u = _model_ok(model), _url_ok(base_url)
    if m and u:
        prof = load_profile(m, u)
        if prof:
            payload["profile"] = {"grade": prof.get("grade"), "created": prof.get("created"),
                                  "set": prof.get("set"), "n_images": prof.get("n_images")}
    return payload, 200


def wait_idle(timeout: Optional[float] = None) -> bool:
    """Wait for the background bench to finish (tests and shutdown)."""
    thread = _THREAD
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()

"""
``deep-research vlm-bench``: measure an image-reading model on a LOCAL
server and save its profile (registered by ``cli.py``; this module only
provides the function).

The labelled folder (``--images``) and the past runs (``--past-runs``)
are the only places where folder paths are accepted, and only here on
the command line; the Web endpoint uses synthetic images only.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

BACKENDS = {"ollama": "ollama", "openai": "openai_compatible",
            "openai_compatible": "openai_compatible", "vllm": "vllm"}
EXIT_OK, EXIT_INPUT, EXIT_UNREACHABLE = 0, 1, 2


def default_seed(today: Optional[datetime] = None) -> int:
    """The date as YYYYMMDD: one set per day unless --seed is given."""
    return int((today or datetime.now()).strftime("%Y%m%d"))


def _err(text: str) -> None:
    print(text, file=sys.stderr)


def bench_command(vlm_model, vlm_base_url, backend, api_key, set_name, images_dir, past_runs_dir,
                  timeout, seed, keep_images, as_json) -> int:
    """Run the benchmark and print the Japanese summary (or JSON with
    ``as_json``). Returns 0 when the bench ran, 2 when the server could
    not be reached, 1 on invalid input."""
    from .bench import make_result, run_bench, summary_text
    from .client import build_vision_client
    from .profile import save_profile
    from .synth import folder_items, make_set, past_run_items

    out = sys.stderr if as_json else sys.stdout
    model = (vlm_model or "").strip()
    if not model:
        _err("画像モデル（--vlm-model）を指定してください。例: --vlm-model qwen2.5vl:7b")
        return EXIT_INPUT
    set_name = (set_name or "quick").strip().lower()
    if set_name not in ("quick", "full"):
        _err("--set は quick か full です")
        return EXIT_INPUT
    backend_value = None
    if backend:
        backend_value = BACKENDS.get(str(backend).strip().lower())
        if backend_value is None:
            _err("--backend は ollama / openai / vllm のどれかです")
            return EXIT_INPUT
    try:
        timeout = float(timeout if timeout is not None else 180)
    except (TypeError, ValueError):
        _err("--timeout は秒数で指定してください")
        return EXIT_INPUT
    if not 10 <= timeout <= 600:
        _err("--timeout は 10〜600 秒です")
        return EXIT_INPUT
    try:
        seed = default_seed() if seed is None else int(seed)
    except (TypeError, ValueError):
        _err("--seed は整数で指定してください")
        return EXIT_INPUT
    base_url = (vlm_base_url or os.environ.get("LOCAL_LLM_BASE_URL") or "").strip() or None

    try:
        client = build_vision_client(model, base_url=base_url, backend=backend_value,
                                     timeout=timeout, api_key=api_key)
    except Exception as e:                              # noqa: BLE001 - reported
        _err(f"画像モデルのクライアントを作れません: {e}")
        return EXIT_INPUT

    labelled_skipped: List[Dict[str, str]] = []
    weak_skipped: List[Dict[str, str]] = []
    extra = []
    try:
        if images_dir:
            extra += folder_items(Path(images_dir), labelled_skipped)
        if past_runs_dir:
            extra += past_run_items(Path(past_runs_dir), weak_skipped)
    except ValueError as e:
        _err(str(e))
        return EXIT_INPUT

    notes: List[str] = []
    keep_dir: Optional[Path] = None
    tmp = None
    if keep_images:
        from .profile import profile_slug, profiles_dir
        keep_dir = profiles_dir() / "bench_images" / (
            f"{profile_slug(model, client.base_url)}_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
        image_dir = keep_dir
    else:
        tmp = tempfile.TemporaryDirectory(prefix="vlm_bench_")
        image_dir = Path(tmp.name)
    try:
        items = make_set(set_name, seed, image_dir, notes) + extra
        for note in client.warnings:
            print(f"[VLM測定] 注意: {note}", file=out)
        print(f"[VLM測定] {model}（{client.base_url}）に {len(items)} 枚の画像を送ります"
              f"（セット {set_name}、乱数の種 {seed}）", file=out)

        def progress(done: int, total: int, item_id: str) -> None:
            print(f"[VLM測定] {done}/{total} {item_id}", file=out, flush=True)

        run = run_bench(client, items, progress=progress)
    finally:
        if tmp is not None:
            tmp.cleanup()

    if run.get("unreachable"):
        first = next((e for r in run["per_image"] for e in r.get("errors") or []), "")
        _err(f"画像モデルのサーバーに接続できません（{client.base_url}）。"
             f"サーバーの起動と URL を確かめてください。詳細: {first[:300]}")
        return EXIT_UNREACHABLE

    result = make_result(run, model=model, base_url=client.base_url,
                         backend=str(getattr(client.llm, "backend", "") or backend_value or ""),
                         set_name=set_name, seed=seed, client_model=client.model, notes=notes,
                         warnings=list(client.warnings),
                         labelled_skipped=labelled_skipped or None, weak_skipped=weak_skipped or None)
    json_path, md_path = save_profile(result)
    if as_json:
        print(json.dumps({"grade": result["grade"], "metrics": result["metrics"],
                          "grade_reasons": result.get("grade_reasons"),
                          "profile": str(json_path), "report": str(md_path),
                          "images": str(keep_dir) if keep_dir else None},
                         ensure_ascii=False, indent=2, default=str))
    else:
        print("", file=out)
        print(summary_text(result), file=out)
        print("", file=out)
        print(f"測定結果（プロファイル）: {json_path}", file=out)
        print(f"報告（日本語）: {md_path}", file=out)
        if keep_dir:
            print(f"試験画像: {keep_dir}", file=out)
    return EXIT_OK

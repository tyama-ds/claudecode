"""
The VLM profile store and the automatic decision.

Profiles live OUTSIDE any run folder (Web jobs each write to
``<base>/<job_id>``, so a profile there could not be found again):
``profiles_dir()`` = env ``DRT_VLM_PROFILE_DIR``, else
``<repo>/vlm_profiles`` (the ``engines/venv.py`` pattern; git-ignored).
The folder is never taken from a request.

Files (slug = sanitised model name + "_" + sha1(base URL)[:8]):
- ``vlm_profile_<slug>.json``: the latest result (overwritten);
- ``vlm_bench_<slug>_<YYYYmmdd-HHMMSS>.md``: the Japanese report of each run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .prompts import PROMPT_VERSION

PROFILE_VERSION = 1
MAX_AGE_DAYS = 180
FEATURES = ("image_check", "chart_values", "chart_features")
MODES = ("off", "auto", "on")

# the LOW warnings of mode "on" without a passing profile (§11.4)
WARN_IMAGE_CHECK_ON = "性能を測っていない、または基準に届かない画像モデルで Web 画像を選別しました"
WARN_CHART_FEATURES_ON = "性能を測っていない、または基準に届かない画像モデルでグラフの特徴を読み取りました"


def profiles_dir() -> Path:
    """Where benchmark profiles are kept (never from a request)."""
    env = os.environ.get("DRT_VLM_PROFILE_DIR")
    if env:
        return Path(env).expanduser()
    # <repo>/vlm_profiles (the package sits at <repo>/deep_research_tool)
    return Path(__file__).resolve().parents[2] / "vlm_profiles"


def normalize_base_url(base_url: Optional[str]) -> str:
    return (base_url or "").strip().rstrip("/")


def base_url_hash(base_url: Optional[str]) -> str:
    """sha1 of the normalised base URL, first 8 hex digits (the URL itself
    is not stored in the profile)."""
    return hashlib.sha1(normalize_base_url(base_url).encode("utf-8")).hexdigest()[:8]


def _safe_model(model: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(model or "")).strip("._-")
    return s[:60] or "model"


def profile_slug(model: str, base_url: str) -> str:
    return f"{_safe_model(model)}_{base_url_hash(base_url)}"


def _slug_of(result: Dict[str, Any]) -> str:
    h = str(result.get("base_url_hash") or "")
    if not re.fullmatch(r"[0-9a-f]{8}", h):
        raise ValueError("base_url_hash が不正です")
    return f"{_safe_model(result.get('model', ''))}_{h}"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        try:
            os.chmod(tmp, 0o644)        # mkstemp makes 0600; a report is meant to be read
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_profile(result: Dict[str, Any]) -> Tuple[Path, Path]:
    """Write the profile JSON (latest, overwritten) and this run's report.
    Returns (json path, md path)."""
    from .bench import render_report
    slug = _slug_of(result)
    folder = profiles_dir()
    try:
        stamp = datetime.fromisoformat(str(result.get("created"))).strftime("%Y%m%d-%H%M%S")
    except (TypeError, ValueError):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = folder / f"vlm_profile_{slug}.json"
    md_path = folder / f"vlm_bench_{slug}_{stamp}.md"
    _atomic_write(md_path, render_report(result))
    _atomic_write(json_path, json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return json_path, md_path


def load_profile(model: str, base_url: str) -> Optional[Dict[str, Any]]:
    """The saved profile of this model on this server, or None (missing,
    unreadable, or recorded for another model / server)."""
    if not model:
        return None
    path = profiles_dir() / f"vlm_profile_{profile_slug(model, base_url)}.json"
    try:
        if not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("grade"), dict):
        return None
    if data.get("model") != model or data.get("base_url_hash") != base_url_hash(base_url):
        return None
    return data


def profile_problem(profile: Optional[Dict[str, Any]], *, model: Optional[str] = None,
                    base_url: Optional[str] = None, now: Optional[datetime] = None) -> Optional[str]:
    """Why a profile cannot be used for automatic decisions (Japanese), or None."""
    if not isinstance(profile, dict) or not isinstance(profile.get("grade"), dict):
        return "この画像モデルの性能をまだ測っていません"
    if model is not None and profile.get("model") != model:
        return "測定結果が別のモデルのものです"
    if base_url is not None and profile.get("base_url_hash") != base_url_hash(base_url):
        return "測定結果が別のサーバーのものです"
    if profile.get("prompt_version") != PROMPT_VERSION:
        return "測定に使った指示文の版が古いため、測り直してください"
    try:
        created = datetime.fromisoformat(str(profile.get("created")))
    except (TypeError, ValueError):
        return "測定日時が読めません"
    if created.tzinfo is not None:
        created = created.astimezone().replace(tzinfo=None)
    age = (now or datetime.now()) - created
    if age > timedelta(days=MAX_AGE_DAYS):
        return f"測定から {MAX_AGE_DAYS} 日を過ぎているため、測り直してください"
    return None


def usable(profile: Optional[Dict[str, Any]], feature: str, mode: str = "auto", *,
           model: Optional[str] = None, base_url: Optional[str] = None,
           now: Optional[datetime] = None) -> Tuple[bool, str]:
    """(use it?, reason in Japanese) for ``feature`` in ``mode``.

    feature: image_check | chart_values | chart_features; mode: off | auto | on.
    A profile counts only when its prompt version is current and it is
    younger than 180 days (and, when ``model`` / ``base_url`` are given,
    it was measured for them; ``load_profile`` already checks both).

    | mode | image_check        | chart_values   | chart_features        |
    | off  | never              | never          | never                 |
    | auto | image_check ok     | grade A        | grade A or B          |
    | on   | always (warning    | still only     | always (warning       |
    |      | without a pass)    | grade A (D12)  | without A / B)        |

    When "on" uses the model without a passing profile, the reason is the
    LOW warning to report."""
    if feature not in FEATURES:
        raise ValueError(f"feature は {', '.join(FEATURES)} のどれかです（{feature!r}）")
    if mode not in MODES:
        raise ValueError(f"mode は off / auto / on のどれかです（{mode!r}）")
    if mode == "off":
        return False, "使わない設定です"
    problem = profile_problem(profile, model=model, base_url=base_url, now=now)
    grade = (profile or {}).get("grade") or {}
    if feature == "image_check":
        passed = problem is None and grade.get("image_check") == "ok"
        if passed:
            return True, "測定結果が基準に届いています（Web 画像の選別: 使える）"
        if mode == "on":
            return True, WARN_IMAGE_CHECK_ON
        return False, problem or "測定結果が Web 画像の選別の基準に届いていません"
    if feature == "chart_values":
        if problem is None and grade.get("chart_read") == "A":
            return True, "測定結果が評価 A です（値を推定として載せます）"
        return False, problem or (f"グラフの読み取りの評価が {grade.get('chart_read', '–')} のため、"
                                  "値は載せません（値は評価 A のときだけ）")
    # chart_features
    if problem is None and grade.get("chart_read") in ("A", "B"):
        return True, f"測定結果が評価 {grade['chart_read']} です（特徴を載せます）"
    if mode == "on":
        return True, WARN_CHART_FEATURES_ON
    return False, problem or (f"グラフの読み取りの評価が {grade.get('chart_read', '–')} のため使いません")

"""
The insight record (``insight_<session>.json``, stage C design §4) after
the pass: the evidence check of a reloaded record, the deterministic
re-check before every insertion of the chapter (§9.4), the summary for
``result["insight"]`` and the Japanese work log ``insight_<session>.md``
(§10). No LLM, no network.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .calc import display_value, recompute
from .checker import quote_found
from .facts import EXCLUDED_KEYS, is_grounded, source_text
from .models import VERDICT_LABEL, facts_by_id

# relative tolerance of a recomputed value (§8.3 rule 7, §9.4)
RECHECK_TOLERANCE = 1e-9


def _evidence(locker: Any, evidence_id: Any) -> Any:
    if locker is None or not evidence_id:
        return None
    try:
        return locker.get_evidence(str(evidence_id))
    except Exception:  # noqa: BLE001 - a broken locker has no evidence
        return None


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= RECHECK_TOLERANCE * max(abs(a), abs(b), 1e-300)


def _selected(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [h for h in record.get("hypotheses") or [] if isinstance(h, dict) and h.get("status") == "selected"]


def _quote(h: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    check = h.get("check") if isinstance(h.get("check"), dict) else None
    quote = (check or {}).get("quote")
    return quote if isinstance(quote, dict) else None


# ----------------------------------------------------------------------
# reloaded records
# ----------------------------------------------------------------------

def evidence_present(record: Dict, locker) -> bool:
    """Does the locker still hold every evidence item the chapter cites
    (its sources and the quoted check pages)? False means the record
    cannot be reused (the caller recomputes the stage)."""
    if not isinstance(record, dict):
        return False
    ids: List[str] = []
    for s in ((record.get("chapter") or {}).get("sources") or []):
        if isinstance(s, dict) and s.get("evidence_id"):
            ids.append(str(s["evidence_id"]))
    for h in _selected(record):
        quote = _quote(h)
        if quote and quote.get("evidence_id"):
            ids.append(str(quote["evidence_id"]))
    return all(_evidence(locker, eid) is not None for eid in dict.fromkeys(ids))


# ----------------------------------------------------------------------
# the deterministic re-check (§9.4)
# ----------------------------------------------------------------------

def _fact_ok(f: Dict[str, Any], locker: Any) -> bool:
    ev = _evidence(locker, f.get("evidence_id"))
    if ev is None:
        return False
    try:
        value, factor, base = float(f.get("value")), float(f.get("factor") or 1.0), float(f.get("base_value"))
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(value) and math.isfinite(base)) or not _close(value * factor, base):
        return False
    return is_grounded(str(f.get("raw_text") or ""), value, str(f.get("unit") or ""), ev)


def _calc_ok(calc: Dict[str, Any], fb: Dict[str, Dict[str, Any]]) -> bool:
    if any(str(i) not in fb for i in calc.get("inputs") or []):
        return False
    value = recompute(calc, fb)
    try:
        stored = float(calc.get("value"))
    except (TypeError, ValueError):
        return False
    if value is None or not math.isfinite(stored) or not _close(value, stored):
        return False
    unit = str(calc.get("unit") or "")
    for key, lang in (("display", "ja"), ("display_en", "en")):
        shown = calc.get(key)
        if shown and shown != display_value(value, unit, lang):
            return False
    return True


def recheck(record: Dict, locker) -> List[str]:
    """Re-check a record against the locker before its chapter is
    inserted (mutates ``record``; returns the ids of the items it dropped
    or downgraded):

    - every fact: its evidence exists and the value is still grounded
      (the value is a number of its quote, the quote is in the page);
    - every calc: recomputed from its stored input facts equals its value
      and its shown text;
    - findings that use a dropped fact or calc, or a quote whose evidence
      is gone, are dropped;
    - hypotheses lose dropped basis ids (no basis left: rejected with
      reason ``recheck``);
    - every decided check quote is re-found in its evidence's text, else
      the verdict becomes 未確認 (``quote_not_found``).

    ``record["recheck"]`` keeps {"dropped", "downgraded"}."""
    if not isinstance(record, dict):
        return []
    lang = "en" if record.get("language") == "en" else "ja"
    dropped: List[str] = []
    downgraded: List[str] = []

    facts = [f for f in record.get("facts") or [] if isinstance(f, dict)]
    bad_facts: Set[str] = {str(f.get("id")) for f in facts if not _fact_ok(f, locker)}
    record["facts"] = [f for f in facts if str(f.get("id")) not in bad_facts]
    dropped += sorted(bad_facts)
    fb = facts_by_id(record["facts"])

    calcs = [c for c in record.get("calcs") or [] if isinstance(c, dict)]
    bad_calcs: Set[str] = {str(c.get("id")) for c in calcs if not _calc_ok(c, fb)}
    record["calcs"] = [c for c in calcs if str(c.get("id")) not in bad_calcs]
    dropped += sorted(bad_calcs)
    calc_ids = {str(c.get("id")) for c in record["calcs"]}

    findings = [x for x in record.get("findings") or [] if isinstance(x, dict)]
    bad_findings: Set[str] = set()
    for x in findings:
        if any(str(i) not in fb for i in x.get("facts") or []) or \
                any(str(i) not in calc_ids for i in x.get("calcs") or []):
            bad_findings.add(str(x.get("id")))
            continue
        for q in x.get("quotes") or []:
            src = (q.get("source") or {}) if isinstance(q, dict) else {}
            eid = src.get("evidence_id") or (q.get("evidence_id") if isinstance(q, dict) else "")
            if eid and _evidence(locker, eid) is None:
                bad_findings.add(str(x.get("id")))
                break
    record["findings"] = [x for x in findings if str(x.get("id")) not in bad_findings]
    dropped += sorted(bad_findings)

    gone = bad_facts | bad_calcs | bad_findings
    for h in record.get("hypotheses") or []:
        if not isinstance(h, dict):
            continue
        because = [str(i) for i in h.get("because") or []]
        if gone and any(i in gone for i in because):
            h["because"] = [i for i in because if i not in gone]
            if not h["because"] and h.get("status") == "selected":
                h["status"] = "rejected"
                h["reject_reason"] = "recheck"
                h["rank"] = None
                dropped.append(str(h.get("id")))
        if h.get("status") != "selected":
            continue
        check = h.get("check") if isinstance(h.get("check"), dict) else None
        if not check or check.get("verdict") not in ("supported", "refuted"):
            continue
        quote = _quote(h)
        ev = _evidence(locker, (quote or {}).get("evidence_id"))
        if quote is None or ev is None or not quote_found(str(quote.get("text") or ""), source_text(ev)):
            check["verdict"] = "unconfirmed"
            check["label"] = VERDICT_LABEL[lang]["unconfirmed"]
            check["reason"] = "quote_not_found"
            check["quote"] = None
            downgraded.append(str(h.get("id")))
    record["recheck"] = {"dropped": dropped, "downgraded": downgraded}
    return dropped + downgraded


def recheck_note(ids: List[str], language: str = "ja") -> str:
    """One warning line for the items ``recheck`` dropped or downgraded
    ('' when there are none)."""
    ids = [str(i) for i in ids or [] if i]
    if not ids:
        return ""
    kinds = {"f": 0, "k": 0, "x": 0, "h": 0}
    for i in ids:
        if i[:1] in kinds:
            kinds[i[:1]] += 1
    if language == "en":
        return (f"The re-check of the analysis chapter left out items that no longer match their sources "
                f"(values {kinds['f']}, calculations {kinds['k']}, findings {kinds['x']}, "
                f"hypotheses {kinds['h']}).")
    return (f"考察の章の再確認で、出典と合わなくなった項目を外しました（数値 {kinds['f']}件・計算 {kinds['k']}件・"
            f"突き合わせ {kinds['x']}件・仮説 {kinds['h']}件）。")


# ----------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------

def _file_names(record: Dict[str, Any]) -> Dict[str, str]:
    sid = str(record.get("session_id") or "").strip()
    files = record.get("files") if isinstance(record.get("files"), dict) else {}
    return {"record": str(files.get("record") or (f"insight_{sid}.json" if sid else "")),
            "log": str(files.get("log") or (f"insight_{sid}.md" if sid else ""))}


def summary(record: Dict) -> Dict:
    """``result["insight"]`` of a record (§10)."""
    record = record if isinstance(record, dict) else {}
    hyps = [h for h in record.get("hypotheses") or [] if isinstance(h, dict)]
    selected = [h for h in hyps if h.get("status") == "selected"]

    def verdict(h: Dict[str, Any]) -> str:
        return str(((h.get("check") or {}) if isinstance(h.get("check"), dict) else {}).get("verdict")
                   or "unconfirmed")
    counts = record.get("counts") or {}
    chapter = record.get("chapter") or {}
    files = _file_names(record)
    shown = {str(i) for i in (chapter.get("printed") or {}).get("hypotheses") or []}
    printed = [h for h in selected if str(h.get("id") or "") in shown]
    return {
        "status": record.get("status"),
        "key": record.get("key"),
        "chapter_chars": int(chapter.get("chars") or 0),
        "findings_printed": len((chapter.get("printed") or {}).get("findings") or []),
        "calcs": len(record.get("calcs") or []),
        "hypotheses": {
            "proposed": len(hyps),
            "rejected": sum(1 for h in hyps if h.get("status") == "rejected"),
            "selected": len(selected),
            "supported": sum(1 for h in selected if verdict(h) == "supported"),
            "refuted": sum(1 for h in selected if verdict(h) == "refuted"),
            "unconfirmed": sum(1 for h in selected if verdict(h) not in ("supported", "refuted")),
        },
        # the hypotheses the chapter prints (the size cap can leave some out)
        "hypotheses_printed": {
            "total": len(printed),
            "supported": sum(1 for h in printed if verdict(h) == "supported"),
            "refuted": sum(1 for h in printed if verdict(h) == "refuted"),
            "unconfirmed": sum(1 for h in printed if verdict(h) not in ("supported", "refuted")),
        },
        "llm_calls": int(counts.get("llm_lens") or 0) + int(counts.get("llm_judge") or 0),
        "searches": int(counts.get("searches") or 0),
        "fetches": int(counts.get("fetches") or 0),
        "skipped": [dict(s) for s in record.get("skipped") or [] if isinstance(s, dict)],
        "record": files["record"],
        "log": files["log"],
    }


# ----------------------------------------------------------------------
# the work log (Japanese, deterministic: the same record gives the same log)
# ----------------------------------------------------------------------

_STATUS_JA = {"complete": "完了", "partial": "一部（時間切れ・失敗あり）", "calc_only": "計算の層だけ",
              "empty": "材料なし（章なし）", "failed": "仮説の段階でエラー",
              "not_attached": "章を載せず（書式の確認の失敗・エラー）"}
_EXCLUDED_JA = {"derived": "導出値（プログラムの計算）", "fermi": "推定・補間", "no_evidence": "出典が台帳に無い",
                "no_metric": "指標名なし", "no_subject": "主体なし", "bad_value": "値が数でない",
                "bad_unit": "単位が読めない", "period_unknown": "時期が分からない",
                "not_grounded": "引用と値・出典が合わない", "same_source_conflict": "同じ出典で値が食い違う",
                "cap": "上限で省いた"}
_LENS_STATUS_JA = {"ok": "成功", "failed": "失敗", "no_json": "JSON なし", "skipped_time": "時間切れで省略",
                   "skipped_small": "台帳が小さいため省略", "running": "実行中"}
_REJECT_JA = {"no_basis": "台帳の ID がない", "new_number": "台帳にない数字", "figure_or_citation": "図表番号・出典番号",
              "too_long": "長すぎる", "assertive": "断定", "restates_ledger": "台帳の言い換え", "duplicate": "重複",
              "recheck": "再確認で根拠が無くなった"}
_REASON_JA = {"quote_verified": "引用を確認", "no_material": "材料なし", "no_web_search": "Web 検索なし",
              "insufficient": "判断できない", "quote_not_found": "引用が資料に無い", "quote_unrelated": "引用が無関係",
              "same_source_as_basis": "もとの出典と同じ", "judge_failed": "判定の失敗", "search_error": "検索の失敗",
              "deadline": "時間切れ", "not_registered": "出典に登録できない",
              "instructions_in_material": "資料に判定への指示のような文"}
_SKIP_JA = {"deadline": "時間切れ", "start_gate": "開始時の時間の目安", "time_budget": "時間の目安を超過",
            "checks_zero": "確認数 0", "lenses_zero": "視点数 0", "small_digest": "台帳が小さい", "no_llm": "LLM なし"}


def _cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "／").replace("\n", " ").strip()


def _num(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return ""


def _log_lines(record: Dict[str, Any]) -> List[str]:
    sid = str(record.get("session_id") or "")
    limits = record.get("limits") or {}
    inputs = record.get("inputs") or {}
    counts = record.get("counts") or {}
    model = record.get("model") or {}
    chapter = record.get("chapter") or {}
    printed_f = set((chapter.get("printed") or {}).get("findings") or [])
    printed_h = set((chapter.get("printed") or {}).get("hypotheses") or [])
    def v(value: Any) -> str:
        return "-" if value is None or value == "" else str(value)
    out: List[str] = [f"# 考察の作業ログ（insight_{sid}）", ""]
    status = str(record.get("status") or "")
    out += ["## 概要",
            f"- 状態: {_STATUS_JA.get(status, v(status))}（{v(status)}）",
            f"- 章の番号: {v(record.get('key'))}／言語: {v(record.get('language'))}／規模: {v(record.get('scale'))}",
            f"- 上限: 視点 {v(limits.get('lenses'))}・確認 {v(limits.get('checks'))}・時間 {v(limits.get('seconds'))} 秒"
            + (f"・章 {limits.get('chapter_chars')} 字" if limits.get("chapter_chars") else ""),
            f"- LLM の使用: {'あり' if record.get('allow_llm') else 'なし'}／Web 検索: "
            f"{'あり' if record.get('web_search') else 'なし'}",
            f"- モデル: 視点 {model.get('lens') or '不明'}／判定 {model.get('judge') or '不明'}",
            f"- 呼び出し: 視点 {counts.get('llm_lens', 0)} 回・判定 {counts.get('llm_judge', 0)} 回・"
            f"検索 {counts.get('searches', 0)} 回・取得 {counts.get('fetches', 0)} 件",
            f"- 章: {chapter.get('chars', 0)} 字・出典 {len(chapter.get('sources') or [])} 件",
            ""]

    out += ["## 入力と除外",
            f"- 数値の保存先: {v(inputs.get('store'))}／台帳: {v(inputs.get('ledger'))}",
            f"- 点 {inputs.get('points', 0)}・事実 {inputs.get('facts', 0)}・記述 {inputs.get('statements', 0)}・"
            f"記述の単位 {inputs.get('units', 0)}"]
    excluded = inputs.get("excluded") or {}
    for key in list(EXCLUDED_KEYS) + sorted(k for k in excluded if k not in EXCLUDED_KEYS):
        if key in excluded:
            out.append(f"- 除外 {_EXCLUDED_JA.get(key, key)}（{key}）: {excluded[key]}")
    out.append("")

    out.append("## 計算を断った理由")
    refusals = record.get("calc_refusals") or {}
    if refusals:
        out += [f"- {code}: {refusals[code]}" for code in sorted(refusals)]
    else:
        out.append("- なし")
    out.append("")

    out.append("## 突き合わせで見つかったこと（関心の高い順）")
    findings = [x for x in record.get("findings") or [] if isinstance(x, dict)]
    if findings:
        out += ["| ID | 種類 | 関心 | 重さ | 章に載せた | 内容 |", "|---|---|---|---|---|---|"]
        for x in findings:
            out.append(f"| {x.get('id')} | {x.get('kind')} | {_num(x.get('interest'))} | {_cell(x.get('severity'))} | "
                       f"{'○' if str(x.get('id')) in printed_f else ''} | {_cell(x.get('title'))} |")
    else:
        out.append("- なし")
    out.append("")

    out.append("## 計算")
    calcs = [c for c in record.get("calcs") or [] if isinstance(c, dict)]
    if calcs:
        for c in calcs:
            formula = c.get("formula") or c.get("method") or ""
            out.append(f"- {c.get('id')} {c.get('rule')}: {_cell(c.get('label'))} = {_cell(c.get('display'))}"
                       + (f"（{_cell(formula)}）" if formula else "") + f" 入力 {', '.join(c.get('inputs') or [])}")
    else:
        out.append("- なし")
    out.append("")

    out.append("## 視点の選択と実行")
    runs = [r for r in record.get("lenses") or [] if isinstance(r, dict)]
    digest = record.get("digest") or {}
    if digest:
        out.append(f"- 台帳の要約: {digest.get('chars', 0)} 字（上限 {digest.get('cap', 0)} 字）・{digest.get('items', 0)} 行")
    if runs:
        for r in runs:
            status_r = str(r.get("status") or "")
            out.append(f"- {r.get('lens')}: {_LENS_STATUS_JA.get(status_r, status_r)}・読めた {r.get('parsed', 0)} 件・"
                       f"残った {r.get('kept', 0)} 件・{_num(r.get('seconds'))} 秒（理由: {_cell(r.get('reason'))}）"
                       + (f"・エラー: {_cell(r.get('error'))}" if r.get("error") else ""))
            for d in r.get("dropped") or []:
                if isinstance(d, dict):
                    out.append(f"  - 読み取りで外した: {d.get('reason')}: {_cell(d.get('text'))}")
    else:
        out.append("- 視点は使っていません")
    out.append("")

    out.append("## 視点ごとの仮説")
    hyps = [h for h in record.get("hypotheses") or [] if isinstance(h, dict)]
    if hyps:
        for h in hyps:
            st = str(h.get("status") or "")
            why = h.get("reject_reason")
            out.append(f"- {h.get('id')}（{h.get('lens')}）{_cell(h.get('statement'))}")
            out.append(f"  - 根拠: {', '.join(str(i) for i in h.get('because') or []) or 'なし'}／効果: {h.get('effect')}"
                       f"／状態: {st}" + (f"（{_REJECT_JA.get(str(why), why)}）" if why else "")
                       + ("／章に載せた" if str(h.get("id")) in printed_h else ""))
            if h.get("if_true"):
                out.append(f"  - 正しければ: {_cell(h.get('if_true'))}")
            if h.get("disconfirm"):
                out.append(f"  - 誤りと言える条件: {_cell(h.get('disconfirm'))}")
            if h.get("query"):
                out.append(f"  - 検索語: {_cell(h.get('query'))}")
    else:
        out.append("- なし")
    out.append("")

    out.append("## 順位")
    scored = [h for h in hyps if h.get("status") in ("selected", "not_selected")]
    if scored:
        out += ["| ID | 視点 | 合計 | 根拠 | 効果 | 新しさ | 確かめやすさ | 裏づけ | 逆張り | 状態 | 順位 |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for h in sorted(scored, key=lambda h: (-float((h.get("scores") or {}).get("total") or 0.0), str(h.get("id")))):
            sc = h.get("scores") or {}
            out.append(f"| {h.get('id')} | {h.get('lens')} | {_num(sc.get('total'))} | {_num(sc.get('anchor'))} | "
                       f"{_num(sc.get('effect'))} | {_num(sc.get('novelty'))} | {_num(sc.get('checkable'))} | "
                       f"{_num(sc.get('grounding'))} | {_num(sc.get('contrarian'))} | {h.get('status')} | "
                       f"{h.get('rank') if h.get('rank') is not None else ''} |")
    else:
        out.append("- なし")
    out.append("")

    out.append("## 確認")
    checked = [h for h in hyps if h.get("status") == "selected" or isinstance(h.get("check"), dict)]
    if checked:
        for h in sorted(checked, key=lambda h: (int(h.get("rank") or 10 ** 6), str(h.get("id")))):
            c = h.get("check") if isinstance(h.get("check"), dict) else {}
            reason = str(c.get("reason") or "")
            out.append(f"- {h.get('id')}: {c.get('label') or '未確認'}（{_REASON_JA.get(reason, reason) or '未実施'}）"
                       f"・検索 {'あり' if c.get('searched') else 'なし'}・取得 {c.get('fetches', 0)} 件"
                       + (f"・検索語「{_cell(c.get('query'))}」" if c.get("query") else ""))
            for p in c.get("pages") or []:
                if isinstance(p, dict):
                    out.append(f"  - {p.get('pid')} {p.get('origin')}: {_cell(p.get('title'))} {_cell(p.get('url'))}"
                               f"（{p.get('span_chars', 0)} 字）")
            q = c.get("quote") if isinstance(c.get("quote"), dict) else None
            if q:
                out.append(f"  - 引用（{q.get('pid')}、{q.get('evidence_id')}）: 「{_cell(q.get('text'))}」 {_cell(q.get('url'))}")
            if c.get("judge_reason"):
                out.append(f"  - 判定の理由（LLM）: {_cell(c.get('judge_reason'))}")
    else:
        out.append("- なし")
    out.append("")

    out.append("## 章の出典")
    sources = [s for s in chapter.get("sources") or [] if isinstance(s, dict)]
    if sources:
        out += [f"- [{s.get('n')}] {_cell(s.get('title'))} {_cell(s.get('url'))}（{s.get('evidence_id')}）"
                for s in sources]
    else:
        out.append("- なし")
    dropped = chapter.get("dropped") or {}
    if dropped.get("findings") or dropped.get("hypotheses"):
        out.append(f"- 長さの上限で省いた: 突き合わせ {', '.join(dropped.get('findings') or []) or 'なし'}／"
                   f"仮説 {', '.join(dropped.get('hypotheses') or []) or 'なし'}")
    out.append("")

    out.append("## 省いたこと")
    skipped = [s for s in record.get("skipped") or [] if isinstance(s, dict)]
    if skipped:
        out += [f"- {s.get('what')}: {_SKIP_JA.get(str(s.get('reason')), s.get('reason'))}（{s.get('reason')}）"
                for s in skipped]
    else:
        out.append("- なし")
    out.append("")

    out.append("## 警告")
    warnings = [str(w) for w in record.get("warnings") or [] if w]
    out += [f"- {_cell(w)}" for w in warnings] or ["- なし"]
    rc = record.get("recheck") or {}
    if rc:
        out += ["", "## 再確認",
                f"- 外した: {', '.join(rc.get('dropped') or []) or 'なし'}",
                f"- 未確認に戻した: {', '.join(rc.get('downgraded') or []) or 'なし'}"]
    seconds = record.get("seconds") or {}
    if seconds:
        out += ["", "## 時間（秒）",
                "- " + "・".join(f"{k} {_num(seconds[k])}" for k in ("facts", "calc", "lenses", "checks", "render", "total")
                                 if k in seconds)]
    return out


def write_log(path, record: Dict) -> Path:
    """Write the work log; ``path`` is the file (a ``.md`` path), or a
    folder (existing, or any other path, created) that gets
    ``insight_<session>.md``. Returns the file written."""
    p = Path(path)
    if p.is_dir() or p.suffix.lower() != ".md":
        sid = re.sub(r"[^A-Za-z0-9_.-]", "_", str((record or {}).get("session_id") or "")) or "session"
        p = p / f"insight_{sid}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(_log_lines(record or {})).rstrip() + "\n", encoding="utf-8")
    return p

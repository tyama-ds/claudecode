"""Claim-exempt chapters and body-evidence isolation (stage C, WP4).

The insight chapter (考察: program calculations and labelled hypotheses)
and the image-estimate appendix (付録E) are program-written. They must
stay out of claim extraction, judging, coverage, the body length,
requirements, length targets, edits and the limitations note, while
their [SOURCE n] citations are still machine-validated. Evidence the
hypothesis checks registered (metadata layer "hypothesis_check") is never
used to judge or edit the body, but still resolves for the chapter.

Fakes only: a content-routed fake LLM, a canned search client and a real
EvidenceLocker in a temporary folder. No network, no real model.

The module-level imports and ``_scenario_snapshot`` use only names that
existed before stage C, so the same scenario can be replayed against the
pre-stage-C code (that is how ``GOLDEN_SNAPSHOT_SHA256`` was produced).
"""

import hashlib
import itertools
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from deep_research_tool.evidence.locker import EvidenceLocker, EvidenceType
from deep_research_tool.report.finalization import (
    ISSUE_INVALID_CITATION,
    ISSUE_REDUNDANCY,
    ISSUE_UNSUPPORTED,
    FinalizationController,
    LoopBudget,
    StructuredVerdict,
    VerificationIssue,
    count_body_chars,
)
from deep_research_tool.report.finalization_runner import FinalizationRunner
from deep_research_tool.verification.claim_verifier import ClaimVerifier


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

# claim sentence -> (importance, phrase the evidence must contain to support it)
CLAIMS = {
    "A社の国内シェアは52%である": ("critical", "国内シェアは52%"),
    "B社の売上高は150億円である": ("important", "売上高は150億円"),
    "市場は今後も拡大が続く見通しである": ("minor", "拡大が続く"),
}

# an insight-chapter sentence: it would be extracted as a claim if the
# chapter were verified as body text
INSIGHT_SENTENCE = "予測の年平均成長率 35.0% は実績の 18.4% の 1.9倍です"


def _j(obj):
    return json.dumps(obj, ensure_ascii=False)


class RoutedLLM:
    """Fake LLM answering by prompt content (never by call order)."""

    MARKERS = (
        ("extract", "検証が必要な事実主張"),
        ("batch", "各主張を、それぞれに提示されたエビデンス"),
        ("judge", "次の主張を、提示されたエビデンス"),
        ("coverage", "実質的に回答しているか"),
        ("patch", "対象は一文のみ"),
        ("edit", "あなたはレポート編集者です"),
    )

    def __init__(self, claims=None):
        self.claims = dict(CLAIMS if claims is None else claims)
        self.calls = []
        self._lock = threading.Lock()

    def kind(self, prompt):
        for kind, marker in self.MARKERS:
            if marker in prompt:
                return kind
        return "other"

    def prompts(self, kind=None):
        return [p for k, p in self.calls if kind is None or k == kind]

    def generate(self, prompt, **kwargs):
        kind = self.kind(prompt)
        with self._lock:
            self.calls.append((kind, prompt))
        handler = getattr(self, "_on_" + kind, None)
        content = handler(prompt) if handler else "{}"
        return SimpleNamespace(content=content)

    # -- handlers ---------------------------------------------------------

    def _on_extract(self, prompt):
        chunk = prompt.split("【本文】\n", 1)[1].split("\n\nJSONで回答", 1)[0]
        found = []
        for phrase, (importance, _support) in self.claims.items():
            pos = chunk.find(phrase)
            if pos < 0:
                continue
            tail = re.match(r"[^。\n]*", chunk[pos + len(phrase):]).group(0)
            nums = sorted({int(n) for n in re.findall(r"\[SOURCE (\d+)\]", tail)})
            found.append((pos, {"claim": phrase, "importance": importance,
                                "source_numbers": nums}))
        return _j({"claims": [c for _pos, c in sorted(found, key=lambda t: t[0])]})

    def _verdict(self, claim_text, evidence):
        support = self.claims.get(claim_text, ("", "\x00"))[1]
        ids = re.findall(r"^\[([^\]]+)\]", evidence, re.M)
        if support in evidence:
            return {"status": "supported", "reason": "一致", "supporting_source_ids": ids}
        return {"status": "unsupported", "reason": "根拠なし", "supporting_source_ids": []}

    def _on_batch(self, prompt):
        body = prompt.split("\n\n", 1)[1].rsplit("\n\nJSONで回答", 1)[0]
        verdicts = []
        for block in body.split("\n\n====\n\n"):
            head, rest = block.split("\n", 1)
            cid = re.match(r"◆ 主張 (\S+?)（", head).group(1)
            claim_text, evidence = rest.split("\n【エビデンス】\n", 1)
            verdict = self._verdict(claim_text.strip(), evidence)
            verdict["id"] = cid
            verdicts.append(verdict)
        return _j({"verdicts": verdicts})

    def _on_judge(self, prompt):
        claim_text = prompt.split("【主張】", 1)[1].split("\n", 2)[1]
        evidence = prompt.split("【エビデンス】\n", 1)[1].split("\n\nJSONで回答", 1)[0]
        return _j(self._verdict(claim_text.strip(), evidence))

    def _on_coverage(self, prompt):
        numbers = re.findall(r"^(\d+)\. ", prompt.split("【重要な問い】", 1)[1]
                             .split("【レポート本文】", 1)[0], re.M)
        return _j({"coverage": [{"question": int(n), "answered": True,
                                 "section_id": "1"} for n in numbers]})

    def _on_patch(self, prompt):
        sentence = prompt.split("【修正対象の一文】\n", 1)[1].split("\n\n【指示】", 1)[0]
        if "断定を避けた" in prompt:
            return sentence.replace("である", "である可能性がある", 1)
        evidence = prompt.split("【エビデンス】\n", 1)[1].split("\n\n【指摘事項】", 1)[0]
        for block in evidence.split("\n---\n"):
            m = re.match(r"\[SOURCE (\d+)\]", block)
            if m and "150億円と公表" in block:
                return f"B社の売上高は150億円である [SOURCE {m.group(1)}]。"
        return sentence

    def _on_edit(self, prompt):
        text = prompt.split("【対象セクション本文】\n", 1)[1].split("\n\n【エビデンス】", 1)[0]
        if "まで短くしてください" in prompt or "重複・冗長" in prompt:
            # keep the heading and the cited sentence, drop the filler
            return text.split("\n\n")[0] + "\n\n" + text.split("\n\n")[1].split("。")[0] + "。"
        return text


class FakeSearch:
    def __init__(self, pages=None):
        self.pages = dict(pages or {})
        self.searched = []
        self.fetched = []

    def search(self, query, **kwargs):
        self.searched.append(query)
        return [SimpleNamespace(url=u, title=f"t:{u}", snippet="") for u in self.pages]

    def get_page_content(self, url, **kwargs):
        self.fetched.append(url)
        return SimpleNamespace(url=url, title=f"page:{url}",
                               text_content=self.pages.get(url, ""), images=[],
                               metadata={})


def _ids():
    counter = itertools.count(1)
    return lambda: f"rnd{next(counter):05d}"


def _filler(n):
    text = ""
    while len(text) < n:
        text += ("本章では市場の構造、需要動向、主要企業の動きについて多面的に"
                 "検討し、根拠に基づく評価を述べる" + str(len(text) % 7) + "。")
    return text


EV1 = ("EV-1", "https://ev1.example.com/a",
       "調査会社の統計によればA社の国内シェアは52%と報告されている。" * 5)
EV2 = ("EV-2", "https://ev2.example.com/b",
       "B社の決算資料ではB社の売上高は120億円と記載されている。" * 5)
EV3 = ("EV-3", "https://ev3.example.com/c",
       "業界団体は国内市場は拡大が続くと予測している。" * 5)
NEW_PAGE = ("https://new.example.com/n",
            "最新の決算発表によるとB社の売上高は150億円と公表された。" * 8)
# a page the insight hypothesis check registered: it would SUPPORT every
# body claim if body judging could see it
HYP = ("HYP-1", "https://hyp.example.com/h",
       ("別の視点の確認で見つかった記述。A社の国内シェアは52%であり、"
        "B社の売上高は150億円で、市場は拡大が続くとされる。") * 4)


def _locker(tmp, items, hypothesis=()):
    locker = EvidenceLocker(research_id="wp4", output_dir=Path(tmp) / "evidence")
    for eid, url, text in items:
        locker.add_evidence(url=url, title=f"t:{url}", content_excerpt=text[:400],
                            extracted_text=text, evidence_type=EvidenceType.WEB_PAGE,
                            id=eid)
    for eid, url, text in hypothesis:
        locker.add_evidence(url=url, title=f"t:{url}", content_excerpt=text[:500],
                            extracted_text=text, evidence_type=EvidenceType.WEB_PAGE,
                            section_reference="7", id=eid,
                            metadata={"layer": "hypothesis_check", "hypothesis_id": "h01"})
    return locker


def _entry(title, content, evidence):
    return {"title": title, "content": content,
            "sources": [url for _eid, url, _t in evidence],
            "extracted_content": [{"title": f"t:{url}", "url": url, "content": text[:2000],
                                   "raw_content": text, "key_points": [text[:30]],
                                   "relevance_score": 0.8}
                                  for _eid, url, text in evidence]}


def _body():
    s1 = "## 1. 市場シェア\n\nA社の国内シェアは52%である [SOURCE 1]。" + _filler(700)
    s2 = "## 2. 業績\n\nB社の売上高は150億円である [SOURCE 1]。" + _filler(700)
    summary = "市場は今後も拡大が続く見通しである。"
    return s1, s2, summary


def _insight_md():
    return ("## 7. 考察 ― 計算と別の視点からの仮説\n\n"
            "この章は本文とは別に、レポートの台帳をプログラムが突き合わせた結果です。\n\n"
            "### 数値を突き合わせて分かること\n"
            f"- 【計算】{INSIGHT_SENTENCE}。\n"
            "  - 式: 0.350 / 0.184 = 1.90\n"
            "  - 【事実】A社の国内シェア: 52% [SOURCE 1]\n\n"
            "### 別の視点からの仮説\n"
            "- 【仮説・裏づけあり】（視点: 工学）充電設備の整備が伸びを支えるのではないか\n"
            "  - 確認結果: 裏づけあり（次の記述が仮説と合う）\n"
            "  - 【事実】（確認で見つかった記述）「市場は拡大が続くとされる」 [SOURCE 2]\n")


def _scenario_snapshot(tmp, *, fixed=False, insight=False, flags=True):
    """Run one finalization end to end and return a canonical snapshot.

    fixed=False: adaptive mode with a search client — an unsupported
    claim is researched, patched and accepted. fixed=True: a 600-char
    fixed target with no search — length passes, a hedge and the
    limitations note. insight=True adds a claim-exempt insight chapter
    citing a hypothesis-check page (stage C only); flags=False leaves its
    exemption to the session entry's layer marker."""
    llm = RoutedLLM()
    search = None if fixed else FakeSearch({NEW_PAGE[0]: NEW_PAGE[1]})
    rp = SimpleNamespace(length_mode="fixed" if fixed else "adaptive",
                         preferred_body_chars=600 if fixed else None,
                         length_tolerance=0.2, exclude_references_from_count=True)
    with patch("deep_research_tool.evidence.locker.uuid4", new=_ids()):
        locker = _locker(tmp, [EV1, EV2, EV3], hypothesis=[HYP] if insight else ())
        s1, s2, summary = _body()
        session = {"1": _entry("市場シェア", s1, [EV1]), "2": _entry("業績", s2, [EV2])}
        chapters = {"1": s1, "2": s2}
        if insight:
            md = _insight_md()
            session["7"] = {"title": "考察", "content": md, "summary": "",
                            "sources": [EV1[1], HYP[1]], "extracted_content": [],
                            "layer_chapter": "insight"}
            chapters["7"] = md
        chapters["要旨"] = summary
        runner = FinalizationRunner(
            evidence_locker=locker, session_contents=session, research_plan=None,
            query="市場調査", requirements="A社とB社の市場での位置づけを明らかにすること",
            language="ja", llm_client=llm, search_client=search, report_config=rp,
            research_config=None, output_dir=Path(tmp) / "out", session_id="wp4")
        runner.render_only_sections.add("要旨")
        runner.citation_exempt_sections.add("要旨")
        if insight and flags:
            runner.render_only_sections.add("7")
            runner.claim_exempt_sections.add("7")
        outcome = runner.run(chapters)
    html = Path(outcome["html_path"]).read_text(encoding="utf-8")
    snap = {
        "decision": outcome["decision"],
        "history": outcome["history"],
        "raw_chapters": outcome["raw_chapters"],
        "chapters": outcome["chapters"],
        "ordered_evidence_ids": outcome["ordered_evidence_ids"],
        "limitations": outcome["limitations"],
        "over_hard_max": outcome["over_hard_max"],
        "length_report": outcome.get("length_report"),
        "verdict": outcome["verdict"].to_dict(),
        "coverage_ledger": outcome.get("coverage_ledger"),
        "evidence_support": outcome.get("evidence_support"),
        "references": [e.id for e in locker.get_reference_evidence()]
        if hasattr(locker, "get_reference_evidence") else None,
        "prompts": sorted(llm.prompts()),
        "fetched": search.fetched if search else [],
        "html": html,
    }
    return snap, llm, runner


def _digest(snap):
    text = json.dumps(snap, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Produced by running ``_scenario_snapshot`` (fixed=False / fixed=True)
# against the pre-stage-C code (commit b21da61). With no claim-exempt
# section and no hypothesis-check evidence, the stage C code must
# reproduce these byte for byte: verdicts, decisions, prompts, the edited
# and rendered body, references and the verification page. (To see what
# differs after a deliberate change, dump the snapshot as JSON on both
# sides; to regenerate, import this module with the reference package
# root first on sys.path and print ``_digest(_scenario_snapshot(...)[0])``.)
GOLDEN_SNAPSHOT_SHA256 = {
    "adaptive": "02750cebdbd6ba03ee878e545df7db314fdb4aa238c1ee69a179e115f460f6d0",
    "fixed": "3ee843137fc30cfa680ccaf7f9d90ff2b0235f96f0de107ab7fd048cf6405f4c",
}


# ---------------------------------------------------------------------------
# regression: empty sets reproduce the pre-stage-C behaviour
# ---------------------------------------------------------------------------

def test_empty_sets_reproduce_the_pre_stage_c_run_adaptive(tmp_path):
    snap, llm, _runner = _scenario_snapshot(tmp_path)
    # the scenario exercises research, a patch and acceptance
    assert snap["decision"] == "accept"
    assert snap["fetched"] == [NEW_PAGE[0]]
    assert llm.prompts("patch")
    assert _digest(snap) == GOLDEN_SNAPSHOT_SHA256["adaptive"]


def test_empty_sets_reproduce_the_pre_stage_c_run_fixed(tmp_path):
    snap, llm, _runner = _scenario_snapshot(tmp_path, fixed=True)
    # length passes, then the limitations note on the last body section
    assert any(str(h["round"]).startswith("length-") for h in snap["history"])
    assert "### 調査上の限界" in snap["raw_chapters"]["2"]
    assert _digest(snap) == GOLDEN_SNAPSHOT_SHA256["fixed"]


def test_verify_report_without_exempt_sections_is_unchanged(tmp_path):
    """None, an empty set, and a set naming no chapter give the same
    verdict and the same LLM prompts."""
    s1, s2, _summary = _body()
    chapters = {"1": s1, "2": s2}
    results = []
    for kwargs in ({}, {"claim_exempt_sections": None},
                   {"claim_exempt_sections": set()},
                   {"claim_exempt_sections": {"no-such-chapter"}}):
        llm = RoutedLLM()
        locker = _locker(tmp_path / str(len(results)), [EV1, EV2, EV3])
        runner = FinalizationRunner(evidence_locker=locker, session_contents={},
                                    language="ja", llm_client=llm,
                                    output_dir=tmp_path)
        runner._register_sections(chapters)
        verifier = ClaimVerifier(llm_client=llm, language="ja")
        verdict = verifier.verify_report(
            chapters=chapters, evidence_list=locker.get_all_evidence(),
            citation_manager=runner.citation_mgr,
            critical_questions=["A社の市場シェアはどの程度か"], **kwargs)
        results.append((_j(verdict.to_dict()), sorted(llm.prompts())))
    assert all(r == results[0] for r in results[1:])


# ---------------------------------------------------------------------------
# ClaimVerifier.verify_report(claim_exempt_sections=...)
# ---------------------------------------------------------------------------

def _verify(tmp, chapters, exempt, *, questions=None, sources=None, progress=None,
            important=()):
    llm = RoutedLLM()
    llm.claims[INSIGHT_SENTENCE] = ("critical", "\x00never")
    locker = _locker(tmp, [EV1, EV2, EV3], hypothesis=[HYP])
    for eid in important:
        locker.get_evidence(eid).importance_score = 0.9
    session = {"1": _entry("市場シェア", chapters["1"], [EV1])}
    if "7" in chapters:
        session["7"] = {"content": chapters["7"], "extracted_content": [],
                        "sources": sources if sources is not None else [EV1[1], HYP[1]]}
    runner = FinalizationRunner(evidence_locker=locker, session_contents=session,
                                language="ja", llm_client=llm, output_dir=tmp)
    runner.claim_exempt_sections |= set(exempt)
    runner._register_sections(chapters)
    verifier = ClaimVerifier(llm_client=llm, language="ja", progress=progress)
    verdict = verifier.verify_report(
        chapters=chapters, evidence_list=runner._body_evidence(),
        citation_manager=runner.citation_mgr,
        critical_questions=questions, claim_exempt_sections=set(exempt))
    return verdict, verifier, llm


def test_exempt_chapter_is_never_extracted_judged_or_covered(tmp_path):
    from deep_research_tool.verification.runtime import VerificationProgress
    s1, _s2, _summary = _body()
    md = _insight_md()
    progress = VerificationProgress()
    verdict, verifier, llm = _verify(
        tmp_path, {"1": s1, "7": md}, {"7"},
        questions=["A社の市場シェアはどの程度か"], progress=progress)
    # no extraction call ever sees the chapter; the chunk totals are the body's
    assert llm.prompts("extract")
    assert not any(INSIGHT_SENTENCE in p for p in llm.prompts("extract"))
    assert verifier.chunks_total == len(verifier._chunk(s1))
    assert progress.snapshot()["chunks_total"] == len(verifier._chunk(s1))
    assert not any(c.section_id == "7" for c in verifier.last_claims)
    # coverage never reads it
    assert llm.prompts("coverage")
    assert not any(INSIGHT_SENTENCE in p for p in llm.prompts("coverage"))
    # it is not body text
    assert verdict.metrics.actual_body_chars == count_body_chars(s1)
    # its citations resolve: the verdict is clean
    assert verdict.metrics.citations_valid
    assert not [i for i in verdict.issues if i.section_id == "7"]


def test_without_the_exemption_the_chapter_would_be_judged(tmp_path):
    """Control: the same chapter, not exempt, is extracted and fails."""
    s1, _s2, _summary = _body()
    verdict, verifier, llm = _verify(tmp_path, {"1": s1, "7": _insight_md()}, set())
    assert any(INSIGHT_SENTENCE in p for p in llm.prompts("extract"))
    assert any(i.section_id == "7" for i in verdict.issues)
    assert verdict.metrics.actual_body_chars > count_body_chars(s1)


def test_citation_validation_still_flags_a_broken_source_in_the_chapter(tmp_path):
    s1, _s2, _summary = _body()
    md = _insight_md() + "  - 【事実】存在しない出典 [SOURCE 9]\n"
    verdict, _verifier, llm = _verify(tmp_path, {"1": s1, "7": md}, {"7"})
    broken = [i for i in verdict.issues
              if i.type == ISSUE_INVALID_CITATION and i.section_id == "7"]
    assert broken and "[9]" in broken[0].reason
    assert verdict.metrics.citations_valid is False
    assert not any("存在しない出典" in p for p in llm.prompts("extract"))


def test_exempt_chapter_raises_no_redundancy_or_unused_evidence(tmp_path):
    s1, _s2, _summary = _body()
    para = ("台帳の数値を突き合わせた結果として、予測の伸びは実績の伸びを大きく上回り、"
            "前提となる設備の整備が追いつくかどうかが見通しを左右すると考えられる。"
            "この点は別の視点からの仮説として扱う。")
    md = "## 7. 考察\n\n" + para + "\n\n" + para + "\n"
    # EV-3 is registered for the chapter, important, and never cited there
    verdict, _verifier, _llm = _verify(tmp_path, {"1": s1, "7": md}, {"7"},
                                       sources=[EV3[1]], important=["EV-3"])
    a = verdict.section_assessments["7"]
    assert a.redundant_passages == [] and a.unused_evidence_ids == []
    assert a.missing_content_units == [] and a.recommended_action == "accept"
    assert a.actual_chars == count_body_chars(md)
    assert not verdict.issues_of(ISSUE_REDUNDANCY)
    assert verdict.metrics.redundant_passages == []
    assert verdict.metrics.unused_high_importance_evidence_ids == []
    # control: as body text the paragraph is redundant and EV-3 unused
    control, _v, _l = _verify(tmp_path / "c", {"1": s1, "7": md}, set(),
                              sources=[EV3[1]], important=["EV-3"])
    assert control.section_assessments["7"].redundant_passages
    assert control.section_assessments["7"].unused_evidence_ids == ["EV-3"]


# ---------------------------------------------------------------------------
# FinalizationController(uncounted_sections=...)
# ---------------------------------------------------------------------------

def _verdict_for(chapters, issues, *, uncounted=(), support=0.5):
    v = StructuredVerdict()
    v.issues = list(issues)
    v.metrics.claim_support_score = support
    v.metrics.claims_total = 1
    v.metrics.actual_body_chars = sum(count_body_chars(t) for k, t in chapters.items()
                                      if k not in uncounted)
    return v


def test_hard_max_room_skips_uncounted_sections():
    chapters = {"1": "あ" * 1000, "7": "考" * 5000}
    plain = FinalizationController(verify_fn=None, hard_max_body_chars=3000)
    assert plain._hard_max_room(chapters) == 0
    ctrl = FinalizationController(verify_fn=None, hard_max_body_chars=3000,
                                  uncounted_sections={"7"})
    assert ctrl._hard_max_room(chapters) == 2000
    assert FinalizationController(verify_fn=None, uncounted_sections={"7"}) \
        ._hard_max_room(chapters) is None


def test_limitations_note_never_lands_in_an_uncounted_chapter():
    issue = VerificationIssue(section_id="1", claim_id="C-1", type=ISSUE_UNSUPPORTED,
                              severity="critical", claim="主張", reason="根拠なし",
                              search_queries=["q"])
    chapters = {"1": "本文", "7": "考察の本文", "要旨": "要旨の本文"}
    ctrl = FinalizationController(
        verify_fn=lambda ch: _verdict_for(ch, [issue], uncounted={"7"}),
        budget=LoopBudget(max_final_research_rounds=0),
        limitations_skip_sections={"要旨"}, uncounted_sections={"7"})
    out = ctrl.run(chapters)
    assert "調査上の限界" in out["chapters"]["1"]
    assert "調査上の限界" not in out["chapters"]["7"]
    # not even as the fallback when every other chapter is skipped
    ctrl = FinalizationController(
        verify_fn=lambda ch: _verdict_for(ch, [issue], uncounted={"7"}),
        budget=LoopBudget(max_final_research_rounds=0),
        limitations_skip_sections={"要旨"}, uncounted_sections={"7"})
    out = ctrl.run({"7": "考察の本文", "要旨": "要旨の本文"})
    assert "調査上の限界" not in out["chapters"]["7"]
    assert "調査上の限界" in out["chapters"]["要旨"]


# ---------------------------------------------------------------------------
# FinalizationRunner
# ---------------------------------------------------------------------------

def _bare_runner(tmp, *, rp=None, llm=None, session=None, locker=None):
    llm = llm or MagicMock()
    return FinalizationRunner(
        evidence_locker=locker or _locker(tmp, [EV1, EV2, EV3], hypothesis=[HYP]),
        session_contents=session if session is not None else {},
        language="ja", llm_client=llm, report_config=rp, output_dir=tmp)


def test_length_target_ignores_exempt_chapters(tmp_path):
    rp = SimpleNamespace(length_mode="fixed", preferred_body_chars=4000)
    runner = _bare_runner(tmp_path, rp=rp)
    runner.render_only_sections |= {"要旨", "7"}
    current = {"1": "あ" * 6000, "2": "い" * 2000, "要旨": "う" * 800, "7": "考" * 3000}
    # before: 4000 - 800 (要旨) - 3000 (7) leaves the 150-char floor per section
    assert runner._section_length_target("1", current) == (6000, 225)
    runner.claim_exempt_sections.add("7")
    # the exempt chapter takes no part of the quota: 3200 split 3:1
    assert runner._section_length_target("1", current) == (6000, 2400)
    assert runner._section_length_target("2", current) == (2000, 800)
    assert runner._section_length_target("7", current) is None


def test_no_section_requirement_for_exempt_chapters(tmp_path):
    runner = _bare_runner(tmp_path)
    runner.claim_exempt_sections.add("7")
    runner._build_requirements([], {"1": "本文", "7": "考察", "付録E": "推定"})
    ids = {r.req_id for r in runner.ledger.requirements()}
    assert "REQ-S1" in ids and "REQ-S7" not in ids
    runner2 = _bare_runner(tmp_path / "b")
    runner2.claim_exempt_sections |= {"7", "付録E"}
    runner2._build_requirements([], {"1": "本文", "7": "考察", "付録E": "推定"})
    assert {r.req_id for r in runner2.ledger.requirements()} == {"REQ-S1"}


def test_exempt_chapter_registers_citations_but_no_section_evidence(tmp_path):
    session = {"1": _entry("市場シェア", "本文", [EV1]),
               "7": {"content": "考察", "sources": [EV1[1], HYP[1]],
                     "extracted_content": [], "layer_chapter": "insight"}}
    runner = _bare_runner(tmp_path, session=session)
    runner.claim_exempt_sections.add("7")
    runner._register_sections({"1": "本文", "7": "考察"})
    assert runner.citation_mgr.mapping("7") == {1: "EV-1", 2: "HYP-1"}
    assert runner.section_evidence["7"] == []
    runner._plan_lengths()
    assert "7" not in runner.planner.plans and "1" in runner.planner.plans


def test_exempt_chapter_is_never_edited(tmp_path):
    llm = MagicMock()
    llm.generate.return_value = MagicMock(content="書き換えた本文")
    rp = SimpleNamespace(length_mode="fixed", preferred_body_chars=1000)
    runner = _bare_runner(tmp_path, rp=rp, llm=llm)
    runner.claim_exempt_sections.add("7")
    current = {"1": "あ" * 3000, "7": "考" * 3000}
    issue = VerificationIssue(section_id="7", type=ISSUE_INVALID_CITATION,
                              severity="critical", reason="存在しない引用番号: [9]")
    for mode in ("rewrite", "compress", "length", "hedge"):
        assert runner._edit_section("7", [issue], current, mode=mode) is None
    llm.generate.assert_not_called()
    assert runner._edit_section("1", [], current, mode="length") == "書き換えた本文"


def test_research_never_registers_evidence_to_an_exempt_chapter(tmp_path):
    search = FakeSearch({NEW_PAGE[0]: NEW_PAGE[1]})
    session = {"1": _entry("市場シェア", "本文", [EV1]),
               "7": {"content": "考察", "sources": [HYP[1]], "extracted_content": []}}
    runner = FinalizationRunner(
        evidence_locker=_locker(tmp_path, [EV1], hypothesis=[HYP]),
        session_contents=session, language="ja", llm_client=MagicMock(),
        search_client=search, output_dir=tmp_path)
    runner.ledger = None          # the legacy round: targets come from issue sections
    runner.claim_exempt_sections.add("7")
    runner._register_sections({"7": "考察", "1": "本文"})
    issue = VerificationIssue(section_id="7", type=ISSUE_UNSUPPORTED, severity="critical",
                              claim="x", search_queries=["q"])
    out = runner._research_round([issue], ["q"])
    assert out["new_sources"] == 1 and out["changed_sections"] == ["1"]
    assert runner.citation_mgr.mapping("7") == {1: "HYP-1"}
    assert session["7"]["sources"] == [HYP[1]] and session["7"]["extracted_content"] == []


def test_body_evidence_filter_hides_hypothesis_check_pages(tmp_path):
    from deep_research_tool.report.finalization_runner import is_body_evidence
    runner = _bare_runner(tmp_path)
    assert runner.body_evidence_filter is is_body_evidence
    ids = [e.id for e in runner._body_evidence()]
    assert ids == ["EV-1", "EV-2", "EV-3"]
    runner.body_evidence_filter = None
    assert [e.id for e in runner._body_evidence()] == ["EV-1", "EV-2", "EV-3", "HYP-1"]
    assert is_body_evidence(SimpleNamespace()) and is_body_evidence(SimpleNamespace(metadata=None))
    assert not is_body_evidence(SimpleNamespace(metadata={"layer": "hypothesis_check"}))


def test_body_evidence_keeps_a_page_a_body_section_registered(tmp_path):
    """Should a hypothesis page ever be merged into a body source, the
    body still verifies the citation it registered itself."""
    session = {"1": _entry("市場シェア", "本文", [HYP]),
               "7": {"content": "考察", "sources": [HYP[1]], "extracted_content": []}}
    runner = _bare_runner(tmp_path, session=session)
    runner.claim_exempt_sections.add("7")
    runner._register_sections({"7": "考察"})
    assert "HYP-1" not in [e.id for e in runner._body_evidence()]
    runner._register_sections({"1": "本文", "7": "考察"})
    assert "HYP-1" in [e.id for e in runner._body_evidence()]


def test_insight_on_leaves_the_body_verification_unchanged(tmp_path):
    """D7: the same body with and without a claim-exempt insight chapter
    citing a hypothesis-check page that would support every body claim:
    the body is judged, edited and decided exactly the same way."""
    for fixed in (False, True):
        off, _llm_off, _r = _scenario_snapshot(tmp_path / f"off{fixed}", fixed=fixed)
        on, llm_on, runner = _scenario_snapshot(tmp_path / f"on{fixed}", fixed=fixed,
                                                insight=True)
        # the identical LLM work: no prompt reads the chapter or the page
        assert on["prompts"] == off["prompts"]
        assert not any(HYP[2][:20] in p or INSIGHT_SENTENCE in p for p in llm_on.prompts())
        assert on["decision"] == off["decision"]
        assert on["history"] == off["history"]
        assert on["limitations"] == off["limitations"]
        assert on["length_report"] == off["length_report"]
        for sid in ("1", "2", "要旨"):
            assert on["raw_chapters"][sid] == off["raw_chapters"][sid]
            assert on["chapters"][sid] == off["chapters"][sid]
        # the chapter itself is frozen as written, its citations renumbered
        # after the body's, and the hypothesis page is in the References
        assert on["raw_chapters"]["7"] == _insight_md()
        n = on["ordered_evidence_ids"].index("HYP-1") + 1
        assert f"[{n}]" in on["chapters"]["7"] and "[SOURCE" not in on["chapters"]["7"]
        assert on["ordered_evidence_ids"][:len(off["ordered_evidence_ids"])] == \
            off["ordered_evidence_ids"]
        assert on["ordered_evidence_ids"][len(off["ordered_evidence_ids"]):] == ["HYP-1"]
        if on["references"] is not None:
            assert "HYP-1" in on["references"]
        v_on, v_off = on["verdict"], off["verdict"]
        assert v_on["issues"] == v_off["issues"]
        assert v_on["metrics"] == v_off["metrics"]
        assert {k: v for k, v in v_on["section_assessments"].items() if k != "7"} == \
            v_off["section_assessments"]
        assert "HYP-1" not in on["evidence_support"]
        assert "### 調査上の限界" not in on["raw_chapters"]["7"]
        # the verification page names the exempt chapter
        assert "検証の対象外の章: 7（考察: 【計算】は式の再計算、【仮説】は追加の検索で別に確認）" \
            "。本文の事実確認には含めません。" in on["html"]
        assert "検証の対象外" not in off["html"]
        assert runner.ledger.get("REQ-S7") is None


def test_a_marked_session_entry_is_exempt_without_flags(tmp_path):
    """verify-only and the ``report`` command pass no flags: the session
    entry's layer marker alone keeps the chapter exempt and unedited."""
    flagged, _l1, _r1 = _scenario_snapshot(tmp_path / "a", fixed=True, insight=True)
    marked, _l2, runner = _scenario_snapshot(tmp_path / "b", fixed=True, insight=True,
                                             flags=False)
    assert {"7"} <= runner.claim_exempt_sections and {"7"} <= runner.render_only_sections
    assert "7" not in runner.citation_exempt_sections
    assert _digest(marked) == _digest(flagged)
    session = {"付録E": {"content": "推定", "sources": [], "extracted_content": [],
                       "layer_chapter": "image_estimate"},
               "1": {"content": "本文", "sources": [], "extracted_content": []}}
    runner = _bare_runner(tmp_path / "c", session=session)
    runner._exempt_layer_chapters({"1": "本文", "付録E": "推定"})
    assert runner.claim_exempt_sections == {"付録E"}
    assert runner.render_only_sections == {"付録E"}
    assert runner.citation_exempt_sections == {"付録E"}


def test_exempt_note_names_each_chapter(tmp_path):
    session = {"7": {"layer_chapter": "insight"}, "付録E": {"layer_chapter": "image_estimate"}}
    runner = _bare_runner(tmp_path, session=session)
    assert runner._claim_exempt_note(["1", "7"]) == ""
    runner.claim_exempt_sections |= {"7", "付録E"}
    assert runner._claim_exempt_note(["1", "7", "付録D", "付録E"]) == (
        "検証の対象外の章: 7（考察: 【計算】は式の再計算、【仮説】は追加の検索で別に確認）、"
        "付録E（画像からの推定）。本文の事実確認には含めません。")
    runner.language = "en"
    runner.session_contents = {}
    runner.claim_exempt_sections = {"Appendix E", "Analysis"}
    assert runner._claim_exempt_note() == (
        "Chapters outside verification: Analysis, Appendix E (values estimated from "
        "images). They are not part of the body fact-check.")


def test_classify_new_evidence_equals_the_old_method(tmp_path):
    from deep_research_tool.evidence.locker import SourceType
    from deep_research_tool.evidence.source_metadata import extract_source_metadata
    from deep_research_tool.report.finalization_runner import classify_new_evidence

    def old_method(url, text):        # the pre-stage-C method body
        meta = extract_source_metadata(url, text=text)
        return (meta["published_date"], SourceType(meta["source_type"]),
                meta["is_primary_source"])

    runner = _bare_runner(tmp_path)
    cases = [
        ("https://www.meti.go.jp/press/2024/05/20240510001.html",
         "経済産業省は2024年5月10日、統計を公表した。" * 5),
        ("https://example.com/blog/post", "公開日: 2023-11-02 ブログ記事" * 5),
        ("https://www.stat.go.jp/data/", ""),
        ("https://arxiv.org/abs/2401.00001", "Published 2024-01-02. Abstract." * 5),
    ]
    for url, text in cases:
        new = classify_new_evidence(url, text)
        assert new == old_method(url, text)
        assert new == runner._classify_new_evidence(url, text)
        published, src_type, is_primary = new
        assert isinstance(src_type, str) and isinstance(is_primary, bool)
        assert published is None or isinstance(published, str)

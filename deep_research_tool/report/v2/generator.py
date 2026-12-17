"""
Report Generator V2 - Enhanced report generation with consistency features.

Version 2.0 adds:
- Global context maintenance across chapters
- Terminology consistency via glossary
- Previous chapter summaries for continuity
- Fact tracking to prevent contradictions
- Post-generation consistency checking
- Two-phase generation (draft + refinement)
"""

import json
import re
import logging
import time
import unicodedata
from collections import Counter
from ...utils.helpers import ResearchWarnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Any, Callable, Tuple
from datetime import datetime

from .context import ReportContext, WritingStyle, TargetAudience, ChapterSummary
from .consistency import ConsistencyChecker, ConsistencyReport
from .glossary import GlossaryManager
from ...utils.helpers import split_prose_and_meta

# Delimiter between chapter prose and metadata JSON in generation responses
CHAPTER_META_DELIMITER = "===CHAPTER_META==="

# Paragraph-leading label prefixes that make prose read like bullet notes
# ("結論：〜", "要点：〜"). Some models emit these compulsively (especially
# when a style instruction mentions conclusions-first); strip the label and
# keep the sentence. Headings / tables / bullets / quotes are left untouched.
_LABEL_PREFIX_RE = re.compile(
    r'^(?:\*\*)?(?:結論|要点|ポイント|概要|まとめ|示唆|考察|分析)(?:\*\*)?[：:]\s*'
)


def strip_label_prefixes(text: str) -> str:
    """Remove note-style label prefixes (結論： etc.) from paragraph starts."""
    out = []
    for line in text.split("\n"):
        stripped = line.lstrip()
        is_block = stripped.startswith(("#", "|", ">", "- ", "* ")) or \
            re.match(r"^\d+[.)]\s", stripped)
        if not is_block:
            indent = line[:len(line) - len(stripped)]
            new = _LABEL_PREFIX_RE.sub("", stripped)
            if new != stripped and new:
                line = indent + new
        out.append(line)
    return "\n".join(out)

logger = logging.getLogger(__name__)


def _protected_prose(text: str, terms=()) -> tuple:
    """Facts a prose-only edit cannot alter without another evidence check."""
    normalized = unicodedata.normalize("NFKC", text)
    citations = tuple(re.findall(r"\[SOURCE\s*:?\s*(\d+)\]", normalized))
    without_refs = re.sub(r"\[SOURCE\s*:?\s*\d+\]", "", normalized)
    # Keep number+unit together: swapping 10mg/20kg to 20mg/10kg must fail
    # even though the document-wide bags of numbers and units are unchanged.
    quantities = tuple(re.findall(
        r"[+−-]?\d+(?:[,\.]\d+)*(?:\s*(?:%|％|mg|kg|g|ml|mL|L|mm|cm|km|m|ppm|ppb|mol|USD|EUR|JPY|年|月|日|億|万|兆|円|人|件|倍|ドル))?", without_refs))
    headings = tuple(re.findall(r"^\s*#{1,6}\s+.*$", normalized, re.MULTILINE))
    urls = Counter(re.findall(r"https?://[^\s)\]>]+", normalized))
    known_terms = tuple((term, normalized.count(unicodedata.normalize("NFKC", term)))
                        for term in sorted(set(terms)) if isinstance(term, str) and term)
    # Preserve quantity order as well as values: this conservative guard also
    # rejects quantity swaps between entities. Final verification still checks
    # the meaning; these anchors alone are not an entailment test.
    return citations, quantities, headings, urls, known_terms


def _section_sort_key(item) -> Tuple:
    """
    Natural sort key for section numbers like "1", "1.1", "2", "10", "10.1".

    Converts section number strings into tuples of integers for proper
    numerical ordering:
        "1"    -> (1,)
        "1.1"  -> (1, 1)
        "2"    -> (2,)
        "10"   -> (10,)
        "10.1" -> (10, 1)

    This ensures "2" comes before "10" (numerical order), not after "1.9"
    and before "10" (lexicographic order).
    """
    key = item[0] if isinstance(item, tuple) else item
    parts = []
    for part in str(key).split('.'):
        try:
            parts.append(int(part))
        except ValueError:
            # Non-numeric parts (e.g., "A", "_executive") sort after numbers
            parts.append(float('inf'))
    return tuple(parts)


class ReportFormatError(Exception):
    """Raised when report cannot be saved in the requested format (strict_format mode)."""

    def __init__(self, message: str, debug_md_path: str = None, original_error: Exception = None):
        super().__init__(message)
        self.debug_md_path = debug_md_path
        self.original_error = original_error


# Pre-compiled regex for XML sanitization (covers ALL illegal XML 1.0 characters)
# XML 1.0 legal chars: #x9 | #xA | #xD | [#x20-#xD7FF] | [#xE000-#xFFFD] | [#x10000-#x10FFFF]
# Everything else is illegal and must be removed.
_XML_ILLEGAL_CHARS_RE = re.compile(
    '['
    '\x00-\x08'          # C0 control chars (except TAB \x09)
    '\x0b\x0c'           # VT, FF (except LF \x0a, CR \x0d)
    '\x0e-\x1f'          # C0 control chars (cont.)
    '\x7f'               # DEL
    '\x80-\x84'          # C1 control chars
    '\x86-\x9f'          # C1 control chars (except NEL \x85)
    '\ud800-\udfff'      # Surrogate pairs (isolated)
    '\ufdd0-\ufdef'      # Non-characters
    '\ufffe\uffff'        # Non-characters (BOM reverse, etc.)
    ']',
)


def _sanitize_for_xml(text: str) -> str:
    """
    Remove characters illegal in XML 1.0 from text.

    DOCX files are XML internally. XML 1.0 spec defines legal chars as:
        #x9 | #xA | #xD | [#x20-#xD7FF] | [#xE000-#xFFFD] | [#x10000-#x10FFFF]

    All other characters (control chars, surrogates, non-characters, DEL, C1 range)
    are stripped to prevent doc.save() XML serialization errors.
    """
    if not text:
        return text
    return _XML_ILLEGAL_CHARS_RE.sub('', text)


@dataclass
class ChapterContent:
    """Generated chapter content with metadata."""
    section_number: str
    section_title: str
    content: str
    word_count: int = 0
    key_points: List[str] = field(default_factory=list)
    terms_used: List[str] = field(default_factory=list)
    facts_stated: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    is_draft: bool = True
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class GenerationResult:
    """Result of report generation."""
    chapters: Dict[str, ChapterContent]
    context: ReportContext
    consistency_report: Optional[ConsistencyReport] = None
    total_word_count: int = 0
    generation_time_seconds: float = 0.0


class ReportGeneratorV2:
    """
    Enhanced report generator with consistency features.

    This is the V2 implementation that ensures consistency across all chapters
    by maintaining global context, terminology, and fact tracking.

    Usage:
        generator = ReportGeneratorV2(
            llm_client=llm,
            writing_style=WritingStyle.BUSINESS,
            target_audience=TargetAudience.BUSINESS,
        )

        result = generator.generate_report(
            research_topic="炭素繊維の市場調査",
            research_plan=plan,
            section_contents=section_contents,
        )
    """

    # Default per-chapter length target (chars) when neither target_pages
    # nor target_characters is specified
    DEFAULT_CHAPTER_CHARS_JA = 1500
    DEFAULT_CHAPTER_CHARS_EN = 2500

    # Short-chapter guard: a chapter below target * ratio triggers one
    # expansion retry; if it is still below, a ResearchWarning is recorded
    SHORT_CHAPTER_RATIO = 0.4

    def __init__(
        self,
        llm_client,
        language: str = "ja",
        writing_style: WritingStyle = WritingStyle.BUSINESS,
        target_audience: TargetAudience = TargetAudience.BUSINESS,
        technical_level: int = 3,
        enable_consistency_check: bool = True,
        enable_two_phase: bool = True,
        enable_polish: bool = True,
        progress_callback: Callable[[str, int, int], None] = None,
        target_pages: Optional[int] = None,
        target_characters: Optional[int] = None,
        figure_placement: str = "inline",
    ):
        """
        Initialize ReportGeneratorV2.

        Args:
            llm_client: LLM API client
            language: Target language
            writing_style: Writing style for the report
            target_audience: Target audience
            technical_level: Technical level (1-5)
            enable_consistency_check: Run consistency check after generation
            enable_two_phase: Enable two-phase generation (draft + refinement)
            enable_polish: Run a final naturalness polish pass over all chapters
            progress_callback: Progress callback function
            target_pages: Target page count (approximate, 1 page ≈ 1500 chars ja / 500 words en)
            target_characters: Target character count (overrides target_pages if set)
            figure_placement: "inline" (default) or "page_top" — numbered figures
                at the top of pages in the PDF (Word: before the paragraph that
                refers to them); HTML and Markdown stay inline
        """
        self.llm = llm_client
        self.language = language
        from .. import figure_layout
        self.figure_placement = figure_layout.normalize_placement(figure_placement)
        # what the reader should be told about the layout (run notes)
        self.layout_notes: List[str] = []
        # figure first: {section number: the chapter's figure brief}
        # (figure_first.FigureFirst.brief). A chapter with a brief gets
        # it — and the rule to explain each figure by its number — in its
        # writing prompt; without one the prompt is what it always was.
        self.figure_briefs: Dict[str, str] = {}
        self._chapter_target_chars = None
        self.writing_style = writing_style
        self.target_audience = target_audience
        self.technical_level = technical_level
        self.enable_consistency_check = enable_consistency_check
        self.enable_two_phase = enable_two_phase
        self.enable_polish = enable_polish
        self.progress_callback = progress_callback
        self.target_pages = target_pages
        self.target_characters = target_characters
        # Stage-1 adaptive length: per-section character targets from the
        # LengthPlanner's pre-draft allocation ({section_id: chars}).
        # When set, each chapter's length instruction uses its own target
        # instead of the uniform per-chapter average.
        self.section_char_targets: Dict[str, int] = {}
        # Optional live-report sink: notified after every chapter draft
        # and after refine/polish updates (content is a DRAFT until the
        # finalization pipeline freezes it)
        self.live_sink = None

        # Initialize components
        self.glossary_manager = GlossaryManager(llm_client, language)
        self.consistency_checker = ConsistencyChecker(llm_client, language)

    def _notify_live(self, section_number: str, section_title: str,
                     content: str) -> None:
        if self.live_sink is None:
            return
        try:
            self.live_sink.on_section(section_number, section_title,
                                      content, draft=True)
        except Exception as e:
            print(f"[ReportGeneratorV2] live sink failed: {e}")
            self.live_sink = None

    def generate_report(
        self,
        research_topic: str,
        research_plan: Any,
        section_contents: Dict[str, Any],
        report_title: str = "",
    ) -> GenerationResult:
        """
        Generate a complete report with consistency features.

        Args:
            research_topic: Original research topic
            research_plan: ResearchPlan object
            section_contents: Dict of section_number -> extracted content
            report_title: Optional report title

        Returns:
            GenerationResult with all chapters and metadata
        """
        import time
        start_time = time.time()

        # Initialize context
        context = ReportContext(
            research_topic=research_topic,
            report_title=report_title or research_topic,
            language=self.language,
            writing_style=self.writing_style,
            target_audience=self.target_audience,
            technical_level=self.technical_level,
        )

        # Phase 0: Initialize glossary
        self._report_progress("Initializing glossary...", 0, 100)
        initial_glossary = self.glossary_manager.create_initial_glossary(
            research_topic=research_topic,
            research_plan=research_plan,
        )
        for key, entry in initial_glossary.items():
            context.add_glossary_term(
                term=entry.get("term", key),
                definition=entry.get("definition", ""),
                aliases=entry.get("aliases", []),
                preferred_form=entry.get("preferred_form", ""),
            )

        # Get sections from plan
        sections = self._get_sections_from_plan(research_plan)
        total_sections = len(sections)

        # Calculate per-chapter target length
        self._chapter_target_chars = None
        if total_sections > 0:
            if self.target_characters:
                self._chapter_target_chars = self.target_characters // total_sections
            elif self.target_pages:
                chars_per_page = 1500 if self.language == "ja" else 2500
                self._chapter_target_chars = (self.target_pages * chars_per_page) // total_sections

        # Default per-chapter target when no explicit target is given.
        # Without a length instruction the LLM tends to write very short
        # chapters (a few hundred characters), so always give one.
        if self._chapter_target_chars is None:
            self._chapter_target_chars = (
                self.DEFAULT_CHAPTER_CHARS_JA if self.language == "ja"
                else self.DEFAULT_CHAPTER_CHARS_EN
            )

        # Phase 1: Generate drafts
        chapters: Dict[str, ChapterContent] = {}

        for i, section in enumerate(sections):
            section_num = section.get("section", str(i + 1))
            section_title = section.get("title", f"Section {i + 1}")
            section_desc = section.get("description", "")

            self._report_progress(
                f"Generating chapter {section_num}: {section_title}",
                int(10 + (i / total_sections) * 60), 100
            )

            # Get content for this section
            content_data = section_contents.get(section_num, {})

            # Generate chapter with context
            chapter = self._generate_chapter(
                section_number=section_num,
                section_title=section_title,
                section_description=section_desc,
                content_data=content_data,
                context=context,
            )

            chapters[section_num] = chapter
            self._notify_live(section_num, section_title, chapter.content)

            # Update context with chapter summary
            summary = self._extract_chapter_summary(chapter)
            context.add_chapter_summary(
                section_number=section_num,
                section_title=section_title,
                summary=summary,
                key_points=chapter.key_points,
                terms_introduced=chapter.terms_used,
                facts_established=chapter.facts_stated,
                word_count=chapter.word_count,
            )

            # Extract and add any new terms
            new_terms = self.glossary_manager.extract_terms_from_content(
                chapter.content, section_num
            )
            for term_candidate in new_terms:
                if term_candidate.term.lower() not in context.glossary:
                    context.add_glossary_term(
                        term=term_candidate.term,
                        definition="",
                        aliases=[term_candidate.expanded_form] if term_candidate.expanded_form else [],
                        section=section_num,
                    )

        # Phase 2: Consistency check and refinement
        consistency_report = None
        if self.enable_consistency_check:
            self._report_progress("Checking consistency...", 75, 100)
            chapter_texts = {k: v.content for k, v in chapters.items()}
            consistency_report = self.consistency_checker.check_all(chapter_texts, context)

            if self.enable_two_phase and not consistency_report.is_consistent:
                self._report_progress("Refining for consistency...", 85, 100)
                chapters = self._refine_chapters(chapters, consistency_report, context)

        # Phase 3: Naturalness polish over all chapters
        if self.enable_polish:
            self._report_progress("Polishing chapters for naturalness...", 90, 100)
            # Newly written chapters already receive the style guide. Only
            # flagged chapters need a second full prose pass.
            style_sections = set()
            if consistency_report is not None:
                from .consistency import IssueType
                for issue in consistency_report.issues:
                    if issue.issue_type in (IssueType.STYLE, IssueType.TERMINOLOGY, IssueType.DUPLICATION):
                        style_sections.add(issue.section)
                        style_sections.update(issue.related_sections)
            for sid, chapter in chapters.items():
                if any(_LABEL_PREFIX_RE.match(line.strip()) for line in chapter.content.splitlines()):
                    style_sections.add(sid)
            chapters = self._polish_chapters(chapters, context, section_ids=style_sections)

        # Calculate totals
        total_word_count = sum(c.word_count for c in chapters.values())
        context.total_word_count = total_word_count

        self._report_progress("Generation complete", 100, 100)

        return GenerationResult(
            chapters=chapters,
            context=context,
            consistency_report=consistency_report,
            total_word_count=total_word_count,
            generation_time_seconds=time.time() - start_time,
        )

    def _figure_block(self, section_number: str) -> str:
        """The figures of a chapter for its writing prompt (figure first):
        the brief and the same rule the research-stage writer gets
        (ContentExtractor._figure_block). "" without a brief."""
        brief = str((getattr(self, "figure_briefs", None) or {}).get(str(section_number)) or "").strip()
        if not brief:
            return ""
        from ...research.content_extractor import ContentExtractor
        stub = object.__new__(ContentExtractor)        # only .language is read
        stub.language = self.language
        return ContentExtractor._figure_block(stub, brief)

    def _generate_chapter(
        self,
        section_number: str,
        section_title: str,
        section_description: str,
        content_data: Any,
        context: ReportContext,
    ) -> ChapterContent:
        """Generate a single chapter with context awareness."""

        # Build the prompt with full context
        context_prompt = context.get_full_context_prompt()

        # Format content data — include both summary and raw content per source.
        # The Researcher stores section_contents entries with keys
        # title/content/summary/sources; extracted_content is preferred when
        # a caller provides per-source material.
        no_info = "情報なし" if self.language == "ja" else "No information"
        if isinstance(content_data, dict):
            sources = content_data.get("sources", [])
            extracted = content_data.get("extracted_content", [])
            if extracted:
                source_blocks = []
                for i, e in enumerate(extracted[:10]):
                    title = e.get("title", "N/A")
                    summary = e.get("content", "")
                    raw = e.get("raw_content", "")
                    key_pts = e.get("key_points", [])
                    block = f"[SOURCE {i+1}] {title}\n"
                    if summary:
                        block += f"【要約】\n{summary}\n"
                    if key_pts:
                        block += f"【要点】{', '.join(key_pts[:5])}\n"
                    if raw:
                        block += f"【原文】\n{raw}\n"
                    source_blocks.append(block)
                content_summary = "\n---\n".join(source_blocks)
            else:
                parts = []
                body = content_data.get("content", "")
                if body:
                    parts.append(body[:4000])
                summary = content_data.get("summary", "")
                if summary:
                    label = "要約: " if self.language == "ja" else "Summary: "
                    parts.append(label + summary[:600])
                if sources:
                    label = "情報源:" if self.language == "ja" else "Sources:"
                    parts.append(label + "\n" + "\n".join(
                        f"- {s}" for s in sources[:10]
                    ))
                content_summary = "\n\n".join(parts) if parts else no_info
        else:
            sources = []
            content_summary = str(content_data)[:4000] if content_data else no_info

        # Per-section target from the stage-1 length allocation wins over
        # the uniform per-chapter average
        section_target = self.section_char_targets.get(section_number) \
            or self._chapter_target_chars
        length_instruction_ja = ""
        length_instruction_en = ""
        if section_target:
            length_instruction_ja = f"\n8. このセクションは約{section_target}文字を目安に執筆する"
            length_instruction_en = f"\n8. Target approximately {section_target} characters for this section"

        figure_block = self._figure_block(section_number)

        if self.language == "ja":
            prompt = f"""{context_prompt}

【現在執筆中のセクション】
セクション番号: {section_number}
タイトル: {section_title}
説明: {section_description}

【収集された情報】
{content_summary}
{figure_block}
【執筆指示】
上記の情報を基に、このセクションの内容を執筆してください。

重要な注意点：
1. 用語統一ルールに従い、一貫した用語を使用する
2. 前章までの内容と矛盾しないようにする
3. 文体・スタイル指示に従う
4. 事実に基づいた記述を行い、推測は「〜と考えられる」などの表現で明示する
5. 必要に応じて前章を参照する
6. 情報の出典を示すため、該当箇所に [SOURCE N] の形式で引用番号を付与する（Nは上記情報のSOURCE番号）
7. 本文は散文パラグラフで記述する。箇条書き（-、*、1.）や表は、比較一覧・手順・仕様など列挙が本質的に適切な場合のみ使用し、通常の説明・分析・考察は必ず文章で書く{length_instruction_ja}

【出力形式】
まず本文をマークダウンでそのまま書く（章見出し「## {section_number}. {section_title}」から始める）。
JSONやコードブロックで囲まない。

本文の後、最後に次の区切り記号とメタ情報を必ず出力する:

{CHAPTER_META_DELIMITER}
{{"key_points": ["要点1", "要点2", "要点3"], "terms_used": ["使用した専門用語1"], "facts_stated": ["記述した重要な事実1"]}}"""
        else:
            prompt = f"""{context_prompt}

[CURRENT SECTION]
Section: {section_number}
Title: {section_title}
Description: {section_description}

[GATHERED INFORMATION]
{content_summary}
{figure_block}
[WRITING INSTRUCTIONS]
Write this section based on the above information.

Important notes:
1. Follow terminology consistency rules
2. Do not contradict previous chapters
3. Follow style instructions
4. Base writing on facts; phrase speculation naturally as your assessment
5. Reference previous chapters when appropriate
6. Include citation markers [SOURCE N] in the text where information from sources is used (N corresponds to the SOURCE number above)
7. Write in continuous prose paragraphs. Use bullet lists or tables only for comparisons, specifications, or steps where enumeration is inherently appropriate{length_instruction_en}

[OUTPUT FORMAT]
Write the body directly as markdown (start with the heading "## {section_number}. {section_title}").
Do not wrap it in JSON or a code block.

After the body, output this delimiter followed by metadata:

{CHAPTER_META_DELIMITER}
{{"key_points": ["point1", "point2", "point3"], "terms_used": ["technical term1"], "facts_stated": ["fact1"]}}"""

        try:
            response = self.llm.generate(prompt)

            # Guard against None/empty response (OpenAI API can return content=None)
            if not response or not response.content:
                _msg = (f"LLM returned empty response for section {section_number} "
                        f"'{section_title}'. This chapter has placeholder content only.")
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.CRITICAL, "ReportGeneratorV2", _msg)
                if self.language == "ja":
                    placeholder = (f"## {section_number}. {section_title}\n\n"
                                   f"**[警告]** このセクションの内容を生成できませんでした"
                                   f"（LLM応答が空でした）。")
                else:
                    placeholder = (f"## {section_number}. {section_title}\n\n"
                                   f"**[WARNING]** Content generation failed for this section "
                                   f"(LLM returned empty response).")
                return ChapterContent(
                    section_number=section_number,
                    section_title=section_title,
                    content=placeholder,
                    word_count=0,
                    is_draft=True,
                )

            body, meta = split_prose_and_meta(response.content, CHAPTER_META_DELIMITER)

            if not body or not body.strip():
                raise ValueError("Empty chapter body in LLM response")

            # Short-chapter guard: a draft far below the target usually means
            # the LLM under-delivered, not that evidence is missing. Retry
            # once with an explicit expansion prompt before accepting it.
            min_chars = (
                int(section_target * self.SHORT_CHAPTER_RATIO)
                if section_target else 800
            )
            if len(body.strip()) < min_chars:
                body, meta = self._expand_short_chapter(
                    section_number=section_number,
                    section_title=section_title,
                    draft_body=body,
                    draft_meta=meta,
                    content_summary=content_summary,
                    context=context,
                    min_chars=min_chars,
                )

            # Note-style label prefixes (結論： etc.) break the prose flow
            body = strip_label_prefixes(body)

            return ChapterContent(
                section_number=section_number,
                section_title=section_title,
                content=body,
                word_count=len(body),
                key_points=meta.get("key_points", []),
                terms_used=meta.get("terms_used", []),
                facts_stated=meta.get("facts_stated", []),
                citations=sources,
                is_draft=True,
            )

        except Exception as e:
            print(f"[ReportGeneratorV2] Chapter generation failed for section {section_number}: {e}")
            return ChapterContent(
                section_number=section_number,
                section_title=section_title,
                content=f"## {section_number}. {section_title}\n\n（生成エラー: {e}）",
                word_count=0,
                is_draft=True,
            )

    def _expand_short_chapter(
        self,
        section_number: str,
        section_title: str,
        draft_body: str,
        draft_meta: Dict[str, Any],
        content_summary: str,
        context: ReportContext,
        min_chars: int,
    ):
        """Retry a too-short chapter once with an explicit expansion prompt.

        Returns (body, meta): the expanded version when the retry produced a
        longer chapter, otherwise the original draft. Records a
        ResearchWarning when the chapter is still below min_chars afterwards,
        so the shortfall is visible in the final report instead of silent.
        """
        target = self._chapter_target_chars or (
            self.DEFAULT_CHAPTER_CHARS_JA if self.language == "ja"
            else self.DEFAULT_CHAPTER_CHARS_EN
        )
        print(f"[ReportGeneratorV2] Section {section_number} draft is short "
              f"({len(draft_body)} chars < {min_chars}); retrying with an "
              f"expansion prompt")

        style_instructions = context.get_style_instructions()
        # figure first: the rewrite keeps the chapter's figure paragraphs
        # (the same brief and rule as its first draft; "" without a brief,
        # so the prompt is unchanged)
        figure_block = self._figure_block(section_number)

        if self.language == "ja":
            prompt = f"""以下はレポートの章「{section_number}. {section_title}」の草稿ですが、短すぎます（現在約{len(draft_body)}字、目標約{target}字）。

【草稿】
{draft_body}

【利用可能な情報源】
{content_summary}

{style_instructions}{figure_block}

【指示】
1. 情報源の具体的な数値・事実・引用を活用し、目標分量まで内容を拡充して書き直す
2. 引用番号 [SOURCE N] は維持・追加する（この表記は一字一句変えない）
3. 情報源にない情報を捏造しない。同じ内容の水増しではなく、根拠・背景・比較・分析・示唆を加えて深める
4. 章見出し「## {section_number}. {section_title}」から始め、本文をマークダウンでそのまま書く（JSONやコードブロックで囲まない）

本文の後、最後に次の区切り記号とメタ情報を必ず出力する:

{CHAPTER_META_DELIMITER}
{{"key_points": ["要点1", "要点2"], "terms_used": ["使用した専門用語1"], "facts_stated": ["記述した事実1"]}}"""
        else:
            prompt = f"""The following draft of report chapter "{section_number}. {section_title}" is too short (about {len(draft_body)} chars now, target about {target} chars).

[DRAFT]
{draft_body}

[AVAILABLE SOURCES]
{content_summary}

{style_instructions}{figure_block}

[INSTRUCTIONS]
1. Rewrite and expand the chapter toward the target length using concrete figures, facts, and quotes from the sources
2. Keep and add [SOURCE N] citation markers exactly as-is
3. Do not fabricate information absent from the sources; deepen with evidence, background, comparison, analysis, and implications rather than padding
4. Start with the heading "## {section_number}. {section_title}" and write the body directly as markdown (no JSON, no code block)

After the body, output this delimiter followed by metadata:

{CHAPTER_META_DELIMITER}
{{"key_points": ["point1", "point2"], "terms_used": ["technical term1"], "facts_stated": ["fact1"]}}"""

        try:
            response = self.llm.generate(prompt)
            if response and response.content:
                new_body, new_meta = split_prose_and_meta(
                    response.content, CHAPTER_META_DELIMITER
                )
                if new_body and len(new_body.strip()) > len(draft_body.strip()):
                    draft_body = new_body
                    draft_meta = new_meta or draft_meta
        except Exception as e:
            print(f"[ReportGeneratorV2] Expansion retry failed for section "
                  f"{section_number}: {e}")

        if len(draft_body.strip()) < min_chars:
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM,
                "ReportGeneratorV2",
                f"Section {section_number} '{section_title}' remains short even "
                f"after an expansion retry ({len(draft_body)} chars, minimum "
                f"{min_chars}, target {target}). The gathered evidence for this "
                f"section is likely insufficient — consider more research "
                f"iterations, more pages per query, or gap-fill rounds.",
            )

        return draft_body, draft_meta

    def _extract_chapter_summary(self, chapter: ChapterContent) -> str:
        """Extract a summary from chapter content."""
        content = chapter.content

        # Try to get first paragraph or first 300 chars
        paragraphs = content.split("\n\n")
        for p in paragraphs:
            p = p.strip()
            if len(p) > 50 and not p.startswith("#"):
                return p[:300] + ("..." if len(p) > 300 else "")

        return content[:300] + ("..." if len(content) > 300 else "")

    def _refine_chapters(
        self,
        chapters: Dict[str, ChapterContent],
        consistency_report: ConsistencyReport,
        context: ReportContext,
    ) -> Dict[str, ChapterContent]:
        """Refine chapters based on consistency issues."""

        # Get sections that need refinement
        sections_to_refine = set()
        for issue in consistency_report.issues:
            if issue.section and issue.section != "全体":
                sections_to_refine.add(issue.section)
            for related in issue.related_sections:
                sections_to_refine.add(related)

        # Refine each affected section
        for section_num in sections_to_refine:
            if section_num not in chapters:
                continue

            chapter = chapters[section_num]
            issues_for_section = consistency_report.get_issues_by_section(section_num)

            if not issues_for_section:
                continue

            # Build refinement prompt
            issues_text = "\n".join([
                f"- [{i.issue_type.value}] {i.description}"
                for i in issues_for_section
            ])

            if self.language == "ja":
                prompt = f"""以下の章を修正してください。

【現在の内容】
{chapter.content}

【検出された問題】
{issues_text}

【修正指示】
上記の問題を解決するように内容を修正してください。
用語の統一、矛盾の解消、文体の調整を行ってください。

修正後の本文のみを出力してください（JSON不要）:"""
            else:
                prompt = f"""Please revise the following chapter.

[CURRENT CONTENT]
{chapter.content}

[DETECTED ISSUES]
{issues_text}

[REVISION INSTRUCTIONS]
Fix the above issues. Unify terminology, resolve contradictions, adjust style.

Output only the revised content (no JSON):"""

            try:
                response = self.llm.generate(prompt)
                refined_content = response.content.strip()

                # Update chapter
                chapter.content = strip_label_prefixes(refined_content)
                chapter.word_count = len(refined_content)
                chapter.is_draft = False
                self._notify_live(section_num, chapter.section_title,
                                  chapter.content)

            except Exception as e:
                print(f"[ReportGeneratorV2] Refinement failed for {section_num}: {e}")
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.MEDIUM,
                    "ReportGeneratorV2",
                    f"Consistency refinement failed for section {section_num}. "
                    f"Chapter remains as draft with potential consistency issues. "
                    f"Error: {e}",
                )

        return chapters

    def _polish_chapters(
        self,
        chapters: Dict[str, ChapterContent],
        context: ReportContext,
        section_ids=None,
    ) -> Dict[str, ChapterContent]:
        """
        Polish all chapters for naturalness (one LLM call per chapter).

        Facts, numbers, citations and heading structure are kept intact; only
        the prose quality is improved. A rewrite whose length falls outside
        60%-150% of the original is rejected to guard against summarizing or
        inflating rewrites.
        """
        style_instructions = context.get_style_instructions()
        prev_tail = ""

        for section_num in sorted(chapters.keys(), key=_section_sort_key):
            chapter = chapters[section_num]
            if not chapter.content or not chapter.content.strip():
                continue
            if section_ids is not None and section_num not in section_ids:
                prev_tail = chapter.content[-300:]
                continue

            if self.language == "ja":
                prompt = f"""あなたは日本語の報告書の推敲者です。以下の章の内容・事実・構成は変えずに、日本語としての自然さだけを磨いてください。

{style_instructions}

【直前の章の末尾（つながりの参考。書き換え対象ではない）】
{prev_tail or "（これが最初の章）"}

【推敲対象の章】
{chapter.content}

【推敲ルール】
1. 事実・数値・固有名詞・出典表記・見出し構成は一切変更しない。情報の追加・削除もしない。
2. 翻訳調・単調な文末・不自然な語順・冗長表現を直し、段落内と段落間の流れを滑らかにする。
3. 文体（です・ます調／である調）は上記スタイル指示に統一する。
4. 「結論：」「要点：」のようなラベル書きや細切れの短文の羅列があれば、通常の流れる文章に書き直す。段落同士は接続表現でつなぎ、章全体を調子の通った文章にする。
5. 修正が不要な文はそのまま残してよい。

推敲後の本文のみを出力（前置き・JSON・コードブロック不要）:"""
            else:
                prompt = f"""You are a prose editor for a research report. Polish the following chapter for naturalness only, without changing its content, facts, or structure.

{style_instructions}

[END OF PREVIOUS CHAPTER (for transition context; not to be rewritten)]
{prev_tail or "(this is the first chapter)"}

[CHAPTER TO POLISH]
{chapter.content}

[EDITING RULES]
1. Do not change facts, numbers, proper nouns, citations, or heading structure. Do not add or remove information.
2. Fix awkward phrasing, monotonous sentence endings, and redundancy; smooth the flow within and between paragraphs.
3. Keep the style consistent with the instructions above.
4. Sentences that need no edits may be kept as-is.

Output only the polished body (no preamble, no JSON, no code block):"""

            try:
                response = self.llm.generate(prompt)
                polished = response.content.strip()

                original_len = len(chapter.content)
                known_terms = list(chapter.terms_used) + list(context.glossary.keys())
                facts_preserved = _protected_prose(chapter.content, known_terms) == _protected_prose(polished, known_terms)
                if polished and facts_preserved and 0.6 * original_len <= len(polished) <= 1.5 * original_len:
                    polished = strip_label_prefixes(polished)
                    chapter.content = polished
                    chapter.word_count = len(polished)
                    chapter.is_draft = False
                    self._notify_live(section_num, chapter.section_title,
                                      chapter.content)
                else:
                    print(f"[ReportGeneratorV2] Polish rejected for {section_num} "
                          f"(facts preserved={facts_preserved}, length {len(polished)} vs original {original_len})")
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.LOW,
                        "ReportGeneratorV2",
                        f"第{section_num}章の推敲結果が事実・引用または長さの検査で棄却され、"
                        f"下書きのまま出力されています。",
                    )
            except Exception as e:
                print(f"[ReportGeneratorV2] Polish failed for {section_num}: {e}")
                ResearchWarnings.get_instance().add(
                    ResearchWarnings.LOW,
                    "ReportGeneratorV2",
                    f"第{section_num}章の推敲パスが失敗し、下書きのまま"
                    f"出力されています。Error: {e}",
                )

            prev_tail = chapter.content[-300:]

        return chapters

    def _get_sections_from_plan(self, research_plan: Any) -> List[Dict[str, str]]:
        """Extract sections from research plan."""
        sections = []

        if hasattr(research_plan, 'table_of_contents'):
            toc = research_plan.table_of_contents
            if hasattr(toc, 'items'):
                for item in toc.items:
                    sections.append({
                        "section": item.section,
                        "title": item.title,
                        "description": getattr(item, 'description', ''),
                    })
                    # Add subsections
                    if hasattr(item, 'subsections'):
                        for sub in item.subsections:
                            sections.append({
                                "section": sub.section,
                                "title": sub.title,
                                "description": getattr(sub, 'description', ''),
                            })

        return sections

    def _report_progress(self, message: str, current: int, total: int) -> None:
        """Report progress if callback is set."""
        if self.progress_callback:
            self.progress_callback(message, current, total)
        else:
            print(f"[ReportGeneratorV2] {message} ({current}/{total})")

    def generate_final_document(
        self,
        result: GenerationResult,
        include_glossary: bool = True,
        include_consistency_summary: bool = False,
        evidence_locker=None,
    ) -> str:
        """
        Generate the final document from generation result.

        Args:
            result: GenerationResult from generate_report
            include_glossary: Include glossary section
            include_consistency_summary: Include consistency check summary
            evidence_locker: EvidenceLocker for generating references section

        Returns:
            Complete document as markdown string
        """
        # Build URL-to-reference mapping for citation renumbering
        evidence_list = []
        url_to_ref = {}
        if evidence_locker is not None:
            # References list: only the cited sources once the body is
            # frozen (first-use order, so entry n is still [n])
            evidence_list = getattr(evidence_locker, "get_reference_evidence",
                                    evidence_locker.get_all_evidence)()
            for i, evidence in enumerate(evidence_list, 1):
                url_to_ref[evidence.url] = i

        lines = []

        # Title
        lines.append(f"# {result.context.report_title}")
        lines.append("")
        lines.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d')}*")
        lines.append("")

        # Table of Contents (use natural sort for proper section ordering)
        lines.append("## 目次" if self.language == "ja" else "## Table of Contents")
        lines.append("")
        for section_num, chapter in sorted(result.chapters.items(), key=_section_sort_key):
            lines.append(f"- {section_num}. {chapter.section_title}")
        lines.append("")

        # Chapters (use natural sort: 1, 1.1, 2, 2.1, ... 10, 10.1)
        for section_num, chapter in sorted(result.chapters.items(), key=_section_sort_key):
            content = chapter.content
            # Renumber [SOURCE N] citations to final reference numbers
            if url_to_ref and chapter.citations:
                content = self._renumber_citations(content, chapter.citations, url_to_ref)
            lines.append(content)
            lines.append("")

        # Glossary
        if include_glossary and result.context.glossary:
            glossary_section = self.build_glossary_markdown(result)
            if glossary_section:
                lines.append(glossary_section)

        # Consistency summary
        if include_consistency_summary and result.consistency_report:
            summary = self.consistency_checker.generate_summary(result.consistency_report)
            lines.append(summary)

        # References section
        if evidence_list:
            lines.append("")
            lines.append("---")
            lines.append("")
            lines.append("## 参考文献" if self.language == "ja" else "## References")
            lines.append("")
            for i, evidence in enumerate(evidence_list, 1):
                quality_badge = self._get_quality_badge(evidence.quality_category)
                lines.append(f"{i}. {quality_badge} {evidence.citation_text}")
            lines.append("")

        return "\n".join(lines)

    def build_glossary_markdown(self, result: "GenerationResult") -> str:
        """Glossary section as markdown (also used to feed the glossary
        into the body BEFORE final verification)."""
        if not result.context.glossary:
            return ""
        return self.glossary_manager.generate_glossary_section(
            {k: {
                "term": v.term,
                "definition": v.definition,
                "aliases": v.aliases,
            } for k, v in result.context.glossary.items()},
            title="用語集" if self.language == "ja" else "Glossary"
        )

    @staticmethod
    def _get_quality_badge(quality) -> str:
        """Get quality badge string for a citation."""
        # Import here to avoid circular imports
        try:
            from ...evidence.locker import QualityCategory
            badges = {
                QualityCategory.AUTHORITATIVE: "[A]",
                QualityCategory.HIGH: "[H]",
                QualityCategory.MEDIUM: "[M]",
                QualityCategory.LOW: "[L]",
                QualityCategory.UNVERIFIED: "[?]",
            }
            return badges.get(quality, "")
        except (ImportError, AttributeError):
            return ""

    @staticmethod
    def _renumber_citations(
        content: str,
        section_sources: List[str],
        url_to_ref: Dict[str, int],
    ) -> str:
        """Renumber [SOURCE N] citations to final reference numbers [N].

        Args:
            content: Chapter content with [SOURCE N] markers
            section_sources: List of source URLs used for this chapter
            url_to_ref: Mapping from URL to final reference number

        Returns:
            Content with renumbered citation markers
        """
        if not content or not section_sources:
            return content

        def replace_citation(match):
            original_num = int(match.group(1))
            source_index = original_num - 1
            if 0 <= source_index < len(section_sources):
                source_url = section_sources[source_index]
                if source_url in url_to_ref:
                    return f"[{url_to_ref[source_url]}]"
            return f"[?{original_num}]"

        return re.sub(r'\[SOURCE:?\s*(\d+)\]', replace_citation, content)

    def save_report(
        self,
        markdown_content: str,
        output_dir: Path,
        filename: str,
        format: str = "markdown",
        strict_format: bool = False,
    ) -> Path:
        """
        Save the generated report in the specified format.

        Args:
            markdown_content: The report content as markdown string
            output_dir: Directory to save the report
            filename: Base filename (without extension)
            format: Output format ('markdown', 'docx', 'pdf', 'html')
            strict_format: If True, raise ReportFormatError instead of falling
                          back to markdown when DOCX generation fails.

        Returns:
            Path to the saved report file

        Raises:
            ReportFormatError: When strict_format=True and DOCX generation fails.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        format_lower = format.lower() if isinstance(format, str) else format.value.lower()

        if format_lower == "docx":
            return self._save_as_docx(markdown_content, output_dir, filename, strict_format=strict_format)
        elif format_lower == "html":
            return self._save_as_html(markdown_content, output_dir, filename)
        elif format_lower == "pdf":
            return self._save_as_pdf(markdown_content, output_dir, filename, strict_format=strict_format)
        else:
            return self._save_as_markdown(markdown_content, output_dir, filename)

    # ------------------------------------------------------------------
    # PDF (reportlab, as the V1 generator: Japanese font, tables, figures)
    # ------------------------------------------------------------------

    def _save_as_pdf(self, markdown_content: str, output_dir: Path, filename: str,
                     strict_format: bool = False) -> Path:
        """The final Markdown as a real PDF. A layout failure is retried
        once with tables as row text and without images (as V1 does); when
        no PDF can be made the report is saved as Markdown with a CRITICAL
        warning — or, with strict_format, ReportFormatError is raised."""
        filepath = output_dir / f"{filename}.pdf"
        self.pdf_images_embedded = 0
        self.pdf_figures_dropped = None
        error = None
        for safe in (False, True):
            self._pdf_safe_mode = safe
            try:
                self._render_markdown_pdf(markdown_content, filepath)
                if safe:
                    # reported with the figure placement (as V1's PDF)
                    self.pdf_figures_dropped = f"{type(error).__name__}: {error}"[:300]
                    print(f"[ReportGeneratorV2] PDF layout failed ({self.pdf_figures_dropped}); "
                          f"rebuilt with tables as text and without figure images")
                return filepath
            except ImportError as e:            # reportlab missing: no retry helps
                error = e
                break
            except Exception as e:
                error = e
                logger.error(f"[ReportGeneratorV2] PDF rendering failed (safe={safe}): {e}")
            finally:
                self._pdf_safe_mode = False
        try:
            if filepath.exists():
                filepath.unlink()            # never leave a partial PDF behind
        except OSError:
            pass
        if strict_format:
            debug_md_path = self._save_as_markdown(markdown_content, output_dir, f"{filename}_debug")
            raise ReportFormatError(
                f"PDF generation failed: {type(error).__name__}: {error}. "
                f"Debug markdown saved to: {debug_md_path}",
                debug_md_path=str(debug_md_path),
                original_error=error,
            )
        md_path = self._save_as_markdown(markdown_content, output_dir, filename)
        ResearchWarnings.get_instance().add(
            ResearchWarnings.CRITICAL,
            "ReportGeneratorV2",
            f"PDF format requested but the V2 generator could not render the PDF "
            f"({type(error).__name__}: {str(error)[:200]}). "
            "Report saved as markdown (.md) instead.",
        )
        return md_path

    def _render_markdown_pdf(self, markdown_content: str, filepath: Path) -> None:
        """Markdown → PDF with the V1 generator's machinery (font
        registration, link-aware paragraphs, table layout). A figure —
        '**図N　…**' title, the image line, its caption lines — is kept on
        one page."""
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import (Image as RLImage, KeepTogether, Paragraph,
                                        SimpleDocTemplate, Spacer, Table, TableStyle)
        from .. import figure_layout
        from ..generator import ReportGenerator, _paragraph
        from ...utils.fonts import register_japanese_font

        text = markdown_content or ""
        self.pdf_images_embedded = 0
        font = None
        if self.language == "ja" or re.search(r"[぀-ヿ一-鿿]", text):
            font = register_japanese_font()
        base = font or "Helvetica"
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("V2Title", parent=styles["Heading1"], fontName=base,
                                     fontSize=20, leading=26, spaceAfter=18, alignment=1)
        h_styles = {
            1: ParagraphStyle("V2H1", parent=styles["Heading1"], fontName=base, fontSize=16,
                              leading=21, spaceBefore=18, spaceAfter=8),
            2: ParagraphStyle("V2H2", parent=styles["Heading2"], fontName=base, fontSize=13,
                              leading=18, spaceBefore=12, spaceAfter=6),
            3: ParagraphStyle("V2H3", parent=styles["Heading3"], fontName=base, fontSize=11.5,
                              leading=16, spaceBefore=10, spaceAfter=4),
        }
        body_style = ParagraphStyle("V2Body", parent=styles["Normal"], fontName=base, fontSize=10.5,
                                    leading=16, spaceBefore=3, spaceAfter=5, wordWrap="CJK")
        bullet_style = ParagraphStyle("V2Bullet", parent=body_style, leftIndent=14, firstLineIndent=-10)
        fig_title_style = ParagraphStyle("V2FigTitle", parent=body_style, fontSize=10, leading=13,
                                         spaceBefore=10, spaceAfter=4, keepWithNext=1)
        caption_style = ParagraphStyle("V2Caption", parent=body_style, fontSize=9, leading=12,
                                       textColor=colors.HexColor("#555555"), spaceBefore=2,
                                       spaceAfter=12)
        blocks = self._pdf_blocks(text)
        # figures at the top of pages: numbered figures only (they carry an
        # anchor line in the Markdown), never while rebuilding without images
        page_top = (getattr(self, "figure_placement", "inline") == "page_top"
                    and not self._pdf_safe_mode
                    and any(kind == "anchor" for kind, _p in blocks))
        pdf_layout = figure_layout.pdf_classes() if page_top else None
        if page_top:
            top_title_style = ParagraphStyle("V2FigTopTitle", parent=fig_title_style,
                                             spaceBefore=0, keepWithNext=0)
            doc = pdf_layout["doc"](
                str(filepath), pagesize=A4,
                block_builder=figure_layout.pdf_top_block_builder(
                    top_title_style, caption_style,
                    lambda markup, style: _paragraph(Paragraph, markup, style)))
        else:
            doc = SimpleDocTemplate(str(filepath), pagesize=A4)
        appendix_titles = set(figure_layout.APPENDIX_HEADING.values())

        def esc(s) -> str:
            return ("" if s is None else str(s)).replace("&", "&amp;").replace(
                "<", "&lt;").replace(">", "&gt;")

        def inline(s) -> str:
            """Escaped text with **bold** / *italic* as markup (links are
            made by _paragraph). A Japanese font has no bold / italic face:
            the markers are dropped (reportlab would only put spaces around
            the run)."""
            out = esc(s)
            bold, italic = (r"\1", r"\1") if font else (r"<b>\1</b>", r"<i>\1</i>")
            out = re.sub(r"\*\*([^*\n]+)\*\*", bold, out)
            out = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", italic, out)
            return out

        def image(path_text):
            path = Path(path_text.strip())
            if self._pdf_safe_mode or not path.is_file():
                return None
            reader = ImageReader(str(path))
            reader.getRGBData()             # a cut-off file fails here, not in doc.build
            iw, ih = reader.getSize()
            w = min(5.5 * inch, doc.width)  # the width Word uses, never wider than the frame
            h = w * ih / max(1, iw)
            if h > 8.0 * inch:
                w, h = w * 8.0 * inch / h, 8.0 * inch
            return RLImage(str(path), width=w, height=h)

        story: list = []
        pending_anchor = None           # the anchor line of the next figure title
        in_appendix = False
        flushed = False
        i = 0
        while i < len(blocks):
            kind, payload = blocks[i]
            if kind == "anchor":
                pending_anchor = payload
            elif kind == "image":
                img = None
                try:
                    img = image(payload[1])
                except Exception as e:
                    logger.warning(f"[ReportGeneratorV2] image skipped in PDF: {e}")
                group = []
                # the figure's title paragraph directly above it (a numbered
                # appendix figure has its 'what it shows' line in between)
                if story and getattr(story[-1], "_v2_fig_title", False):
                    group.append(story.pop())
                elif (len(story) >= 2 and getattr(story[-2], "_v2_fig_anchor", None)
                      and getattr(story[-1], "_v2_para", False)):
                    shows = story.pop()
                    group += [story.pop(), shows]
                anchored = getattr(group[0], "_v2_fig_anchor", None) if group else None
                captions = []
                # its caption lines directly below it
                while i + 1 < len(blocks) and blocks[i + 1][0] == "caption":
                    i += 1
                    captions.append("<br/>".join(inline(c) for c in blocks[i][1]))
                if page_top and img is not None and anchored and not in_appendix and len(group) == 1:
                    # a web image's 'Source: …' line goes with it (as the
                    # Markdown / Word page-top layout moves it with the block)
                    if (i + 1 < len(blocks) and blocks[i + 1][0] == "para" and blocks[i + 1][1]
                            and str(blocks[i + 1][1][0]).startswith("Source: ")):
                        i += 1
                        captions.append("<br/>".join(inline(c) for c in blocks[i][1]))
                    # queued for the top of a page: a marker goes before the
                    # paragraph that names the figure
                    number = int(anchored.split("-")[1])
                    spec = figure_layout.FigureSpec(
                        number, group[0]._v2_markup, Path(payload[1].strip()), "<br/>".join(captions))
                    at = len(story)
                    for k in range(len(story) - 1, -1, -1):
                        if getattr(story[k], "_v2_heading", False):
                            break
                        if number in getattr(story[k], "_v2_refs", ()):
                            at = k
                            break
                    keep = at > 0 and figure_layout._keeps_with_next(story[at - 1])  # noqa: SLF001
                    story.insert(at, pdf_layout["mark"]([spec], keep_with_next=keep))
                    self.pdf_images_embedded += 1
                    i += 1
                    continue
                if img is not None:
                    group.append(img)
                    self.pdf_images_embedded += 1
                group += [_paragraph(Paragraph, c, caption_style) for c in captions]
                if img is not None:
                    story.append(KeepTogether(group))
                else:                              # no image (safe mode): the text stays
                    story.extend(group)
            elif kind == "title":
                story.append(_paragraph(Paragraph, inline(payload), title_style))
            elif kind == "heading":
                level, txt = payload
                if page_top and level <= 1:
                    in_appendix = txt.strip() in appendix_titles
                    if not flushed and (in_appendix or re.match(
                            r"(?i)^(?:参考文献|引用文献|References|用語集|Glossary)\s*$", txt.strip())):
                        # figures still queued go to the top of a new page,
                        # before the back matter
                        story.append(pdf_layout["flush"]())
                        flushed = True
                p = _paragraph(Paragraph, inline(txt), h_styles[min(max(level, 1), 3)])
                p._v2_heading = True
                story.append(p)
            elif kind == "fig_title":
                p = _paragraph(Paragraph, f"<b>{inline(payload)}</b>", fig_title_style)
                p._v2_fig_title = True
                if pending_anchor:
                    p._v2_fig_anchor = pending_anchor
                    p._v2_markup = f"<b>{inline(payload)}</b>"
                    pending_anchor = None
                story.append(p)
            elif kind == "table":
                header, *rows = payload
                story.extend(ReportGenerator._pdf_table(
                    self, header, rows, doc.width, body_style, inline, colors, Table,
                    TableStyle, Paragraph))
                story.append(Spacer(1, 6))
            elif kind == "bullet":
                story.append(_paragraph(Paragraph, "• " + inline(payload), bullet_style))
            elif kind == "rule":
                story.append(Spacer(1, 8))
            elif kind == "caption":
                story.append(_paragraph(Paragraph, "<br/>".join(inline(c) for c in payload),
                                        caption_style))
            else:                                  # para: its lines as written
                p = _paragraph(Paragraph, "<br/>".join(inline(l) for l in payload), body_style)
                p._v2_para = True
                if page_top:
                    p._v2_refs = tuple(figure_layout.refs_in("\n".join(payload)))
                story.append(p)
            i += 1
        if not story:
            story.append(Paragraph("", body_style))
        if page_top and not flushed:
            story.append(pdf_layout["flush"]())
        doc.build(story)
        if page_top:
            self.pdf_figures_on_top = int(getattr(doc, "figures_on_top", 0) or 0)

    @staticmethod
    def _pdf_blocks(text: str) -> List[Tuple[str, Any]]:
        """The final Markdown as blocks for the PDF: ('title', t) for '# ',
        ('heading', (level, t)), ('fig_title', t) for a '**図N　…**' /
        '**Figure N. …**' line, ('image', (alt, path)), ('caption', [lines])
        for the italic lines under an image, ('table', rows), ('bullet', t),
        ('rule', None) and ('para', [lines])."""
        blocks: List[Tuple[str, Any]] = []
        para: List[str] = []
        table: List[List[str]] = []
        fig_title_re = re.compile(r"^\*\*((?:図\d+|Figure \d+\.?)(?:[\s　].*)?)\*\*$")
        # '<a id="fig-N"></a>': the anchor line above a numbered figure
        anchor_re = re.compile(r'^<a id="(fig-\d+)"></a>$')

        def flush_para():
            if para:
                blocks.append(("para", list(para)))
                para.clear()

        def flush_table():
            if table:
                blocks.append(("table", [list(r) for r in table]))
                table.clear()

        prev_blank = False
        for raw in (text or "").split("\n"):
            s = raw.strip()
            if s.startswith("|") and s.endswith("|") and len(s) > 1:
                flush_para()
                cells = [c.strip() for c in s[1:-1].split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c or "--") for c in cells):
                    continue                          # separator row
                table.append(cells)
                prev_blank = False
                continue
            flush_table()
            if not s or (s.startswith("<!--") and s.endswith("-->")):
                # (an HTML comment — '<!-- Chart not found: … -->' — is not text)
                flush_para()
                prev_blank = prev_blank or not s
                continue
            if anchor_re.match(s):
                flush_para()
                blocks.append(("anchor", anchor_re.match(s).group(1)))
                continue
            after_blank, prev_blank = prev_blank, False
            m = re.match(r"^(#{1,6})\s+(.*)$", s)
            img = re.match(r"^!\[(.*)\]\((.+)\)$", s)
            if m:
                flush_para()
                level = len(m.group(1))
                blocks.append(("title", m.group(2).strip()) if level == 1
                              else ("heading", (level - 1, m.group(2).strip())))
            elif img:
                flush_para()
                blocks.append(("image", (img.group(1), img.group(2))))
            elif fig_title_re.match(s):
                flush_para()
                blocks.append(("fig_title", fig_title_re.match(s).group(1)))
            elif re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", s):
                flush_para()
                blocks.append(("rule", None))
            elif re.match(r"^[-*+•]\s+", s):
                flush_para()
                blocks.append(("bullet", re.sub(r"^[-*+•]\s+", "", s)))
            elif (blocks and not para
                  and (blocks[-1][0] == "image" or (blocks[-1][0] == "caption" and not after_blank))
                  and len(s) > 2 and s.startswith("*") and s.endswith("*") and not s.startswith("**")):
                # the caption block under an image: its consecutive italic lines
                line = s[1:-1]
                if blocks[-1][0] == "caption":
                    blocks[-1][1].append(line)
                else:
                    blocks.append(("caption", [line]))
            else:
                para.append(s)
        flush_para()
        flush_table()
        return blocks

    def _save_as_markdown(self, content: str, output_dir: Path, filename: str) -> Path:
        """Save report as markdown file."""
        filepath = output_dir / f"{filename}.md"
        filepath.write_text(content, encoding="utf-8")
        return filepath

    def _save_as_docx(
        self,
        markdown_content: str,
        output_dir: Path,
        filename: str,
        strict_format: bool = False,
    ) -> Path:
        """Convert markdown content to DOCX and save.

        Uses 3-layer defense against XML illegal characters:
        1. Pre-sanitize the entire markdown content
        2. Sanitize every text insertion into the Document
        3. BytesIO pre-validation before writing to disk

        Args:
            markdown_content: Markdown text to convert
            output_dir: Output directory
            filename: Base filename (without extension)
            strict_format: If True, raise ReportFormatError on failure instead
                          of falling back to markdown.

        Returns:
            Path to the saved DOCX file.

        Raises:
            ReportFormatError: When strict_format=True and DOCX generation fails.
        """
        try:
            from docx import Document
            from docx.shared import Pt, Inches, Cm
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            if strict_format:
                raise ReportFormatError(
                    "python-docx is not installed. Cannot generate DOCX in strict_format mode. "
                    "Install with: pip install python-docx"
                )
            logger.error("[ReportGeneratorV2] python-docx not installed. Falling back to markdown.")
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL,
                "ReportGeneratorV2",
                "DOCX format requested but python-docx is not installed. "
                "Report saved as markdown (.md) instead. "
                "Install with: pip install python-docx",
            )
            return self._save_as_markdown(markdown_content, output_dir, filename)

        # Layer 1: Pre-sanitize the entire markdown content
        markdown_content = _sanitize_for_xml(markdown_content)

        # numbered figures (anchor lines in the Markdown), page_top: Word
        # cannot pin a figure to the top of a page, so each figure goes
        # right before the paragraph that refers to it — and the run says so
        from .. import figure_layout
        if getattr(self, "figure_placement", "inline") == "page_top" and re.search(
                r'(?m)^<a id="fig-\d+"></a>\s*$', markdown_content):
            markdown_content = figure_layout.markdown_figures_before_refs(markdown_content)
            note = figure_layout.word_page_top_note(self.language)
            if note not in self.layout_notes:
                self.layout_notes.append(note)

        doc = Document()
        lines = markdown_content.split("\n")
        i = 0

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Empty line (or the anchor line of a numbered figure: no text)
            if not stripped or figure_layout.MD_ANCHOR_RE.match(stripped):
                i += 1
                continue

            # Layer 2: Sanitize every text fragment before insertion
            stripped = _sanitize_for_xml(stripped)

            # Headings
            if stripped.startswith("#"):
                level, text = self._parse_heading(stripped)
                text = _sanitize_for_xml(text)
                try:
                    doc.add_heading(text, level=level)
                except Exception as e:
                    logger.warning(f"[DOCX] Heading add failed: {e}, adding as paragraph")
                    doc.add_paragraph(text)
                i += 1
                continue

            # Markdown table detection (lines starting with |)
            if stripped.startswith("|") and "|" in stripped[1:]:
                table_lines = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    table_lines.append(_sanitize_for_xml(lines[i].strip()))
                    i += 1
                if table_lines:
                    self._add_markdown_table_to_docx(doc, table_lines)
                continue

            # Unordered list items
            if re.match(r'^[-*+]\s', stripped):
                text = _sanitize_for_xml(re.sub(r'^[-*+]\s+', '', stripped))
                try:
                    para = doc.add_paragraph(style='List Bullet')
                except KeyError:
                    para = doc.add_paragraph()
                    text = "- " + text
                self._add_formatted_runs(para, text)
                i += 1
                continue

            # Ordered list items
            if re.match(r'^\d+\.\s', stripped):
                text = _sanitize_for_xml(re.sub(r'^\d+\.\s+', '', stripped))
                try:
                    para = doc.add_paragraph(style='List Number')
                except KeyError:
                    para = doc.add_paragraph()
                    text = stripped  # Keep the number prefix
                self._add_formatted_runs(para, text)
                i += 1
                continue

            # Italic metadata line (e.g., *Generated: 2024-01-01*)
            if stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**"):
                para = doc.add_paragraph()
                run = para.add_run(_sanitize_for_xml(stripped.strip("*")))
                run.italic = True
                run.font.size = Pt(9)
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                i += 1
                continue

            # Image reference: ![alt](path)
            img_match = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', stripped)
            if img_match:
                alt_text = _sanitize_for_xml(img_match.group(1))
                img_path = img_match.group(2)
                self._add_image_to_docx(doc, img_path, alt_text)
                i += 1
                continue

            # Regular paragraph: collect consecutive non-empty, non-special lines
            para_lines = []
            start_i = i  # Track starting position to prevent infinite loop
            while i < len(lines):
                l = lines[i].strip()
                if not l or l.startswith("#") or re.match(r'^[-*+]\s', l) or re.match(r'^\d+\.\s', l) or l.startswith("|"):
                    break
                # Check for image reference
                if re.match(r'!\[([^\]]*)\]\(([^)]+)\)', l):
                    break
                if figure_layout.MD_ANCHOR_RE.match(l):
                    break
                para_lines.append(_sanitize_for_xml(l))
                i += 1

            # Safety: if no lines were consumed, force advance to avoid infinite loop
            if i == start_i:
                i += 1

            if para_lines:
                para = doc.add_paragraph()
                self._add_formatted_runs(para, " ".join(para_lines))
            continue

        # Layer 3: BytesIO pre-validation - test XML serialization before writing to disk
        filepath = output_dir / f"{filename}.docx"
        from io import BytesIO

        try:
            buf = BytesIO()
            doc.save(buf)
            # Serialization succeeded - write to disk
            buf.seek(0)
            with open(filepath, 'wb') as f:
                f.write(buf.read())
        except Exception as save_error:
            logger.error(f"[ReportGeneratorV2] BytesIO pre-validation failed: {save_error}")
            # Retry: aggressive per-paragraph sanitization
            try:
                logger.info("[ReportGeneratorV2] Retrying with per-paragraph sanitization...")
                self._sanitize_docx_paragraphs(doc)
                self._sanitize_docx_tables(doc)
                buf2 = BytesIO()
                doc.save(buf2)
                buf2.seek(0)
                with open(filepath, 'wb') as f:
                    f.write(buf2.read())
                logger.info("[ReportGeneratorV2] Retry succeeded after per-element sanitization.")
            except Exception as retry_error:
                if strict_format:
                    # Save debug markdown so content is not lost
                    debug_md_path = self._save_as_markdown(markdown_content, output_dir, f"{filename}_debug")
                    raise ReportFormatError(
                        f"DOCX generation failed even after sanitization. "
                        f"Original error: {save_error} / Retry error: {retry_error}. "
                        f"Debug markdown saved to: {debug_md_path}",
                        debug_md_path=str(debug_md_path),
                        original_error=retry_error,
                    )
                logger.error(
                    f"[ReportGeneratorV2] Retry also failed: {retry_error}. "
                    f"Falling back to markdown."
                )
                return self._save_as_markdown(markdown_content, output_dir, filename)
        return filepath

    @staticmethod
    def _sanitize_docx_paragraphs(doc):
        """Sanitize all paragraph text in a Document to remove illegal XML chars."""
        for paragraph in doc.paragraphs:
            for run in paragraph.runs:
                if run.text:
                    run.text = _sanitize_for_xml(run.text)

    @staticmethod
    def _sanitize_docx_tables(doc):
        """Sanitize all table cell text in a Document to remove illegal XML chars."""
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            if run.text:
                                run.text = _sanitize_for_xml(run.text)

    def _add_markdown_table_to_docx(self, doc, table_lines: list):
        """Convert markdown table lines to a DOCX table."""
        try:
            from docx.shared import Pt

            # Parse header row
            rows_data = []
            for line in table_lines:
                cells = [c.strip() for c in line.strip("|").split("|")]
                # Skip separator row (contains only -, :, spaces)
                if all(re.match(r'^[-:]+$', c.strip()) for c in cells if c.strip()):
                    continue
                rows_data.append(cells)

            if not rows_data:
                return

            num_cols = max(len(row) for row in rows_data)
            table = doc.add_table(rows=len(rows_data), cols=num_cols)
            table.style = "Table Grid"

            for row_idx, row_data in enumerate(rows_data):
                for col_idx, cell_text in enumerate(row_data):
                    if col_idx < num_cols:
                        cell = table.rows[row_idx].cells[col_idx]
                        cell.text = _sanitize_for_xml(cell_text.strip())
                        # Bold header row
                        if row_idx == 0:
                            for paragraph in cell.paragraphs:
                                for run in paragraph.runs:
                                    run.bold = True
                                    run.font.size = Pt(9)

            doc.add_paragraph()  # Spacing after table
        except Exception as e:
            print(f"[ReportGeneratorV2] Table insertion failed: {e}")

    def _add_image_to_docx(self, doc, img_path: str, alt_text: str = ""):
        """Add an image to the DOCX document."""
        try:
            from docx.shared import Inches
            import os

            # Check if file exists (handle both absolute and relative paths)
            if os.path.exists(img_path):
                doc.add_picture(img_path, width=Inches(5.5))
            elif os.path.exists(os.path.join(str(self.output_dir if hasattr(self, 'output_dir') else '.'), img_path)):
                full_path = os.path.join(str(self.output_dir if hasattr(self, 'output_dir') else '.'), img_path)
                doc.add_picture(full_path, width=Inches(5.5))

            if alt_text:
                para = doc.add_paragraph()
                run = para.add_run(alt_text)
                run.italic = True
                from docx.shared import Pt
                run.font.size = Pt(9)
        except Exception as e:
            # If image can't be added, add alt text as placeholder
            if alt_text:
                doc.add_paragraph(f"[Image: {alt_text}]")

    def _save_as_html(self, markdown_content: str, output_dir: Path, filename: str) -> Path:
        """Convert markdown content to HTML and save."""
        # Simple markdown to HTML conversion
        html_body = self._markdown_to_html(markdown_content)
        html_doc = f"""<!DOCTYPE html>
<html lang="{self.language}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
body {{ font-family: 'Helvetica Neue', Arial, 'Hiragino Kaku Gothic ProN', sans-serif; max-width: 900px; margin: 0 auto; padding: 2em; line-height: 1.8; }}
h1 {{ border-bottom: 2px solid #333; padding-bottom: 0.3em; }}
h2 {{ border-bottom: 1px solid #ccc; padding-bottom: 0.2em; }}
ul, ol {{ padding-left: 1.5em; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""
        filepath = output_dir / f"{filename}.html"
        filepath.write_text(html_doc, encoding="utf-8")
        return filepath

    @staticmethod
    def _parse_heading(line: str) -> tuple:
        """Parse a markdown heading line into (level, text)."""
        match = re.match(r'^(#{1,6})\s+(.*)', line)
        if match:
            level = min(len(match.group(1)), 4)  # docx supports levels 0-4
            return level - 1, match.group(2).strip()
        return 0, line.strip("#").strip()

    @staticmethod
    def _add_formatted_runs(paragraph, text: str):
        """Add text with bold/italic formatting as runs to a paragraph."""
        text = _sanitize_for_xml(text)
        # Split by bold (**text**) and italic (*text*) markers
        parts = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*)', text)
        for part in parts:
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                run = paragraph.add_run(_sanitize_for_xml(part[2:-2]))
                run.bold = True
            elif part.startswith("*") and part.endswith("*"):
                run = paragraph.add_run(_sanitize_for_xml(part[1:-1]))
                run.italic = True
            else:
                paragraph.add_run(_sanitize_for_xml(part))

    @staticmethod
    def _markdown_to_html(markdown_text: str) -> str:
        """Simple markdown to HTML conversion."""
        import html as _html
        from .. import figure_layout
        lines = markdown_text.split("\n")
        html_lines = []
        in_list = False
        list_type = None
        table: list = []                 # pipe-table rows being collected
        # numbered figures: '<a id="fig-N"></a>' above the title line gives
        # the title its id; 図N in the text then links to it
        anchors: Dict[int, str] = {}
        pending_anchor = None
        in_figure = False                # inside an anchored figure's block
        figure_image = False             # … and past its image

        def flush_table():
            if not table:
                return
            rows = [[_html.escape(c.strip()) for c in r.strip().strip("|").split("|")] for r in table]
            rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r if c)]
            if rows:
                head, *body = rows
                html_lines.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
                                  + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                                            for r in body) + "</table>")
            table.clear()

        for line in lines:
            stripped = line.strip()
            # Markdown pipe tables (inserted tables, the figure appendix)
            if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1:
                if in_list:
                    html_lines.append(f"</{list_type}>")
                    in_list = False
                    list_type = None
                table.append(stripped)
                continue
            flush_table()

            if not stripped:
                if in_list:
                    html_lines.append(f"</{list_type}>")
                    in_list = False
                    list_type = None
                html_lines.append("")
                continue

            anchor_match = figure_layout.MD_ANCHOR_RE.match(stripped)
            if anchor_match:
                if in_list:
                    html_lines.append(f"</{list_type}>")
                    in_list = False
                    list_type = None
                pending_anchor = anchor_match.group(1)
                in_figure = figure_image = False
                continue

            # Headings
            heading_match = re.match(r'^(#{1,6})\s+(.*)', stripped)
            if heading_match:
                in_figure = figure_image = False
                if in_list:
                    html_lines.append(f"</{list_type}>")
                    in_list = False
                level = len(heading_match.group(1))
                text = heading_match.group(2)
                html_lines.append(f"<h{level}>{text}</h{level}>")
                continue

            # Unordered list
            if re.match(r'^[-*+]\s', stripped):
                text = re.sub(r'^[-*+]\s+', '', stripped)
                if not in_list or list_type != "ul":
                    if in_list:
                        html_lines.append(f"</{list_type}>")
                    html_lines.append("<ul>")
                    in_list = True
                    list_type = "ul"
                html_lines.append(f"  <li>{text}</li>")
                continue

            # Ordered list
            ol_match = re.match(r'^\d+\.\s+(.*)', stripped)
            if ol_match:
                text = ol_match.group(1)
                if not in_list or list_type != "ol":
                    if in_list:
                        html_lines.append(f"</{list_type}>")
                    html_lines.append("<ol>")
                    in_list = True
                    list_type = "ol"
                html_lines.append(f"  <li>{text}</li>")
                continue

            # Regular paragraph
            if in_list:
                html_lines.append(f"</{list_type}>")
                in_list = False
                list_type = None
            # An image on its own line (inserted figures and charts)
            img_match = re.match(r'^!\[(.*)\]\((.+)\)$', stripped)
            if img_match:
                figure_image = in_figure
                html_lines.append(
                    f'<figure><img src="{_html.escape(img_match.group(2).strip())}" '
                    f'alt="{_html.escape(img_match.group(1))}" style="max-width:100%"></figure>')
                continue
            # Apply inline formatting
            formatted = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', stripped)
            formatted = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', formatted)
            if pending_anchor:
                # the title line of a numbered figure
                anchors[int(pending_anchor.split("-")[1])] = pending_anchor
                html_lines.append(f'<p id="{pending_anchor}" class="figure-title">{formatted}</p>')
                pending_anchor = None
                in_figure, figure_image = True, False
                continue
            if in_figure and stripped.startswith("*") and stripped.endswith("*") \
                    and not stripped.startswith("**"):
                html_lines.append(f'<p class="figure-caption">{formatted}</p>')
                continue
            if figure_image:
                in_figure = figure_image = False
            html_lines.append(f"<p>{formatted}</p>")

        flush_table()
        if in_list:
            html_lines.append(f"</{list_type}>")

        page = "\n".join(html_lines)
        return figure_layout.link_refs_html(page, anchors) if anchors else page

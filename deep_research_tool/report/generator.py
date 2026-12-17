"""
Report Generator - Generate research reports in multiple formats.
"""

import re
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

from ..evidence.locker import EvidenceLocker, QualityCategory, SourceType
from ..evidence.quality_evaluator import get_quality_summary
from ..research.researcher import ResearchSession
from ..verification.verifier import VerificationResult
from . import figure_layout
from .length_controller import (
    ContentLengthController,
    LengthTarget,
    LengthInfo,
    get_length_summary,
)


class ReportFormat(str, Enum):
    """Supported report formats."""
    MARKDOWN = "markdown"
    DOCX = "docx"
    PDF = "pdf"
    HTML = "html"


# session_contents marker of the program-written layer chapters (考察 /
# 付録E); the same string as insight.models.LAYER_MARKER
_LAYER_MARKER = "layer_chapter"

# a URL may hold balanced parentheses ('…/Foo_(bar)') and a quote
_MD_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)")


def _pdf_links(escaped: str) -> str:
    """A Markdown link prints as its text, linked ('[統計](https://…)' was
    printed raw and wrapped mid-URL)."""
    def link(m):
        href = m.group(2).replace('"', "%22").replace("'", "%27")
        return f'<a href="{href}" color="#1a5fb4">{m.group(1)}</a>'
    return _MD_LINK.sub(link, escaped)


def _pdf_plain(escaped: str) -> str:
    """The same text with links as their text only (when the linked markup
    cannot be laid out, nothing is cut off)."""
    return _MD_LINK.sub(lambda m: m.group(1), escaped)


def _html_linked(value) -> str:
    """HTML-escaped text with a Markdown link as a link (a figure caption
    or table cell printed '[統計](https://…)' raw)."""
    import html as _html
    return _MD_LINK.sub(lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>',
                        _html.escape('' if value is None else str(value)))


def _paragraph(Paragraph, markup: str, style):
    """A Paragraph with Markdown links as links; when that markup cannot be
    parsed, the text without the links — whole, never cut to 500 characters."""
    try:
        return Paragraph(_pdf_links(markup), style)
    except Exception:
        try:
            return Paragraph(_pdf_plain(markup), style)
        except Exception:
            import html as _h
            return Paragraph(_h.escape(re.sub(r"<[^>]+>", "", _pdf_plain(markup))), style)


class ReportGenerator:
    """
    Generate research reports in various formats.

    Supports:
    - Markdown (.md)
    - Word Document (.docx)
    - PDF (.pdf)
    - HTML (.html)
    """

    def __init__(
        self,
        output_dir: Path = None,
        include_toc: bool = True,
        include_citations: bool = True,
        include_images: bool = True,
        include_quality_summary: bool = True,
        language: str = "ja",
        figure_placement: str = "inline",
        figure_registry: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize ReportGenerator.

        Args:
            output_dir: Directory for output files
            include_toc: Include table of contents
            include_citations: Include citations/references
            include_images: Include images in report
            include_quality_summary: Include quality statistics summary
            language: Report language
            figure_placement: "inline" (default) or "page_top" — figures
                at the top of pages in the PDF; other formats stay inline
            figure_registry: figures/figure_registry.json as a dict (the
                numbers carried on the figures are used without it)
        """
        self.output_dir = output_dir or Path("./output/reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.include_toc = include_toc
        self.include_citations = include_citations
        self.include_images = include_images
        self.include_quality_summary = include_quality_summary
        self.language = language
        # the run's frozen FigureTableCollection: the PDF / HTML renderers
        # place its figures, charts and tables under their chapters
        # (Markdown / Word get theirs from FigureTableGenerator afterwards)
        self.figure_collection = None
        self.figures_inserted = 0
        # set when the PDF had to be rebuilt without figure images
        self.pdf_figures_dropped = None
        self._pdf_safe_mode = False
        # figure-first layout: where numbered figures go ("inline" |
        # "page_top") and the registry that numbers them. Without a
        # numbered figure neither changes anything.
        self.figure_placement = figure_layout.normalize_placement(figure_placement)
        self.figure_registry = figure_registry
        # what the reader should be told about the layout (run notes)
        self.layout_notes: List[str] = []
        self._html_anchors: Dict[int, str] = {}

    # ------------------------------------------------------------------
    # figure-first layout (numbered figures only)
    # ------------------------------------------------------------------

    def _numbered(self) -> bool:
        """True when the collection has figures with a registry number."""
        return self.figure_collection is not None and figure_layout.has_numbers(
            self.figure_collection, self.figure_registry)

    def _number_of(self, fig) -> int:
        return figure_layout.number_of(fig, self.figure_registry)

    @staticmethod
    def _split_paragraphs(text: str) -> List[str]:
        return [p for p in (text or "").split("\n\n") if p.strip()]

    def _layout_plan(self, plan, contents, prepare=None):
        """Where the numbered body figures go in this report (None when
        no figure is numbered): figure_layout.Placement over the chapters
        and sub-chapters of the plan, paragraphs split as the renderer
        splits them."""
        if plan is None or not self._numbered():
            return None
        prepare = prepare or (lambda t: t)
        chapters = []
        for item in plan.table_of_contents.items:
            for node in [item] + list(item.subsections):
                data = contents.get(node.section, {}) or {}
                chapters.append((str(node.section),
                                 self._split_paragraphs(prepare(data.get("content", "") or ""))))
        return figure_layout.plan_placement(chapters, self.figure_collection, self.figure_registry)

    def _summary_extras(self, exec_summary):
        """(key number rows, key figure or None) of the executive summary."""
        rows = figure_layout.summary_key_numbers(exec_summary)
        fig = figure_layout.summary_key_figure(
            exec_summary, self.figure_collection, self.figure_registry)
        return rows, fig

    def generate_report(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        format: ReportFormat = ReportFormat.MARKDOWN,
        verification_result: VerificationResult = None,
        filename: str = None,
        min_quality: QualityCategory = None,
        quality_categories: List[QualityCategory] = None,
        source_types: List[SourceType] = None,
        target_pages: int = None,
        target_characters: int = None,
    ) -> Path:
        """
        Generate a complete research report.

        Args:
            session: Research session with content
            evidence_locker: Evidence locker with sources
            format: Output format
            verification_result: Optional verification results
            filename: Custom filename (without extension)
            min_quality: Minimum quality category for citations
            quality_categories: Specific quality categories to include
            source_types: Source types to include in citations
            target_pages: Target page count (approximate)
            target_characters: Target character count

        Returns:
            Path to generated report
        """
        if not filename:
            filename = f"research_report_{session.session_id}"

        # Create a filtered evidence list if quality filters are specified
        if min_quality or quality_categories or source_types:
            filtered_evidence = evidence_locker.filter_evidence(
                min_quality=min_quality,
                quality_categories=quality_categories,
                source_types=source_types,
            )
        else:
            filtered_evidence = None  # Use all evidence

        # Apply content length adjustment if targets are specified
        adjusted_session = self._apply_length_adjustment(
            session=session,
            format=format,
            target_pages=target_pages,
            target_characters=target_characters,
        )
        # the session actually rendered (a shrunk copy when the legacy
        # length adjustment ran): the measured body length counts this
        self.last_rendered_session = adjusted_session

        if format == ReportFormat.MARKDOWN:
            return self._generate_markdown(
                adjusted_session, evidence_locker, verification_result, filename, filtered_evidence
            )
        elif format == ReportFormat.DOCX:
            return self._generate_docx(
                adjusted_session, evidence_locker, verification_result, filename, filtered_evidence
            )
        elif format == ReportFormat.PDF:
            return self._generate_pdf(
                adjusted_session, evidence_locker, verification_result, filename, filtered_evidence
            )
        elif format == ReportFormat.HTML:
            return self._generate_html(
                adjusted_session, evidence_locker, verification_result, filename, filtered_evidence
            )
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _apply_length_adjustment(
        self,
        session: ResearchSession,
        format: ReportFormat,
        target_pages: int = None,
        target_characters: int = None,
    ) -> ResearchSession:
        """
        Apply content length adjustment to meet page/character targets.

        Args:
            session: Original research session
            format: Output format
            target_pages: Target page count
            target_characters: Target character count

        Returns:
            Session with adjusted content (or original if no targets)
        """
        # No adjustment needed if no targets specified
        if target_pages is None and target_characters is None:
            return session

        # Create length target
        length_target = LengthTarget(
            target_pages=target_pages,
            target_characters=target_characters,
        )

        # Create controller
        controller = ContentLengthController(
            target=length_target,
            format_type=format.value,
            language=self.language,
        )

        # Program-written layer chapters (the 考察 chapter, the image
        # estimates: entries marked "layer_chapter") are not body text:
        # they are held out of the measure and the cut and put back
        # unchanged, in their place. Without such an entry the contents
        # are measured and adjusted exactly as before.
        contents = session.section_contents
        held = {sid for sid, data in (contents or {}).items()
                if isinstance(data, dict) and data.get(_LAYER_MARKER)}
        body = ({sid: data for sid, data in contents.items() if sid not in held}
                if held else contents)

        # Check if adjustment is needed
        needs_adj, ratio = controller.needs_adjustment(body)

        if not needs_adj:
            return session

        # Create a copy of the session with adjusted content
        adjusted_contents = controller.adjust_content(
            body,
            adjustment_ratio=ratio,
        )
        if held:
            adjusted_contents = {sid: (contents[sid] if sid in held
                                       else adjusted_contents.get(sid, contents[sid]))
                                 for sid in contents}

        # Create a modified session (shallow copy with new section_contents)
        # We don't modify the original session
        from copy import copy
        adjusted_session = copy(session)
        adjusted_session.section_contents = adjusted_contents

        return adjusted_session

    def get_length_info(
        self,
        session: ResearchSession,
        format: ReportFormat = ReportFormat.PDF,
    ) -> LengthInfo:
        """
        Get length information for a research session.

        Args:
            session: Research session
            format: Output format for estimation

        Returns:
            LengthInfo with character count and page estimate
        """
        controller = ContentLengthController(
            format_type=format.value,
            language=self.language,
        )
        return controller.calculate_length(session.section_contents)

    def get_length_summary(
        self,
        session: ResearchSession,
        format: ReportFormat = ReportFormat.PDF,
    ) -> str:
        """
        Get human-readable length summary for a session.

        Args:
            session: Research session
            format: Output format for estimation

        Returns:
            Summary string
        """
        return get_length_summary(
            section_contents=session.section_contents,
            format_type=format.value,
            language=self.language,
        )

    def _generate_markdown(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        verification_result: VerificationResult,
        filename: str,
        filtered_evidence: List = None,
    ) -> Path:
        """Generate Markdown report."""
        plan = session.research_plan
        content_parts = []

        # Use filtered evidence or all evidence
        evidence_list = filtered_evidence if filtered_evidence is not None else getattr(evidence_locker, "get_reference_evidence", evidence_locker.get_all_evidence)()

        # Renumber citations to match final reference order
        renumbered_contents = self._renumber_all_citations(session, evidence_list)

        # Title and metadata
        content_parts.append(f"# {plan.title if plan else session.query}\n")
        content_parts.append(f"**Research Date:** {session.started_at[:10]}\n")
        content_parts.append(f"**Session ID:** {session.session_id}\n")
        content_parts.append("\n---\n")

        # Executive Summary
        exec_summary = renumbered_contents.get("_executive_summary", {})
        if exec_summary:
            content_parts.append("## Executive Summary\n")
            content_parts.append(exec_summary.get("executive_summary", "") + "\n")

            if exec_summary.get("key_findings"):
                content_parts.append("\n### Key Findings\n")
                for finding in exec_summary["key_findings"]:
                    content_parts.append(f"- {finding}\n")

            # recommendations are frozen with the summary (manifest
            # extras): they must reach the artifact like the findings
            if exec_summary.get("recommendations"):
                content_parts.append("\n### Recommendations\n")
                for rec in exec_summary["recommendations"]:
                    content_parts.append(f"- {rec}\n")

            # key numbers and the key figure (figure-first runs only)
            extra_lines = figure_layout.summary_markdown_lines(
                exec_summary, self.figure_collection, self.figure_registry, self.language)
            if extra_lines:
                content_parts.append("\n".join(extra_lines) + "\n")

            content_parts.append("\n---\n")

        # Table of Contents
        if self.include_toc and plan:
            content_parts.append("## Table of Contents\n")
            for item in plan.table_of_contents.items:
                content_parts.append(f"- [{item.section}. {item.title}](#{self._slugify(item.title)})\n")
                for sub in item.subsections:
                    content_parts.append(f"  - [{sub.section}. {sub.title}](#{self._slugify(sub.title)})\n")
            # the numbered 考察 chapter (printed after the plan's chapters)
            for sid, title in self._layer_toc_entries(plan, renumbered_contents):
                content_parts.append(f"- [{sid}. {title}](#{self._slugify(title)})\n")
            content_parts.append("\n---\n")

        # Main Content Sections
        if plan:
            for item in plan.table_of_contents.items:
                section_content = renumbered_contents.get(item.section, {})

                content_parts.append(f"\n## {item.section}. {item.title}\n")

                if section_content:
                    # Section content with citation markers converted to footnotes
                    main_content = section_content.get("content", "")
                    content_parts.append(self._process_citations(main_content) + "\n")
                    # The images stored during research are NOT listed here:
                    # they are unchecked page images (logos, banners,
                    # portraits). Web images reach the report only through
                    # the figure collection, after the relevance rules.

                # Subsections
                for sub in item.subsections:
                    sub_content = renumbered_contents.get(sub.section, {})
                    content_parts.append(f"\n### {sub.section}. {sub.title}\n")
                    if sub_content:
                        content_parts.append(self._process_citations(
                            sub_content.get("content", "")
                        ) + "\n")

        # Chapters outside the plan (e.g. the verified figure appendix)
        for sid, text in self._extra_sections(plan, renumbered_contents):
            content_parts.append("\n")
            if not text.lstrip().startswith("#"):
                content_parts.append(f"## {sid}\n\n")
            content_parts.append(self._process_citations(text).rstrip() + "\n")

        # Verification Summary
        if verification_result:
            content_parts.append("\n---\n")
            content_parts.append("## Verification Summary\n")
            content_parts.append(f"**Overall Reliability:** {verification_result.overall_reliability_score:.1%}\n\n")
            content_parts.append("| Confidence Level | Count |\n")
            content_parts.append("|-----------------|-------|\n")
            content_parts.append(f"| High | {verification_result.high_confidence_count} |\n")
            content_parts.append(f"| Medium | {verification_result.medium_confidence_count} |\n")
            content_parts.append(f"| Low | {verification_result.low_confidence_count} |\n")
            content_parts.append(f"| Unsupported | {verification_result.unsupported_count} |\n")

            if verification_result.hallucination_risk_count > 0:
                content_parts.append(f"\n**Hallucination Risks:** {verification_result.hallucination_risk_count} claims flagged\n")

        # Quality Summary
        if self.include_quality_summary:
            content_parts.append("\n---\n")
            content_parts.append("## Source Quality Summary\n")
            quality_stats = evidence_locker.get_quality_statistics()

            if self.language == "ja":
                content_parts.append(f"**総エビデンス数:** {quality_stats['total_evidence']}\n")
                content_parts.append(f"**高品質情報の割合:** {quality_stats['high_quality_percentage']}%\n")
                content_parts.append(f"**平均品質スコア:** {quality_stats['average_quality_score']}\n\n")

                content_parts.append("### 品質カテゴリ分布\n")
                content_parts.append("| カテゴリ | 件数 |\n")
                content_parts.append("|----------|------|\n")
                category_labels = {
                    "authoritative": "権威的",
                    "high": "高品質",
                    "medium": "中品質",
                    "low": "低品質",
                    "unverified": "未検証",
                }
                for cat, count in quality_stats.get("quality_distribution", {}).items():
                    label = category_labels.get(cat, cat)
                    content_parts.append(f"| {label} | {count} |\n")
            else:
                content_parts.append(f"**Total Evidence:** {quality_stats['total_evidence']}\n")
                content_parts.append(f"**High Quality Percentage:** {quality_stats['high_quality_percentage']}%\n")
                content_parts.append(f"**Average Quality Score:** {quality_stats['average_quality_score']}\n\n")

                content_parts.append("### Quality Distribution\n")
                content_parts.append("| Category | Count |\n")
                content_parts.append("|----------|-------|\n")
                for cat, count in quality_stats.get("quality_distribution", {}).items():
                    content_parts.append(f"| {cat.title()} | {count} |\n")

            # Note if filtering was applied
            if filtered_evidence is not None:
                total_all = len(evidence_locker.get_all_evidence())
                if self.language == "ja":
                    content_parts.append(f"\n*注: このレポートでは品質フィルタリングにより {len(evidence_list)}/{total_all} 件のエビデンスを使用しています。*\n")
                else:
                    content_parts.append(f"\n*Note: This report uses {len(evidence_list)}/{total_all} evidence items after quality filtering.*\n")

        # References. The body's [N] markers were converted to markdown
        # footnote links [^N] (_process_citations), so matching footnote
        # DEFINITIONS [^N]: ... are emitted — a [^1] without a [^1]:
        # definition renders as a broken link in markdown viewers.
        if self.include_citations:
            content_parts.append("\n---\n")
            content_parts.append("## References\n")

            for i, evidence in enumerate(evidence_list, 1):
                quality_badge = self._get_quality_badge(evidence.quality_category)
                content_parts.append(
                    f"[^{i}]: {quality_badge} {evidence.citation_text}\n")

        # Write file
        filepath = self.output_dir / f"{filename}.md"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("".join(content_parts))

        return filepath

    def _get_quality_badge(self, quality: QualityCategory) -> str:
        """Get quality badge for citation."""
        badges = {
            QualityCategory.AUTHORITATIVE: "[A]",
            QualityCategory.HIGH: "[H]",
            QualityCategory.MEDIUM: "[M]",
            QualityCategory.LOW: "[L]",
            QualityCategory.UNVERIFIED: "[?]",
        }
        return badges.get(quality, "")

    def _generate_docx(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        verification_result: VerificationResult,
        filename: str,
        filtered_evidence: List = None,
    ) -> Path:
        """Generate Word document report."""
        try:
            from docx import Document
            from docx.shared import Inches, Pt
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            raise ImportError(
                "python-docx not installed. Install with: pip install python-docx"
            )

        doc = Document()
        plan = session.research_plan

        # Use filtered evidence or all evidence
        evidence_list = filtered_evidence if filtered_evidence is not None else getattr(evidence_locker, "get_reference_evidence", evidence_locker.get_all_evidence)()

        # Renumber citations to match final reference order
        renumbered_contents = self._renumber_all_citations(session, evidence_list)

        # Title
        title = doc.add_heading(plan.title if plan else session.query, 0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Metadata
        meta = doc.add_paragraph()
        meta.add_run(f"Research Date: {session.started_at[:10]}\n").bold = True
        meta.add_run(f"Session ID: {session.session_id}")

        doc.add_paragraph()  # Spacing

        # Executive Summary
        exec_summary = renumbered_contents.get("_executive_summary", {})
        if exec_summary:
            doc.add_heading("Executive Summary", level=1)
            doc.add_paragraph(exec_summary.get("executive_summary", ""))

            if exec_summary.get("key_findings"):
                doc.add_heading("Key Findings", level=2)
                for finding in exec_summary["key_findings"]:
                    doc.add_paragraph(finding, style="List Bullet")

            if exec_summary.get("recommendations"):
                doc.add_heading("Recommendations", level=2)
                for rec in exec_summary["recommendations"]:
                    doc.add_paragraph(rec, style="List Bullet")

            self._docx_summary_extras(doc, exec_summary)

        # Table of Contents placeholder
        if self.include_toc and plan:
            doc.add_heading("Table of Contents", level=1)
            for item in plan.table_of_contents.items:
                try:
                    doc.add_paragraph(
                        f"{item.section}. {item.title}",
                        style="TOC Heading"
                    )
                except KeyError:
                    # "TOC Heading" style may not exist in the default template
                    para = doc.add_paragraph(f"{item.section}. {item.title}")
                    if para.runs:
                        para.runs[0].bold = True

        # Main Content
        if plan:
            for item in plan.table_of_contents.items:
                section_content = renumbered_contents.get(item.section, {})

                doc.add_heading(f"{item.section}. {item.title}", level=1)

                if section_content:
                    content = section_content.get("content", "")
                    # Split into paragraphs
                    paragraphs = content.split("\n\n")
                    for para in paragraphs:
                        if para.strip():
                            doc.add_paragraph(self._strip_citations(para))

                # Subsections
                for sub in item.subsections:
                    sub_content = renumbered_contents.get(sub.section, {})
                    doc.add_heading(f"{sub.section}. {sub.title}", level=2)
                    if sub_content:
                        doc.add_paragraph(self._strip_citations(
                            sub_content.get("content", "")
                        ))

        # Chapters outside the plan (e.g. the verified figure appendix)
        for sid, text in self._extra_sections(plan, renumbered_contents):
            blocks = self._markdown_blocks(self._strip_citations(text))
            if not blocks or blocks[0][0] not in ("h2", "h3"):
                doc.add_heading(sid, level=1)
            for kind, payload in blocks:
                if kind == "h2":
                    doc.add_heading(payload, level=1)
                elif kind == "h3":
                    doc.add_heading(payload, level=2)
                elif kind == "table":
                    ncols = max(len(r) for r in payload)
                    t = doc.add_table(rows=len(payload), cols=ncols)
                    try:
                        t.style = "Table Grid"
                    except Exception:
                        pass
                    for i, row in enumerate(payload):
                        for j, cell in enumerate(row):
                            t.rows[i].cells[j].text = cell
                elif kind == "bullet":
                    doc.add_paragraph(payload, style="List Bullet")
                else:
                    doc.add_paragraph(payload)

        # Verification Summary
        if verification_result:
            doc.add_heading("Verification Summary", level=1)
            doc.add_paragraph(
                f"Overall Reliability: {verification_result.overall_reliability_score:.1%}"
            )

            table = doc.add_table(rows=5, cols=2)
            table.style = "Table Grid"
            table.rows[0].cells[0].text = "Confidence Level"
            table.rows[0].cells[1].text = "Count"
            table.rows[1].cells[0].text = "High"
            table.rows[1].cells[1].text = str(verification_result.high_confidence_count)
            table.rows[2].cells[0].text = "Medium"
            table.rows[2].cells[1].text = str(verification_result.medium_confidence_count)
            table.rows[3].cells[0].text = "Low"
            table.rows[3].cells[1].text = str(verification_result.low_confidence_count)
            table.rows[4].cells[0].text = "Unsupported"
            table.rows[4].cells[1].text = str(verification_result.unsupported_count)

        # Quality Summary
        if self.include_quality_summary:
            doc.add_heading("Source Quality Summary", level=1)
            quality_stats = evidence_locker.get_quality_statistics()
            doc.add_paragraph(
                f"Total Evidence: {quality_stats['total_evidence']}\n"
                f"High Quality Percentage: {quality_stats['high_quality_percentage']}%\n"
                f"Average Quality Score: {quality_stats['average_quality_score']}"
            )

        # References
        if self.include_citations:
            doc.add_heading("References", level=1)
            for i, evidence in enumerate(evidence_list, 1):
                quality_badge = self._get_quality_badge(evidence.quality_category)
                doc.add_paragraph(f"{i}. {quality_badge} {evidence.citation_text}")

        # Save
        filepath = self.output_dir / f"{filename}.docx"
        doc.save(filepath)

        return filepath

    def _docx_summary_extras(self, doc, exec_summary) -> None:
        """Key numbers (a three-column table) and the key figure under the
        executive summary; nothing when the summary carries neither."""
        rows, fig = self._summary_extras(exec_summary)
        lang = "ja" if self.language == "ja" else "en"
        if rows:
            doc.add_heading(figure_layout.KEY_NUMBERS_HEADING[lang], level=2)
            table = doc.add_table(rows=len(rows) + 1, cols=3)
            try:
                table.style = "Table Grid"
            except Exception:
                pass
            for j, head in enumerate(figure_layout.KEY_NUMBERS_COLUMNS[lang]):
                table.rows[0].cells[j].text = head
            for i, row in enumerate(rows, 1):
                # the source as its title (its URL is in the references)
                for j, text in enumerate((row["label"], row["value"], row["source"])):
                    table.rows[i].cells[j].text = text
        if fig is not None and figure_layout.docx_embeddable(fig):
            doc.add_heading(figure_layout.KEY_FIGURE_HEADING[lang], level=2)
            try:
                figure_layout._docx_fill_figure(  # noqa: SLF001
                    doc, fig, self._number_of(fig), self.language, 5.5, lambda s: s)
            except Exception as e:
                print(f"[ReportGenerator] key figure skipped in Word: {e}")

    def _register_japanese_fonts(self):
        """Register Japanese fonts for PDF generation."""
        from deep_research_tool.utils.fonts import register_japanese_font
        return register_japanese_font()

    def _generate_pdf(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        verification_result: VerificationResult,
        filename: str,
        filtered_evidence: List = None,
    ) -> Path:
        """Generate PDF report using reportlab with Japanese font support."""
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                PageBreak, KeepTogether
            )
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
        except ImportError:
            raise ImportError(
                "reportlab not installed. Install with: pip install reportlab"
            )

        filepath = self.output_dir / f"{filename}.pdf"
        # figures at the top of pages: only for numbered figures, and not
        # while the PDF is being rebuilt without images
        numbered = self._numbered()
        page_top = (numbered and self.figure_placement == "page_top"
                    and not self._pdf_safe_mode)
        if page_top:
            pdf_layout = figure_layout.pdf_classes()
            doc = pdf_layout["doc"](str(filepath), pagesize=A4)
        else:
            pdf_layout = None
            doc = SimpleDocTemplate(str(filepath), pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        plan = session.research_plan

        # Use filtered evidence or all evidence
        evidence_list = filtered_evidence if filtered_evidence is not None else getattr(evidence_locker, "get_reference_evidence", evidence_locker.get_all_evidence)()

        # Renumber citations to match final reference order
        renumbered_contents = self._renumber_all_citations(session, evidence_list)

        # Register Japanese fonts if language is Japanese
        japanese_font = None
        # a Japanese font also for an English report that quotes Japanese
        # titles or text (Helvetica printed them as blocks)
        cjk = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
        # what the PDF prints — never the source pages kept with each section
        # (extracted_content), which an English report does not show
        printed = [str(getattr(plan, "title", "") or ""), str(getattr(session, "query", "") or "")]
        for sid, data in (renumbered_contents or {}).items():
            if not isinstance(data, dict):
                continue
            if sid == "_executive_summary":
                printed += [str(data.get("executive_summary", "") or "")]
                printed += [str(x) for k in ("key_findings", "recommendations") for x in (data.get(k) or [])]
                printed += [" ".join(r.values()) for r in figure_layout.summary_key_numbers(data)]
            elif not str(sid).startswith("_"):
                printed += [str(data.get("content", "") or "")]
        try:
            printed += [f"{i.section} {i.title}" for i in plan.table_of_contents.get_flat_sections()] if plan else []
        except Exception:
            pass
        printed += [str(getattr(e, "citation_text", "") or "") for e in evidence_list]
        coll = self.figure_collection
        if coll is not None:
            printed += [f"{f.title} {f.caption}" for f in coll.figures + coll.charts]
            printed += [figure_layout.shows_of(f) for f in coll.figures + coll.charts
                        if figure_layout.shows_of(f)]
            printed += [f"{t.title} {t.caption} {t.headers} {t.rows}" for t in coll.tables]
        if self.language == "ja" or any(cjk.search(t) for t in printed):
            japanese_font = self._register_japanese_fonts()

        # Determine fonts to use
        base_font = japanese_font if japanese_font else 'Helvetica'
        base_font_bold = japanese_font if japanese_font else 'Helvetica-Bold'

        # Custom styles with Japanese font support
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontName=base_font,
            fontSize=24,
            spaceAfter=30,
            alignment=1,  # Center
        )

        heading1_style = ParagraphStyle(
            'CustomH1',
            parent=styles['Heading1'],
            fontName=base_font,
            fontSize=16,
            spaceBefore=20,
            spaceAfter=10,
        )

        heading2_style = ParagraphStyle(
            'CustomH2',
            parent=styles['Heading2'],
            fontName=base_font,
            fontSize=14,
            spaceBefore=15,
            spaceAfter=8,
        )

        body_style = ParagraphStyle(
            'CustomBody',
            parent=styles['Normal'],
            fontName=base_font,
            fontSize=11,
            spaceBefore=6,
            spaceAfter=6,
            wordWrap='CJK',  # Enable CJK word wrapping
        )
        caption_style = ParagraphStyle(
            'FigureCaption', parent=body_style, fontSize=9, leading=12,
            textColor=colors.HexColor("#555555"), spaceBefore=2, spaceAfter=12,
        )
        self.figures_inserted = 0
        self._figure_no = 0            # 図N restarts with every rendered file
        placed: set = set()

        def _esc_text(s):
            # a numeric 0 / 0.0 cell is a value, not an empty cell
            return ("" if s is None else str(s)).replace("&", "&amp;").replace(
                "<", "&lt;").replace(">", "&gt;")

        def _figures(section_id):
            for flowable in self._pdf_figure_flowables(
                    self._figure_items(section_id, placed), doc.width, body_style,
                    caption_style, _esc_text, colors, Table, TableStyle, Paragraph,
                    KeepTogether, inch):
                story.append(flowable)

        # numbered figures: at the paragraph that names them (inline), or
        # queued for the top of a page (page_top)
        layout_plan = self._layout_plan(plan, renumbered_contents, self._strip_citations)
        if page_top:
            fig_title_style = ParagraphStyle(
                'FigureTopTitle', parent=body_style, fontSize=10, leading=13,
                spaceBefore=0, spaceAfter=4)
            doc._fig_builder = figure_layout.pdf_top_block_builder(  # noqa: SLF001
                fig_title_style, caption_style,
                lambda markup, style: _paragraph(Paragraph, markup, style))

        def _inline_figures(figs):
            for flowable in self._pdf_figure_flowables(
                    [("image", f) for f in figs], doc.width, body_style, caption_style,
                    _esc_text, colors, Table, TableStyle, Paragraph, KeepTogether, inch):
                story.append(flowable)

        def _queue_figures(figs):
            specs = self._pdf_figure_specs(figs, _esc_text)
            if specs:
                keep = bool(story) and figure_layout._keeps_with_next(story[-1])  # noqa: SLF001
                story.append(pdf_layout["mark"](specs, keep_with_next=keep))

        def _body(section_id, text, style_of=None):
            """A chapter's paragraphs, each followed (inline) or preceded
            by the marker (page_top) of the figures placed at it."""
            k = 0
            for para in text.split("\n\n"):
                if not para.strip():
                    continue
                figs = layout_plan.at(section_id, k) if layout_plan is not None else []
                k += 1
                if figs and page_top:
                    _queue_figures(figs)
                # Escape special characters for reportlab
                safe_para = para.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                story.append(_paragraph(Paragraph, safe_para, body_style))
                if figs and not page_top:
                    _inline_figures(figs)
            tail = layout_plan.tail.get(section_id, []) if layout_plan is not None else []
            if tail:
                (_queue_figures if page_top else _inline_figures)(tail)

        # Title
        story.append(Paragraph(
            plan.title if plan else session.query,
            title_style
        ))
        story.append(Spacer(1, 12))
        story.append(Paragraph(
            f"<b>Research Date:</b> {session.started_at[:10]}",
            body_style
        ))
        story.append(Paragraph(
            f"<b>Session ID:</b> {session.session_id}",
            body_style
        ))
        story.append(Spacer(1, 30))

        # Executive Summary
        exec_summary = renumbered_contents.get("_executive_summary", {})
        if exec_summary:
            story.append(Paragraph("Executive Summary", heading1_style))
            # Paragraph reads markup: escape like the findings below
            # ('R&D' was printed as 'R&D;' and failed the artifact check)
            summary_safe = str(exec_summary.get("executive_summary", "") or "").replace(
                "&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph(summary_safe, body_style))
            for head, key in (("Key Findings", "key_findings"),
                              ("Recommendations", "recommendations")):
                if exec_summary.get(key):
                    story.append(Paragraph(head, heading2_style))
                    for entry in exec_summary[key]:
                        safe = str(entry).replace("&", "&amp;").replace(
                            "<", "&lt;").replace(">", "&gt;")
                        try:
                            story.append(Paragraph("• " + safe, body_style))
                        except Exception:
                            story.append(Paragraph("• " + safe[:500], body_style))
            # key numbers and the key figure (figure-first runs only)
            key_rows, key_fig = self._summary_extras(exec_summary)
            lang = "ja" if self.language == "ja" else "en"
            if key_rows:
                story.append(Paragraph(figure_layout.KEY_NUMBERS_HEADING[lang], heading2_style))
                story.extend(self._pdf_table(
                    list(figure_layout.KEY_NUMBERS_COLUMNS[lang]),
                    [[r["label"], r["value"],
                      (f"[{r['source']}]({r['url']})" if r["url"] and r["url"] != r["source"]
                       and "]" not in r["source"] else r["source"])] for r in key_rows],
                    doc.width, body_style, _esc_text, colors, Table, TableStyle, Paragraph))
            if key_fig is not None and not self._pdf_safe_mode:
                count = self.figures_inserted        # a copy: not counted as placed
                flows = self._pdf_figure_flowables(
                    [("image", key_fig)], doc.width, body_style, caption_style,
                    _esc_text, colors, Table, TableStyle, Paragraph, KeepTogether, inch)
                self.figures_inserted = count
                if flows:
                    # the heading goes to the next page with its figure (never
                    # left alone at the foot of the summary page; keepWithNext
                    # does not join a KeepTogether, so one block holds both)
                    head = Paragraph(figure_layout.KEY_FIGURE_HEADING[lang], heading2_style)
                    first = flows[0]
                    story.append(KeepTogether([head] + list(getattr(first, "_content", None) or [first])))
                    story.extend(flows[1:])
            story.append(Spacer(1, 20))

        # Main Content
        if plan:
            for item in plan.table_of_contents.items:
                section_content = renumbered_contents.get(item.section, {})

                story.append(Paragraph(
                    f"{item.section}. {item.title}",
                    heading1_style
                ))

                if section_content:
                    content = self._strip_citations(
                        section_content.get("content", "")
                    )
                    # Split long content into paragraphs
                    _body(str(item.section), content)
                elif layout_plan is not None:
                    _body(str(item.section), "")
                _figures(str(item.section))

                # Subsections
                for sub in item.subsections:
                    sub_content = renumbered_contents.get(sub.section, {})
                    story.append(Paragraph(
                        f"{sub.section}. {sub.title}",
                        heading2_style
                    ))
                    if sub_content:
                        # every paragraph, as for a chapter (it was cut at 2,000
                        # characters, so the PDF lost the rest of the subsection)
                        sub_text = self._strip_citations(sub_content.get("content", ""))
                        _body(str(sub.section), sub_text)
                    elif layout_plan is not None:
                        _body(str(sub.section), "")
                    _figures(str(sub.section))

        if page_top:
            # figures still queued when the body ends go to the top of a
            # new page, before the back matter
            story.append(pdf_layout["flush"]())

        # Chapters outside the plan (e.g. the verified figure appendix)
        def _esc(s):
            return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        for sid, text in self._extra_sections(plan, renumbered_contents):
            blocks = self._markdown_blocks(self._strip_citations(text))
            if not blocks or blocks[0][0] not in ("h2", "h3"):
                story.append(Paragraph(_esc(sid), heading1_style))
            for kind, payload in blocks:
                try:
                    if kind == "h2":
                        story.append(_paragraph(Paragraph, _esc(payload), heading1_style))
                    elif kind == "h3":
                        story.append(_paragraph(Paragraph, _esc(payload), heading2_style))
                    elif kind == "table":
                        story.extend(self._pdf_table(payload[0], payload[1:], doc.width, body_style,
                                                     _esc, colors, Table, TableStyle, Paragraph))
                    else:
                        prefix = "• " if kind == "bullet" else ""
                        story.append(_paragraph(Paragraph, prefix + _esc(payload), body_style))
                except Exception:
                    story.append(Paragraph("Content unavailable", body_style))

        # figures of chapters the plan does not list
        orphans = self._orphan_figure_items(placed)
        if orphans:
            story.append(Paragraph("図表" if self.language == "ja" else "Figures and tables",
                                   heading1_style))
            for flowable in self._pdf_figure_flowables(
                    orphans, doc.width, body_style, caption_style, _esc_text, colors,
                    Table, TableStyle, Paragraph, KeepTogether, inch):
                story.append(flowable)

        # the appendix: figures the body does not use (number, title, what
        # it shows, the image, its caption and source)
        if numbered:
            entries = figure_layout.appendix_entries(
                coll, self.figure_registry, self.language,
                extra=layout_plan.orphans if layout_plan is not None
                else figure_layout.body_figures(coll, self.figure_registry))
            if entries:
                story.append(Paragraph(_esc_text(figure_layout.appendix_heading(self.language)),
                                       heading1_style))
                story.extend(self._pdf_appendix_flowables(
                    entries, doc.width, body_style, caption_style, _esc_text, Paragraph,
                    KeepTogether, inch))

        # Verification Summary
        if verification_result:
            story.append(PageBreak())
            story.append(Paragraph("Verification Summary", heading1_style))
            story.append(Paragraph(
                f"<b>Overall Reliability:</b> {verification_result.overall_reliability_score:.1%}",
                body_style
            ))
            story.append(Spacer(1, 10))

            # Verification table
            table_data = [
                ["Confidence Level", "Count"],
                ["High", str(verification_result.high_confidence_count)],
                ["Medium", str(verification_result.medium_confidence_count)],
                ["Low", str(verification_result.low_confidence_count)],
                ["Unsupported", str(verification_result.unsupported_count)],
            ]

            table = Table(table_data, colWidths=[3*inch, 1.5*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ]))
            story.append(table)

        # References
        if self.include_citations:
            story.append(PageBreak())
            story.append(Paragraph("References", heading1_style))

            for i, evidence in enumerate(evidence_list, 1):
                quality_badge = self._get_quality_badge(evidence.quality_category)
                safe_citation = evidence.citation_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                try:
                    story.append(Paragraph(f"{i}. {quality_badge} {safe_citation[:200]}", body_style))
                except Exception:
                    story.append(Paragraph(f"{i}. [Citation formatting error]", body_style))

        # Build PDF
        try:
            doc.build(story)
        except Exception as e:
            # a layout failure must not lose the whole report: rebuild once
            # with every table as row text and without figure images
            if self._pdf_safe_mode:
                raise
            print(f"[ReportGenerator] PDF layout failed ({type(e).__name__}: {e}); "
                  f"rebuilding with tables as text and without figure images")
            self._pdf_safe_mode = True
            try:
                path = self._generate_pdf(session, evidence_locker, verification_result, filename,
                                          filtered_evidence)
            finally:
                self._pdf_safe_mode = False
            self.pdf_figures_dropped = f"{type(e).__name__}: {e}"[:300]
            return path

        return filepath

    def _generate_html(
        self,
        session: ResearchSession,
        evidence_locker: EvidenceLocker,
        verification_result: VerificationResult,
        filename: str,
        filtered_evidence: List = None,
    ) -> Path:
        """Generate HTML report."""
        plan = session.research_plan

        # Use filtered evidence or all evidence
        evidence_list = filtered_evidence if filtered_evidence is not None else getattr(evidence_locker, "get_reference_evidence", evidence_locker.get_all_evidence)()

        # Renumber citations to match final reference order
        renumbered_contents = self._renumber_all_citations(session, evidence_list)

        # Build content sections
        sections_html = []
        self.figures_inserted = 0
        self._figure_no = 0            # 図N restarts with every rendered file
        placed: set = set()
        # numbered figures go to the paragraph that names them (HTML is
        # always inline: figure_placement only concerns PDF and Word)
        numbered = self._numbered()
        layout_plan = self._layout_plan(plan, renumbered_contents)
        self._html_anchors = {}
        if plan:
            for item in plan.table_of_contents.items:
                section_content = renumbered_contents.get(item.section, {})

                section_html = f"""
                <section id="{self._slugify(item.title)}">
                    <h2>{item.section}. {item.title}</h2>
                    <div class="section-content">
                        {self._html_body(str(item.section), section_content.get('content', ''), layout_plan)}
                    </div>
                """
                # web images come only from the figure collection (checked
                # for relevance); the raw images of the research stage are
                # never written out
                section_html += self._html_figures(self._figure_items(str(item.section), placed))

                # Subsections
                for sub in item.subsections:
                    sub_content = renumbered_contents.get(sub.section, {})
                    section_html += f"""
                    <section id="{self._slugify(sub.title)}">
                        <h3>{sub.section}. {sub.title}</h3>
                        <div class="section-content">
                            {self._html_body(str(sub.section), sub_content.get('content', ''), layout_plan)}
                        </div>
                        {self._html_figures(self._figure_items(str(sub.section), placed))}
                    </section>
                    """

                section_html += "</section>"
                sections_html.append(section_html)

        # Chapters outside the plan (e.g. the verified figure appendix)
        import html as _html
        for sid, text in self._extra_sections(plan, renumbered_contents):
            blocks = self._markdown_blocks(text)
            parts = [f'<section id="{self._slugify(sid) or "extra"}">']
            if not blocks or blocks[0][0] not in ("h2", "h3"):
                parts.append(f"<h2>{_html.escape(sid)}</h2>")
            for kind, payload in blocks:
                if kind == "h2":
                    parts.append(f"<h2>{_html_linked(payload)}</h2>")
                elif kind == "h3":
                    parts.append(f"<h3>{_html_linked(payload)}</h3>")
                elif kind == "table":
                    head, *body = payload
                    parts.append("<table>" + "<tr>" + "".join(
                        f"<th>{_html.escape(c)}</th>" for c in head) + "</tr>"
                        + "".join("<tr>" + "".join(
                            f"<td>{_html_linked(c)}</td>" for c in r) + "</tr>"
                            for r in body) + "</table>")
                elif kind == "bullet":
                    parts.append(f"<ul><li>{self._markdown_to_html(payload)[3:-4]}</li></ul>")
                else:
                    parts.append(self._markdown_to_html(payload))
            parts.append("</section>")
            sections_html.append("\n".join(parts))
        orphans = self._orphan_figure_items(placed)
        if orphans:
            sections_html.append(
                '<section id="figures"><h2>' + ("図表" if self.language == "ja" else "Figures and tables")
                + "</h2>" + self._html_figures(orphans) + "</section>")
        if numbered:
            entries = figure_layout.appendix_entries(
                self.figure_collection, self.figure_registry, self.language,
                extra=layout_plan.orphans if layout_plan is not None
                else figure_layout.body_figures(self.figure_collection, self.figure_registry))
            if entries:
                sections_html.append(self._html_appendix(entries))

        # Executive summary
        exec_summary = renumbered_contents.get("_executive_summary", {})
        exec_html = ""
        summary_extra = ""
        if exec_summary:
            summary_extra = self._html_summary_extras(exec_summary)
            findings_html = "".join(
                f"<li>{f}</li>" for f in exec_summary.get("key_findings", [])
            )
            recs_html = "".join(
                f"<li>{r}</li>" for r in exec_summary.get("recommendations", [])
            )
            exec_html = f"""
            <section class="executive-summary">
                <h2>Executive Summary</h2>
                <p>{exec_summary.get('executive_summary', '')}</p>
                <h3>Key Findings</h3>
                <ul>{findings_html}</ul>
                {f'<h3>Recommendations</h3><ul>{recs_html}</ul>' if recs_html else ''}{summary_extra}
            </section>
            """

        # Verification summary
        verification_html = ""
        if verification_result:
            verification_html = f"""
            <section class="verification-summary">
                <h2>Verification Summary</h2>
                <div class="reliability-score">
                    <span class="score">{verification_result.overall_reliability_score:.1%}</span>
                    <span class="label">Overall Reliability</span>
                </div>
                <table class="verification-table">
                    <tr><th>Confidence Level</th><th>Count</th></tr>
                    <tr><td>High</td><td>{verification_result.high_confidence_count}</td></tr>
                    <tr><td>Medium</td><td>{verification_result.medium_confidence_count}</td></tr>
                    <tr><td>Low</td><td>{verification_result.low_confidence_count}</td></tr>
                    <tr><td>Unsupported</td><td>{verification_result.unsupported_count}</td></tr>
                </table>
                {f'<p class="warning">Hallucination Risks: {verification_result.hallucination_risk_count} claims flagged</p>' if verification_result.hallucination_risk_count > 0 else ''}
            </section>
            """

        # Quality Summary
        quality_html = ""
        if self.include_quality_summary:
            quality_stats = evidence_locker.get_quality_statistics()
            quality_rows = "".join(
                f"<tr><td>{cat.title()}</td><td>{count}</td></tr>"
                for cat, count in quality_stats.get("quality_distribution", {}).items()
            )
            filter_note = ""
            if filtered_evidence is not None:
                total_all = len(evidence_locker.get_all_evidence())
                filter_note = f'<p class="filter-note">This report uses {len(evidence_list)}/{total_all} evidence items after quality filtering.</p>'

            quality_html = f"""
            <section class="quality-summary">
                <h2>Source Quality Summary</h2>
                <div class="quality-stats">
                    <div class="stat-item">
                        <span class="stat-value">{quality_stats['total_evidence']}</span>
                        <span class="stat-label">Total Evidence</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-value">{quality_stats['high_quality_percentage']}%</span>
                        <span class="stat-label">High Quality</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-value">{quality_stats['average_quality_score']}</span>
                        <span class="stat-label">Avg. Score</span>
                    </div>
                </div>
                <table class="quality-table">
                    <tr><th>Category</th><th>Count</th></tr>
                    {quality_rows}
                </table>
                {filter_note}
            </section>
            """

        # References
        references_html = ""
        if self.include_citations:
            refs = "".join(
                f'<li><span class="quality-badge quality-{e.quality_category.value}">{self._get_quality_badge(e.quality_category)}</span> {e.citation_text}</li>'
                for e in evidence_list
            )
            references_html = f"""
            <section class="references">
                <h2>References</h2>
                <ol>{refs}</ol>
                <div class="quality-legend">
                    <span class="legend-item"><span class="quality-badge quality-authoritative">[A]</span> Authoritative</span>
                    <span class="legend-item"><span class="quality-badge quality-high">[H]</span> High</span>
                    <span class="legend-item"><span class="quality-badge quality-medium">[M]</span> Medium</span>
                    <span class="legend-item"><span class="quality-badge quality-low">[L]</span> Low</span>
                    <span class="legend-item"><span class="quality-badge quality-unverified">[?]</span> Unverified</span>
                </div>
            </section>
            """

        # TOC
        toc_html = ""
        if self.include_toc and plan:
            toc_items = "".join(
                f'<li><a href="#{self._slugify(item.title)}">{item.section}. {item.title}</a></li>'
                for item in plan.table_of_contents.items
            )
            # the numbered 考察 chapter (its section id is its key)
            import html as _toc_html
            toc_items += "".join(
                f'<li><a href="#{self._slugify(sid) or "extra"}">{sid}. {_toc_html.escape(title)}</a></li>'
                for sid, title in self._layer_toc_entries(plan, renumbered_contents))
            toc_html = f'<nav class="toc"><h2>Table of Contents</h2><ol>{toc_items}</ol></nav>'

        # 図N in the text links to its figure (figures with an anchor only)
        body_html = ''.join(sections_html)
        extra_css = ""
        if self._html_anchors:
            body_html = figure_layout.link_refs_html(body_html, self._html_anchors)
            exec_html = figure_layout.link_refs_html(exec_html, self._html_anchors)
            extra_css = (
                "\n        a.fig-ref { color: var(--accent-color); text-decoration: none; }"
                "\n        a.fig-ref:hover { text-decoration: underline; }"
                "\n        figure.report-figure:target { outline: 2px solid var(--accent-color); "
                "outline-offset: 6px; }"
                "\n        .figure-shows { text-align: left; margin-bottom: 8px; }"
                "\n        .key-figure { margin-top: 10px; }")

        html_content = f"""
<!DOCTYPE html>
<html lang="{self.language}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{plan.title if plan else session.query}</title>
    <style>
        :root {{
            --primary-color: #2c3e50;
            --accent-color: #3498db;
            --text-color: #333;
            --bg-color: #fff;
            --border-color: #e1e1e1;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.8;
            color: var(--text-color);
            background: var(--bg-color);
            max-width: 900px;
            margin: 0 auto;
            padding: 40px 20px;
        }}
        header {{
            text-align: center;
            margin-bottom: 40px;
            padding-bottom: 20px;
            border-bottom: 2px solid var(--accent-color);
        }}
        h1 {{ color: var(--primary-color); font-size: 2.5em; margin-bottom: 10px; }}
        h2 {{ color: var(--primary-color); margin: 30px 0 15px; padding-bottom: 10px; border-bottom: 1px solid var(--border-color); }}
        h3 {{ color: var(--primary-color); margin: 20px 0 10px; }}
        p {{ margin-bottom: 15px; }}
        .meta {{ color: #666; font-size: 0.9em; }}
        .toc {{ background: #f8f9fa; padding: 20px; border-radius: 8px; margin: 30px 0; }}
        .toc ol {{ padding-left: 25px; }}
        .toc li {{ margin: 8px 0; }}
        .toc a {{ color: var(--accent-color); text-decoration: none; }}
        .toc a:hover {{ text-decoration: underline; }}
        .executive-summary {{ background: #e8f4fd; padding: 25px; border-radius: 8px; margin: 30px 0; }}
        .section-content {{ padding: 10px 0; }}
        .figures {{ display: flex; gap: 20px; flex-wrap: wrap; margin: 20px 0; }}
        figure {{ flex: 1; min-width: 200px; text-align: center; }}
        figure img {{ max-width: 100%; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        figcaption {{ font-size: 0.9em; color: #666; margin-top: 8px; }}
        figure.report-figure {{ flex: 1 1 100%; max-width: 760px; margin: 0 auto; }}
        figure.report-figure img {{ box-shadow: none; border-radius: 0; }}
        figure.report-figure figcaption {{ text-align: left; }}
        figure.report-figure {{ break-inside: avoid; page-break-inside: avoid; }}
        figure.report-figure .figure-title {{ font-weight: bold; text-align: left; margin-bottom: 6px; }}
        .report-table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
        .report-table th, .report-table td {{ padding: 6px 10px; border: 1px solid var(--border-color); text-align: left; }}
        .report-table caption {{ text-align: left; font-weight: bold; padding: 6px 0; }}
        .verification-summary {{ background: #fff3cd; padding: 25px; border-radius: 8px; margin: 30px 0; }}
        .reliability-score {{ text-align: center; margin: 20px 0; }}
        .reliability-score .score {{ font-size: 3em; font-weight: bold; color: var(--primary-color); display: block; }}
        .reliability-score .label {{ font-size: 0.9em; color: #666; }}
        .verification-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        .verification-table th, .verification-table td {{ padding: 12px; border: 1px solid var(--border-color); text-align: left; }}
        .verification-table th {{ background: var(--primary-color); color: white; }}
        .warning {{ color: #dc3545; font-weight: bold; }}
        .references {{ margin-top: 40px; padding-top: 20px; border-top: 2px solid var(--border-color); }}
        .references ol {{ padding-left: 25px; }}
        .references li {{ margin: 10px 0; font-size: 0.9em; }}
        .quality-summary {{ background: #e8f4fd; padding: 25px; border-radius: 8px; margin: 30px 0; }}
        .quality-stats {{ display: flex; justify-content: space-around; margin: 20px 0; flex-wrap: wrap; }}
        .stat-item {{ text-align: center; padding: 15px; }}
        .stat-value {{ font-size: 2em; font-weight: bold; color: var(--primary-color); display: block; }}
        .stat-label {{ font-size: 0.9em; color: #666; }}
        .quality-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        .quality-table th, .quality-table td {{ padding: 10px; border: 1px solid var(--border-color); text-align: left; }}
        .quality-table th {{ background: var(--primary-color); color: white; }}
        .filter-note {{ font-style: italic; color: #666; margin-top: 15px; }}
        .quality-badge {{ font-weight: bold; margin-right: 5px; padding: 2px 6px; border-radius: 3px; font-size: 0.8em; }}
        .quality-authoritative {{ background: #28a745; color: white; }}
        .quality-high {{ background: #17a2b8; color: white; }}
        .quality-medium {{ background: #ffc107; color: #333; }}
        .quality-low {{ background: #fd7e14; color: white; }}
        .quality-unverified {{ background: #6c757d; color: white; }}
        .quality-legend {{ margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 5px; }}
        .legend-item {{ margin-right: 15px; display: inline-block; }}
        @media print {{
            body {{ max-width: none; }}
            .toc {{ page-break-after: always; }}
            section {{ page-break-inside: avoid; }}
        }}{extra_css}
    </style>
</head>
<body>
    <header>
        <h1>{plan.title if plan else session.query}</h1>
        <p class="meta">Research Date: {session.started_at[:10]} | Session: {session.session_id}</p>
    </header>

    {toc_html}
    {exec_html}
    {body_html}
    {verification_html}
    {quality_html}
    {references_html}

    <footer style="margin-top: 40px; text-align: center; color: #666; font-size: 0.8em;">
        <p>Generated by Deep Research Tool</p>
    </footer>
</body>
</html>
"""

        filepath = self.output_dir / f"{filename}.html"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html_content)

        return filepath

    @staticmethod
    def _layer_toc_entries(plan, contents) -> List[Tuple[str, str]]:
        """(key, title) of the 考察 chapter when it has a chapter number
        (a numeric key): a table-of-contents line after the plan's
        chapters. Nothing without such an entry."""
        out = []
        for sid, text in ReportGenerator._extra_sections(plan, contents):
            data = (contents or {}).get(sid)
            if not (isinstance(data, dict) and data.get(_LAYER_MARKER) == "insight" and sid.isdigit()):
                continue
            first = text.lstrip().split("\n", 1)[0]
            m = re.match(r"^#{1,3}\s*(?:\d+\.\s*)?(.+?)\s*$", first)
            if m:
                out.append((sid, m.group(1)))
        return out

    @staticmethod
    def _extra_sections(plan, contents) -> List[Tuple[str, str]]:
        """Chapters stored in section_contents that are NOT part of the
        research plan — e.g. the verified figure appendix (付録D) that the
        finalization step adds after the body is frozen. They ship after
        the main body: a frozen chapter that never reaches the artifact
        fails the artifact content check."""
        planned = set()
        if plan is not None:
            for item in plan.table_of_contents.items:
                planned.add(str(item.section))
                for sub in item.subsections:
                    planned.add(str(sub.section))
        out = []
        for sid, data in (contents or {}).items():
            if str(sid).startswith("_") or str(sid) in planned:
                continue
            text = data.get("content", "") if isinstance(data, dict) else ""
            if text and str(text).strip():
                out.append((str(sid), str(text)))
        return out

    @staticmethod
    def _markdown_blocks(text: str) -> List[Tuple[str, Any]]:
        """Split simple markdown into blocks for the DOCX/PDF/HTML
        renderers: ("h2"|"h3", title), ("table", rows), ("bullet", text),
        ("para", text). Headings written as "## 付録D. 図表一覧" keep
        their text; table separator rows (|---|) are dropped."""
        blocks: List[Tuple[str, Any]] = []
        para: List[str] = []
        table: List[List[str]] = []

        def flush_para():
            if para:
                blocks.append(("para", "\n".join(para).strip()))
                para.clear()

        def flush_table():
            if table:
                blocks.append(("table", [list(r) for r in table]))
                table.clear()

        for raw in (text or "").splitlines():
            line = raw.rstrip()
            s = line.strip()
            if s.startswith("|") and s.endswith("|") and len(s) > 1:
                flush_para()
                cells = [c.strip() for c in s[1:-1].split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c or "--") for c in cells):
                    continue                          # separator row
                table.append(cells)
                continue
            flush_table()
            m = re.match(r"^(#{1,6})\s+(.*)$", s)
            if m:
                flush_para()
                blocks.append(("h3" if len(m.group(1)) >= 3 else "h2",
                               m.group(2).strip()))
            elif re.match(r"^[-*•]\s+", s):
                flush_para()
                blocks.append(("bullet", re.sub(r"^[-*•]\s+", "", s)))
            elif not s:
                flush_para()
            else:
                para.append(s)
        flush_para()
        flush_table()
        return blocks

    # ------------------------------------------------------------------
    # figures for the PDF / HTML renderers
    # ------------------------------------------------------------------

    def _figure_items(self, section_id: str, placed: set) -> List[Tuple[str, Any]]:
        """A chapter's figures, tables and charts (the Markdown insertion
        order); each chapter is placed once."""
        coll = self.figure_collection
        if coll is None or section_id in placed:
            return []
        placed.add(section_id)
        # (figures with a registry number are placed by the figure layout)
        return ([("image", f) for f in coll.get_figures_for_section(section_id)
                 if not self._number_of(f)]
                + [("table", t) for t in coll.get_tables_for_section(section_id)]
                + [("image", c) for c in coll.get_charts_for_section(section_id)
                   if not self._number_of(c)])

    def _orphan_figure_items(self, placed: set) -> List[Tuple[str, Any]]:
        """Items whose chapter is not in the plan (never silently dropped)."""
        coll = self.figure_collection
        if coll is None:
            return []
        return ([("image", f) for f in coll.figures if f.section_id not in placed
                 and not self._number_of(f)]
                + [("table", t) for t in coll.tables if t.section_id not in placed]
                + [("image", c) for c in coll.charts if c.section_id not in placed
                   and not self._number_of(c)])

    def _next_figure_heading(self, fig) -> str:
        """「図N　タイトル」 for the next figure placed (numbered in report
        order; the counter restarts with every rendered file)."""
        from .figure_table_generator import figure_heading
        number = self._number_of(fig)
        if number:
            # one numbering in every format: the registry's number
            return figure_heading(number, fig.title, self.language)
        self._figure_no = getattr(self, "_figure_no", 0) + 1
        return figure_heading(self._figure_no, fig.title, self.language)

    def _pdf_figure_specs(self, figs, esc) -> list:
        """Numbered figures as page-top specs (title markup, image file,
        caption markup); a figure whose image cannot be read is left out."""
        from reportlab.lib.utils import ImageReader
        from .figure_table_generator import figure_caption_lines
        specs = []
        for fig in figs:
            try:
                path = figure_layout.image_file(fig)
                if path is None or self._pdf_safe_mode:
                    continue
                ImageReader(str(path)).getRGBData()     # a cut-off file fails HERE
                specs.append(figure_layout.FigureSpec(
                    self._number_of(fig), f"<b>{esc(self._next_figure_heading(fig))}</b>", path,
                    "<br/>".join(esc(c) for c in figure_caption_lines(fig))))
                self.figures_inserted += 1
            except Exception as e:
                print(f"[ReportGenerator] figure skipped in PDF: {e}")
        return specs

    def _pdf_appendix_flowables(self, entries, avail_width, body_style, caption_style, esc,
                                Paragraph, KeepTogether, inch) -> list:
        """The appendix entries: 図N　タイトル, what the figure shows, the
        image (when it can be read), its caption and its source."""
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import Image as RLImage
        from reportlab.lib.utils import ImageReader
        title_style = ParagraphStyle('AppendixFigureTitle', parent=body_style, fontSize=10,
                                     leading=13, spaceBefore=10, spaceAfter=4, keepWithNext=1)
        out = []
        for entry in entries:
            block = [_paragraph(Paragraph, f"<b>{esc(entry['heading'])}</b>", title_style)]
            if entry["shows"]:
                block.append(_paragraph(Paragraph, esc(entry["shows"]), body_style))
            try:
                if entry["path"] is not None and not self._pdf_safe_mode:
                    reader = ImageReader(str(entry["path"]))
                    reader.getRGBData()
                    iw, ih = reader.getSize()
                    w = min(5.5 * inch, avail_width)
                    h = w * ih / max(1, iw)
                    if h > 7.0 * inch:
                        w, h = w * 7.0 * inch / h, 7.0 * inch
                    block.append(RLImage(str(entry["path"]), width=w, height=h))
                    self.figures_inserted += 1
            except Exception as e:
                print(f"[ReportGenerator] appendix image skipped in PDF: {e}")
            lines = list(entry["caption"]) + ([entry["source"]] if entry["source"] else [])
            if lines:
                block.append(_paragraph(Paragraph, "<br/>".join(esc(c) for c in lines),
                                        caption_style))
            out.append(KeepTogether(block))
        return out

    def _pdf_figure_flowables(self, items, avail_width, body_style, caption_style, esc,
                              colors, Table, TableStyle, Paragraph, KeepTogether, inch) -> list:
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import Image as RLImage
        from reportlab.lib.utils import ImageReader
        from .figure_table_generator import figure_caption_lines
        title_style = ParagraphStyle('FigureTitle', parent=body_style, fontSize=10, leading=13,
                                     spaceBefore=10, spaceAfter=4, keepWithNext=1)
        out = []
        for kind, obj in items:
            try:
                if kind == "image":
                    path = Path(obj.image_path) if obj.image_path else None
                    if path is None or not path.exists() or self._pdf_safe_mode:
                        continue
                    reader = ImageReader(str(path))
                    reader.getRGBData()         # decode now: a cut-off file fails HERE, not in doc.build
                    iw, ih = reader.getSize()
                    # the width Word uses (5.5 in), never wider than the frame
                    w = min(5.5 * inch, avail_width)
                    h = w * ih / max(1, iw)
                    if h > 8.0 * inch:
                        w, h = w * 8.0 * inch / h, 8.0 * inch
                    image = RLImage(str(path), width=w, height=h)
                    # 図N　タイトル above, ONE caption block below (caption,
                    # then 見るべき点), all on one page
                    block = [_paragraph(Paragraph, f"<b>{esc(self._next_figure_heading(obj))}</b>",
                                        title_style), image]
                    lines = figure_caption_lines(obj)
                    if lines:
                        block.append(_paragraph(Paragraph, "<br/>".join(esc(c) for c in lines),
                                                caption_style))
                    out.append(KeepTogether(block))
                    self.figures_inserted += 1
                elif obj.headers:
                    out.append(_paragraph(Paragraph, f"<b>{esc(obj.title or '')}</b>", body_style))
                    out.extend(self._pdf_table(list(obj.headers),
                                               [list(r)[:len(obj.headers)] for r in obj.rows],
                                               avail_width, body_style, esc, colors, Table,
                                               TableStyle, Paragraph))
                    if obj.caption and obj.caption != obj.title:
                        out.append(_paragraph(Paragraph, esc(obj.caption), caption_style))
                    self.figures_inserted += 1
            except Exception as e:
                print(f"[ReportGenerator] figure skipped in PDF: {e}")
        return out

    def _pdf_table(self, header, rows, avail_width, body_style, esc, colors, Table, TableStyle,
                   Paragraph) -> list:
        """A table for the PDF: equal column widths (without them one long
        cell squeezed the others below zero and the whole build failed);
        a table with a cell taller than a page (or any table, when the PDF
        is being rebuilt after a layout failure) is set as one paragraph per
        row instead (a row cannot split across pages)."""
        ncols = max([len(header)] + [len(r) for r in rows]) or 1
        col_w = avail_width / ncols
        # characters per line INSIDE the cell padding (6 pt each side), and
        # the row height that gives: a row taller than ~600 pt cannot be laid
        # out, and a column narrower than the padding cannot hold a cell
        inner = col_w - 12
        fs = max(1.0, float(body_style.fontSize))
        lead = float(getattr(body_style, "leading", 0) or fs * 1.2)
        per_line = max(1, int(inner / fs)) if inner > 0 else 0
        # a grid only when a column holds two full-width characters and the
        # widest number of the table on one line ('12,345' is not printed as
        # '12,3' over '45'), and no row is taller than a page
        try:
            from reportlab.pdfbase.pdfmetrics import stringWidth
            widest = max([stringWidth(tok, body_style.fontName, fs)
                          for r in [header] + rows for c in r
                          for tok in re.findall(r"[約▲△▼▽±+\-−$¥€£(（]*[0-9][0-9,.]*[%％)）]?",
                                                "" if c is None else str(c))]
                         or [0.0])
        except Exception:
            widest = 0.0
        too_tall = inner < max(2 * fs, widest) or any(
            (len("" if c is None else str(c)) / per_line + 1) * lead > 600
            for r in [header] + rows for c in r) or self._pdf_safe_mode
        if too_tall:
            # one line per row, cells separated by ' | ' (the same text as
            # the table, so the verified content still matches)
            out = [_paragraph(Paragraph, "<b>" + " | ".join(esc(h) for h in header) + "</b>", body_style)]
            for r in rows:
                out.append(_paragraph(Paragraph, " | ".join(esc(c) for c in r), body_style))
            return out
        cells = [[_paragraph(Paragraph, esc(c), body_style) for c in r] + [""] * (ncols - len(r))
                 for r in [header] + rows]
        t = Table(cells, colWidths=[col_w] * ncols, repeatRows=1)
        t.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BACKGROUND', (0, 0), (-1, 0), colors.beige),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        return [t]

    def _html_body(self, section_id: str, content: str, layout_plan) -> str:
        """A chapter's text as HTML. With numbered figures placed in this
        chapter, each paragraph is followed by the figures placed at it;
        otherwise the text is converted as it always was."""
        if layout_plan is None:
            return self._markdown_to_html(content)
        tail = layout_plan.tail.get(section_id, [])
        paragraphs = self._split_paragraphs(content)
        if not tail and not any(layout_plan.at(section_id, k) for k in range(len(paragraphs))):
            return self._markdown_to_html(content)
        parts = []
        for k, para in enumerate(paragraphs):
            parts.append(self._markdown_to_html(para))
            figs = layout_plan.at(section_id, k)
            if figs:
                parts.append(self._html_figures([("image", f) for f in figs]))
        if tail:
            parts.append(self._html_figures([("image", f) for f in tail]))
        return "".join(parts)

    @staticmethod
    def _html_image_tag(fig) -> str:
        """The figure's image as an <img> with the file embedded ('' when
        the file is not there)."""
        import base64
        import html as _html
        path = figure_layout.image_file(fig)
        if path is None:
            return ""
        ext = path.suffix.lstrip(".").lower() or "png"
        mime = {"jpg": "jpeg", "svg": "svg+xml"}.get(ext, ext)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return (f'<img src="data:image/{mime};base64,{data}" '
                f'alt="{_html.escape(fig.alt_text or fig.title or "")}">')

    def _html_appendix(self, entries) -> str:
        """The appendix section: every figure the body does not use, with
        its number, title, what it shows, the image, caption and source."""
        text = _html_linked
        parts = []
        for entry in entries:
            try:
                image = self._html_image_tag(entry["fig"])
            except Exception as e:
                print(f"[ReportGenerator] appendix image skipped in HTML: {e}")
                image = ""
            lines = list(entry["caption"]) + ([entry["source"]] if entry["source"] else [])
            caption = (f'<figcaption>{"<br>".join(text(c) for c in lines)}</figcaption>'
                       if lines else "")
            shows = f'<p class="figure-shows">{text(entry["shows"])}</p>' if entry["shows"] else ""
            parts.append(
                f'<figure class="report-figure" id="{entry["anchor"]}">'
                f'<div class="figure-title">{text(entry["heading"])}</div>'
                f'{shows}{image}{caption}</figure>')
            self._html_anchors[entry["number"]] = entry["anchor"]
            if image:
                self.figures_inserted += 1
        return ('<section id="figure-appendix"><h2>'
                + text(figure_layout.appendix_heading(self.language))
                + '</h2><div class="figures">' + "".join(parts) + "</div></section>")

    def _html_summary_extras(self, exec_summary) -> str:
        """Key numbers (a table) and the key figure for the executive
        summary; '' when the summary carries neither."""
        import html as _html
        rows, fig = self._summary_extras(exec_summary)
        lang = "ja" if self.language == "ja" else "en"
        out = ""
        if rows:
            head = "".join(f"<th>{_html.escape(c)}</th>"
                           for c in figure_layout.KEY_NUMBERS_COLUMNS[lang])
            body = ""
            for r in rows:
                source = _html.escape(r["source"])
                if r["url"]:
                    source = f'<a href="{_html.escape(r["url"], quote=True)}">{source}</a>'
                body += (f"<tr><td>{_html.escape(r['label'])}</td>"
                         f"<td>{_html.escape(r['value'])}</td><td>{source}</td></tr>")
            out += (f"<h3>{_html.escape(figure_layout.KEY_NUMBERS_HEADING[lang])}</h3>"
                    f'<table class="report-table key-numbers"><tr>{head}</tr>{body}</table>')
        if fig is not None:
            try:
                image = self._html_image_tag(fig)
            except Exception:
                image = ""
            if image:
                from .figure_table_generator import figure_caption_lines
                lines = figure_caption_lines(fig)
                caption = (f'<figcaption>{"<br>".join(_html_linked(c) for c in lines)}</figcaption>'
                           if lines else "")
                anchor = figure_layout.anchor_of(fig, self.figure_registry)
                # a copy of the figure: the anchor stays on the one in the body
                out += (f"<h3>{_html.escape(figure_layout.KEY_FIGURE_HEADING[lang])}</h3>"
                        f'<figure class="report-figure key-figure">'
                        f'<div class="figure-title"><a href="#{anchor}">'
                        f'{_html_linked(self._next_figure_heading(fig))}</a></div>'
                        f'{image}{caption}</figure>')
        return out

    def _html_figures(self, items) -> str:
        import base64
        import html as _html
        from .figure_table_generator import figure_caption_lines
        text = _html_linked
        parts = []
        for kind, obj in items:
            try:
                if kind == "image":
                    path = Path(obj.image_path) if obj.image_path else None
                    if path is None or not path.exists():
                        continue
                    ext = path.suffix.lstrip(".").lower() or "png"
                    mime = {"jpg": "jpeg", "svg": "svg+xml"}.get(ext, ext)
                    data = base64.b64encode(path.read_bytes()).decode("ascii")
                    # 図N　タイトル above the image, ONE caption block below
                    # it (caption, then 見るべき点)
                    lines = figure_caption_lines(obj)
                    caption = (f'<figcaption>{"<br>".join(text(c) for c in lines)}</figcaption>'
                               if lines else "")
                    # a numbered figure carries its anchor (図N links to it)
                    number = self._number_of(obj)
                    anchor = figure_layout.anchor_of(obj, self.figure_registry) if number else ""
                    if anchor:
                        self._html_anchors[number] = anchor
                    id_attr = f' id="{anchor}"' if anchor else ""
                    parts.append(
                        f'<figure class="report-figure"{id_attr}>'
                        f'<div class="figure-title">{text(self._next_figure_heading(obj))}</div>'
                        f'<img src="data:image/{mime};base64,{data}" '
                        f'alt="{_html.escape(obj.alt_text or obj.title or "")}">'
                        f'{caption}</figure>')
                    self.figures_inserted += 1
                elif obj.headers:
                    head = "".join(f"<th>{_html.escape('' if h is None else str(h))}</th>"
                                   for h in obj.headers)
                    body = "".join("<tr>" + "".join(
                        f"<td>{text(c)}</td>" for c in r)
                        + "</tr>" for r in obj.rows)
                    title = str(obj.title or "")
                    cap = title + (f" — {obj.caption}" if obj.caption and obj.caption != title else "")
                    parts.append(f"<table class=\"report-table\"><caption>{text(cap)}</caption>"
                                 f"<tr>{head}</tr>{body}</table>")
                    self.figures_inserted += 1
            except Exception as e:
                print(f"[ReportGenerator] figure skipped in HTML: {e}")
        return ('<div class="figures">' + "".join(parts) + "</div>") if parts else ""

    def _slugify(self, text: str) -> str:
        """Convert text to URL-friendly slug."""
        text = text.lower()
        text = re.sub(r'[^\w\s-]', '', text)
        text = re.sub(r'[\s_-]+', '-', text)
        return text.strip('-')

    def _build_url_to_reference_map(
        self,
        evidence_list: List,
    ) -> Dict[str, int]:
        """
        Build a mapping from source URL to final reference number.

        Args:
            evidence_list: List of evidence items in final order

        Returns:
            Dictionary mapping URL to reference number (1-indexed)
        """
        url_to_ref = {}
        for i, evidence in enumerate(evidence_list, 1):
            url_to_ref[evidence.url] = i
        return url_to_ref

    def _renumber_citations_in_section(
        self,
        content: str,
        section_sources: List[str],
        url_to_ref: Dict[str, int],
    ) -> str:
        """
        Renumber citations in section content to match final reference numbers.

        During synthesis, sources are numbered [SOURCE 1], [SOURCE 2], etc.
        based on the order they were passed to the synthesizer.
        This method converts those to match the final reference list order.

        Args:
            content: Section content with [SOURCE N] markers
            section_sources: List of URLs used for this section (in synthesis order)
            url_to_ref: Mapping from URL to final reference number

        Returns:
            Content with corrected reference numbers
        """
        if not content or not section_sources:
            return content

        # Find all [SOURCE N] patterns and replace with correct numbers
        def replace_citation(match):
            original_num = int(match.group(1))
            # Source numbers are 1-indexed
            source_index = original_num - 1

            if 0 <= source_index < len(section_sources):
                source_url = section_sources[source_index]
                if source_url in url_to_ref:
                    new_ref_num = url_to_ref[source_url]
                    return f"[{new_ref_num}]"

            # If we can't map, keep original but mark it
            return f"[?{original_num}]"

        # Replace [SOURCE N] and [SOURCE: N] patterns
        result = re.sub(r'\[SOURCE:?\s*(\d+)\]', replace_citation, content)
        return result

    def _renumber_all_citations(
        self,
        session: 'ResearchSession',
        evidence_list: List,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Renumber all citations in session contents to match final reference order.

        Args:
            session: Research session with section contents
            evidence_list: Final ordered list of evidence

        Returns:
            Updated section_contents with correct citation numbers
        """
        from copy import deepcopy

        url_to_ref = self._build_url_to_reference_map(evidence_list)
        updated_contents = deepcopy(session.section_contents)

        for section_id, section_data in updated_contents.items():
            if section_id.startswith("_"):
                continue

            content = section_data.get("content", "")
            section_sources = section_data.get("sources", [])

            if content and section_sources:
                updated_content = self._renumber_citations_in_section(
                    content, section_sources, url_to_ref
                )
                updated_contents[section_id]["content"] = updated_content

        return updated_contents

    def _process_citations(self, text: str) -> str:
        """Convert citation markers to markdown footnotes."""
        # Convert [N] to [^N] for markdown footnotes
        text = re.sub(r'\[(\d+)\]', r'[^\1]', text)
        # Handle legacy format [SOURCE: N]
        text = re.sub(r'\[SOURCE:\s*(\d+)\]', r'[^\1]', text)
        # Convert [ANALYSIS] to italic marker
        text = text.replace('[ANALYSIS]', '*[Analysis]*')
        return text

    def _strip_citations(self, text: str) -> str:
        """Normalize citation markers for DOCX output.

        Keeps reference numbers as [N] in the text so that they remain
        visible and correspond to the References section at the end.
        Only removes legacy/internal markers that are not user-facing.
        """
        # Keep [N] references — these match the References section numbering.
        # Normalize [SOURCE: N] to [N]
        text = re.sub(r'\[SOURCE:\s*(\d+)\]', r'[\1]', text)
        # Remove unmapped citations [?N]
        text = re.sub(r'\[\?\d+\]', '', text)
        # Convert [ANALYSIS] to visible marker
        text = text.replace('[ANALYSIS]', '(Analysis)')
        return text.strip()

    def _markdown_to_html(self, text: str) -> str:
        """Simple markdown to HTML conversion."""
        if not text:
            return ""

        # Process citations first
        text = self._process_citations(text)

        # Basic markdown conversion
        # Headers (already handled in structure)
        # Bold
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
        # Italic
        text = re.sub(r'\*(.+?)\*', r'<em>\1</em>', text)
        # Links: a URL may hold one level of parentheses ('…/ビール_(日本)'),
        # as the artifact check reads it; a script URL is not linked
        def link(m):
            href = m.group(2).strip()
            if re.match(r"(?i)(?:javascript|vbscript|data):", href):
                return m.group(1)
            return f'<a href="{href.replace(chr(34), "%22")}">{m.group(1)}</a>'
        text = re.sub(r'\[([^\]]+)\]\(((?:[^()]|\([^()]*\))+)\)', link, text)
        # Line breaks
        text = text.replace('\n\n', '</p><p>')
        text = text.replace('\n', '<br>')

        return f"<p>{text}</p>"

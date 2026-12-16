"""
Content Extractor - Extract and process information from search results.
"""

import contextvars
import json
import re
from contextlib import contextmanager
from .cache import SingleFlightCache, content_hash
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime

from ..utils.concurrency import ContextThreadPoolExecutor
from ..utils.helpers import (
    ResearchWarnings,
    extract_json_array_from_response,
    extract_json_from_response,
    split_prose_and_meta,
)

# Per-section writing target of the report scale (ContentExtractor.section_target)
_SECTION_TARGET: contextvars.ContextVar = contextvars.ContextVar(
    "section_target_chars", default=None)

# Delimiter between prose body and metadata JSON in synthesis responses
SECTION_META_DELIMITER = "===SECTION_META==="

# Style guide embedded in Japanese prose-generation prompts
JA_STYLE_GUIDE = """【文体ガイドライン】
- 常体（「だ・である」調）で統一し、調査報告書として自然で引き締まった日本語で書くこと。
- 翻訳調を避けること。例：「〜することができる」→「〜できる」、「〜が存在する」→「〜がある」、「〜という事実」→「〜こと」、「それは〜を意味する」→「つまり〜だ」。不要な受動態や「それ」「これら」の多用も避ける。
- 一文はおおむね60字以内を目安とし、長くなった文は分割する。文末表現（「〜である」「〜だ」「〜といえる」「〜がうかがえる」など）が同じ形で連続しないよう変化をつける。
- 「まず」「一方で」「さらに」「このため」「その結果」「もっとも」などの接続表現で論理の流れを示す。ただし機械的に多用しない。
- 箇条書きは、並列的な列挙が明らかに読みやすい場合に限って使い、基本は段落の文章として論じる。段落は3〜5文でまとめ、段落間のつながりを意識する。
- 主語と述語のねじれ、同じ語の近接した繰り返し、冗長な修飾（「非常に大きな重要性を持つ」→「きわめて重要だ」）に注意する。
- 数値・固有名詞・年号は出典の表記を正確に保持する。"""


@dataclass
class ExtractedContent:
    """Extracted and processed content from a source."""
    source_url: str
    source_title: str
    raw_content: str
    processed_content: str = ""
    key_points: List[str] = field(default_factory=list)
    quotes: List[Dict[str, str]] = field(default_factory=list)
    images: List[Dict[str, str]] = field(default_factory=list)
    relevance_score: float = 0.0
    importance_score: float = 0.0  # importance to the overall research purpose
    extraction_notes: str = ""
    extracted_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "source_url": self.source_url,
            "source_title": self.source_title,
            "raw_content": self.raw_content,
            "processed_content": self.processed_content,
            "key_points": self.key_points,
            "quotes": self.quotes,
            "images": self.images,
            "relevance_score": self.relevance_score,
            "importance_score": self.importance_score,
            "extraction_notes": self.extraction_notes,
            "extracted_at": self.extracted_at,
            "metadata": self.metadata,
        }


class ContentExtractor:
    """Extract and process content from search results using LLM."""

    # Chunked extraction settings
    CHUNK_SIZE = 6000          # Characters per chunk for LLM processing
    CHUNK_OVERLAP = 500        # Overlap between chunks to preserve context
    MIN_CHUNK_RATIO = 0.2      # Runt chunks smaller than this ratio merge into previous
    MAX_CHUNKS = 8             # Cap chunks per page so one huge page can't
                               # explode into dozens of sequential LLM calls
    CHUNK_WORKERS = 4          # Parallel workers for multi-chunk extraction

    def __init__(
        self,
        llm_client,
        language: str = "ja",
        evaluation_llm_client=None,
        target_chars_per_section: Optional[int] = None,
        max_parallel_workers: Optional[int] = None,
        extraction_max_tokens: Optional[int] = None,
        max_chunks: Optional[int] = None,
    ):
        """
        Initialize ContentExtractor.

        Args:
            llm_client: LLM API client for prose generation (synthesis)
            language: Target language for processing
            evaluation_llm_client: Optional separate LLM client for
                evaluation-type calls (content extraction, source quality,
                image relevance); defaults to llm_client
            target_chars_per_section: Target characters per section (for dynamic output sizing)
            extraction_max_tokens: max_tokens of each chunk extraction call
                (None = the client's default)
            max_chunks: Most chunks one page is extracted from (None =
                MAX_CHUNKS); _select_chunks keeps the most relevant ones
        """
        self.llm = llm_client
        self.eval_llm = evaluation_llm_client or llm_client
        self.language = language
        self.target_chars_per_section = target_chars_per_section
        # upper bound per section from the user's hard ceiling (None = no
        # bound). Caps the size; unlike the target it never asks for more.
        self.max_chars_per_section: Optional[int] = None
        # app-wide parallelism ceiling (parallel_max_workers); the stage
        # cap CHUNK_WORKERS still applies on top
        self.max_parallel_workers = max_parallel_workers
        self.max_selected_chars = None
        # output cap of a chunk extraction call (None = client default)
        self.extraction_max_tokens = extraction_max_tokens
        if max_chunks is not None:
            # instance override (1..8). 0 or less would switch the cap off
            # (every chunk of a long page): refuse it here too
            if isinstance(max_chunks, bool) or int(max_chunks) < 1:
                raise ValueError(f"max_chunks must be a positive integer (got {max_chunks!r})")
            self.MAX_CHUNKS = int(max_chunks)
        self.extraction_cache = SingleFlightCache()
        self.timings = None

    def _check_cancel(self):
        check = getattr(self, 'cancel_check', None)
        if check is not None:
            check()

    def cache_shape(self, raw_content: str):
        """(max_chunks, window) as far as they change THIS page's extraction
        compared with the defaults (8 chunks of CHUNK_SIZE): None where the
        setting cannot bind — a page with fewer chunks than the cap is
        extracted the same under any cap, so its cached result stays valid
        when the cap changes. Mirrors _select_chunks."""
        import math
        size = len(raw_content or "")
        budget = int(self.max_selected_chars) if self.max_selected_chars else None
        cap = self.MAX_CHUNKS or max(1, math.ceil(size / self.CHUNK_SIZE))
        window = self.CHUNK_SIZE
        if budget:
            cap = min(cap, max(1, math.ceil(budget / self.CHUNK_SIZE)))
            window = min(window, max(1, budget // cap))
        if window != self.CHUNK_SIZE:
            return cap, window                    # another chunking altogether
        step = max(1, window - min(self.CHUNK_OVERLAP, window // 4))
        n_chunks = max(1, math.ceil(size / step))
        return (cap if n_chunks > cap else None), None

    def _select_chunks(self, raw_content, section_context, research_query):
        """Rank bounded windows across the entire source; keep exact offsets."""
        import math
        # Bound each candidate BEFORE scoring: clipping a high-ranked 6k
        # window to a 1k budget afterwards can remove the matching passage.
        budget = int(self.max_selected_chars) if self.max_selected_chars else None
        cap = self.MAX_CHUNKS or max(1, math.ceil(len(raw_content) / self.CHUNK_SIZE))
        window = self.CHUNK_SIZE
        if budget:
            cap = min(cap, max(1, math.ceil(budget / self.CHUNK_SIZE)))
            window = min(window, max(1, budget // cap))
        overlap = min(self.CHUNK_OVERLAP, window // 4)
        step = max(1, window - overlap)
        starts = list(range(0, len(raw_content), step)) or [0]
        chunks = [raw_content[start:start + window] for start in starts]
        query = f"{section_context} {research_query}".lower()
        terms = set(re.findall(r'[a-z0-9][a-z0-9_-]{2,}', query))
        for word in re.findall(r'[\u3040-\u30ff\u3400-\u9fff]+', query):
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
        scores = [sum(min(chunk.lower().count(term), 3) for term in terms)
                  for chunk in chunks]
        if len(chunks) > cap:
            chosen = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:cap]
            if not any(scores):
                chosen = ([round(i * (len(chunks) - 1) / (cap - 1)) for i in range(cap)]
                          if cap > 1 else [0])
            indices = sorted(chosen)
        else:
            indices = list(range(len(chunks)))
        spans = []
        for i in indices:
            start = starts[i]
            text = chunks[i]
            if not text:
                continue
            spans.append({'start_offset': start, 'end_offset': start + len(text),
                          'chunk_index': i, 'text': text})
        return spans or [{'start_offset': 0, 'end_offset': 0, 'chunk_index': 0, 'text': ''}]

    def _split_into_chunks(self, text: str) -> List[str]:
        """Split text into overlapping chunks, merging runt tails."""
        if len(text) <= self.CHUNK_SIZE:
            return [text]

        chunks = []
        pos = 0
        while pos < len(text):
            end = pos + self.CHUNK_SIZE
            chunk = text[pos:end]
            chunks.append(chunk)
            pos = end - self.CHUNK_OVERLAP

        # Merge runt last chunk into previous
        if len(chunks) > 1 and len(chunks[-1]) < self.CHUNK_SIZE * self.MIN_CHUNK_RATIO:
            chunks[-2] += chunks[-1][self.CHUNK_OVERLAP:]  # append non-overlapping part
            chunks.pop()

        return chunks

    def _extract_single_chunk(
        self,
        chunk_text: str,
        source_url: str,
        source_title: str,
        section_context: str,
        research_query: str,
        lang_instruction: str,
        chunk_label: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Extract relevant information from a single chunk of content."""
        from ..utils.concurrency import track_activity
        with track_activity("extract"):
            return self._extract_single_chunk_impl(
                chunk_text, source_url, source_title, section_context,
                research_query, lang_instruction, chunk_label)

    def _extract_single_chunk_impl(
        self,
        chunk_text: str,
        source_url: str,
        source_title: str,
        section_context: str,
        research_query: str,
        lang_instruction: str,
        chunk_label: str = "",
    ) -> Optional[Dict[str, Any]]:
        prompt = f"""Source URL: {source_url}
Source Title: {source_title}
{chunk_label}
Research Context:
- Query: {research_query}
- Section: {section_context}

Source Content:
{chunk_text}

{lang_instruction}

Analyze this content and extract relevant information. Return as JSON:
{{
    "processed_content": "Summarized relevant content (500-1000 words)",
    "key_points": ["key point 1", "key point 2", ...],
    "quotes": [
        {{"text": "exact quote from source", "context": "why this quote is relevant"}}
    ],
    "relevance_score": 0.0-1.0,
    "extraction_notes": "Notes about the quality/limitations of this source"
}}

Focus on information directly relevant to the research query and section.
Include exact quotes that could be cited in the report.
Rate relevance from 0 (not relevant) to 1 (highly relevant)."""

        try:
            self._check_cancel()
            # max_tokens only when set: otherwise the call is unchanged and
            # the client's default applies. A reply cut at the cap leaves
            # incomplete JSON, which fails to parse -> the chunk fails
            if self.extraction_max_tokens:
                response = self.eval_llm.generate(prompt, max_tokens=self.extraction_max_tokens)
            else:
                response = self.eval_llm.generate(prompt)
            data = extract_json_from_response(response.content)
            if data is not None:
                return data
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
        if self.extraction_max_tokens:
            # most likely cut at the cap (incomplete JSON): once more
            # without it, so a too-small cap costs one extra call for this
            # chunk instead of losing it (and the result can be cached)
            try:
                self._check_cancel()
                data = extract_json_from_response(self.eval_llm.generate(prompt).content)
                if data is not None:
                    return data
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        return None

    @staticmethod
    def _jaccard_bigram(a: str, b: str) -> float:
        """Character-bigram Jaccard similarity (works for CJK text without spaces)."""
        if len(a) < 2 or len(b) < 2:
            return 1.0 if a == b else 0.0
        sa = {a[i:i+2] for i in range(len(a) - 1)}
        sb = {b[i:i+2] for i in range(len(b) - 1)}
        inter = sa & sb
        union = sa | sb
        return len(inter) / len(union) if union else 0.0

    def _merge_chunk_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge extraction results from multiple chunks with deduplication."""
        all_content = []
        all_key_points = []
        all_quotes = []
        relevance_scores = []
        all_notes = []

        for r in results:
            pc = r.get("processed_content", "")
            if pc and len(pc.strip()) >= 10:
                all_content.append(pc.strip())

            for kp in r.get("key_points", []):
                # Deduplicate by bigram similarity
                if not any(self._jaccard_bigram(kp, existing) > 0.6 for existing in all_key_points):
                    all_key_points.append(kp)

            for q in r.get("quotes", []):
                q_text = q.get("text", "")
                if q_text and not any(
                    self._jaccard_bigram(q_text, eq.get("text", "")) > 0.6
                    for eq in all_quotes
                ):
                    all_quotes.append(q)

            try:
                relevance_scores.append(float(r.get("relevance_score", 0.5)))
            except (TypeError, ValueError):
                relevance_scores.append(0.5)

            notes = r.get("extraction_notes", "")
            if notes:
                all_notes.append(notes)

        return {
            "processed_content": "\n\n".join(all_content),
            "key_points": all_key_points,
            "quotes": all_quotes,
            "relevance_score": max(relevance_scores) if relevance_scores else 0.5,
            "extraction_notes": " | ".join(all_notes) if all_notes else "",
        }

    def extract_relevant_content(
        self, raw_content: str, source_url: str, source_title: str,
        section_context: str, research_query: str,
    ) -> ExtractedContent:
        self._check_cancel()
        key = (content_hash(raw_content), source_url, source_title, section_context,
               research_query, self.language, id(self.eval_llm),
               str(getattr(self.eval_llm, 'model', '')), 'extraction-v2-full-span',
               self.CHUNK_SIZE, self.CHUNK_OVERLAP, self.MAX_CHUNKS, self.max_selected_chars,
               self.extraction_max_tokens)
        def extract():
            operation = self._extract_relevant_content_uncached
            args = (raw_content, source_url, source_title, section_context, research_query)
            return (self.timings.call('extract', operation, *args) if self.timings is not None
                    else operation(*args))
        return self.extraction_cache.get_or_compute(
            key, extract,
            cacheable=lambda value: (value.metadata.get('extraction_complete', True)
                                     and 'failed' not in str(value.extraction_notes).lower()),
        )

    def _extract_relevant_content_uncached(
        self,
        raw_content: str,
        source_url: str,
        source_title: str,
        section_context: str,
        research_query: str,
    ) -> ExtractedContent:
        """
        Extract relevant content from raw source material.

        For short content (<= CHUNK_SIZE), processes in a single LLM call.
        For longer content, splits into overlapping chunks, extracts from each,
        and merges results with bigram-Jaccard deduplication.

        Args:
            raw_content: Raw text content from the source
            source_url: URL of the source
            source_title: Title of the source
            section_context: The section this content is for
            research_query: The original research query

        Returns:
            ExtractedContent with processed information
        """
        lang_instruction = (
            "Respond in Japanese." if self.language == "ja"
            else f"Respond in {self.language}."
        )

        spans = self._select_chunks(raw_content, section_context, research_query)
        chunks = [span['text'] for span in spans]
        selected_spans = [{k: v for k, v in span.items() if k != 'text'} for span in spans]
        source_metadata = {'source_spans': [], 'failed_spans': list(selected_spans),
                           'extraction_complete': False,
                           'source_hash': content_hash(raw_content),
                           'source_characters': len(raw_content)}

        def usable(data):
            return isinstance(data, dict) and bool(
                (isinstance(data.get('processed_content'), str) and data['processed_content'].strip())
                or data.get('key_points') or data.get('quotes'))

        if len(chunks) == 1:
            # Single chunk – direct extraction (same as before but without truncation loss)
            data = self._extract_single_chunk(
                chunks[0], source_url, source_title,
                section_context, research_query, lang_instruction,
            )
            if usable(data):
                source_metadata.update(source_spans=selected_spans, failed_spans=[], extraction_complete=True)
                processed = data.get("processed_content", "")
                if not processed or len(processed.strip()) < 10:
                    processed = raw_content[:2000]
                return ExtractedContent(
                    source_url=source_url,
                    source_title=source_title,
                    raw_content=raw_content,
                    processed_content=processed,
                    key_points=data.get("key_points", []),
                    quotes=data.get("quotes", []),
                    relevance_score=float(data.get("relevance_score", 0.5)),
                    extraction_notes=data.get("extraction_notes", ""),
                    metadata=source_metadata,
                )
        else:
            # Multi-chunk extraction. Chunks are independent, so extract them
            # concurrently instead of one blocking LLM call after another.
            print(f"[ContentExtractor] Chunked extraction: {len(chunks)} chunks "
                  f"for '{source_title[:40]}' ({len(raw_content):,} chars)")

            def _work(item):
                self._check_cancel()
                i, chunk = item
                label = f"(Chunk {i + 1}/{len(chunks)})"
                return self._extract_single_chunk(
                    chunk, source_url, source_title,
                    section_context, research_query, lang_instruction,
                    chunk_label=label,
                )

            from ..utils.concurrency import effective_workers
            workers = effective_workers(self.max_parallel_workers,
                                        self.CHUNK_WORKERS, len(chunks))
            if workers > 1:
                import concurrent.futures
                with ContextThreadPoolExecutor(max_workers=workers) as ex:
                    # map preserves input order, so merged output is deterministic
                    results = list(ex.map(_work, list(enumerate(chunks))))
            else:
                results = [_work(item) for item in enumerate(chunks)]
            chunk_results = [r for r in results if usable(r)]
            source_metadata['source_spans'] = [span for span, result in zip(selected_spans, results) if usable(result)]
            source_metadata['failed_spans'] = [span for span, result in zip(selected_spans, results) if not usable(result)]
            source_metadata['extraction_complete'] = not source_metadata['failed_spans']

            if chunk_results:
                merged = self._merge_chunk_results(chunk_results)
                if source_metadata['failed_spans']:
                    note = f"Partial extraction: {len(source_metadata['failed_spans'])}/{len(spans)} chunks failed"
                    merged['extraction_notes'] = (str(merged.get('extraction_notes') or '') + ' | ' + note).strip(' |')
                    ResearchWarnings.get_instance().add(
                        ResearchWarnings.MEDIUM, 'ContentExtractor',
                        f"{note} for '{source_title[:60]}'; failed spans remain available for retry.")
                processed = merged.get("processed_content", "")
                if not processed or len(processed.strip()) < 10:
                    processed = raw_content[:2000]
                return ExtractedContent(
                    source_url=source_url,
                    source_title=source_title,
                    raw_content=raw_content,
                    processed_content=processed,
                    key_points=merged.get("key_points", []),
                    quotes=merged.get("quotes", []),
                    relevance_score=float(merged.get("relevance_score", 0.5)),
                    extraction_notes=merged.get("extraction_notes", ""),
                    metadata=source_metadata,
                )

        # Fallback: all chunks failed
        ResearchWarnings.get_instance().add(
            ResearchWarnings.CRITICAL,
            "ContentExtractor",
            f"All chunk extractions failed for '{source_title[:60]}' ({source_url[:80]}). "
            f"Using raw text.",
        )
        return ExtractedContent(
            source_url=source_url,
            source_title=source_title,
            raw_content=raw_content,
            processed_content=raw_content[:2000],
            relevance_score=0.5,
            extraction_notes="LLM extraction failed for all chunks, returning raw content",
            metadata=source_metadata,
        )

    def synthesize_section_content(
        self,
        section_title: str,
        section_description: str,
        extracted_contents: List[ExtractedContent],
        requirements: str = "",
        figure_brief: str = "",
    ) -> Dict[str, Any]:
        """
        Synthesize multiple extracted contents into section content.

        Args:
            section_title: Title of the section
            section_description: Description of what the section should cover
            extracted_contents: List of extracted content from sources
            requirements: Original research requirements
            figure_brief: The figures chosen for this section before it is
                written (number, title, what each shows, its values). Empty
                = the prompt is exactly the one without figures.

        Returns:
            Dictionary with synthesized content and metadata
        """
        # Prepare source summaries (importance = relevance to the overall
        # research purpose, scored against the research goal upstream)
        source_summaries = []
        for i, ec in enumerate(extracted_contents, 1):
            importance = ec.importance_score or ec.relevance_score
            summary = f"""
[SOURCE {i}] {ec.source_title}
URL: {ec.source_url}
Relevance: {ec.relevance_score:.2f}
Importance: {importance:.2f}

Content:
{ec.processed_content[:2000]}

Key Points:
{chr(10).join('- ' + kp for kp in ec.key_points[:5])}
"""
            source_summaries.append(summary)

        sources_text = "\n---\n".join(source_summaries)
        length_rule = self._length_rule()
        if length_rule:
            length_rule = ("7. " if self.language == "ja" else "6. ") + length_rule + "\n"
        figure_block = self._figure_block(figure_brief)

        if self.language == "ja":
            # Japanese: write prose directly (no JSON wrapping), metadata after a delimiter
            prompt = f"""あなたは調査レポートの執筆者です。以下の情報源をもとに、レポートの1セクションの本文を執筆してください。

【セクション】{section_title}
【セクションの説明】{section_description}
【調査要件】{requirements if requirements else "包括的な分析"}

【情報源】
{sources_text}
{figure_block}
{JA_STYLE_GUIDE}

【執筆ルール】
1. 情報源に基づく事実には、文末に [SOURCE N] の形式で出典番号を付けること。この表記は一字一句変えない（翻訳・省略・変形しない）。
2. あなた自身の分析・解釈は、「〜と考えられる」「〜と推察される」「〜可能性がある」などの表現で、事実の記述と自然に区別すること。
3. 情報源にない主張はしない。情報源の間で内容が食い違う場合は、その旨を本文中で明記する。
4. 各情報源の Importance（調査目的への重要度）を考慮し、重要度の高い情報源を中心に本文を構成すること。重要度の低い情報源は補足として簡潔に扱うか、内容が薄ければ使わなくてよい。
5. 見出しや箇条書きの多用は避け、本文（マークダウンの段落）として書く。セクションタイトルは出力しない。
6. JSONやコードブロックで囲まず、本文をそのまま書き始めること。
{length_rule}
本文を書き終えたら、最後に次の区切り記号とメタ情報を必ず出力すること:

{SECTION_META_DELIMITER}
{{"summary": "このセクションの要約（2〜3文）", "analysis_points": ["主要な分析ポイント"], "information_gaps": ["さらに調査が必要な点"], "confidence_level": "high/medium/low"}}"""
        else:
            prompt = f"""Section: {section_title}
Description: {section_description}

Research Requirements: {requirements if requirements else "Comprehensive analysis"}

Available Sources:
{sources_text}
{figure_block}
Write in {self.language}.

Synthesize the information from these sources into well-written section content using continuous prose paragraphs. Avoid bullet points except for comparisons, specifications, or steps where enumeration is inherently appropriate.

IMPORTANT:
1. Clearly distinguish between:
   - Factual information from sources (cite as [SOURCE N])
   - Your own analysis or interpretation (phrase naturally as your assessment)
2. Do not make claims that aren't supported by the sources
3. Note any conflicting information between sources
4. Build the body around high-Importance sources (importance to the research
   purpose); treat low-importance sources as brief supplements or omit them
5. Write flowing paragraphs (markdown), not JSON. Do not output the section title.
{length_rule}
After the body, output this delimiter followed by metadata:

{SECTION_META_DELIMITER}
{{"summary": "Brief summary of key findings", "analysis_points": ["Your analytical insights"], "information_gaps": ["Areas needing more research"], "confidence_level": "high/medium/low"}}"""

        self._check_cancel()
        response = self.llm.generate(prompt)

        # Prepare fallback content in case parsing fails or content is empty
        fallback_content = "\n\n".join(
            ec.processed_content for ec in extracted_contents if ec.processed_content
        )

        try:
            body, meta = split_prose_and_meta(response.content, SECTION_META_DELIMITER)

            if not body or len(body.strip()) < 10:
                body = fallback_content
                if not meta.get("summary"):
                    meta["summary"] = "Content compiled from multiple sources"

            return {
                "content": body,
                "summary": meta.get("summary", ""),
                "source_references": meta.get(
                    "source_references",
                    list(range(1, len(extracted_contents) + 1)),
                ),
                "analysis_points": meta.get("analysis_points", []),
                "information_gaps": meta.get("information_gaps", []),
                "confidence_level": meta.get("confidence_level", "medium"),
            }
        except Exception as _parse_err:
            ResearchWarnings.get_instance().add(
                ResearchWarnings.CRITICAL,
                "ContentExtractor",
                f"Section synthesis parse failed for '{section_title}'. "
                f"Using concatenated raw content (confidence=low). "
                f"Analysis points and structured source references lost. "
                f"Error: {_parse_err}",
            )

        # Fallback
        return {
            "content": fallback_content,
            "summary": "Content synthesized from multiple sources",
            "source_references": list(range(1, len(extracted_contents) + 1)),
            "analysis_points": [],
            "information_gaps": ["Synthesis failed, review needed"],
            "confidence_level": "low",
        }

    def synthesize_section_content_enhanced(
        self,
        section_title: str,
        section_description: str,
        extracted_contents: List[ExtractedContent],
        requirements: str = "",
        figure_brief: str = "",
    ) -> Dict[str, Any]:
        """
        Enhanced multi-pass content synthesis for better report quality.

        This method generates content in three phases:
        1. Generate detailed outline with key points
        2. Generate detailed content for each point
        3. Integrate all content into cohesive section

        Args:
            section_title: Title of the section
            section_description: Description of what the section should cover
            extracted_contents: List of extracted content from sources
            requirements: Original research requirements
            figure_brief: The section's figures (see
                synthesize_section_content); given to the integration
                pass, which writes the final body

        Returns:
            Dictionary with synthesized content and metadata
        """
        lang_instruction = (
            "Write in Japanese." if self.language == "ja"
            else f"Write in {self.language}."
        )

        # Prepare source summaries
        source_summaries = []
        for i, ec in enumerate(extracted_contents, 1):
            importance = ec.importance_score or ec.relevance_score
            summary = f"""[SOURCE {i}] {ec.source_title}
URL: {ec.source_url}
Importance: {importance:.2f}
Content: {ec.processed_content[:1500]}
Key Points: {', '.join(ec.key_points[:3]) if ec.key_points else 'N/A'}
"""
            source_summaries.append(summary)

        sources_text = "\n---\n".join(source_summaries)

        # Phase 1: Generate detailed outline
        print(f"[DEBUG] Phase 1: Generating outline for {section_title}")
        outline = self._generate_section_outline(
            section_title, section_description, sources_text, requirements, lang_instruction
        )

        if not outline:
            print(f"[WARNING] Outline generation failed, falling back to basic synthesis")
            if figure_brief:
                return self.synthesize_section_content(
                    section_title, section_description, extracted_contents, requirements,
                    figure_brief=figure_brief,
                )
            return self.synthesize_section_content(
                section_title, section_description, extracted_contents, requirements
            )

        # Phase 2: Generate detailed content for each outline point
        # Calculate dynamic per-point character target
        num_points = len(outline) if outline else 1
        target_per_point = self._calc_target_per_point(num_points)
        print(f"[DEBUG] Phase 2: Generating content for {num_points} outline points "
              f"(target {target_per_point} chars/point)")

        def generate_point(item):
            self._check_cancel()
            i, point = item
            print(f"[DEBUG] Generating content for point {i+1}: {point.get('title', '')[:30]}...")
            point_content = self._generate_point_content(
                section_title, point, sources_text, lang_instruction,
                target_chars=target_per_point,
            )
            return {
                "title": point.get("title", f"Point {i+1}"),
                "content": point_content
            }

        from ..utils.concurrency import effective_workers
        workers = effective_workers(self.max_parallel_workers, 4, len(outline))
        if workers > 1:
            from ..utils.concurrency import ContextThreadPoolExecutor as ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as executor:
                detailed_sections = list(executor.map(generate_point, enumerate(outline)))
        else:
            detailed_sections = [generate_point(item) for item in enumerate(outline)]

        # Phase 3: Integrate all content
        print(f"[DEBUG] Phase 3: Integrating {len(detailed_sections)} sections")
        integrate_kw = {"figure_brief": figure_brief} if figure_brief else {}
        final_content, section_summary = self._integrate_content(
            section_title, section_description, detailed_sections, lang_instruction,
            include_summary=True, **integrate_kw,
        )

        # Collect source references
        source_refs = list(range(1, len(extracted_contents) + 1))

        # Real information gaps: outline points whose content generation
        # produced nothing substantial are unanswered by the evidence.
        # (This used to be a hardcoded empty list, so gap-fill and the
        # finalization loop never saw what was actually missing.)
        information_gaps = [
            s["title"] for s in detailed_sections
            if not s.get("content")
            or len(s["content"].strip()) < 100
            or "could not be generated" in s["content"]
            or "生成できませんでした" in s["content"]
        ]

        return {
            "content": final_content,
            "summary": section_summary,
            "source_references": source_refs,
            "analysis_points": [s["title"] for s in detailed_sections],
            "information_gaps": information_gaps,
            "confidence_level": "medium" if len(extracted_contents) >= 2 else "low",
            "outline": outline,
        }

    def _generate_section_outline(
        self,
        section_title: str,
        section_description: str,
        sources_text: str,
        requirements: str,
        lang_instruction: str,
    ) -> List[Dict[str, str]]:
        """Generate a detailed outline for the section."""
        p_lo, p_hi = self._outline_points_range()
        if self.language == "ja":
            prompt = f"""【セクション】{section_title}
【セクションの説明】{section_description}
【調査要件】{requirements if requirements else "包括的な分析"}

【情報源】
{sources_text[:6000]}

情報源に基づいて、このセクションの詳細なアウトラインを作成してください。
トピックを網羅する{p_lo}〜{p_hi}個の論点で構成すること。論点の並びは、読み手が自然に理解できる論理的な流れ（概要→詳細→分析など）にすること。

JSONで回答:
{{
    "outline": [
        {{"title": "論点のタイトル", "description": "この論点で扱う内容", "key_facts": ["含めるべき事実1", "事実2"]}}
    ]
}}

JSONのみを出力:"""
        else:
            prompt = f"""Section: {section_title}
Description: {section_description}
Requirements: {requirements if requirements else "Comprehensive analysis"}

Available Sources:
{sources_text[:6000]}

{lang_instruction}

Based on the available sources, create a detailed outline for this section.
The outline should have {p_lo}-{p_hi} key points that comprehensively cover the topic.

Return as JSON:
{{
    "outline": [
        {{"title": "Point title", "description": "What this point should cover", "key_facts": ["fact1", "fact2"]}}
    ]
}}

Output JSON only:"""

        try:
            self._check_cancel()
            response = self.llm.generate(prompt)
            content = response.content
            outline = []
            try:
                data = extract_json_from_response(content)
                outline = data.get("outline", [])
            except (json.JSONDecodeError, ValueError):
                pass
            if not outline:
                # Tolerate legacy bare-array responses
                try:
                    outline = extract_json_array_from_response(content)
                except (json.JSONDecodeError, ValueError):
                    pass
            if outline and len(outline) > 0:
                # the point count drives the length: never more than asked
                return outline[:p_hi]
            print("[WARNING] Outline parsing produced no outline entries")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[WARNING] Outline parsing failed: {e}")

        # Fallback: create basic outline
        return [
            {"title": "Overview", "description": f"Overview of {section_title}", "key_facts": []},
            {"title": "Key Findings", "description": "Main findings from research", "key_facts": []},
            {"title": "Analysis", "description": "Analysis and interpretation", "key_facts": []},
        ]

    # Default per-point target when no page target is specified
    DEFAULT_SECTION_CHARS = 3000

    def _calc_target_per_point(self, num_points: int) -> int:
        """Calculate target characters per outline point.

        Uses target_chars_per_section when available, otherwise falls back
        to DEFAULT_SECTION_CHARS.  Result is clamped to [500, 3000].
        """
        section_target = self._section_size()
        raw = section_target // max(num_points, 1)
        # an explicit budget is honoured: the old 500-char floor turned a
        # 4,000-char report into 4-6 x 500 chars PER SECTION
        floor = self.MIN_POINT_CHARS if self._is_sized() else 500
        return max(floor, min(3000, raw))

    # smallest per-point request under an explicit budget
    MIN_POINT_CHARS = 120

    # heading of the figure block of a writer prompt (figure first)
    FIGURE_BLOCK_HEADING_JA = "【この章の図】"
    FIGURE_BLOCK_HEADING_EN = "Figures of this section:"
    # shortest paragraph that counts as the explanation of a figure
    FIGURE_PARAGRAPH_MIN_CHARS = 150

    def _figure_block(self, figure_brief: str, integrating: bool = False) -> str:
        """The part of a writer prompt about the section's figures: the
        brief (which figures, what each shows, its values) and the rule.
        Empty brief = "" (the prompt is unchanged). ``integrating``: the
        integration pass, whose other rules forbid adding anything."""
        brief = (figure_brief or "").strip()
        if not brief:
            return ""
        n = self.FIGURE_PARAGRAPH_MIN_CHARS
        if self.language == "ja":
            heading = self.FIGURE_BLOCK_HEADING_JA
            lines = [
                f"- 上に挙げた図それぞれについて、図番号（図N）を名指しして、その図が示す内容を説明する段落を1つ書く（1段落{n}字以上）。",
                "- その段落で使う数値は、その図について挙げた値だけにする。挙げていない値を作らない。",
                "- 上に挙げていない図には言及しない（新しい図番号を作らない）。",
            ]
            if integrating:
                lines.append("- 図の段落は、挙げた値を使って書き加えてよい（下の統合ルール4の例外）。")
            rule = "【図のルール】\n" + "\n".join(lines)
        else:
            heading = self.FIGURE_BLOCK_HEADING_EN
            lines = [
                f"- For every figure listed above, write one paragraph of at least {n} characters "
                "that names the figure by its number (図N) and explains what it shows.",
                "- In that paragraph use only the values listed for that figure. Do not invent values.",
                "- Do not mention any figure that is not listed above (no new figure numbers).",
            ]
            if integrating:
                lines.append("- The figure paragraphs may be added from the listed values "
                             "(an exception to requirement 4 below).")
            rule = "Figure rules:\n" + "\n".join(lines)
        if heading not in brief:
            brief = f"{heading}\n{brief}"
        return f"\n{brief}\n\n{rule}\n"

    @contextmanager
    def section_target(self, chars: Optional[int]):
        """Write the section(s) synthesized inside to ``chars`` instead of
        the extractor-wide target (report scale: every section has its own
        target). Context-local, so concurrent sections do not share it."""
        token = _SECTION_TARGET.set(int(chars) if chars else None)
        try:
            yield
        finally:
            _SECTION_TARGET.reset(token)

    def _target(self) -> Optional[int]:
        """The section target in force: the context's own, else the
        extractor-wide one."""
        return _SECTION_TARGET.get() or self.target_chars_per_section

    def _section_cap(self) -> Optional[int]:
        cap = getattr(self, "max_chars_per_section", None)
        return int(cap) if cap else None

    def _section_size(self) -> int:
        """The size a section is drafted to: the target, else the default,
        never above the ceiling's share (a ceiling only ever shrinks)."""
        size = self._target() or self.DEFAULT_SECTION_CHARS
        cap = self._section_cap()
        return min(size, cap) if cap else size

    def _is_sized(self) -> bool:
        """True when a target or a binding ceiling sets the section size."""
        cap = self._section_cap()
        return bool(self._target()
                    or (cap and cap < self.DEFAULT_SECTION_CHARS))

    def _outline_points_range(self) -> tuple:
        """How many outline points a section is drafted from.

        4-6 points by default; a small per-section budget gets fewer
        points so each still has room for substance."""
        if not self._is_sized():
            return (4, 6)
        per_section = self._section_size()
        if per_section < 900:
            return (2, 3)
        if per_section < 1800:
            return (3, 4)
        return (4, 6)

    def _length_rule(self, per_section: Optional[int] = None) -> str:
        """A prompt line stating the section's size (empty when free).

        A target gives 「約N字（lo〜hi字）」 (hi never above the ceiling's
        share); a ceiling alone gives 「N字以内」 — an upper bound, so the
        writer is never asked to fill a ceiling."""
        target = per_section or self._target()
        cap = self._section_cap()
        if target:
            target = min(target, cap) if cap else target
            lo, hi = int(target * 0.8), int(target * 1.2)
            if cap:
                hi = max(target, min(hi, cap))
            if self.language == "ja":
                return (f"本文の長さは約{target:,}字（{lo:,}〜{hi:,}字）に収めること。"
                        f"この長さを超えないよう、重要度の低い内容は省く。")
            return (f"Keep the body to about {target:,} characters "
                    f"({lo:,}-{hi:,}); omit low-importance detail rather than exceed it.")
        if cap:
            if self.language == "ja":
                return (f"本文は{cap:,}字以内に収めること（上限であり、埋める必要はない）。"
                        f"超えそうな場合は重要度の低い内容を省く。")
            return (f"Keep the body within {cap:,} characters (a ceiling, not a size "
                    f"to fill); omit low-importance detail rather than exceed it.")
        return ""

    def _generate_point_content(
        self,
        section_title: str,
        point: Dict[str, Any],
        sources_text: str,
        lang_instruction: str,
        target_chars: int = 600,
    ) -> str:
        """Generate detailed content for a single outline point."""
        # Build a natural range string: target ± 20%
        char_lo = int(target_chars * 0.8)
        char_hi = int(target_chars * 1.2)

        if self.language == "ja":
            prompt = f"""【セクション】{section_title}
【執筆する論点】{point.get('title', '')}
【論点の説明】{point.get('description', '')}
【含めるべき事実】{', '.join(point.get('key_facts', []))}

【情報源】
{sources_text[:5000]}

この論点について、{char_lo}〜{char_hi}字程度の本文を執筆してください。

【執筆ルール】
1. 常体（である調）で、翻訳調を避けた自然な日本語の段落として書く。文末表現が単調に繰り返されないよう変化をつける。
2. 情報源に基づく事実には [SOURCE N] の形式で出典番号を付ける（この表記は一字一句変えない）。
3. 具体的で情報量のある記述にする。情報源にない主張はしない。
4. 見出し・タイトル・箇条書きは付けず、本文の段落のみを書く。

本文のみを出力（JSON不要）:"""
        else:
            prompt = f"""Section: {section_title}
Point to elaborate: {point.get('title', '')}
Point description: {point.get('description', '')}
Key facts to include: {', '.join(point.get('key_facts', []))}

Available Sources:
{sources_text[:5000]}

{lang_instruction}

Write detailed content ({char_lo}-{char_hi} characters) for this specific point.

IMPORTANT:
1. Use factual information from the sources
2. Cite sources as [SOURCE N] where appropriate
3. Be specific and informative
4. Do not include a title or heading, just the content paragraph(s)
5. Write in prose paragraphs, not bullet points

Write the content directly (no JSON):"""

        try:
            self._check_cancel()
            response = self.llm.generate(prompt)
            content = response.content.strip()
            # Remove any JSON wrapping if present
            if content.startswith("{") or content.startswith("["):
                try:
                    data = json.loads(content)
                    if isinstance(data, dict) and "content" in data:
                        content = data["content"]
                except:
                    pass
            return content if content else f"{point.get('title', '')}: Information could not be generated."
        except Exception as e:
            self._check_cancel()
            print(f"[WARNING] Point content generation failed: {e}")
            return f"{point.get('title', '')}: Information could not be generated due to an error."

    def _integrate_content(
        self,
        section_title: str,
        section_description: str,
        detailed_sections: List[Dict[str, str]],
        lang_instruction: str,
        include_summary: bool = False,
        figure_brief: str = "",
    ) -> str:
        """Integrate multiple content sections into cohesive text
        (``figure_brief``: the section's figures; empty = the prompt is
        exactly the one without figures)."""
        sections_text = "\n\n".join(
            f"### {s['title']}\n{s['content']}"
            for s in detailed_sections
        )
        length_rule = self._length_rule()
        if length_rule:
            length_rule = ("6. " if self.language == "ja" else "7. ") + length_rule + "\n"
        figure_block = self._figure_block(figure_brief, integrating=True)

        if self.language == "ja":
            prompt = f"""以下は同じセクション「{section_title}」のために書かれた下書きの断片です。これらを、一人の書き手が最初から書き下ろしたような、一貫した流れを持つ本文に統合してください。

【セクションの説明】{section_description}

【下書き断片】
{sections_text}
{figure_block}
{JA_STYLE_GUIDE}

【統合ルール】
1. 事実と [SOURCE N] の出典表記はすべて正確に維持する（[SOURCE N] は一字一句変えない）。
2. 重複する記述は一度だけにまとめ、断片の順序も論理的な流れを優先して入れ替えてよい。
3. 「### 見出し」のような断片の区切りは残さず、段落のつながり（接続表現・指示の受け直し）で文章として流れを作る。
4. 断片にない情報を加えない。
5. 冒頭はセクションの主題を1〜2文で導入し、末尾は次の論点につながる形か、小括で締める。
{length_rule}
統合後の本文のみを出力（JSON・見出し不要）:"""
        else:
            prompt = f"""Section: {section_title}
Description: {section_description}

Content parts to integrate:
{sections_text}
{figure_block}
{lang_instruction}

Rewrite these draft fragments into one cohesive section that reads as if
written by a single author from scratch.

Requirements:
1. Maintain all factual information and citations [SOURCE N] exactly
2. Merge duplicated statements; you may reorder fragments for logical flow
3. Remove the "### heading" fragment markers; connect paragraphs with transitions
4. Do not add information not present in the original parts
5. Open with 1-2 sentences introducing the section's theme, close with a brief wrap-up
6. Write in continuous prose paragraphs. Use bullet lists or tables only for comparisons, specifications, or steps where enumeration is inherently appropriate
{length_rule}
Write the integrated content directly (no JSON, no section title):"""

        if include_summary:
            prompt += (f'\n本文の後に {SECTION_META_DELIMITER} を置き、'
                       '続けて要約をJSONで出力: {"summary": "本文に基づく2〜3文の要約"}'
                       if self.language == 'ja' else
                       f'\nAfter the body write {SECTION_META_DELIMITER}, followed by '
                       'JSON: {"summary": "2-3 sentences grounded in the body"}')

        try:
            self._check_cancel()
            response = self.llm.generate(prompt)
            content = response.content.strip()
            if content:
                if include_summary:
                    body, meta = split_prose_and_meta(content, SECTION_META_DELIMITER)
                    return body, str(meta.get('summary') or body[:300])
                return content
        except Exception as e:
            self._check_cancel()
            print(f"[WARNING] Content integration failed: {e}")
            ResearchWarnings.get_instance().add(
                ResearchWarnings.MEDIUM,
                "ContentExtractor",
                f"セクション「{section_title}」の統合パスが失敗し、論点ごとの"
                f"下書き断片をそのまま連結しました。この章は文章の流れが"
                f"途切れている可能性があります。Error: {e}",
            )

        # Fallback: just join the sections
        fallback = "\n\n".join(s['content'] for s in detailed_sections)
        return (fallback, fallback[:300]) if include_summary else fallback

    def _generate_section_summary(
        self,
        section_title: str,
        content: str,
        lang_instruction: str,
    ) -> str:
        """Generate a brief summary of the section content."""
        if self.language == "ja":
            prompt = f"""【セクション】{section_title}

【本文】
{content[:2000]}

このセクションの要点を、常体（である調）の自然な日本語で2〜3文に要約してください。
要約のみを出力（JSON不要）:"""
        else:
            prompt = f"""Section: {section_title}

Content:
{content[:2000]}

{lang_instruction}

Write a brief summary (2-3 sentences) of this section's key points.
Write the summary directly (no JSON):"""

        try:
            self._check_cancel()
            response = self.llm.generate(prompt)
            return response.content.strip()
        except Exception:
            self._check_cancel()
            return f"Summary of {section_title}"

    def evaluate_source_quality(
        self,
        source_url: str,
        source_content: str,
    ) -> Dict[str, Any]:
        """
        Evaluate the quality and reliability of a source.

        Args:
            source_url: URL of the source
            source_content: Content from the source

        Returns:
            Quality evaluation dictionary
        """
        prompt = f"""Evaluate the quality and reliability of this source:

URL: {source_url}

Content Sample:
{source_content[:3000]}

Analyze and return as JSON:
{{
    "source_type": "official/academic/news/blog/social/commercial/unknown",
    "reliability_indicators": {{
        "has_author": true/false,
        "has_date": true/false,
        "has_citations": true/false,
        "professional_tone": true/false
    }},
    "reliability_score": 0.0-1.0,
    "potential_biases": ["bias 1", "bias 2"],
    "recommended_use": "primary source/supporting source/verify with other sources/avoid",
    "evaluation_notes": "Brief notes on source quality"
}}"""

        self._check_cancel()
        response = self.eval_llm.generate(prompt)

        try:
            return extract_json_from_response(response.content)
        except (json.JSONDecodeError, ValueError):
            pass

        return {
            "source_type": "unknown",
            "reliability_score": 0.5,
            "recommended_use": "verify with other sources",
            "evaluation_notes": "Automatic evaluation failed",
        }

    def extract_images_with_context(
        self,
        images: List[Dict[str, str]],
        page_content: str,
        section_context: str,
    ) -> List[Dict[str, Any]]:
        """
        Analyze and contextualize images from a page.

        Args:
            images: List of image info (src, alt, title)
            page_content: Content of the page
            section_context: Research section context

        Returns:
            List of images with relevance analysis
        """
        if not images:
            return []

        # Filter to potentially relevant images
        relevant_images = []
        for img in images[:10]:  # Limit to first 10 images
            src = img.get("src", "")
            alt = img.get("alt", "")

            # Skip small icons and UI elements
            if any(skip in src.lower() for skip in ["icon", "logo", "button", "avatar"]):
                continue

            relevant_images.append({
                "src": src,
                "alt": alt,
                "title": img.get("title", ""),
                "relevance": "unknown",
            })

        if not relevant_images:
            return []

        # Use LLM to evaluate image relevance
        images_text = "\n".join(
            f"{i+1}. ALT: {img['alt']}, Title: {img['title']}"
            for i, img in enumerate(relevant_images)
        )

        prompt = f"""Research Context: {section_context}

Page Content Summary:
{page_content[:1500]}

Images found:
{images_text}

Which images might be useful for illustrating this research topic?
Return as JSON array with relevance (high/medium/low/none):
[{{"index": 1, "relevance": "high/medium/low/none", "suggested_caption": "..."}}]"""

        self._check_cancel()
        response = self.eval_llm.generate(prompt)

        try:
            evaluations = extract_json_array_from_response(response.content)

            for eval_item in evaluations:
                idx = eval_item.get("index", 0) - 1
                if 0 <= idx < len(relevant_images):
                    relevant_images[idx]["relevance"] = eval_item.get("relevance", "low")
                    relevant_images[idx]["suggested_caption"] = eval_item.get("suggested_caption", "")
        except (json.JSONDecodeError, ValueError):
            pass

        # Return only high/medium relevance images
        return [
            img for img in relevant_images
            if img.get("relevance") in ["high", "medium"]
        ]

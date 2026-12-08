"""Quote matching of the imozuru mode (ported from the imozuru skill's report.py).

No network, no LLM: files in a temporary folder only.
"""

import pytest

from deep_research_tool.research import imozuru_quote
from deep_research_tool.research.imozuru_quote import norm, verify


@pytest.fixture
def sources(tmp_path):
    src = tmp_path / "topic" / "sources"
    src.mkdir(parents=True)
    lines = [
        "# Recycling of carbon fibre",                       # 1
        "",                                                  # 2
        "The tensile strength   fell by 12 % after",         # 3
        "pyrolysis at 500 °C in the first trial.",           # 4
        "",                                                  # 5
        "- 5 mg of residue remained on the fibre",           # 6
        "- the surface was oxidised",                        # 7
        "- sizing has to be applied again",                  # 8
        "",                                                  # 9
        "Left column text about cost      right column text about energy",   # 10
        "more left column words           more right column words",          # 11
        "",                                                  # 12
        "気温は－5度まで下がり、繊維は脆くなった。",            # 13
        "The COVID-19 period cut output by 18-65 units.",    # 14
        "Cafe\u0301 Carbone published the 2019 – 2020 figures.",   # 15 (decomposed accent)
        "",                                                  # 16
        "last line of the file",                             # 17
    ]
    (src / "001-example-com.md").write_text("\n".join(lines), encoding="utf-8")
    (src / "002-plain.txt").write_text("\n".join(lines), encoding="utf-8")
    (tmp_path / "topic" / "secret.md").write_text("top secret line\n", encoding="utf-8")
    return src


def q(text, line, file="001-example-com.md", **extra):
    return dict({"file": file, "line": line, "text": text}, **extra)


class TestNorm:
    def test_whitespace_and_line_breaks_are_collapsed(self):
        assert norm("a  b\n\tc ") == "a b c"

    def test_bullets_are_dropped_but_a_possible_minus_sign_is_kept(self):
        assert norm("- item one\n* item two") == "item one item two"
        assert norm("- 5 mg") == "- 5 mg"
        assert norm("- .5 mg") == "- .5 mg"

    def test_nfc_but_not_nfkc(self):
        assert norm("Cafe\u0301") == "Caf\u00e9"
        assert norm("１２") != norm("12")


class TestVerify:
    def test_exact_quote_at_its_line(self, sources):
        ok, context, first, last = verify(sources, q("fell by 12 % after", 3))
        assert ok
        assert first == 1 and last == 9
        assert context[2].startswith("The tensile strength")

    def test_whitespace_normalised_and_quote_may_span_lines(self, sources):
        assert verify(sources, q("The tensile strength fell by 12 % after pyrolysis at 500 °C", 3))[0]

    def test_two_lines_either_side_are_allowed_three_are_not(self, sources):
        assert verify(sources, q("fell by 12 % after", 1))[0]       # line 3 is within 1 + 2
        assert verify(sources, q("fell by 12 % after", 5))[0]       # line 3 is within 5 - 2
        assert not verify(sources, q("fell by 12 % after", 6))[0]   # wrong line
        assert not verify(sources, q("last line of the file", 3))[0]

    def test_end_extends_the_range(self, sources):
        assert not verify(sources, q("sizing has to be applied again", 3))[0]
        assert verify(sources, q("sizing has to be applied again", 3, end=6))[0]

    def test_paraphrase_is_refused(self, sources):
        assert not verify(sources, q("tensile strength dropped by 12 %", 3))[0]
        assert not verify(sources, q("fell by 21 % after", 3))[0]

    def test_lines_outside_the_file_are_refused(self, sources):
        for line in (0, -1, 18, 999):
            assert verify(sources, q("# Recycling of carbon fibre", line)) == (False, [], 0, 0)
        assert not verify(sources, q("fell by 12 % after", 3, end=2))[0]
        assert not verify(sources, q("fell by 12 % after", "3"))[0]
        assert not verify(sources, q("fell by 12 % after", 3.0))[0]
        assert not verify(sources, q("fell by 12 % after", True))[0]

    def test_ellipsis_pieces_are_matched_in_order(self, sources):
        assert verify(sources, q("Left column text about cost…more left column words", 10))[0]
        assert not verify(sources, q("more left column words…Left column text about cost", 10))[0]
        assert not verify(sources, q("Left column text about cost…words that are not there", 10))[0]
        assert not verify(sources, q("…", 10))[0]
        assert not verify(sources, q("", 10))[0]

    def test_minus_rule_a_number_right_after_a_minus_needs_the_sign(self, sources):
        assert not verify(sources, q("5 mg of residue", 6))[0]
        assert verify(sources, q("- 5 mg of residue", 6))[0]
        assert not verify(sources, q("5度まで下がり", 13))[0]
        assert verify(sources, q("－5度まで下がり", 13))[0]

    def test_minus_rule_leaves_hyphens_inside_words_and_ranges_alone(self, sources):
        assert verify(sources, q("19 period cut output", 14))[0]     # COVID-19
        assert verify(sources, q("65 units", 14))[0]                  # 18-65
        assert verify(sources, q("2020 figures", 15))[0]              # "2019 – 2020": a spaced en dash

    def test_composed_accent_matches_decomposed_source(self, sources):
        assert verify(sources, q("Caf\u00e9 Carbone published", 15))[0]

    def test_bullets_across_lines_only_in_markdown(self, sources):
        text = "the surface was oxidised sizing has to be applied again"
        assert verify(sources, q(text, 7))[0]
        assert not verify(sources, q(text, 7, file="002-plain.txt"))[0]

    def test_path_escape_is_refused(self, sources, tmp_path):
        for name in ("../secret.md", "sub/../../secret.md", str(sources.parent / "secret.md"),
                     "C:\\Windows\\win.ini", "missing.md", ""):
            assert verify(sources, q("top secret line", 1, file=name)) == (False, [], 0, 0)

    def test_symlink_out_of_sources_is_refused(self, sources):
        link = sources / "003-link.md"
        try:
            link.symlink_to(sources.parent / "secret.md")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available here")
        assert verify(sources, q("top secret line", 1, file="003-link.md")) == (False, [], 0, 0)

    def test_malformed_requests_never_raise(self, sources):
        assert not verify(sources, {})[0]
        assert not verify(sources, {"file": None, "line": 1, "text": "x"})[0]
        assert not verify(sources, {"file": "001-example-com.md", "line": 3})[0]
        assert not verify(sources, {"file": "001-example-com.md", "line": 3, "text": None})[0]

    def test_form_feed_does_not_shift_line_numbers(self, sources):
        (sources / "004-pdf.md").write_text("page one\fstill line one\nline two here\n", encoding="utf-8")
        assert verify(sources, q("line two here", 2, file="004-pdf.md"))[0]


def test_license_notice_is_in_the_module_and_the_notices_file():
    from pathlib import Path
    header = imozuru_quote.__doc__
    assert "Copyright (c) 2026 MaryCache" in header
    assert "Permission is hereby granted, free of charge" in header
    notices = Path(imozuru_quote.__file__).resolve().parents[1] / "THIRD_PARTY_NOTICES.md"
    text = notices.read_text(encoding="utf-8")
    assert "Copyright (c) 2026 MaryCache" in text
    assert "The above copyright notice and this permission notice shall be included" in text

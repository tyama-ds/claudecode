# Third-party notices

This file lists third-party material that is included in, or adapted for, this tool.

## imozuru (MaryCache/imozuru)

- Source: https://github.com/MaryCache/imozuru
- License: MIT
- What is used:
  - **Code (ported):** the quote-matching functions `norm`, `verify`, `_in_order` and `_after_minus`, with the
    constants they use, from `skills/imozuru/scripts/report.py`. They live in
    `deep_research_tool/research/imozuru_quote.py` (comments translated to English; the matching rules are unchanged).
  - **Method (re-implemented, no code copied):** the optional research mode "芋づる式（imozuru）" in
    `deep_research_tool/research/imozuru.py` follows the procedure described in the skill's `SKILL.md`
    (the points that decide when to stop, the map with terms / people / venues / originals, the chaining moves,
    the stop rules, the section order of `map.md` and the shape of `extracts.json`). The skill's other scripts
    (`fetch.py`, `chain.py`, `digest.py`, `dashboard.py`, `watch.py`, …) are not included.

```text
MIT License

Copyright (c) 2026 MaryCache

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

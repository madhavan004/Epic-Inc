# Extraction Report

Source: `9781944548155.pdf`, "Unmanned Aircraft Systems in the Cyber Domain" (2nd ed., 2019, CC BY-NC-SA 4.0). One PDF, 667 pages, text layer present (no OCR needed). Extracted with PyMuPDF.

## Stats
- Source files: 1
- Total entries: 667 (one per page)
- Total characters: 1,180,375
- Average characters per entry: 1,769
- Near-empty entries (< 50 chars): 5 (kept in corpus.json)

## Near-empty pages
- p1: cover page (image only, no text)
- p7: blank page
- p99, p307, p513: section divider pages (e.g. "SECTION I / THE UAS PLAYING FIELD"), only a title

## Issues and how they were handled
- Running footers on every page (author list + page number on odd pages, page number + chapter title on even pages, roman numerals in front matter). Removed with regex. On some pages the author footer wraps onto two lines, so it is stripped from the raw text before line joining. Verified no footer-like endings remain.
- Soft hyphens (U+00AD) used for line-break hyphenation inside words: removed and the word is rejoined. Hard-hyphen line breaks are rejoined and the hyphen kept.
- Lines broken mid-sentence: joined into paragraphs when the next line starts lowercase, a digit, or an opening quote/bracket.
- Non-breaking spaces replaced with normal spaces; extra whitespace and blank lines collapsed.
- Some pages end mid-word or mid-sentence because the source text continues on the next page (entries are per page, not per paragraph).
- Glossary, abbreviation and bibliography pages come out as short lines/URLs; readable but not prose. Figures and diagrams are not captured (text only). Tables were not specially handled (no pdfplumber pass).
- Single-column layout, so no interleaving problems seen in spot checks (pages 42, 202, 402).

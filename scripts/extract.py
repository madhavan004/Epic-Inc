# scripts/extract.py
import json
import re
from pathlib import Path

import pymupdf  # PyMuPDF

SOURCES = Path("data/sources")
MIN_CHARS = 50

# Running footers in this book (one per page, always the last line):
#   odd pages : "R. K. Nichols, J.J.C.H. Ryan, ... J.P. Hood  |  103"
#   even pages: "104  |  Chapter 3: Understanding Hostile Use ..."
#   front matter: "Unmanned Aircraft Systems in the Cyber Domain  |  xliii"
#                 "xliv  |  Abbreviations: Acronyms"
PAGE_NUM = r"(?:\d+|[ivxlcdm]+)"
FOOTER_PATTERNS = [
    re.compile(rf"^R\. ?K\. Nichols.*\|\s*{PAGE_NUM}$", re.I),
    re.compile(rf"^Unmanned Aircraft Systems in the Cyber Domain\s*\|\s*{PAGE_NUM}$", re.I),
    re.compile(rf"^{PAGE_NUM}\s*\|\s*.+$", re.I),
]


def is_footer(line: str) -> bool:
    return any(p.match(line) for p in FOOTER_PATTERNS)


def clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    # author footer sometimes wraps onto 2 lines: strip it from the raw text end
    text = re.sub(
        rf"\n?R\. ?K\. Nichols[^|]*\|\s*{PAGE_NUM}\s*$", "", text.rstrip(), flags=re.I
    )
    # drop repeated footer lines (only checked on the last 2 non-empty lines)
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    for _ in range(2):
        if lines and is_footer(lines[-1]):
            lines.pop()
    text = "\n".join(lines)
    # soft-hyphen line breaks: "commu\xad\nnication" -> "communication"
    text = re.sub("\u00ad\n", "", text)
    text = text.replace("\u00ad", "")
    # hard-hyphen line breaks: "counter-\nmeasures" -> keep hyphen, join
    text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)
    # join lines inside a paragraph: a newline not after sentence-ending
    # punctuation and not before a bullet/heading-like line becomes a space
    text = re.sub(r"(?<![.!?:;])\n(?=[a-z0-9(“\"'])", " ", text)
    # collapse whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def extract_pdf(path):
    doc = pymupdf.open(path)
    for i, page in enumerate(doc, start=1):
        yield i, clean(page.get_text())


def extract_text_file(path):
    yield 1, clean(path.read_text(encoding="utf-8"))


def main():
    entries, near_empty = [], []
    for path in sorted(SOURCES.iterdir()):
        ext = path.suffix.lower()
        if ext == ".pdf":
            pages = extract_pdf(path)
        elif ext in {".txt", ".md"}:
            pages = extract_text_file(path)
        else:
            continue
        for page, text in pages:
            if len(text) < MIN_CHARS:
                near_empty.append((path.name, page))  # keep it, but count it
            entries.append(
                {
                    "source": path.name,
                    "page": page,
                    "char_count": len(text),
                    "text": text,
                }
            )

    Path("data/corpus.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    Path("data/sample.json").write_text(
        json.dumps(entries[:10], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    chars = sum(e["char_count"] for e in entries)
    files = len({e["source"] for e in entries})
    print(f"source files: {files}")
    print(f"total entries: {len(entries)}")
    print(f"total characters: {chars}")
    print(f"avg characters/entry: {chars // max(len(entries), 1)}")
    print(f"near-empty entries (<{MIN_CHARS} chars): {len(near_empty)}")
    if near_empty:
        print("near-empty pages:", ", ".join(f"{s}:p{p}" for s, p in near_empty))


if __name__ == "__main__":
    main()

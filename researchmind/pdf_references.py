"""从 PDF 参考文献区提取带物理页码的原始条目。"""

import re
import unicodedata
from pathlib import Path

from researchmind.models import EvidenceRef
from tools.pdf_reader import fitz

HEADING = re.compile(r"^\s*(?:References?|Bibliography|参考文献)\s*$", re.I)
END = re.compile(r"^\s*(?:appendix(?: [A-Z])?|supplementary (?:material|information)|publisher[’']s note|disclaimer)\b", re.I)
NUMBERED = re.compile(r"^\s*(?:\[\d+\]|\d{1,3}\.(?:\s*$|\s+(?=[^\W\d_])))")
AUTHOR = re.compile(r"^\s*[^\W\d_][\w’'\-]+,\s+[A-ZÀ-Þ]\.")
AUTHOR_YEAR = re.compile(r"\((?:19|20)\d{2}[a-z]?\)\.")


def pdf_reference_entries(path: Path, document_id: str, title: str) -> tuple[EvidenceRef, ...]:
    if fitz is None or not path.is_file():
        return ()
    entries = []
    active = False
    with fitz.open(path) as pdf:
        for page in pdf:
            lines = page.get_text().splitlines()
            headings = [index for index, line in enumerate(lines) if HEADING.fullmatch(line)]
            if headings:
                active = True
                lines = lines[headings[-1] + 1:]
            if not active:
                continue
            end = next((i for i, line in enumerate(lines) if END.match(line)), len(lines))
            numbered = [i for i, line in enumerate(lines[:end]) if NUMBERED.match(line)]
            author_year = [i for i, line in enumerate(lines[:end])
                           if AUTHOR.match(line) and (i == 0 or not lines[i - 1].rstrip().endswith("-"))
                           and AUTHOR_YEAR.search(" ".join(lines[i:min(i + 4, end)])[:240])]
            starts = max((numbered, author_year), key=len)
            for index, (start, stop) in enumerate(zip(starts, starts[1:] + [end]), start=1):
                quote = "\n".join(lines[start:stop]).strip()
                entries.append(EvidenceRef(
                    f"ref-p{page.number + 1}-{index}", document_id, title,
                    path.name, page.number + 1, quote, section_hint="参考文献",
                ))
            if end < len(lines) and entries:
                break
            if end < len(lines):
                active = False
    return tuple(entries)


def normalize_reference_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", re.sub(r"[\u200b\u00ad]", "", text)).split())

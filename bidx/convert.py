"""공고 문서를 '줄' 단위로 쪼개고 각 줄에 문서명·쪽·조항 위치를 붙인다.

나라장터 공고문은 '3. 견적제출자격  가. ...  나. ...  1) ...  ※ ...' 식으로
번호가 매겨져 있다. pypdf 추출본은 줄바꿈이 사라지므로 번호 표지를 기준으로
다시 나눈다. 번호는 순서대로 나올 때만 표지로 인정해서 본문 속 '다.' 같은
오탐을 거른다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

LETTERS = "가나다라마바사아자차카타파하"

_CHAP = re.compile(r"(?<!\d)(\d{1,2})\.\s+(?=[가-힣「])")
_ITEM = re.compile(rf"(?:(?<=\s)|^)([{LETTERS}])\.\s")
_SUB = re.compile(r"(?:(?<=\s)|^)(\d{1,2})\)\s")
_NOTE = re.compile(r"[※⁕]")
_PAGE_NO = re.compile(r"^\s*-\s*\d+\s*-\s*")


@dataclass
class Line:
    id: str
    doc: str
    page: int
    section: str
    text: str

    def as_dict(self) -> dict:
        return asdict(self)


def _pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [p.extract_text() or "" for p in PdfReader(str(path)).pages]


def _text_pages(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split("\f")


def load_pages(path: Path) -> list[str]:
    if path.suffix.lower() == ".pdf":
        return _pdf_pages(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return _text_pages(path)
    raise ValueError(f"지원하지 않는 형식: {path.suffix} (pdf, txt만 지원)")


def segment(path: Path) -> list[Line]:
    """문서를 조항 단위 줄로 나눈다. 줄 ID는 문서 안에서 L001부터."""
    doc = path.name
    chap, item, sub = 0, "", 0
    lines: list[Line] = []

    def section() -> str:
        if not chap:
            return "머리말"
        s = str(chap)
        if item:
            s += f".{item}"
        if sub:
            s += f".{sub})"
        return s

    for page_no, raw in enumerate(load_pages(path), start=1):
        text = _PAGE_NO.sub("", raw)
        cands = []
        for kind, rx in (("chap", _CHAP), ("item", _ITEM), ("sub", _SUB), ("note", _NOTE)):
            cands += [(m.start(), kind, m.group(1) if m.groups() else "") for m in rx.finditer(text)]
        cands.sort()

        cuts: list[tuple[int, str]] = [(0, section())]
        for pos, kind, label in cands:
            if kind == "chap" and int(label) == chap + 1:
                chap, item, sub = chap + 1, "", 0
            elif kind == "item" and chap and _next_letter(item) == label:
                item, sub = label, 0
            elif kind == "sub" and item and int(label) == sub + 1:
                sub += 1
            elif kind == "note":
                pass
            else:
                continue
            cuts.append((pos, section()))

        for (start, sec), (end, _) in zip(cuts, cuts[1:] + [(len(text), "")]):
            body = re.sub(r"\s+", " ", text[start:end]).strip()
            if body:
                lines.append(Line(f"L{len(lines) + 1:03d}", doc, page_no, sec, body))
    return lines


def _next_letter(cur: str) -> str:
    return LETTERS[0] if not cur else LETTERS[LETTERS.index(cur) + 1] if cur != LETTERS[-1] else ""


def render(lines: list[Line]) -> str:
    """LLM에 넣을 형태: [L012 p3 §5.나] 본문"""
    return "\n".join(f"[{l.id} p{l.page} §{l.section}] {l.text}" for l in lines)


if __name__ == "__main__":
    import sys

    for l in segment(Path(sys.argv[1])):
        print(f"{l.id}\tp{l.page}\t{l.section}\t{l.text}")

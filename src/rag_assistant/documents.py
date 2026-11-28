"""Loading files and splitting them into overlapping chunks with source metadata."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass
class Document:
    source: str
    text: str
    page: int | None = None


@dataclass
class Chunk:
    chunk_id: int
    source: str
    text: str
    page: int | None = None
    heading: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def citation(self) -> str:
        loc = f", p.{self.page}" if self.page else ""
        head = f" § {self.heading}" if self.heading else ""
        return f"{self.source}{loc}{head}"


def load_documents(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(folder)
    docs: list[Document] = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED):
        name = str(path.relative_to(folder))
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            for i, page in enumerate(PdfReader(path).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(name, text, page=i))
        else:
            docs.append(Document(name, path.read_text(encoding="utf-8", errors="ignore")))
    return docs


_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


def _blocks(text: str) -> list[tuple[str | None, str]]:
    """Split text into paragraphs, remembering the closest Markdown heading."""
    heading, out, buf = None, [], []

    def flush():
        if buf:
            out.append((heading, " ".join(buf).strip()))
            buf.clear()

    for line in text.splitlines():
        m = _HEADING.match(line.strip())
        if m:
            flush()
            heading = m.group(1).strip()
        elif not line.strip():
            flush()
        else:
            buf.append(line.strip())
    flush()
    return [(h, t) for h, t in out if t]


def chunk_documents(docs: list[Document], chunk_words: int = 120,
                    overlap_words: int = 30) -> list[Chunk]:
    """Pack paragraphs into ~chunk_words chunks; long paragraphs are split with overlap."""
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")
    chunks: list[Chunk] = []

    def emit(doc: Document, heading: str | None, words: list[str]):
        if words:
            chunks.append(Chunk(len(chunks), doc.source, " ".join(words), doc.page, heading))

    for doc in docs:
        current: list[str] = []
        current_heading = None
        for heading, para in _blocks(doc.text):
            words = para.split()
            if heading != current_heading:
                emit(doc, current_heading, current)
                current, current_heading = [], heading
            if len(current) + len(words) <= chunk_words:
                current += words
                continue
            emit(doc, current_heading, current)
            current = []
            if len(words) <= chunk_words:
                current = words
                continue
            # a single long paragraph: sliding window with overlap
            step = chunk_words - overlap_words
            for start in range(0, len(words), step):
                emit(doc, current_heading, words[start:start + chunk_words])
                if start + chunk_words >= len(words):
                    break
        emit(doc, current_heading, current)
    return chunks

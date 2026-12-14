"""Streaming SHA-256 hasher and PDF/Markdown/text document parser."""

import hashlib
import re
from pathlib import Path

import pymupdf

from src.models import ParsedPage

_SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}
_HASH_CHUNK_SIZE = 65536
_MD_HEADING_RE = re.compile(r"^#{1,2}\s+(.+?)\s*#*\s*$")


def compute_file_hash(file_path: Path) -> str:
    """Compute the lowercase SHA-256 hex digest of a file in 64 KB chunks."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _clean_text(raw_text: str) -> str:
    """Normalize line endings, strip trailing spaces, and collapse excess blank lines."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


def _parse_pdf(file_path: Path) -> list[ParsedPage]:
    """Extract cleaned 1-indexed pages from a PDF document using PyMuPDF."""
    pages: list[ParsedPage] = []
    with pymupdf.open(file_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            blocks = [
                _clean_text(block[4])
                for block in page.get_text("blocks", sort=True)
                if block[6] == 0 and block[4].strip()
            ]
            cleaned = _clean_text("\n\n".join(blocks)) if blocks else ""
            if not cleaned:
                cleaned = _clean_text(page.get_text("text"))
            if cleaned:
                pages.append(
                    ParsedPage(
                        page_number=page_number,
                        text=cleaned,
                        section_title=None,
                    )
                )
    return pages


def _parse_markdown(file_path: Path) -> list[ParsedPage]:
    """Parse UTF-8 Markdown into sections split by # and ## headings."""
    raw_text = file_path.read_text(encoding="utf-8")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    pages: list[ParsedPage] = []
    current_title: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        cleaned = _clean_text("\n".join(current_lines))
        if cleaned:
            pages.append(
                ParsedPage(
                    page_number=1,
                    text=cleaned,
                    section_title=current_title,
                )
            )

    for line in normalized.split("\n"):
        match = _MD_HEADING_RE.match(line)
        if match:
            _flush()
            current_title = match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    _flush()
    return pages


def _parse_text(file_path: Path) -> list[ParsedPage]:
    """Parse a plain UTF-8 text file into a single ParsedPage."""
    cleaned = _clean_text(file_path.read_text(encoding="utf-8"))
    if not cleaned:
        return []
    return [ParsedPage(page_number=1, text=cleaned, section_title=None)]


def parse_document(file_path: Path) -> list[ParsedPage]:
    """Parse a .pdf, .md, or .txt document into cleaned ParsedPage entries."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in _SUPPORTED_EXTENSIONS:
        supported = sorted(_SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file extension '{suffix}'. Expected one of {supported}.")

    if suffix == ".pdf":
        return _parse_pdf(file_path)
    if suffix == ".md":
        return _parse_markdown(file_path)
    return _parse_text(file_path)

"""
ingestion.py — Step 1: PDF ingestion + smart chunking
Handles huge PDFs by reading page-by-page (never loads entire file into RAM).
Produces overlapping chunks so context is never lost at boundaries.
"""

import pdfplumber
import re
from dataclasses import dataclass
from typing import Generator


# ── Config ────────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 800   # target tokens per chunk (~600 words)
OVERLAP_SIZE  = 120   # overlap tokens between chunks (prevents boundary blindness)
WORDS_PER_TOK = 0.75  # rough word→token ratio for splitting


@dataclass
class Chunk:
    text:      str
    source:    str   # "doc_a" or "doc_b"
    page_nums: list  # which pages this chunk spans
    chunk_id:  int


# ── Helpers ───────────────────────────────────────────────────────────────────
def _approx_tokens(text: str) -> int:
    return int(len(text.split()) / WORDS_PER_TOK)


def _split_into_chunks(text: str, page_nums: list, source: str, start_id: int) -> list[Chunk]:
    """
    Split a block of text into overlapping chunks.
    Works on word boundaries so we never cut a word in half.
    """
    words   = text.split()
    step    = int(CHUNK_SIZE * WORDS_PER_TOK)
    overlap = int(OVERLAP_SIZE * WORDS_PER_TOK)
    chunks  = []
    i       = 0
    cid     = start_id

    while i < len(words):
        window = words[i : i + step]
        chunk_text = " ".join(window).strip()
        if chunk_text:
            chunks.append(Chunk(
                text      = chunk_text,
                source    = source,
                page_nums = page_nums,
                chunk_id  = cid,
            ))
            cid += 1
        i += step - overlap   # slide forward with overlap

    return chunks


def _clean(text: str) -> str:
    """Remove junk characters and normalize whitespace."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)  # keep printable ASCII
    return text.strip()


# ── Main function ─────────────────────────────────────────────────────────────
def ingest_pdf(pdf_path: str, source_name: str, progress_callback=None) -> list[Chunk]:
    """
    Read a (potentially huge) PDF page by page and return a list of Chunk objects.
    Uses a rolling buffer so we never load the full text into RAM at once.
    
    Args:
        pdf_path:          path to the PDF file
        source_name:       "doc_a" or "doc_b"
        progress_callback: optional fn(current_page, total_pages) for UI updates
    
    Returns:
        List of Chunk objects ready for embedding
    """
    all_chunks    = []
    chunk_counter = 0
    buffer_text   = ""
    buffer_pages  = []

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)

        for page_num, page in enumerate(pdf.pages, start=1):
            if progress_callback:
                progress_callback(page_num, total_pages)

            raw = page.extract_text()
            if not raw:
                continue   # skip blank / image-only pages

            cleaned = _clean(raw)
            buffer_text  += " " + cleaned
            buffer_pages.append(page_num)

            # Flush buffer into chunks whenever it grows large enough
            # (keeps RAM usage constant regardless of PDF size)
            if _approx_tokens(buffer_text) >= CHUNK_SIZE * 3:
                new_chunks = _split_into_chunks(
                    buffer_text, buffer_pages, source_name, chunk_counter
                )
                all_chunks.extend(new_chunks)
                chunk_counter += len(new_chunks)

                # Keep last overlap worth of text in buffer for continuity
                overlap_words = int(OVERLAP_SIZE * WORDS_PER_TOK)
                last_words    = buffer_text.split()[-overlap_words:]
                buffer_text   = " ".join(last_words)
                buffer_pages  = [buffer_pages[-1]]

        # Flush remaining buffer
        if buffer_text.strip():
            new_chunks = _split_into_chunks(
                buffer_text, buffer_pages, source_name, chunk_counter
            )
            all_chunks.extend(new_chunks)

    return all_chunks


def get_pdf_page_count(pdf_path: str) -> int:
    with pdfplumber.open(pdf_path) as pdf:
        return len(pdf.pages)
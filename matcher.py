"""
matcher.py — Step 3: Semantic matching logic
Finds semantically related chunk pairs between Doc A and Doc B.
Uses a similarity threshold to separate matched pairs from unique content.
Designed to handle huge docs without loading everything into RAM.
"""

import chromadb
from embeddings import query_similar
from ingestion import Chunk
from dataclasses import dataclass

# ── Config ────────────────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.45   # pairs above this are "same topic"
TOP_K                = 3      # how many Doc B candidates to check per Doc A chunk
BATCH_SIZE           = 20     # process N chunks at a time to keep RAM low


@dataclass
class MatchedPair:
    chunk_a:   dict   # {"text", "page_nums", "chunk_id"}
    chunk_b:   dict   # {"text", "page_nums", "chunk_id", "score"}
    score:     float  # cosine similarity


@dataclass
class UniqueChunk:
    text:      str
    source:    str   # "doc_a" or "doc_b"
    page_nums: str
    chunk_id:  int


# ── Main function ─────────────────────────────────────────────────────────────
def find_matches(
    chunks_a:     list[Chunk],
    collection_b: chromadb.Collection,
    progress_callback=None,
) -> tuple[list[MatchedPair], list[UniqueChunk], list[UniqueChunk]]:
    """
    For every chunk in Doc A, query Doc B's vector store for similar chunks.
    
    Strategy:
    - Score >= threshold  → MatchedPair (same topic in both docs → merge)
    - Score <  threshold  → UniqueChunk from A (only in Doc A → preserve as-is)
    - Chunks in B never matched → UniqueChunk from B (only in Doc B → preserve as-is)

    Args:
        chunks_a:          list of Chunk from Doc A
        collection_b:      ChromaDB collection for Doc B
        progress_callback: optional fn(done, total)

    Returns:
        (matched_pairs, unique_to_a, unique_to_b)
    """
    matched_pairs  = []
    unique_to_a    = []
    matched_b_ids  = set()   # track which B chunks have been matched

    total = len(chunks_a)

    for i, chunk_a in enumerate(chunks_a):
        if progress_callback:
            progress_callback(i + 1, total)

        # Query Doc B for similar chunks
        hits = query_similar(chunk_a.text, collection_b, top_k=TOP_K)

        best = hits[0] if hits else None

        if best and best["score"] >= SIMILARITY_THRESHOLD:
            matched_pairs.append(MatchedPair(
                chunk_a = {
                    "text":      chunk_a.text,
                    "page_nums": str(chunk_a.page_nums),
                    "chunk_id":  chunk_a.chunk_id,
                },
                chunk_b = best,
                score   = best["score"],
            ))
            matched_b_ids.add(str(best["chunk_id"]))
        else:
            unique_to_a.append(UniqueChunk(
                text      = chunk_a.text,
                source    = "doc_a",
                page_nums = str(chunk_a.page_nums),
                chunk_id  = chunk_a.chunk_id,
            ))

    # Find Doc B chunks that were never matched → unique to B
    all_b = collection_b.get(include=["documents", "metadatas"])
    unique_to_b = []
    for doc, meta in zip(all_b["documents"], all_b["metadatas"]):
        if str(meta["chunk_id"]) not in matched_b_ids:
            unique_to_b.append(UniqueChunk(
                text      = doc,
                source    = "doc_b",
                page_nums = meta["page_nums"],
                chunk_id  = meta["chunk_id"],
            ))

    # Sort unique chunks by their original chunk_id to preserve doc order
    unique_to_a.sort(key=lambda x: x.chunk_id)
    unique_to_b.sort(key=lambda x: x.chunk_id)

    return matched_pairs, unique_to_a, unique_to_b


def match_summary(
    matched: list[MatchedPair],
    unique_a: list[UniqueChunk],
    unique_b: list[UniqueChunk],
) -> dict:
    """Return a summary dict for display in the UI."""
    return {
        "matched_pairs":  len(matched),
        "unique_to_a":    len(unique_a),
        "unique_to_b":    len(unique_b),
        "avg_score":      round(
            sum(p.score for p in matched) / max(len(matched), 1), 3
        ),
        "total_sections": len(matched) + len(unique_a) + len(unique_b),
    }
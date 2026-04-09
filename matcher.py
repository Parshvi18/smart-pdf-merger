# """
# matcher.py — Step 3: Semantic matching logic
# Finds semantically related chunk pairs between Doc A and Doc B.
# Uses a similarity threshold to separate matched pairs from unique content.
# Designed to handle huge docs without loading everything into RAM.
# """

# import chromadb
# from embeddings import query_similar
# from ingestion import Chunk
# from dataclasses import dataclass

# # ── Config ────────────────────────────────────────────────────────────────────
# SIMILARITY_THRESHOLD = 0.45   # pairs above this are "same topic"
# TOP_K                = 3      # how many Doc B candidates to check per Doc A chunk
# BATCH_SIZE           = 20     # process N chunks at a time to keep RAM low


# @dataclass
# class MatchedPair:
#     chunk_a:   dict   # {"text", "page_nums", "chunk_id"}
#     chunk_b:   dict   # {"text", "page_nums", "chunk_id", "score"}
#     score:     float  # cosine similarity


# @dataclass
# class UniqueChunk:
#     text:      str
#     source:    str   # "doc_a" or "doc_b"
#     page_nums: str
#     chunk_id:  int


# # ── Main function ─────────────────────────────────────────────────────────────
# def find_matches(
#     chunks_a:     list[Chunk],
#     collection_b: chromadb.Collection,
#     progress_callback=None,
# ) -> tuple[list[MatchedPair], list[UniqueChunk], list[UniqueChunk]]:
#     """
#     For every chunk in Doc A, query Doc B's vector store for similar chunks.
    
#     Strategy:
#     - Score >= threshold  → MatchedPair (same topic in both docs → merge)
#     - Score <  threshold  → UniqueChunk from A (only in Doc A → preserve as-is)
#     - Chunks in B never matched → UniqueChunk from B (only in Doc B → preserve as-is)

#     Args:
#         chunks_a:          list of Chunk from Doc A
#         collection_b:      ChromaDB collection for Doc B
#         progress_callback: optional fn(done, total)

#     Returns:
#         (matched_pairs, unique_to_a, unique_to_b)
#     """
#     matched_pairs  = []
#     unique_to_a    = []
#     matched_b_ids  = set()   # track which B chunks have been matched

#     total = len(chunks_a)

#     for i, chunk_a in enumerate(chunks_a):
#         if progress_callback:
#             progress_callback(i + 1, total)

#         # Query Doc B for similar chunks
#         hits = query_similar(chunk_a.text, collection_b, top_k=TOP_K)

#         best = hits[0] if hits else None

#         if best and best["score"] >= SIMILARITY_THRESHOLD:
#             matched_pairs.append(MatchedPair(
#                 chunk_a = {
#                     "text":      chunk_a.text,
#                     "page_nums": str(chunk_a.page_nums),
#                     "chunk_id":  chunk_a.chunk_id,
#                 },
#                 chunk_b = best,
#                 score   = best["score"],
#             ))
#             matched_b_ids.add(str(best["chunk_id"]))
#         else:
#             unique_to_a.append(UniqueChunk(
#                 text      = chunk_a.text,
#                 source    = "doc_a",
#                 page_nums = str(chunk_a.page_nums),
#                 chunk_id  = chunk_a.chunk_id,
#             ))

#     # Find Doc B chunks that were never matched → unique to B
#     all_b = collection_b.get(include=["documents", "metadatas"])
#     unique_to_b = []
#     for doc, meta in zip(all_b["documents"], all_b["metadatas"]):
#         if str(meta["chunk_id"]) not in matched_b_ids:
#             unique_to_b.append(UniqueChunk(
#                 text      = doc,
#                 source    = "doc_b",
#                 page_nums = meta["page_nums"],
#                 chunk_id  = meta["chunk_id"],
#             ))

#     # Sort unique chunks by their original chunk_id to preserve doc order
#     unique_to_a.sort(key=lambda x: x.chunk_id)
#     unique_to_b.sort(key=lambda x: x.chunk_id)

#     return matched_pairs, unique_to_a, unique_to_b


# def match_summary(
#     matched: list[MatchedPair],
#     unique_a: list[UniqueChunk],
#     unique_b: list[UniqueChunk],
# ) -> dict:
#     """Return a summary dict for display in the UI."""
#     return {
#         "matched_pairs":  len(matched),
#         "unique_to_a":    len(unique_a),
#         "unique_to_b":    len(unique_b),
#         "avg_score":      round(
#             sum(p.score for p in matched) / max(len(matched), 1), 3
#         ),
#         "total_sections": len(matched) + len(unique_a) + len(unique_b),
#     }



"""
matcher.py — Step 3: Semantic matching with deduplication + topic grouping

Fixes:
- ❌ Redundancy: skip chunks that are too similar to already-matched ones
- ❌ Just stitching: group chunks by topic so the merger sees the full picture
"""

import chromadb
from embeddings import query_similar
from ingestion import Chunk
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer, util
import torch

# ── Config ────────────────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD  = 0.45   # min score to consider two chunks "same topic"
DEDUP_THRESHOLD       = 0.82   # if two chunks are this similar → skip (duplicate)
TOP_K                 = 3      # how many Doc B candidates to check per Doc A chunk


@dataclass
class MatchedPair:
    chunk_a:  dict
    chunk_b:  dict
    score:    float
    topic_id: int = 0    # which topic group this pair belongs to


@dataclass
class UniqueChunk:
    text:      str
    source:    str
    page_nums: str
    chunk_id:  int
    topic_id:  int = 0


@dataclass
class TopicGroup:
    """
    A group of matched pairs that are all about the same topic.
    Instead of merging pair-by-pair, we merge the whole group at once.
    This is what fixes the "just stitching" problem.
    """
    topic_id: int
    pairs:    list[MatchedPair] = field(default_factory=list)

    def combined_text_a(self) -> str:
        """All Doc A text for this topic combined."""
        return "\n\n".join(p.chunk_a["text"] for p in self.pairs)

    def combined_text_b(self) -> str:
        """All Doc B text for this topic combined."""
        return "\n\n".join(p.chunk_b["text"] for p in self.pairs)


# ── Deduplication ─────────────────────────────────────────────────────────────
def _is_duplicate(text: str, seen_texts: list[str], model: SentenceTransformer) -> bool:
    """
    Check if a chunk is too similar to something we've already matched.
    Uses cosine similarity between embeddings.
    Returns True if this chunk is a duplicate and should be skipped.
    """
    if not seen_texts:
        return False

    new_emb  = model.encode(text, convert_to_tensor=True)
    seen_emb = model.encode(seen_texts, convert_to_tensor=True)
    scores   = util.cos_sim(new_emb, seen_emb)[0]

    return bool(scores.max().item() >= DEDUP_THRESHOLD)


# ── Topic grouping ────────────────────────────────────────────────────────────
def _group_into_topics(
    pairs: list[MatchedPair],
    model: SentenceTransformer,
    group_threshold: float = 0.55,
) -> list[TopicGroup]:
    """
    Group matched pairs by topic similarity.
    Pairs about the same topic get merged together as a unit.

    Example:
      Pair 1: "OSP dashboard approve button"
      Pair 2: "OSP dashboard discontinue action"
      Pair 3: "Segment creation rules"
      → Group 1: [Pair 1, Pair 2]  (both about OSP dashboard)
      → Group 2: [Pair 3]          (about segment creation)
    """
    if not pairs:
        return []

    # Embed all pair texts
    texts      = [p.chunk_a["text"] for p in pairs]
    embeddings = model.encode(texts, convert_to_tensor=True)

    groups     = []
    assigned   = set()

    for i, pair in enumerate(pairs):
        if i in assigned:
            continue

        # Start a new group with this pair
        group = TopicGroup(topic_id=len(groups))
        group.pairs.append(pair)
        pair.topic_id = group.topic_id
        assigned.add(i)

        # Find other pairs similar enough to join this group
        for j, other_pair in enumerate(pairs):
            if j in assigned or j == i:
                continue
            score = util.cos_sim(embeddings[i], embeddings[j]).item()
            if score >= group_threshold:
                other_pair.topic_id = group.topic_id
                group.pairs.append(other_pair)
                assigned.add(j)

        groups.append(group)

    return groups


# ── Main function ─────────────────────────────────────────────────────────────
def find_matches(
    chunks_a:     list[Chunk],
    collection_b: chromadb.Collection,
    progress_callback=None,
) -> tuple[list[TopicGroup], list[UniqueChunk], list[UniqueChunk]]:
    """
    Match Doc A chunks to Doc B chunks, deduplicate, and group by topic.

    Returns:
        (topic_groups, unique_to_a, unique_to_b)
    """
    from embeddings import get_model
    model = get_model()

    matched_pairs  = []
    unique_to_a    = []
    matched_b_ids  = set()
    seen_a_texts   = []   # for deduplication

    total = len(chunks_a)

    for i, chunk_a in enumerate(chunks_a):
        if progress_callback:
            progress_callback(i + 1, total)

        # Skip if this chunk is too similar to one we already matched
        if _is_duplicate(chunk_a.text, seen_a_texts, model):
            continue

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
            seen_a_texts.append(chunk_a.text)
            matched_b_ids.add(str(best["chunk_id"]))
        else:
            unique_to_a.append(UniqueChunk(
                text      = chunk_a.text,
                source    = "doc_a",
                page_nums = str(chunk_a.page_nums),
                chunk_id  = chunk_a.chunk_id,
            ))

    # Find unmatched Doc B chunks
    all_b      = collection_b.get(include=["documents", "metadatas"])
    unique_to_b = []
    seen_b_texts = []

    for doc, meta in zip(all_b["documents"], all_b["metadatas"]):
        if str(meta["chunk_id"]) not in matched_b_ids:
            # Deduplicate unique B chunks too
            if not _is_duplicate(doc, seen_b_texts, model):
                unique_to_b.append(UniqueChunk(
                    text      = doc,
                    source    = "doc_b",
                    page_nums = meta["page_nums"],
                    chunk_id  = meta["chunk_id"],
                ))
                seen_b_texts.append(doc)

    # Sort uniques by chunk order
    unique_to_a.sort(key=lambda x: x.chunk_id)
    unique_to_b.sort(key=lambda x: x.chunk_id)

    # Group matched pairs by topic
    topic_groups = _group_into_topics(matched_pairs, model)

    return topic_groups, unique_to_a, unique_to_b


def match_summary(
    topic_groups: list[TopicGroup],
    unique_a: list[UniqueChunk],
    unique_b: list[UniqueChunk],
) -> dict:
    total_pairs = sum(len(g.pairs) for g in topic_groups)
    return {
        "topic_groups":   len(topic_groups),
        "matched_pairs":  total_pairs,
        "unique_to_a":    len(unique_a),
        "unique_to_b":    len(unique_b),
        "total_sections": len(topic_groups) + len(unique_a) + len(unique_b),
        "avg_score":      round(
            sum(p.score for g in topic_groups for p in g.pairs) / max(total_pairs, 1), 3
        ),
    }
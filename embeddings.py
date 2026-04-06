"""
embeddings.py — Step 2: Embeddings + Vector DB
Uses sentence-transformers (local, free) to embed chunks.
Stores in ChromaDB (local disk, persistent across runs).
Processes in small batches so 8GB RAM is never overwhelmed.
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from ingestion import Chunk
import os

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL  = "all-MiniLM-L6-v2"   # 80MB model, fast, great for semantic search
BATCH_SIZE   = 32                    # embed 32 chunks at a time → safe on 8GB RAM
DB_PATH      = "./chroma_db"         # persisted to disk so re-runs skip re-embedding


# ── Singleton model loader ────────────────────────────────────────────────────
_model = None

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


# ── ChromaDB client ───────────────────────────────────────────────────────────
def get_client() -> chromadb.Client:
    return chromadb.PersistentClient(
        path=DB_PATH,
        settings=Settings(anonymized_telemetry=False),
    )


# ── Main functions ────────────────────────────────────────────────────────────
def embed_and_store(
    chunks: list[Chunk],
    collection_name: str,
    progress_callback=None,
    reset: bool = True,
) -> chromadb.Collection:
    """
    Embed all chunks in batches and store in ChromaDB.
    
    Args:
        chunks:            list of Chunk objects from ingestion.py
        collection_name:   "doc_a" or "doc_b"
        progress_callback: optional fn(done, total) for UI progress bar
        reset:             if True, drop + recreate the collection (fresh run)
    
    Returns:
        ChromaDB collection ready for querying
    """
    client = get_client()
    model  = get_model()

    # Fresh collection for this run
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},   # cosine similarity for semantic search
    )

    total = len(chunks)
    done  = 0

    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]

        texts = [c.text for c in batch]
        ids   = [f"{collection_name}_chunk_{c.chunk_id}" for c in batch]
        metas = [
            {
                "source":    c.source,
                "page_nums": str(c.page_nums),
                "chunk_id":  c.chunk_id,
            }
            for c in batch
        ]

        # Encode batch → list of float vectors
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.add(
            ids        = ids,
            documents  = texts,
            embeddings = embeddings,
            metadatas  = metas,
        )

        done += len(batch)
        if progress_callback:
            progress_callback(done, total)

    return collection


def query_similar(
    query_text: str,
    collection: chromadb.Collection,
    top_k: int = 3,
) -> list[dict]:
    """
    Find the top-K most semantically similar chunks in a collection.
    Returns list of dicts with keys: text, score, page_nums, chunk_id
    """
    model = get_model()
    query_vec = model.encode([query_text]).tolist()

    results = collection.query(
        query_embeddings = query_vec,
        n_results        = top_k,
        include          = ["documents", "distances", "metadatas"],
    )

    hits = []
    for doc, dist, meta in zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0],
    ):
        hits.append({
            "text":      doc,
            "score":     1 - dist,      # cosine distance → similarity score
            "page_nums": meta["page_nums"],
            "chunk_id":  meta["chunk_id"],
        })

    return hits


def clear_db():
    """Wipe the entire vector DB (for fresh reruns)."""
    import shutil
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
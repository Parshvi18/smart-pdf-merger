"""
merger.py — Step 4: PM-style merge using Mistral API
Sends each matched pair to Mistral's cloud AI.
No Ollama needed — runs on Mistral's servers, zero load on your PC.
"""

import requests
import time
from matcher import MatchedPair, UniqueChunk

# ── Config ────────────────────────────────────────────────────────────────────
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
MODEL           = "mistral-small-latest"   # free tier model
MAX_RETRIES     = 3
TIMEOUT         = 60   # seconds


# ── Prompts ───────────────────────────────────────────────────────────────────
MERGE_PROMPT = """You are a senior product manager merging two versions of the same section.

SECTION FROM DOCUMENT A:
{text_a}

SECTION FROM DOCUMENT B:
{text_b}

Your task:
- Merge both into ONE clear, concise section
- Remove ALL redundancy (never repeat the same idea)
- Combine similar ideas into a single explanation
- If both say the same thing → unify into one better sentence
- If one has better detail → prefer it
- Maintain a logical flow
- Use short paragraphs or bullet points if helpful

IMPORTANT:
- Do NOT repeat information
- Do NOT create multiple headings for same idea
- Output should feel like written by ONE person

Write ONLY the merged section, nothing else:"""

UNIQUE_PROMPT = """You are a product manager refining a document section.

SECTION:
{text}

- Clean and rewrite for clarity
- Remove minor repetition inside the text
- Keep important information only
- Make it concise and readable

Return ONLY the improved section."""


# ── Mistral API caller ────────────────────────────────────────────────────────
def _call_mistral(prompt: str, api_key: str) -> str:
    """
    Send a prompt to Mistral API and get back the response text.
    Has retry logic in case of temporary failures.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",   # this is where your API key is used
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       MODEL,
        "temperature": 0.2,      # low = more consistent, factual output
        "max_tokens":  1024,     # max words in response per section
        "messages": [
            {"role": "user", "content": prompt}
        ],
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(
                MISTRAL_API_URL,
                headers = headers,
                json    = payload,
                timeout = TIMEOUT,
            )

            # If key is wrong or expired
            if r.status_code == 401:
                return "[❌ Invalid API key — please check your Mistral API key]"

            # If rate limited
            if r.status_code == 429:
                wait = 10 * attempt
                time.sleep(wait)
                continue

            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()

        except Exception as e:
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 3)
            else:
                return f"[Merge failed: {e}]"


def check_mistral(api_key: str) -> bool:
    """Quick check to verify the API key works."""
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        }
        payload = {
            "model":      MODEL,
            "max_tokens": 10,
            "messages":   [{"role": "user", "content": "Hi"}],
        }
        r = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=10)
        return r.status_code == 200
    except Exception:
        return False

def final_cleanup(full_text: str, api_key: str) -> str:
    prompt = f"""
You are a senior product manager finalizing a document.

Rewrite the following document into a clean, structured, non-redundant version.

Goals:
- Remove repetition across sections
- Merge similar sections together
- Organize into clear headings
- Improve flow and readability
- Keep all important information

Document:
{full_text}

Return ONLY the final cleaned document.
"""
    return _call_mistral(prompt, api_key)

# ── Main merge pipeline ───────────────────────────────────────────────────────
def merge_all(
    matched_pairs:     list[MatchedPair],
    unique_to_a:       list[UniqueChunk],
    unique_to_b:       list[UniqueChunk],
    api_key:           str,
    doc_type:          str = "General / Mixed",
    progress_callback  = None,
) -> str:
    """
    Merge all sections into one final unified document.

    Order:
    1. Matched pairs  — sections found in both docs → merged by AI
    2. Unique to A    — only in Doc A → polished by AI
    3. Unique to B    — only in Doc B → polished by AI

    Returns the full merged document as a Markdown string.
    """
    total    = len(matched_pairs) + len(unique_to_a) + len(unique_to_b)
    done     = 0
    sections = []

    # ── Phase 1: Merge matched pairs ─────────────────────────────────────────
    if matched_pairs:
        sections.append("## Merged Content\n")

    sorted_pairs = sorted(matched_pairs, key=lambda p: p.chunk_a["chunk_id"])

    for pair in sorted_pairs:
        done += 1
        if progress_callback:
            progress_callback(done, total, f"Merging section {done} of {total}")

        prompt = MERGE_PROMPT.format(
            text_a = pair.chunk_a["text"],
            text_b = pair.chunk_b["text"],
        )
        merged = _call_mistral(prompt, api_key)
        sections.append(merged + "\n")

    # ── Phase 2: Unique to Doc A ──────────────────────────────────────────────
    if unique_to_a:
        sections.append("\n## Additional Content from Document A\n")
        for chunk in unique_to_a:
            done += 1
            if progress_callback:
                progress_callback(done, total, f"Polishing section {done} of {total}")

            prompt  = UNIQUE_PROMPT.format(text=chunk.text)
            cleaned = _call_mistral(prompt, api_key)
            sections.append(cleaned + "\n")

    # ── Phase 3: Unique to Doc B ──────────────────────────────────────────────
    if unique_to_b:
        sections.append("\n## Additional Content from Document B\n")
        for chunk in unique_to_b:
            done += 1
            if progress_callback:
                progress_callback(done, total, f"Polishing section {done} of {total}")

            prompt  = UNIQUE_PROMPT.format(text=chunk.text)
            cleaned = _call_mistral(prompt, api_key)
            sections.append(cleaned + "\n")

    final_doc = "\n".join(sections)

    #  FINAL GLOBAL CLEANUP
    final_doc = final_cleanup(final_doc, api_key)

    return final_doc
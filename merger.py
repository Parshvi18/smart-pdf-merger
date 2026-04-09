# """
# merger.py — Step 4: PM-style merge using Mistral API
# Sends each matched pair to Mistral's cloud AI.
# No Ollama needed — runs on Mistral's servers, zero load on your PC.
# """

# import requests
# import time
# from matcher import MatchedPair, UniqueChunk

# # ── Config ────────────────────────────────────────────────────────────────────
# MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
# MODEL           = "mistral-small-latest"   # free tier model
# MAX_RETRIES     = 3
# TIMEOUT         = 60   # seconds


# # ── Prompts ───────────────────────────────────────────────────────────────────
# MERGE_PROMPT = """You are a senior product manager merging two versions of the same section.

# SECTION FROM DOCUMENT A:
# {text_a}

# SECTION FROM DOCUMENT B:
# {text_b}

# Your task:
# - Merge both into ONE clear, concise section
# - Remove ALL redundancy (never repeat the same idea)
# - Combine similar ideas into a single explanation
# - If both say the same thing → unify into one better sentence
# - If one has better detail → prefer it
# - Maintain a logical flow
# - Use short paragraphs or bullet points if helpful

# IMPORTANT:
# - Do NOT repeat information
# - Do NOT create multiple headings for same idea
# - Output should feel like written by ONE person

# Write ONLY the merged section, nothing else:"""

# UNIQUE_PROMPT = """You are a product manager refining a document section.

# SECTION:
# {text}

# - Clean and rewrite for clarity
# - Remove minor repetition inside the text
# - Keep important information only
# - Make it concise and readable

# Return ONLY the improved section."""


# # ── Mistral API caller ────────────────────────────────────────────────────────
# def _call_mistral(prompt: str, api_key: str) -> str:
#     """
#     Send a prompt to Mistral API and get back the response text.
#     Has retry logic in case of temporary failures.
#     """
#     headers = {
#         "Authorization": f"Bearer {api_key}",   # this is where your API key is used
#         "Content-Type":  "application/json",
#     }
#     payload = {
#         "model":       MODEL,
#         "temperature": 0.2,      # low = more consistent, factual output
#         "max_tokens":  1024,     # max words in response per section
#         "messages": [
#             {"role": "user", "content": prompt}
#         ],
#     }

#     for attempt in range(1, MAX_RETRIES + 1):
#         try:
#             r = requests.post(
#                 MISTRAL_API_URL,
#                 headers = headers,
#                 json    = payload,
#                 timeout = TIMEOUT,
#             )

#             # If key is wrong or expired
#             if r.status_code == 401:
#                 return "[❌ Invalid API key — please check your Mistral API key]"

#             # If rate limited
#             if r.status_code == 429:
#                 wait = 10 * attempt
#                 time.sleep(wait)
#                 continue

#             r.raise_for_status()
#             return r.json()["choices"][0]["message"]["content"].strip()

#         except Exception as e:
#             if attempt < MAX_RETRIES:
#                 time.sleep(attempt * 3)
#             else:
#                 return f"[Merge failed: {e}]"


# def check_mistral(api_key: str) -> bool:
#     """Quick check to verify the API key works."""
#     try:
#         headers = {
#             "Authorization": f"Bearer {api_key}",
#             "Content-Type":  "application/json",
#         }
#         payload = {
#             "model":      MODEL,
#             "max_tokens": 10,
#             "messages":   [{"role": "user", "content": "Hi"}],
#         }
#         r = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=10)
#         return r.status_code == 200
#     except Exception:
#         return False

# def final_cleanup(full_text: str, api_key: str) -> str:
#     prompt = f"""
# You are a senior product manager finalizing a document.

# Rewrite the following document into a clean, structured, non-redundant version.

# Goals:
# - Remove repetition across sections
# - Merge similar sections together
# - Organize into clear headings
# - Improve flow and readability
# - Keep all important information

# Document:
# {full_text}

# Return ONLY the final cleaned document.
# """
#     return _call_mistral(prompt, api_key)

# # ── Main merge pipeline ───────────────────────────────────────────────────────
# def merge_all(
#     matched_pairs:     list[MatchedPair],
#     unique_to_a:       list[UniqueChunk],
#     unique_to_b:       list[UniqueChunk],
#     api_key:           str,
#     doc_type:          str = "General / Mixed",
#     progress_callback  = None,
# ) -> str:
#     """
#     Merge all sections into one final unified document.

#     Order:
#     1. Matched pairs  — sections found in both docs → merged by AI
#     2. Unique to A    — only in Doc A → polished by AI
#     3. Unique to B    — only in Doc B → polished by AI

#     Returns the full merged document as a Markdown string.
#     """
#     total    = len(matched_pairs) + len(unique_to_a) + len(unique_to_b)
#     done     = 0
#     sections = []

#     # ── Phase 1: Merge matched pairs ─────────────────────────────────────────
#     if matched_pairs:
#         sections.append("## Merged Content\n")

#     sorted_pairs = sorted(matched_pairs, key=lambda p: p.chunk_a["chunk_id"])

#     for pair in sorted_pairs:
#         done += 1
#         if progress_callback:
#             progress_callback(done, total, f"Merging section {done} of {total}")

#         prompt = MERGE_PROMPT.format(
#             text_a = pair.chunk_a["text"],
#             text_b = pair.chunk_b["text"],
#         )
#         merged = _call_mistral(prompt, api_key)
#         sections.append(merged + "\n")

#     # ── Phase 2: Unique to Doc A ──────────────────────────────────────────────
#     if unique_to_a:
#         sections.append("\n## Additional Content from Document A\n")
#         for chunk in unique_to_a:
#             done += 1
#             if progress_callback:
#                 progress_callback(done, total, f"Polishing section {done} of {total}")

#             prompt  = UNIQUE_PROMPT.format(text=chunk.text)
#             cleaned = _call_mistral(prompt, api_key)
#             sections.append(cleaned + "\n")

#     # ── Phase 3: Unique to Doc B ──────────────────────────────────────────────
#     if unique_to_b:
#         sections.append("\n## Additional Content from Document B\n")
#         for chunk in unique_to_b:
#             done += 1
#             if progress_callback:
#                 progress_callback(done, total, f"Polishing section {done} of {total}")

#             prompt  = UNIQUE_PROMPT.format(text=chunk.text)
#             cleaned = _call_mistral(prompt, api_key)
#             sections.append(cleaned + "\n")

#     final_doc = "\n".join(sections)

#     #  FINAL GLOBAL CLEANUP
#     final_doc = final_cleanup(final_doc, api_key)

#     return final_doc



"""
merger.py — Step 4: True PM-style merge (not just stitching)

Fixes all 5 problems:
✅ 1. Dedup already done in matcher — no repeated content fed to AI
✅ 2. Merges whole topic groups at once — not pair by pair
✅ 3. Final structure pass — reorganizes into proper PM sections
✅ 4. Cleanup pass — strips markdown artifacts, fixes formatting
✅ 5. Prioritization — prompt teaches AI to weight rules > definitions > examples
"""

import requests
import time
import re
from matcher import TopicGroup, UniqueChunk

# ── Config ────────────────────────────────────────────────────────────────────
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
MODEL           = "mistral-small-latest"
MAX_RETRIES     = 3
TIMEOUT         = 90


# ── Prompts ───────────────────────────────────────────────────────────────────

# Used for merging a full topic group (all related content at once)
TOPIC_MERGE_PROMPT = """You are a senior product manager writing a final specification document.

You have been given ALL content about ONE specific topic from two documents.
Your job is to write ONE clean, unified section about this topic.

CONTENT FROM DOCUMENT A:
{text_a}

CONTENT FROM DOCUMENT B:
{text_b}

Rules for writing the merged section:
1. Write as ONE unified section — not "Doc A says... Doc B says..."
2. PRIORITIZE content in this order:
   - 🔴 Business rules and constraints (most important — keep all of them)
   - 🟡 Workflows and processes (keep, compress if repeated)
   - 🟢 Definitions and concepts (keep once, remove duplicates)
   - ⚪ Examples (keep only 1-2 best examples, remove rest)
3. If both docs say the same thing differently → write it ONCE in the clearest way
4. If they contradict → pick the more specific/detailed version
5. Use this format:
   ### [Topic Name]
   [1-2 sentence summary of what this section covers]

   **Key Rules:**
   - rule 1
   - rule 2

   **How it works:**
   [workflow or process description]

   **Notes:**
   [any edge cases or important caveats]

Write ONLY the merged section. No preamble. No "Here is the merged section:". Just the content."""


# Used for unique chunks (content only in one doc)
UNIQUE_PROMPT = """You are a senior product manager writing a specification document.

Clean up this section for inclusion in a final document:

{text}

Rules:
1. Fix any broken formatting or awkward phrasing
2. Keep ALL information — do not remove content
3. PRIORITIZE: rules > workflows > definitions > examples
4. Use clean Markdown: ### heading, **bold** for labels, - for bullets
5. Remove any raw code artifacts like backtick markdown labels

Write ONLY the cleaned section. No preamble."""


# Used ONCE at the end to reorganize the entire document
STRUCTURE_PASS_PROMPT = """You are a senior product manager doing a final review of a merged specification document.

The document below was created by merging two source documents section by section.
Your job is to reorganize it into a clean, professional PM document.

MERGED CONTENT:
{content}

Reorganize this into the following structure:
# [Document Title — infer from content]

## 1. Overview
[2-3 sentence summary of what this document covers]

## 2. Key Concepts & Definitions
[All definitions and concepts, each defined once]

## 3. Business Rules & Constraints
[All rules clearly listed — this is the most important section]

## 4. Workflows & Processes
[Step by step workflows, approvals, actions]

## 5. Dashboard & UI Actions
[Any UI actions, buttons, statuses if present]

## 6. Edge Cases & Special Scenarios
[Exceptions, special cases, error conditions]

## 7. Summary
[Brief closing summary]

Rules:
- Remove ALL redundancy — if something appears twice, keep only the best version
- Do NOT add fake information — only reorganize what exists
- Every section must have content — if a section has nothing, skip it
- Keep all business rules — do not compress or remove rules
- Write in a clear, professional tone throughout

Write the complete reorganized document:"""


# ── Mistral API caller ────────────────────────────────────────────────────────
def _call_mistral(prompt: str, api_key: str, max_tokens: int = 1500) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       MODEL,
        "temperature": 0.15,       # very low — we want consistent, factual output
        "max_tokens":  max_tokens,
        "messages":    [{"role": "user", "content": prompt}],
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(
                MISTRAL_API_URL,
                headers = headers,
                json    = payload,
                timeout = TIMEOUT,
            )
            if r.status_code == 401:
                return "[❌ Invalid API key]"
            if r.status_code == 429:
                time.sleep(15 * attempt)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 4)
            else:
                return f"[Section merge failed: {e}]"


def check_mistral(api_key: str) -> bool:
    try:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {"model": MODEL, "max_tokens": 5, "messages": [{"role": "user", "content": "Hi"}]}
        r = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=10)
        return r.status_code == 200
    except Exception:
        return False


# ── Cleanup ───────────────────────────────────────────────────────────────────
def _cleanup(text: str) -> str:
    """
    Fix raw text artifacts that appear in AI output.
    Fixes problem ❌4 — broken formatting and markdown artifacts.
    """
    # Remove lines that are just "markdown" or "```" artifacts
    text = re.sub(r'^```\w*\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^```\s*$', '', text, flags=re.MULTILINE)

    # Remove repeated consecutive blank lines (max 1 blank line)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Remove repeated consecutive identical headings
    lines      = text.split('\n')
    seen_lines = []
    prev_line  = None
    for line in lines:
        stripped = line.strip()
        # Skip if exact same heading repeated back to back
        if stripped.startswith('#') and stripped == prev_line:
            continue
        seen_lines.append(line)
        if stripped:
            prev_line = stripped

    return '\n'.join(seen_lines).strip()


# ── Main merge pipeline ───────────────────────────────────────────────────────
def merge_all(
    topic_groups:      list[TopicGroup],
    unique_to_a:       list[UniqueChunk],
    unique_to_b:       list[UniqueChunk],
    api_key:           str,
    doc_type:          str = "General / Mixed",
    progress_callback  = None,
) -> str:
    """
    Full merge pipeline:
    Phase 1 — Merge each topic group as a whole unit
    Phase 2 — Clean and add unique sections
    Phase 3 — Final structure pass to reorganize entire document
    Phase 4 — Final cleanup of artifacts
    """
    total    = len(topic_groups) + len(unique_to_a) + len(unique_to_b) + 1  # +1 for structure pass
    done     = 0
    raw_sections = []

    # ── Phase 1: Merge topic groups ───────────────────────────────────────────
    # Each group contains all related matched pairs merged together at once
    # This fixes ❌2 — no more pair-by-pair stitching
    for group in topic_groups:
        done += 1
        if progress_callback:
            progress_callback(done, total, f"Merging topic {done} of {len(topic_groups)} ({len(group.pairs)} related chunks)")

        prompt = TOPIC_MERGE_PROMPT.format(
            text_a = group.combined_text_a(),
            text_b = group.combined_text_b(),
        )
        merged = _call_mistral(prompt, api_key, max_tokens=1500)
        raw_sections.append(_cleanup(merged))

    # ── Phase 2: Unique sections ──────────────────────────────────────────────
    for chunk in unique_to_a + unique_to_b:
        done += 1
        source_label = "A" if chunk.source == "doc_a" else "B"
        if progress_callback:
            progress_callback(done, total, f"Polishing unique section from Doc {source_label} ({done - len(topic_groups)} of {len(unique_to_a) + len(unique_to_b)})")

        prompt  = UNIQUE_PROMPT.format(text=chunk.text)
        cleaned = _call_mistral(prompt, api_key, max_tokens=1000)
        raw_sections.append(_cleanup(cleaned))

    # ── Phase 3: Structure pass ───────────────────────────────────────────────
    # Send ALL merged sections to AI once more to reorganize into proper PM structure
    # This fixes ❌3 — weak structure with scattered repeated headings
    if progress_callback:
        progress_callback(total, total, "Final structure pass — reorganizing into PM document format...")

    combined_raw = "\n\n---\n\n".join(raw_sections)

    # If content is very large, truncate for structure pass (keep first 12000 chars)
    if len(combined_raw) > 12000:
        combined_raw = combined_raw[:12000] + "\n\n[... additional content truncated for reorganization ...]"

    final_structured = _call_mistral(
        STRUCTURE_PASS_PROMPT.format(content=combined_raw),
        api_key,
        max_tokens = 3000,   # larger — this is the full final document
    )

    # ── Phase 4: Final cleanup ────────────────────────────────────────────────
    return _cleanup(final_structured)
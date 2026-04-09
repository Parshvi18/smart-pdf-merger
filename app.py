# """
# app.py — Smart PDF Merger (Mistral API version)
# Full RAG pipeline — no Ollama needed.
# AI merging runs on Mistral's servers, everything else runs locally.
# """

# import streamlit as st
# import tempfile
# import os
# import time

# # Load .env file if it exists (so user can store key there instead of typing it)
# try:
#     from dotenv import load_dotenv
#     load_dotenv()
# except ImportError:
#     pass  # dotenv is optional

# from ingestion  import ingest_pdf, get_pdf_page_count
# from embeddings import embed_and_store, clear_db
# from matcher    import find_matches, match_summary
# from merger     import merge_all, check_mistral
# from output     import markdown_to_pdf

# # ── Page config ───────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title = "Smart PDF Merger",
#     page_icon  = "🧠",
#     layout     = "wide",
# )

# # ── Styles ────────────────────────────────────────────────────────────────────
# st.markdown("""
# <style>
#   .stButton > button {
#     background: linear-gradient(135deg, #6366f1, #8b5cf6);
#     color: white; border: none; border-radius: 10px;
#     padding: 0.6rem 1.6rem; font-weight: 600;
#     font-size: 1rem; width: 100%;
#   }
#   .stButton > button:hover { opacity: 0.88; }
#   .stButton > button:disabled { opacity: 0.4; }
#   .metric-box {
#     border: 1px solid #e2e8f0; border-radius: 10px;
#     padding: 1rem; text-align: center;
#   }
#   .stat-num { font-size: 2rem; font-weight: 700; color: #6366f1; }
#   .stat-lbl { font-size: 0.8rem; color: #64748b; }
#   .status-ok  { color: #16a34a; font-weight: 600; }
#   .status-err { color: #dc2626; font-weight: 600; }
#   .info-box {
#     background: #f0f9ff; border-left: 4px solid #6366f1;
#     border-radius: 6px; padding: 0.8rem 1rem;
#     font-size: 0.9rem; margin-bottom: 1rem;
#   }
#   h1 { color: #4f46e5 !important; }
# </style>
# """, unsafe_allow_html=True)

# # ── Header ────────────────────────────────────────────────────────────────────
# st.title("🧠 Smart PDF Merger")
# st.markdown("Full RAG pipeline: **chunk → embed → match → merge**. AI powered by Mistral API. Built for huge PDFs.")
# st.divider()

# # ── Sidebar ───────────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.header("⚙️ Settings")

#     # API key — check .env first, then let user type it
#     env_key = os.environ.get("MISTRAL_API_KEY", "")

#     st.markdown("**🔑 Mistral API Key**")
#     api_key = st.text_input(
#         "Paste your key here",
#         value       = env_key,
#         type        = "password",
#         placeholder = "xxxxxxxxxxxxxxxxxxxxxxxx",
#         label_visibility = "collapsed",
#     )
#     st.caption("Get a free key at [console.mistral.ai](https://console.mistral.ai)")

#     # Validate key
#     key_valid = False
#     if api_key:
#         if len(api_key) > 10:
#             key_valid = True
#             st.markdown('<p class="status-ok">✅ API key entered</p>', unsafe_allow_html=True)
#         else:
#             st.markdown('<p class="status-err">❌ Key looks too short</p>', unsafe_allow_html=True)
#     else:
#         st.markdown('<p class="status-err">❌ No API key</p>', unsafe_allow_html=True)

#     st.divider()

#     st.markdown("**📄 Document Type**")
#     doc_type = st.selectbox("Type", [
#         "Product Requirements (PRD)",
#         "Research / Reports",
#         "Technical Specs",
#         "General / Mixed",
#     ])

#     st.divider()

#     st.markdown("**🔧 Advanced**")
#     similarity_threshold = st.slider(
#         "Similarity threshold",
#         min_value = 0.2,
#         max_value = 0.8,
#         value     = 0.45,
#         step      = 0.05,
#         help      = "Higher = stricter matching. Lower = more sections get merged together."
#     )

#     if st.button("🗑️ Clear embedding cache"):
#         clear_db()
#         st.success("Cache cleared!")

#     st.divider()

#     # How to get API key guide
#     with st.expander("🆘 How to get a free API key"):
#         st.markdown("""
# 1. Go to [console.mistral.ai](https://console.mistral.ai)
# 2. Click **Sign Up** (free, no credit card)
# 3. Go to **API Keys** on the left
# 4. Click **Create new key**
# 5. Copy and paste it above
#         """)

#     with st.expander("💾 Save key permanently (.env)"):
#         st.markdown("""
# Create a file called `.env` in your project folder and add:
# ```
# MISTRAL_API_KEY=your_key_here
# ```
# The app will load it automatically next time.
#         """)

# # ── File Upload ───────────────────────────────────────────────────────────────
# col1, col2 = st.columns(2)
# with col1:
#     st.markdown("**📄 Document A**")
#     file_a = st.file_uploader(
#         "Upload first PDF", type="pdf", key="a",
#         label_visibility="collapsed"
#     )
#     if file_a:
#         size_mb = round(file_a.size / 1024 / 1024, 1)
#         st.caption(f"📎 {file_a.name} — {size_mb} MB")

# with col2:
#     st.markdown("**📄 Document B**")
#     file_b = st.file_uploader(
#         "Upload second PDF", type="pdf", key="b",
#         label_visibility="collapsed"
#     )
#     if file_b:
#         size_mb = round(file_b.size / 1024 / 1024, 1)
#         st.caption(f"📎 {file_b.name} — {size_mb} MB")

# # ── Status messages ───────────────────────────────────────────────────────────
# st.divider()
# if not api_key:
#     st.warning("👈 Paste your Mistral API key in the sidebar to get started.")
# elif not key_valid:
#     st.warning("👈 Your API key looks incorrect — please check it.")
# elif not (file_a and file_b):
#     st.info("📂 Upload both PDF documents above to begin.")

# # ── Run button ────────────────────────────────────────────────────────────────
# can_run = bool(file_a and file_b and key_valid)
# run     = st.button("✨ Start Smart Merge", disabled=not can_run)

# # ── Pipeline ──────────────────────────────────────────────────────────────────
# if run:
#     t_start = time.time()

#     # First verify the API key actually works
#     with st.spinner("Verifying API key..."):
#         if not check_mistral(api_key):
#             st.error("❌ Could not connect to Mistral API. Please check your API key.")
#             st.stop()

#     # Save uploaded files to temp files on disk
#     # (Streamlit uploads live in memory — we need them on disk for pdfplumber)
#     with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as ta:
#         ta.write(file_a.read())
#         path_a = ta.name

#     with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tb:
#         tb.write(file_b.read())
#         path_b = tb.name

#     try:

#         # ── STEP 1: Ingestion ─────────────────────────────────────────────────
#         st.markdown("---")
#         st.markdown("### ① PDF Ingestion + Chunking")
#         st.caption("Reading your PDFs page by page and cutting into overlapping chunks...")

#         prog1a = st.progress(0, text="Reading Document A...")
#         prog1b = st.progress(0, text="Reading Document B...")

#         pages_a = get_pdf_page_count(path_a)
#         pages_b = get_pdf_page_count(path_b)
#         st.caption(f"Doc A: **{pages_a} pages** | Doc B: **{pages_b} pages**")

#         chunks_a = ingest_pdf(
#             path_a, "doc_a",
#             progress_callback = lambda cur, tot: prog1a.progress(
#                 cur / tot,
#                 text = f"Doc A — reading page {cur} of {tot}..."
#             ),
#         )
#         prog1a.progress(1.0, text=f"✅ Doc A done — {len(chunks_a)} chunks created")

#         chunks_b = ingest_pdf(
#             path_b, "doc_b",
#             progress_callback = lambda cur, tot: prog1b.progress(
#                 cur / tot,
#                 text = f"Doc B — reading page {cur} of {tot}..."
#             ),
#         )
#         prog1b.progress(1.0, text=f"✅ Doc B done — {len(chunks_b)} chunks created")

#         # ── STEP 2: Embeddings ────────────────────────────────────────────────
#         st.markdown("---")
#         st.markdown("### ② Embeddings + Vector DB")
#         st.caption("Converting text chunks into numbers (vectors) so we can search by meaning...")

#         prog2a = st.progress(0, text="Embedding Doc A...")
#         prog2b = st.progress(0, text="Embedding Doc B...")

#         col_a = embed_and_store(
#             chunks_a, "doc_a",
#             progress_callback = lambda d, t: prog2a.progress(
#                 d / t,
#                 text = f"Embedding Doc A — {d} of {t} chunks done"
#             ),
#         )
#         prog2a.progress(1.0, text="✅ Doc A embedded and stored")

#         col_b = embed_and_store(
#             chunks_b, "doc_b",
#             progress_callback = lambda d, t: prog2b.progress(
#                 d / t,
#                 text = f"Embedding Doc B — {d} of {t} chunks done"
#             ),
#         )
#         prog2b.progress(1.0, text="✅ Doc B embedded and stored")

#         # ── STEP 3: Semantic Matching ─────────────────────────────────────────
#         st.markdown("---")
#         st.markdown("### ③ Semantic Matching")
#         st.caption("Finding which sections from Doc A and Doc B are about the same topic...")

#         prog3 = st.progress(0, text="Matching sections...")

#         import matcher as _m
#         _m.SIMILARITY_THRESHOLD = similarity_threshold

#         matched, unique_a, unique_b = find_matches(
#             chunks_a, col_b,
#             progress_callback = lambda d, t: prog3.progress(
#                 d / t,
#                 text = f"Matching — checked {d} of {t} chunks from Doc A"
#             ),
#         )
#         prog3.progress(1.0, text="✅ Matching complete")

#         # Show match stats in nice boxes
#         summary = match_summary(matched, unique_a, unique_b)
#         m1, m2, m3, m4 = st.columns(4)
#         m1.markdown(f'<div class="metric-box"><div class="stat-num">{summary["matched_pairs"]}</div><div class="stat-lbl">Matched pairs<br>(same topic in both)</div></div>', unsafe_allow_html=True)
#         m2.markdown(f'<div class="metric-box"><div class="stat-num">{summary["unique_to_a"]}</div><div class="stat-lbl">Unique to Doc A<br>(only in A)</div></div>', unsafe_allow_html=True)
#         m3.markdown(f'<div class="metric-box"><div class="stat-num">{summary["unique_to_b"]}</div><div class="stat-lbl">Unique to Doc B<br>(only in B)</div></div>', unsafe_allow_html=True)
#         m4.markdown(f'<div class="metric-box"><div class="stat-num">{summary["avg_score"]}</div><div class="stat-lbl">Avg similarity<br>score</div></div>', unsafe_allow_html=True)

#         # ── STEP 4: AI Merge ──────────────────────────────────────────────────
#         st.markdown("---")
#         st.markdown("### ④ PM-Style Merge via Mistral AI")
#         st.caption("Sending each matched pair to Mistral AI to synthesize into one unified section...")

#         total_sections = summary["total_sections"]
#         prog4          = st.progress(0, text="Starting AI merge...")
#         current_label  = st.empty()

#         def merge_progress(done, total, label):
#             prog4.progress(done / total, text=f"{label}")
#             current_label.caption(f"🤖 Mistral is working on: {label}")

#         merged_text = merge_all(
#             matched_pairs    = matched,
#             unique_to_a      = unique_a,
#             unique_to_b      = unique_b,
#             api_key          = api_key,
#             doc_type         = doc_type,
#             progress_callback= merge_progress,
#         )

#         prog4.progress(1.0, text="✅ AI merge complete")
#         current_label.empty()

#         # ── Results ───────────────────────────────────────────────────────────
#         elapsed = round(time.time() - t_start)
#         st.markdown("---")
#         st.success(f"✅ All done in {elapsed} seconds! {total_sections} sections processed.")

#         st.subheader("📝 Your Merged Document")
#         with st.expander("Click to read the full merged document", expanded=True):
#             st.markdown(merged_text)

#         # Generate PDF and offer downloads
#         st.divider()
#         st.markdown("**⬇️ Download your merged document:**")
#         pdf_bytes = markdown_to_pdf(merged_text, title="Smart Merged Document")

#         dl1, dl2 = st.columns(2)
#         with dl1:
#             st.download_button(
#                 label             = "⬇️ Download as PDF",
#                 data              = pdf_bytes,
#                 file_name         = "merged_document.pdf",
#                 mime              = "application/pdf",
#                 use_container_width = True,
#             )
#         with dl2:
#             st.download_button(
#                 label             = "⬇️ Download as Markdown",
#                 data              = merged_text.encode(),
#                 file_name         = "merged_document.md",
#                 mime              = "text/markdown",
#                 use_container_width = True,
#             )

#     finally:
#         # Always delete temp files even if something crashes
#         try:
#             os.unlink(path_a)
#             os.unlink(path_b)
#         except Exception:
#             pass


"""
app.py — Smart PDF Merger (improved — true PM-style merge)
Full RAG pipeline with:
- Deduplication (no repeated content)
- Topic grouping (merges related chunks together)
- Structure pass (proper PM document format)
- Cleanup (no raw artifacts)
- Prioritization (rules > workflows > definitions > examples)
"""

import streamlit as st
import tempfile
import os
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from ingestion  import ingest_pdf, get_pdf_page_count
from embeddings import embed_and_store, clear_db
from matcher    import find_matches, match_summary
from merger     import merge_all, check_mistral
from output     import markdown_to_pdf

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Smart PDF Merger", page_icon="🧠", layout="wide")

st.markdown("""
<style>
  .stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white; border: none; border-radius: 10px;
    padding: 0.6rem 1.6rem; font-weight: 600;
    font-size: 1rem; width: 100%;
  }
  .stButton > button:hover  { opacity: 0.88; }
  .stButton > button:disabled { opacity: 0.4; }
  .metric-box {
    border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 1rem; text-align: center;
  }
  .stat-num { font-size: 2rem; font-weight: 700; color: #6366f1; }
  .stat-lbl { font-size: 0.78rem; color: #64748b; margin-top: 2px; }
  .status-ok  { color: #16a34a; font-weight: 600; }
  .status-err { color: #dc2626; font-weight: 600; }
  h1 { color: #4f46e5 !important; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🧠 Smart PDF Merger")
st.markdown("""
**True PM-style merge** — not just stitching. This system:
- 🔍 Finds semantically related sections across both documents
- 🗂️ Groups related content into topics
- ✂️ Deduplicates before merging
- 🤖 Merges each topic as a whole unit (not chunk by chunk)
- 🏗️ Reorganizes into a proper PM document structure
- 🧹 Cleans up all formatting artifacts
""")
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    env_key = os.environ.get("MISTRAL_API_KEY", "")
    st.markdown("**🔑 Mistral API Key**")
    api_key = st.text_input(
        "API Key", value=env_key, type="password",
        placeholder="paste your key here",
        label_visibility="collapsed",
    )
    st.caption("Free key at [console.mistral.ai](https://console.mistral.ai)")

    key_valid = len(api_key) > 10 if api_key else False
    if api_key:
        if key_valid:
            st.markdown('<p class="status-ok">✅ Key entered</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="status-err">❌ Key too short</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-err">❌ No key</p>', unsafe_allow_html=True)

    st.divider()
    doc_type = st.selectbox("Document Type", [
        "Product Requirements (PRD)",
        "Research / Reports",
        "Technical Specs",
        "General / Mixed",
    ])

    st.divider()
    st.markdown("**🔧 Tuning**")
    similarity_threshold = st.slider(
        "Match threshold", 0.2, 0.8, 0.45, 0.05,
        help="How similar two chunks must be to be considered 'same topic'"
    )
    dedup_threshold = st.slider(
        "Dedup threshold", 0.6, 0.95, 0.82, 0.05,
        help="How similar two chunks must be to be considered duplicates (and skipped)"
    )

    if st.button("🗑️ Clear embedding cache"):
        clear_db()
        st.success("Cache cleared!")

    st.divider()
    with st.expander("🆘 Get free Mistral API key"):
        st.markdown("""
1. Go to [console.mistral.ai](https://console.mistral.ai)
2. Sign up free (no credit card)
3. API Keys → Create new key
4. Paste it above
        """)

# ── File Upload ───────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.markdown("**📄 Document A**")
    file_a = st.file_uploader("Doc A", type="pdf", key="a", label_visibility="collapsed")
    if file_a:
        st.caption(f"📎 {file_a.name} — {round(file_a.size/1024/1024, 1)} MB")

with col2:
    st.markdown("**📄 Document B**")
    file_b = st.file_uploader("Doc B", type="pdf", key="b", label_visibility="collapsed")
    if file_b:
        st.caption(f"📎 {file_b.name} — {round(file_b.size/1024/1024, 1)} MB")

st.divider()

if not api_key:
    st.warning("👈 Paste your Mistral API key in the sidebar.")
elif not (file_a and file_b):
    st.info("📂 Upload both PDFs to begin.")

can_run = bool(file_a and file_b and key_valid)
run     = st.button("✨ Start Smart Merge", disabled=not can_run)

# ── Pipeline ──────────────────────────────────────────────────────────────────
if run:
    t_start = time.time()

    with st.spinner("Verifying API key..."):
        if not check_mistral(api_key):
            st.error("❌ Mistral API key invalid. Please check it.")
            st.stop()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as ta:
        ta.write(file_a.read()); path_a = ta.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tb:
        tb.write(file_b.read()); path_b = tb.name

    try:
        # ── STEP 1: Ingestion ─────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### ① Ingestion + Chunking")
        st.caption("Reading PDFs page by page → splitting into overlapping chunks")

        p1a = st.progress(0, text="Reading Doc A...")
        p1b = st.progress(0, text="Reading Doc B...")

        pages_a = get_pdf_page_count(path_a)
        pages_b = get_pdf_page_count(path_b)
        st.caption(f"Doc A: **{pages_a} pages** | Doc B: **{pages_b} pages**")

        chunks_a = ingest_pdf(path_a, "doc_a",
            progress_callback=lambda c, t: p1a.progress(c/t, text=f"Doc A — page {c}/{t}"))
        p1a.progress(1.0, text=f"✅ Doc A — {len(chunks_a)} chunks")

        chunks_b = ingest_pdf(path_b, "doc_b",
            progress_callback=lambda c, t: p1b.progress(c/t, text=f"Doc B — page {c}/{t}"))
        p1b.progress(1.0, text=f"✅ Doc B — {len(chunks_b)} chunks")

        # ── STEP 2: Embeddings ────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### ② Embeddings + Vector DB")
        st.caption("Converting chunks to meaning-vectors → storing in ChromaDB for semantic search")

        p2a = st.progress(0, text="Embedding Doc A...")
        p2b = st.progress(0, text="Embedding Doc B...")

        col_a = embed_and_store(chunks_a, "doc_a",
            progress_callback=lambda d, t: p2a.progress(d/t, text=f"Embedding Doc A — {d}/{t}"))
        p2a.progress(1.0, text="✅ Doc A embedded")

        col_b = embed_and_store(chunks_b, "doc_b",
            progress_callback=lambda d, t: p2b.progress(d/t, text=f"Embedding Doc B — {d}/{t}"))
        p2b.progress(1.0, text="✅ Doc B embedded")

        # ── STEP 3: Matching + Dedup + Grouping ───────────────────────────────
        st.markdown("---")
        st.markdown("### ③ Semantic Matching + Deduplication + Topic Grouping")
        st.caption("Finding related sections → removing duplicates → grouping by topic")

        p3 = st.progress(0, text="Matching chunks...")

        import matcher as _m
        _m.SIMILARITY_THRESHOLD = similarity_threshold
        _m.DEDUP_THRESHOLD      = dedup_threshold

        topic_groups, unique_a, unique_b = find_matches(
            chunks_a, col_b,
            progress_callback=lambda d, t: p3.progress(d/t, text=f"Matching {d}/{t} chunks from Doc A")
        )
        p3.progress(1.0, text="✅ Matching + grouping complete")

        summary = match_summary(topic_groups, unique_a, unique_b)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.markdown(f'<div class="metric-box"><div class="stat-num">{summary["topic_groups"]}</div><div class="stat-lbl">Topic groups<br>found</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-box"><div class="stat-num">{summary["matched_pairs"]}</div><div class="stat-lbl">Matched pairs<br>deduplicated</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-box"><div class="stat-num">{summary["unique_to_a"]}</div><div class="stat-lbl">Unique to<br>Doc A</div></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-box"><div class="stat-num">{summary["unique_to_b"]}</div><div class="stat-lbl">Unique to<br>Doc B</div></div>', unsafe_allow_html=True)
        m5.markdown(f'<div class="metric-box"><div class="stat-num">{summary["avg_score"]}</div><div class="stat-lbl">Avg similarity<br>score</div></div>', unsafe_allow_html=True)

        # ── STEP 4: AI Merge ──────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### ④ AI Merge → Structure → Cleanup")
        st.caption("Merging by topic group → final structure pass → cleaning artifacts")

        total_steps   = summary["total_sections"] + 1  # +1 for structure pass
        p4            = st.progress(0, text="Starting merge...")
        current_label = st.empty()

        def on_progress(done, total, label):
            p4.progress(min(done / total, 1.0), text=label)
            current_label.caption(f"🤖 {label}")

        merged_text = merge_all(
            topic_groups      = topic_groups,
            unique_to_a       = unique_a,
            unique_to_b       = unique_b,
            api_key           = api_key,
            doc_type          = doc_type,
            progress_callback = on_progress,
        )

        p4.progress(1.0, text="✅ Merge + structure + cleanup complete")
        current_label.empty()

        # ── Output ────────────────────────────────────────────────────────────
        elapsed = round(time.time() - t_start)
        st.markdown("---")
        st.success(f"✅ Done in {elapsed}s — {summary['topic_groups']} topics merged into one structured document")

        st.subheader("📝 Your Merged Document")
        with st.expander("Read the full merged document", expanded=True):
            st.markdown(merged_text)

        st.divider()
        pdf_bytes = markdown_to_pdf(merged_text, title="Smart Merged Document")

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button("⬇️ Download PDF", data=pdf_bytes,
                file_name="merged_document.pdf", mime="application/pdf",
                use_container_width=True)
        with dl2:
            st.download_button("⬇️ Download Markdown", data=merged_text.encode(),
                file_name="merged_document.md", mime="text/markdown",
                use_container_width=True)

    finally:
        try:
            os.unlink(path_a)
            os.unlink(path_b)
        except Exception:
            pass
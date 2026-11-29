"""
app.py — Streamlit UI that walks through RAG one visible step at a time.

Run:  streamlit run app.py
"""

import os

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()  # reads ANTHROPIC_API_KEY from .env if present

st.set_page_config(page_title="RAG from Scratch", page_icon="📄", layout="wide")
st.title("📄 RAG from Scratch — see every step")
st.caption("Upload a PDF → chunk → embed → semantic search → augment prompt → (optional) generate answer")


# ----------------------------- Sidebar settings -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 1500, 500, 50)
    overlap = st.slider("Chunk overlap (characters)", 0, 400, 100, 25)
    top_k = st.slider("Top-K chunks to retrieve", 1, 10, 3)
    min_score = st.slider("Minimum similarity (cutoff)", 0.0, 0.8, 0.25, 0.05,
                          help="Chunks scoring below this are dropped. If none pass, "
                               "the LLM is not called. 0 disables the cutoff.")
    st.divider()
    st.subheader("🤖 Generation (optional)")
    api_key = st.text_input("Anthropic API key", type="password",
                            value=os.getenv("ANTHROPIC_API_KEY", ""),
                            help="Loaded from .env if set. Leave empty to see retrieval only.")
    llm_model = st.text_input("Model", "claude-haiku-5-5")
    st.divider()
    st.markdown(
        "**Try this:** change chunk size and watch retrieval quality change. "
        "Too small = fragments without context. Too big = vague matches."
    )


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)…")
def get_embedder():
    return rag.load_embedder()


@st.cache_data(show_spinner=False)
def process_pdf(file_bytes: bytes, chunk_size: int, overlap: int):
    import io
    pages = rag.extract_pages(io.BytesIO(file_bytes))
    chunks = rag.chunk_pages(pages, chunk_size, overlap)
    return pages, chunks


@st.cache_data(show_spinner="Embedding chunks…")
def embed_chunks(texts: tuple[str, ...]) -> np.ndarray:
    return rag.embed(get_embedder(), list(texts))


# ------------------------------- Step 1: Ingest ------------------------------
st.header("1️⃣ Ingest — read the PDF")
uploaded = st.file_uploader("Upload a PDF", type="pdf")
if not uploaded:
    st.info("Upload any text-based PDF to begin (a policy doc, spec, manual, paper…).")
    with st.expander("📘 What is RAG and why does it exist?", expanded=True):
        st.markdown("""
An LLM only knows what it saw during training. It doesn't know **your** PDF.
Two ways to fix that:

| Approach | How | Downside |
|---|---|---|
| Fine-tuning | Retrain the model on your data | Expensive, slow, hard to update, still hallucinates |
| **RAG** | At question time, *find* the relevant passages and *paste* them into the prompt | Retrieval quality limits answer quality |

**RAG = Retrieve the right text → Augment the prompt with it → Generate a grounded answer.**

The hard part is *retrieval*: out of hundreds of passages, which 3 answer the question?
That's what **semantic search** with **embeddings** solves — and this app shows you how.
""")
    st.stop()

pages, chunks = process_pdf(uploaded.getvalue(), chunk_size, overlap)
if not chunks:
    st.error("No text found. This PDF is probably scanned images — it would need OCR first.")
    st.stop()

total_chars = sum(len(p["text"]) for p in pages)
c1, c2 = st.columns(2)
c1.metric("Pages with text", len(pages))
c2.metric("Characters extracted", f"{total_chars:,}")
with st.expander("See extracted text from page 1"):
    st.write(pages[0]["text"][:1500] + ("…" if len(pages[0]["text"]) > 1500 else ""))


# ------------------------------- Step 2: Chunk -------------------------------
st.header("2️⃣ Chunk — split into small pieces")
st.markdown(f"""
Created **{len(chunks)} chunks** of up to **{chunk_size}** characters with **{overlap}** characters of overlap.

*Why?* One embedding of a whole document is a blurry average. Small chunks each get a
sharp vector about **one idea**, and we only send the relevant few to the LLM.
*Overlap* ensures a sentence cut at a boundary still appears whole in a neighbouring chunk.
""")
with st.expander("Inspect the first 3 chunks (notice the overlapping text)"):
    for c in chunks[:3]:
        st.markdown(f"**Chunk {c.id}** · page {c.page} · {len(c.text)} chars")
        st.code(c.text, language=None)


# ------------------------------- Step 3: Embed -------------------------------
st.header("3️⃣ Embed — turn each chunk into a vector")
chunk_vecs = embed_chunks(tuple(c.text for c in chunks))
st.markdown(f"""
Each chunk is now a list of **{chunk_vecs.shape[1]} numbers** (model: `{rag.EMBED_MODEL_NAME}`).
Matrix shape: **{chunk_vecs.shape[0]} chunks × {chunk_vecs.shape[1]} dimensions**.

An embedding model is trained so that texts with **similar meaning** produce vectors that
**point in similar directions**. No single number means anything on its own — the meaning
lives in the *direction* of the whole vector.
""")
with st.expander("Peek at a real embedding vector"):
    st.write(f"First 12 of {chunk_vecs.shape[1]} values for chunk 0:")
    st.code(np.array2string(chunk_vecs[0][:12], precision=4), language=None)
    st.caption(f"Vector length (norm) = {np.linalg.norm(chunk_vecs[0]):.3f} → normalized to 1, "
               "so cosine similarity is just a dot product.")

with st.expander("🧪 Mini-lab: see semantic similarity with your own sentences"):
    colA, colB = st.columns(2)
    s1 = colA.text_input("Sentence A", "The customer's card was declined at checkout.")
    s2 = colB.text_input("Sentence B", "The issuer rejected the transaction.")
    s3 = st.text_input("Sentence C (unrelated)", "I baked a chocolate cake on Sunday.")
    v = rag.embed(get_embedder(), [s1, s2, s3])
    m1, m2 = st.columns(2)
    m1.metric("Similarity A ↔ B", f"{float(v[0] @ v[1]):.3f}")
    m2.metric("Similarity A ↔ C", f"{float(v[0] @ v[2]):.3f}")
    st.caption("A and B share almost no words, yet score high. That is semantic similarity — "
               "matching on meaning, not on vocabulary.")


# ----------------------------- Step 4: Retrieve ------------------------------
st.header("4️⃣ Retrieve — semantic search")
query = st.text_input("Ask a question about your PDF", placeholder="e.g. What is the refund policy?")
if not query:
    st.stop()

query_vec = rag.embed(get_embedder(), [query])[0]
top, all_scores = rag.semantic_search(query_vec, chunk_vecs, top_k)
retrieved = [chunks[i] for i, score in top if score >= min_score]

st.markdown("""
The query goes through the **same** embedding model, then we compute **cosine similarity**
between the query vector and every chunk vector, and keep the top-K.
`score = query_vec · chunk_vec` → 1.0 = same meaning, ~0 = unrelated.
""")

for rank, (i, score) in enumerate(top, start=1):
    c = chunks[i]
    with st.container(border=True):
        status = "" if score >= min_score else " · ⛔ below cutoff"
        st.markdown(f"**#{rank} · Chunk {c.id} · page {c.page} · similarity `{score:.3f}`{status}**")
        st.progress(max(0.0, min(1.0, score)))
        st.write(c.text)

with st.expander("📊 Similarity score of every chunk (how the ranking was decided)"):
    df = pd.DataFrame({"chunk": range(len(chunks)), "similarity": all_scores})
    st.bar_chart(df, x="chunk", y="similarity")
    st.caption("Most chunks score low; only a few spike. Retrieval = pick the spikes.")

with st.expander("⚖️ Semantic search vs. keyword search on the same query"):
    kw = rag.keyword_search(query, chunks, top_k)
    left, right = st.columns(2)
    left.markdown("**Semantic (meaning)**")
    for i, s in top:
        left.markdown(f"- Chunk {i} (p.{chunks[i].page}) — score {s:.3f}")
    right.markdown("**Keyword (word counts)**")
    if kw:
        for i, s in kw:
            right.markdown(f"- Chunk {i} (p.{chunks[i].page}) — {s} word hits")
    else:
        right.warning("No chunk contains your query words — keyword search finds nothing.")
    st.caption("Rephrase your question with synonyms (words not in the PDF). "
               "Keyword search breaks; semantic search usually still finds the right chunk.")


# ------------------------------ Step 5: Augment ------------------------------
st.header("5️⃣ Augment — build the prompt")
if not retrieved:
    st.warning(f"No chunk reached the minimum similarity of {min_score:.2f} "
               f"(best score: {top[0][1]:.3f}). The question is probably not covered by "
               "this PDF, so no prompt is built and the LLM will not be called. "
               "Lower the cutoff in the sidebar to override.")
    st.stop()
prompt = rag.build_prompt(query, retrieved)
st.markdown("""
The retrieved chunks are pasted into the prompt along with instructions to answer **only**
from them and cite sources. This is the "augmentation": the model gets fresh, relevant
knowledge at question time without any retraining.
""")
with st.expander("See the exact prompt sent to the LLM"):
    st.code(prompt, language="xml")


# ------------------------------ Step 6: Generate -----------------------------
st.header("6️⃣ Generate — grounded answer")
if not api_key:
    st.info("Add an Anthropic API key in the sidebar to generate an answer. "
            "Everything above (the 'R' and 'A' of RAG) already works without it.")
else:
    if st.button("Generate answer", type="primary"):
        with st.spinner("Asking the LLM…"):
            try:
                answer = rag.generate_answer(prompt, api_key, llm_model)
                st.markdown(answer)
                cited = rag.cited_sources(answer, len(retrieved))
                st.subheader("Sources used")
                if not cited:
                    st.info("The answer cites no sources (e.g. the model said it doesn't know).")
                for n, c in enumerate(retrieved, start=1):
                    label = f"[{n}] Chunk {c.id} · page {c.page}"
                    if n in cited:
                        st.success(f"**✅ Cited — {label}**\n\n{c.text}")
                    else:
                        with st.expander(f"Not cited — {label}"):
                            st.write(c.text)
            except Exception as e:
                st.error(f"LLM call failed: {e}")

"""
rag.py — The entire RAG pipeline in ~100 lines, no frameworks.

RAG = Retrieval-Augmented Generation:
    1. INGEST   : PDF  -> raw text
    2. CHUNK    : text -> small overlapping pieces
    3. EMBED    : each chunk -> a vector (list of numbers capturing MEANING)
    4. RETRIEVE : query -> vector -> find the most similar chunk vectors
    5. AUGMENT  : paste the retrieved chunks into the prompt
    6. GENERATE : LLM answers using ONLY that context

Kept deliberately simple (numpy instead of a vector DB, no LangChain) so you can
see exactly what each step does. Every production RAG system is a scaled-up
version of these same six steps.
"""

from dataclasses import dataclass
import re

import numpy as np
from pypdf import PdfReader


# ---------------------------------------------------------------------------
# 1. INGEST — get plain text out of the PDF, remembering which page it came from
# ---------------------------------------------------------------------------
def extract_pages(pdf_file) -> list[dict]:
    """Return [{'page': 1, 'text': '...'}, ...]. Page numbers let us cite sources later."""
    reader = PdfReader(pdf_file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""          # scanned/image PDFs return "" (would need OCR)
        text = re.sub(r"\s+", " ", text).strip()  # collapse newlines / double spaces
        if text:
            pages.append({"page": i, "text": text})
    return pages


# ---------------------------------------------------------------------------
# 2. CHUNK — split text into pieces small enough to be "about one thing"
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    id: int
    page: int
    text: str


def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
    """
    Fixed-size character chunking with overlap.

    Why chunk at all?
      - An embedding of a whole 50-page PDF is a blurry average of everything.
        Small chunks give sharp, specific vectors that match specific questions.
      - The LLM's context window is finite; we only send the relevant pieces.

    Why overlap?
      - A sentence that straddles a boundary would be cut in half. Overlap means
        the end of chunk N is repeated at the start of chunk N+1, so no idea is lost.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks, step = [], chunk_size - overlap
    for p in pages:
        text = p["text"]
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size].strip()
            if len(piece) > 30:                   # skip tiny trailing scraps
                chunks.append(Chunk(id=len(chunks), page=p["page"], text=piece))
            if start + chunk_size >= len(text):
                break
    return chunks


# ---------------------------------------------------------------------------
# 3. EMBED — turn text into vectors
# ---------------------------------------------------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"   # small (~90 MB), fast on CPU, 384-dimension vectors


def load_embedder():
    """
    An embedding model maps text -> a point in a 384-dimensional space, trained so
    that texts with similar MEANING land close together:
        "card was declined"  ≈  "transaction rejected by issuer"
    even though they share no words. That is what makes search 'semantic'.
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL_NAME)


def embed(model, texts: list[str]) -> np.ndarray:
    # normalize_embeddings=True scales each vector to length 1, so that
    # cosine similarity becomes a plain dot product (cheaper, same result).
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


# ---------------------------------------------------------------------------
# 4. RETRIEVE — semantic search = nearest neighbours by cosine similarity
# ---------------------------------------------------------------------------
def semantic_search(query_vec: np.ndarray, chunk_vecs: np.ndarray, top_k: int = 3):
    """
    cosine_similarity(a, b) = (a · b) / (|a| * |b|)
    Vectors are already unit length, so it is just a · b.

      1.0  -> pointing the same way (same meaning)
      0.0  -> unrelated
     <0.0  -> opposite-ish (rare with text models)

    `chunk_vecs @ query_vec` scores the query against EVERY chunk in one shot.
    A vector database (FAISS, Chroma, pgvector...) does exactly this, just with
    indexes that stay fast at millions of chunks.
    """
    scores = chunk_vecs @ query_vec
    top_idx = np.argsort(scores)[::-1][:top_k]   # highest score first
    return [(int(i), float(scores[i])) for i in top_idx], scores


def keyword_search(query: str, chunks: list[Chunk], top_k: int = 3):
    """
    Naive keyword baseline for comparison: count how many query words appear
    in each chunk. Fails on synonyms/paraphrases — which is exactly the problem
    semantic search solves.
    """
    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
    scored = []
    for c in chunks:
        text = c.text.lower()
        scored.append((c.id, sum(text.count(w) for w in words)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [s for s in scored[:top_k] if s[1] > 0]


# ---------------------------------------------------------------------------
# 5. AUGMENT — build the prompt
# ---------------------------------------------------------------------------
def build_prompt(query: str, retrieved: list[Chunk]) -> str:
    """
    The 'A' in RAG. We don't retrain the model on your PDF; we just put the
    relevant passages into the prompt and instruct the model to stay grounded
    in them. Tagging each passage with its page lets the model cite sources.
    """
    context = "\n\n".join(
        f'<source id="{i+1}" page="{c.page}">\n{c.text}\n</source>'
        for i, c in enumerate(retrieved)
    )
    return (
        "Answer the question using ONLY the sources below. "
        "Cite sources like [1], [2]. If the answer is not in the sources, "
        "say you don't know — do not make anything up.\n\n"
        f"<sources>\n{context}\n</sources>\n\n"
        f"Question: {query}"
    )


# ---------------------------------------------------------------------------
# 6. GENERATE — send the augmented prompt to an LLM
# ---------------------------------------------------------------------------
def generate_answer(prompt: str, api_key: str, model: str = "claude-haiku-5-5") -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )
    # Responses may start with a "thinking" block; keep only the text blocks.
    return "".join(b.text for b in resp.content if b.type == "text")


def cited_sources(answer: str, n_sources: int) -> list[int]:
    """Return the 1-based source ids cited in the answer, e.g. '[1]', '[2, 3]', '[1][2]'."""
    ids = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for num in re.findall(r"\d+", group):
            if 1 <= int(num) <= n_sources:
                ids.add(int(num))
    return sorted(ids)

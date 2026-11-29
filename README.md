# RAG from Scratch (Streamlit)

A minimal Retrieval-Augmented Generation app: upload a PDF, ask a question, and watch every
step: chunking, embeddings, semantic search, prompt building and the answer.

## Run it

On macOS or Linux:

```bash
cp .env.example .env     # optional: add your Anthropic API key
./run.sh                 # creates .venv, installs dependencies, starts the app
```

Or manually:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first run downloads the embedding model (~90 MB).
Upload `rag_test_document.pdf` (a synthetic test document) to try it.

An Anthropic API key is **optional**: steps 1–5 run locally, and the key only enables step 6
(generation). Put it in `.env` or paste it into the sidebar. `.env` is git-ignored; never put a
real key in `.env.example`.

## Features beyond the basics

- **Relevance cutoff:** chunks scoring below a minimum similarity (default 0.25, adjustable) are
  dropped. If none pass, the LLM is not called.
- **Cited-source highlighting:** the chunks the answer cites are highlighted under the answer.

## Files

| File | Purpose |
|---|---|
| `rag.py` | The whole pipeline as plain functions. Read this first. |
| `app.py` | Streamlit UI that shows each step's intermediate output. |
| `run.sh` | One-command launcher. |
| `TUTORIAL.md` / `TUTORIAL.pdf` | Theory plus line-by-line code walkthrough with worked examples. |
| `rag_test_document.pdf` | Synthetic document for testing. |

## The 6 steps

1. **Ingest**: `pypdf` extracts text per page. Page numbers are kept for citations.
2. **Chunk**: split into ~500-char pieces with ~100-char overlap. Small pieces give sharp,
   specific vectors, and overlap keeps sentences that cross a boundary intact.
3. **Embed**: `all-MiniLM-L6-v2` turns each chunk into a 384-number vector. Texts with similar
   *meaning* get vectors pointing in similar *directions*.
4. **Retrieve**: embed the question with the same model, then score it against every chunk
   with **cosine similarity** (`a·b / |a||b|`, which is just `a·b` for normalized vectors).
   Keep the top-K.
5. **Augment**: paste the top-K chunks into the prompt and tell the model to answer only
   from them and to cite them.
6. **Generate**: send the prompt to an LLM (Claude).

## Semantic vs keyword search

Keyword search matches **words**, so "card declined" won't find "issuer rejected the
transaction." Semantic search matches **meaning** because both phrases land near each other
in embedding space. The app puts both side by side so you can see the difference. Rephrase
a question using synonyms and watch keyword search fail while semantic search still works.

## Experiments to try

- **Chunk size 200 vs 1200**: small chunks lose context, big chunks get vague, high-ish scores everywhere.
- **Overlap 0**: answers that sit on a chunk boundary get missed.
- **Top-K 1 vs 8**: too few can miss the answer, too many add noise and cost.
- **Ask something not in the PDF**: similarity scores stay low, and the grounded prompt makes
  the model say "I don't know" instead of making something up.

## What production RAG adds (next steps)

| This demo | Production |
|---|---|
| numpy array in memory | Vector DB (FAISS, Chroma, pgvector, Pinecone) with ANN indexes |
| Fixed-size char chunks | Structure-aware chunking (headings, paragraphs, tables) |
| Pure vector search | **Hybrid** search (BM25 keyword + vectors) and a **re-ranker** |
| Raw query | Query rewriting and multi-query expansion |
| No evaluation | Retrieval metrics (recall@K, MRR) and answer faithfulness evals |
| Text PDFs only | OCR for scanned docs, table extraction |

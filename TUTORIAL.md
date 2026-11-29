# RAG from Scratch — The Complete Tutorial

A theory-plus-code walkthrough of this project. It starts with the ideas, then explains **every
line** of every file, then traces a real question through the real PDF that ships with the project.

> All numbers in the worked examples (chunk boundaries, similarity scores, prompts) were produced
> by running this project's own code on `rag_test_document.pdf`. Your numbers will match when you
> use the same PDF and the default settings (chunk size 500, overlap 100, Top-K 3).

---

## Table of contents

1. [What is RAG, and why does it exist?](#1-what-is-rag-and-why-does-it-exist)
2. [The theory, step by step](#2-the-theory-step-by-step)
3. [Project layout](#3-project-layout)
4. [The reference PDF](#4-the-reference-pdf)
5. [`rag.py` — line by line](#5-ragpy--line-by-line)
6. [`app.py` — line by line](#6-apppy--line-by-line)
7. [Supporting files — line by line](#7-supporting-files--line-by-line)
8. [Worked example: your pricing question](#8-worked-example-your-pricing-question)
9. [Worked example: a question that is not in the PDF](#9-worked-example-a-question-that-is-not-in-the-pdf)
10. [Bugs we hit and what they teach](#10-bugs-we-hit-and-what-they-teach)
11. [Experiments to try](#11-experiments-to-try)
12. [From demo to production](#12-from-demo-to-production)
13. [Glossary](#13-glossary)

---

## 1. What is RAG, and why does it exist?

A large language model (LLM) only knows what was in its training data. It has never seen **your**
PDF. If you ask it "What is the monthly base fee for the Production tier?" about a document it was
never shown, it will either refuse or, worse, invent a plausible-sounding number
(a *hallucination*).

There are two main ways to give a model knowledge it doesn't have:

| Approach | How it works | Downsides |
|---|---|---|
| **Fine-tuning** | Retrain the model's weights on your data | Expensive, slow, hard to update when the document changes, and the model can still hallucinate |
| **RAG** (Retrieval-Augmented Generation) | At question time, *find* the relevant passages and *paste* them into the prompt | Answer quality is limited by retrieval quality |

RAG is three words doing three jobs:

- **Retrieval** — out of all the text in your document, find the few passages relevant to the question.
- **Augmented** — add those passages to the prompt.
- **Generation** — the LLM writes an answer using only what you gave it.

The model's weights never change. Updating knowledge means swapping the PDF, not retraining.

The hard part is the **R**. A 50-page PDF can contain hundreds of passages. Which three answer the
question? That is what *embeddings* and *semantic search* solve.

---

## 2. The theory, step by step

The pipeline has six steps. Steps 1–3 run once per document. Steps 4–6 run once per question.

```
        ┌────────── once per PDF ──────────┐   ┌──────────── once per question ────────────┐
 PDF ─► 1.Ingest ─► 2.Chunk ─► 3.Embed ───────► 4.Retrieve ─► 5.Augment ─► 6.Generate ─► Answer
        (text)      (pieces)   (vectors)        (top-K)       (prompt)     (LLM call)
```

### 2.1 Ingest

A PDF is a layout format, not a text format. A library (`pypdf`) walks each page and pulls out the
text. We keep the **page number** with every piece of text so the final answer can say where it
came from. Whitespace is collapsed because PDFs contain many stray newlines.

*Limit:* scanned PDFs are pictures of text. `pypdf` returns an empty string for them. They need
OCR (optical character recognition), which this demo does not include.

### 2.2 Chunk

We split each page into small overlapping pieces called **chunks**.

**Why not embed the whole document?** An embedding is one vector summarising a piece of text.
Summarise 50 pages into one vector and you get a blurry average of everything. A 500-character
chunk is about *one idea*, so its vector is sharp and matches specific questions well.

**Why not send the whole document to the LLM?** Context windows are finite, and every extra token
costs money and adds noise.

**Why overlap?** Chunks are cut at fixed character positions, so a sentence can be sliced in half.
With a 100-character overlap, the last 100 characters of chunk *N* are repeated at the start of
chunk *N+1*, so a sentence cut at one boundary appears whole in the neighbour.

With `chunk_size=500` and `overlap=100`, the window moves forward by `step = 500 − 100 = 400`
characters each time:

```
text:    |<------------------------ page text ------------------------>|
chunk 0: [0 ........................ 500)
chunk 1:               [400 ........................ 900)
chunk 2:                             [800 ........................ 1300)
                       └─100 shared─┘ └─100 shared─┘
```

The trade-off is real: tiny chunks lose surrounding context, huge chunks become vague (see
[experiments](#11-experiments-to-try)).

### 2.3 Embed

An **embedding model** is a neural network that turns text into a list of numbers (a **vector**).
Here, `all-MiniLM-L6-v2` produces **384 numbers** per text. It is trained so that texts with
similar **meaning** end up as vectors that point in similar **directions**, even if they share no
words:

> "The customer's card was declined at checkout." ≈ "The issuer rejected the transaction."

The app's mini-lab measures exactly this. With the real model, those two sentences score **0.460**,
while the first sentence against "I baked a chocolate cake on Sunday." scores only **0.084**.

Important properties:

- No single number in the vector means anything alone. The meaning lives in the *direction* of the
  whole vector.
- The **same model** must embed both the chunks and the question. Vectors from different models
  live in different spaces and cannot be compared.
- We ask for **normalised** vectors (length exactly 1). That simplifies the next step.
- This runs **locally** on your CPU. No API call, no cost.

### 2.4 Retrieve — cosine similarity

To compare two vectors we measure the angle between them with **cosine similarity**:

```
cos(a, b) = (a · b) / (|a| × |b|)
```

- `a · b` is the **dot product**: multiply matching positions, then add them all up.
- `|a|` is the vector's length: `sqrt(a₁² + a₂² + …)`.

A two-dimensional toy example (real vectors have 384 dimensions, but the maths is identical):

```
a = (1, 0)   b = (0.8, 0.6)       both have length 1
a · b = 1×0.8 + 0×0.6 = 0.8       so cosine similarity = 0.8
```

| Score | Meaning |
|---|---|
| ≈ 1.0 | Same direction, same meaning |
| ≈ 0.0 | Unrelated |
| < 0 | Opposite-ish (rare with text models) |

Because we normalised every vector to length 1, `|a| × |b| = 1`, so cosine similarity is just
`a · b`. Scoring the question against **every chunk at once** is a single matrix multiplication:
`chunk_vecs @ query_vec`. A vector database (FAISS, Chroma, pgvector) does the same thing with
special indexes so it stays fast at millions of chunks. We then keep the **top-K** highest scores.

**Relevance cutoff (added in this project):** top-K always returns K chunks, even for a question
the document doesn't cover; they are just the "least bad" ones. A minimum similarity (default
0.25) drops chunks that score too low. If none survive, the app skips the LLM entirely.

**Keyword search (for comparison):** the app also counts how many query words appear in each chunk.
This fails on paraphrases ("card declined" vs "issuer rejected the transaction"), which is the
problem semantic search solves.

### 2.5 Augment — the prompt

The retrieved chunks are pasted into a prompt together with rules for the model:

1. Use **only** the sources provided.
2. **Cite** them as `[1]`, `[2]`.
3. If the answer isn't there, **say you don't know**.

Each chunk is wrapped in a `<source id="…" page="…">` tag. Tags make it unambiguous where each
passage starts and ends, and the `id` is what the model uses when citing.

### 2.6 Generate

The prompt goes to Claude through the **Messages API**: one HTTPS request containing the model
name, a token limit and a list of messages. The reply is a list of **content blocks**. Depending
on the model, the list can include a `thinking` block (the model's reasoning) before the `text`
block holding the answer. Code must therefore pick out the blocks of type `text`.

Afterwards, the app parses the `[n]` citations from the answer and highlights those chunks, so you
can verify each claim against the source text.

### 2.7 Why the model can still be wrong

Grounding is a **request**, not a guarantee. Things that go wrong in practice:

- The right chunk wasn't retrieved (small Top-K, bad chunking, vocabulary mismatch).
- The right chunk was split in half and neither half is complete.
- The chunk contains several similar facts (e.g. three tiers' prices) and the model picks the wrong one.

This is why the app shows every intermediate result: when an answer is wrong you can see *which
step* failed.

---

## 3. Project layout

```
Basic RAG/
├── app.py                 Streamlit UI: shows every step on one page
├── rag.py                 The pipeline as plain functions (read this first)
├── rag_test_document.pdf  The reference PDF used in the examples
├── requirements.txt       Python dependencies
├── run.sh                 One-command launcher
├── .env                   Your secret API key (never commit this)
├── .env.example           Template for .env
├── .gitignore             Keeps .env and .venv out of git
├── README.md              Short overview
└── TUTORIAL.md            This document
```

Separation of concerns: `rag.py` contains **logic only** (no Streamlit), so it can be tested or
reused anywhere. `app.py` contains **presentation only** and calls into `rag.py`.

---

## 4. The reference PDF

`rag_test_document.pdf` is a synthetic two-page document: *"Aetheris Cloud Platform: Technical &
Policy Reference (2026)"*. Extracted with the project's own `extract_pages`, it yields:

**Page 1 (1,530 characters)**

> Aetheris Cloud Platform: Technical & Policy Reference (2026) Document ID: ACP-REF-2026-04
> Effective Date: October 15, 2026 Author: Enterprise Architecture Group, NovaCore Systems Inc.
> 1. Executive Overview Aetheris Cloud Platform (ACP) is a distributed serverless compute and
> vector storage environment launched in Q1 2025 by NovaCore Systems Inc. Designed for low-latency
> AI workloads, ACP automatically scales container instances across four global availability zones
> while maintaining strict tenant isolation. Unlike legacy virtual machine architectures, ACP bills
> strictly by millisecond execution time and active memory allocation. The default workspace quota
> includes 500 GB of NVMe block storage and up to 10,000 concurrent API requests per second.
> 2. Service Tiers & Pricing Structure Organizations can select from three primary subscription
> tiers based on throughput requirements and compliance needs. Tier Name Monthly Base Fee Included
> Compute Vector Index Limit Uptime SLA Developer $0 100,000 vCPU-sec 1 Million vectors 99.5%
> Production $450 2,500,000 vCPU- sec 50 Million vectors 99.95% Enterprise $2,200 15,000,000 vCPU-
> sec Unlimited 99.99% 3. Security & Data Retention Policies All data ingested into ACP is
> encrypted at rest using AES-256-GCM and in transit via TLS 1.3. Customer-managed encryption keys
> (CMEK) are supported exclusively on the Production and Enterprise tiers. Log Retention: Standard
> audit logs are retained for 90 days on Developer accounts and 365 days on Production and
> Enterprise accounts. •

**Page 2 (866 characters)**

> Data Deletion: Upon workspace termination, cryptographic erasure occurs within 24 hours, and
> physical disk blocks are overwritten within 7 calendar days. Compliance Certifications: ACP holds
> active SOC 2 Type II, ISO 27001, and HIPAA compliance attestations as of September 2026.
> 4. Incident Response & Escalation In the event of a Severity 1 (Critical) outage, the on-call Site
> Reliability Engineering (SRE) team acknowledges alerts within 15 minutes. Status updates are
> posted every 30 minutes on the internal status portal until full service restoration is
> verified. For billing discrepancies or quota increase requests, account administrators must
> submit a ticket referencing the workspace UUID at least 48 hours prior to scheduled load testing.
> Confidential — Synthetic Test Document generated for Retrieval-Augmented Generation (RAG)
> pipeline verification. • •

Notice how the pricing table has been flattened into one line of text. The column structure is
gone, and "Production $450" only makes sense because the words happen to sit next to each other.
This is a common weakness of plain-text extraction (see [production](#12-from-demo-to-production)).

**Chunking with the defaults (size 500, overlap 100, step 400) produces 6 chunks:**

| Chunk | Page | Character range on its page | Notes |
|---|---|---|---|
| 0 | 1 | 0 – 500 | Title, document ID, executive overview start |
| 1 | 1 | 400 – 900 | Rest of overview, quota, start of "Service Tiers" heading |
| 2 | 1 | 800 – 1300 | **The pricing table** (Developer / Production / Enterprise) |
| 3 | 1 | 1200 – 1530 | Security policies, log retention |
| 4 | 2 | 0 – 500 | Data deletion, compliance |
| 5 | 2 | 400 – 866 | Incident response, billing tickets |

Chunk 2 begins mid-word ("ations can select…", the tail of "Organizations") and ends mid-word
("Customer-ma"). This is what fixed-size character chunking looks like, and it is why overlap
matters.

---

## 5. `rag.py` — line by line

Line numbers match the file.

### Module docstring and imports (lines 1–21)

```python
1   """
2   rag.py — The entire RAG pipeline in ~100 lines, no frameworks.
...
15  """
```
**Lines 1–15:** a *module docstring*, a triple-quoted string that is the first statement in the
file. Python stores it as the module's documentation (`help(rag)` shows it). It summarises the six
steps. It has no effect on behaviour.

```python
17  from dataclasses import dataclass
18  import re
19
20  import numpy as np
21  from pypdf import PdfReader
```

| Line | Explanation |
|---|---|
| 17 | Imports the `dataclass` decorator from the standard library. It auto-writes boilerplate for simple "record" classes (used by `Chunk`). |
| 18 | Imports `re`, the regular-expression module (whitespace cleanup, word splitting, citation parsing). |
| 19 | Blank line. PEP 8 groups imports: standard library first, third-party after. |
| 20 | Imports NumPy under the conventional alias `np`. It does the fast vector maths. |
| 21 | Imports `PdfReader` from `pypdf`, which opens PDFs and extracts text. |

### Step 1: Ingest (lines 24–36)

```python
27  def extract_pages(pdf_file) -> list[dict]:
28      """Return [{'page': 1, 'text': '...'}, ...]. Page numbers let us cite sources later."""
29      reader = PdfReader(pdf_file)
30      pages = []
31      for i, page in enumerate(reader.pages, start=1):
32          text = page.extract_text() or ""          # scanned/image PDFs return "" (would need OCR)
33          text = re.sub(r"\s+", " ", text).strip()  # collapse newlines / double spaces
34          if text:
35              pages.append({"page": i, "text": text})
36      return pages
```

| Line | Explanation |
|---|---|
| 27 | Defines `extract_pages`. `pdf_file` can be a path or a file-like object. `-> list[dict]` is a *type hint*: documentation only, not enforced. It promises a list of dictionaries. |
| 28 | Docstring describing the return shape. |
| 29 | Opens the PDF. `PdfReader` parses the file structure and gives access to `reader.pages`. |
| 30 | Creates an empty list to collect results. |
| 31 | Loops over the pages. `enumerate(..., start=1)` pairs each page with a human-friendly number starting at 1 (PDF pages are not 0-indexed to readers). |
| 32 | `page.extract_text()` returns the page's text. For image-only pages it returns an empty string or `None`; `or ""` turns `None` into `""` so the next line never fails. |
| 33 | `re.sub(r"\s+", " ", text)` replaces every run of whitespace (spaces, tabs, newlines) with one space. `.strip()` trims both ends. The `r"..."` prefix makes a *raw string* so `\s` reaches the regex engine untouched. |
| 34 | Skips pages with no text, so blank or image-only pages don't create empty chunks. |
| 35 | Stores the page as a dict: `{"page": 1, "text": "Aetheris Cloud…"}`. |
| 36 | Returns the list. For the reference PDF: 2 pages of 1,530 and 866 characters. |

### Step 2: Chunk (lines 39–74)

```python
42  @dataclass
43  class Chunk:
44      id: int
45      page: int
46      text: str
```

| Line | Explanation |
|---|---|
| 42 | `@dataclass` is a *decorator*. Python reads the annotated fields below and generates `__init__`, `__repr__` and `__eq__` for you. |
| 43 | Declares a class named `Chunk`. |
| 44 | `id`: the chunk's position in the overall list (0, 1, 2…). |
| 45 | `page`: the PDF page it came from, used for citations. |
| 46 | `text`: the chunk's text. |

You can now write `Chunk(id=0, page=1, text="…")` and read `chunk.page` instead of juggling dicts.

```python
49  def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
...
62      if overlap >= chunk_size:
63          raise ValueError("overlap must be smaller than chunk_size")
64
65      chunks, step = [], chunk_size - overlap
66      for p in pages:
67          text = p["text"]
68          for start in range(0, len(text), step):
69              piece = text[start:start + chunk_size].strip()
70              if len(piece) > 30:                   # skip tiny trailing scraps
71                  chunks.append(Chunk(id=len(chunks), page=p["page"], text=piece))
72              if start + chunk_size >= len(text):
73                  break
74      return chunks
```

| Line | Explanation |
|---|---|
| 49 | Takes the pages from step 1 plus two settings with defaults (500 and 100). Returns a list of `Chunk`. |
| 50–61 | Docstring explaining why we chunk and why we overlap. |
| 62–63 | Safety check. If overlap ≥ size, `step` would be zero or negative and the loop below would never advance (or `range` would raise an error). We fail early with a clear message. |
| 65 | Tuple assignment: `chunks = []` and `step = chunk_size - overlap` (400 by default). `step` is how far the window slides. |
| 66 | Loops over pages. Each page is chunked independently, so a chunk never spans two pages; that keeps the page number honest. |
| 67 | Grabs the page's text. |
| 68 | `range(0, len(text), step)` yields window start positions 0, 400, 800, … until the end of the text. |
| 69 | Slices out up to `chunk_size` characters from `start` (Python slicing safely stops at the end of the string), then trims whitespace. |
| 70 | Ignores scraps of 30 characters or fewer: they carry too little meaning to embed usefully. |
| 71 | Appends a new `Chunk`. `id=len(chunks)` gives the next sequential id, because the list's current length is the next free index. |
| 72–73 | If this window already reaches the end of the text, stop. Without this, the loop would create one more window that is mostly a duplicate of the tail. |
| 74 | Returns every chunk from every page. |

**Trace for page 1 (1,530 chars):** starts are 0, 400, 800, 1200 → windows `[0:500]`, `[400:900]`,
`[800:1300]`, `[1200:1700]` (the last only has 330 characters). At start 1200 the end `1700 ≥ 1530`,
so the loop breaks. That is chunks 0–3. Page 2 (866 chars): starts 0 and 400 → chunks 4–5.

### Step 3: Embed (lines 77–97)

```python
80  EMBED_MODEL_NAME = "all-MiniLM-L6-v2"   # small (~90 MB), fast on CPU, 384-dimension vectors
```
**Line 80:** a module-level constant naming the model. It is a constant (UPPER_CASE) so `app.py`
can display it (`rag.EMBED_MODEL_NAME`) and there is one place to change it.

```python
83  def load_embedder():
...
90      from sentence_transformers import SentenceTransformer
91      return SentenceTransformer(EMBED_MODEL_NAME)
```

| Line | Explanation |
|---|---|
| 83 | Function that loads the model into memory. |
| 85–89 | Docstring on what embeddings are. |
| 90 | The import is **inside** the function (a *lazy import*). `sentence_transformers` pulls in PyTorch, which is slow to import. Importing it only when needed keeps `import rag` fast. |
| 91 | Creates the model. The first time, it downloads ~90 MB of weights and caches them on disk. |

```python
94  def embed(model, texts: list[str]) -> np.ndarray:
95      # normalize_embeddings=True scales each vector to length 1, so that
96      # cosine similarity becomes a plain dot product (cheaper, same result).
97      return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
```

| Line | Explanation |
|---|---|
| 94 | Takes the model and a list of strings. Returns a NumPy array. |
| 95–96 | Comment on why we normalise (see [§2.4](#24-retrieve--cosine-similarity)). |
| 97 | `model.encode(...)` runs the neural network on the whole list (it batches internally). `normalize_embeddings=True` rescales each vector to length 1. `convert_to_numpy=True` returns a NumPy array. The result has shape `(number_of_texts, 384)`. For the reference PDF: `(6, 384)`. |

### Step 4: Retrieve (lines 100–133)

```python
103 def semantic_search(query_vec: np.ndarray, chunk_vecs: np.ndarray, top_k: int = 3):
...
116     scores = chunk_vecs @ query_vec
117     top_idx = np.argsort(scores)[::-1][:top_k]   # highest score first
118     return [(int(i), float(scores[i])) for i in top_idx], scores
```

| Line | Explanation |
|---|---|
| 103 | Takes the question's vector (shape `(384,)`), all chunk vectors (shape `(N, 384)`) and how many results to keep. |
| 104–115 | Docstring on cosine similarity and what the score range means. |
| 116 | `@` is NumPy's matrix-multiplication operator. `(N,384) @ (384,)` gives a vector of `N` numbers: the dot product of every chunk with the question. Because everything is length 1, these *are* the cosine similarities. |
| 117 | `np.argsort(scores)` returns chunk indices ordered from lowest to highest score. `[::-1]` reverses that (highest first). `[:top_k]` keeps the best K. |
| 118 | Builds a list of `(chunk_index, score)` pairs. `int()` and `float()` convert NumPy number types into plain Python ones. Also returns the full `scores` array so the UI can chart every chunk. |

```python
121 def keyword_search(query: str, chunks: list[Chunk], top_k: int = 3):
...
127     words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
128     scored = []
129     for c in chunks:
130         text = c.text.lower()
131         scored.append((c.id, sum(text.count(w) for w in words)))
132     scored.sort(key=lambda x: x[1], reverse=True)
133     return [s for s in scored[:top_k] if s[1] > 0]
```

| Line | Explanation |
|---|---|
| 127 | Lower-cases the query, `re.findall(r"\w+", …)` pulls out the words, the filter `len(w) > 2` drops very short words ("is", "of"), and the `{…}` set comprehension removes duplicates. |
| 128 | List to hold `(chunk_id, hits)` pairs. |
| 129–131 | For each chunk, lower-case its text and add up how many times each query word occurs (`str.count`). Note this is *substring* counting, so "fee" would also match inside "feedback". |
| 132 | Sorts by hit count, highest first. `lambda x: x[1]` is a tiny anonymous function returning the count from each pair. |
| 133 | Keeps the top K and discards zero-hit chunks, so "no results" is a real outcome. |

Keyword search is crude by design: it exists as the baseline that shows what semantic search improves on.

### Step 5: Augment (lines 136–155)

```python
139 def build_prompt(query: str, retrieved: list[Chunk]) -> str:
...
145     context = "\n\n".join(
146         f'<source id="{i+1}" page="{c.page}">\n{c.text}\n</source>'
147         for i, c in enumerate(retrieved)
148     )
149     return (
150         "Answer the question using ONLY the sources below. "
151         "Cite sources like [1], [2]. If the answer is not in the sources, "
152         "say you don't know — do not make anything up.\n\n"
153         f"<sources>\n{context}\n</sources>\n\n"
154         f"Question: {query}"
155     )
```

| Line | Explanation |
|---|---|
| 139 | Takes the question and the chunks that survived retrieval. Returns one string. |
| 145–148 | A generator expression builds one tagged block per chunk, and `"\n\n".join(...)` glues them together with blank lines between. |
| 146 | An **f-string**: `{i+1}` makes ids 1-based (humans cite `[1]`, not `[0]`), `{c.page}` adds the page, `{c.text}` inserts the passage. |
| 147 | `enumerate(retrieved)` supplies the index `i`. |
| 149–155 | Adjacent string literals inside parentheses are concatenated by Python. The result is: the instructions, then `<sources>…</sources>`, then the question. |
| 150 | Rule 1: use **only** the sources. |
| 151 | Rule 2: cite as `[1]`, `[2]`. Rule 3 (second half of the line and line 152): admit ignorance rather than invent. |
| 153 | The sources, inside an outer `<sources>` tag. |
| 154 | The user's question last. |

Position matters: **the id in the prompt is the rank among retrieved chunks, not the chunk id.**
Source `[1]` is the highest-scoring chunk that passed the cutoff, whatever its `Chunk.id` is.

### Step 6: Generate (lines 158–180)

```python
161 def generate_answer(prompt: str, api_key: str, model: str = "claude-haiku-5-5") -> str:
162     import anthropic
163     client = anthropic.Anthropic(api_key=api_key)
164     resp = client.messages.create(
165         model=model,
166         max_tokens=800,
167         messages=[{"role": "user", "content": prompt}],
168     )
169     # Responses may start with a "thinking" block; keep only the text blocks.
170     return "".join(b.text for b in resp.content if b.type == "text")
```

| Line | Explanation |
|---|---|
| 161 | Takes the prompt, your API key and a model id (default `claude-haiku-5-5`, a small, fast, cheap model). |
| 162 | Lazy import, so the app starts and retrieval works even if you never use generation. |
| 163 | Creates the API client with your key. It sends HTTPS requests to Anthropic. |
| 164 | `client.messages.create(...)` is the Messages API call: **the only network call in the whole project.** |
| 165 | Which model to run. |
| 166 | `max_tokens=800` caps the length of the reply (about 600 words). If the model returns thinking blocks, they count against this budget too. |
| 167 | The conversation: a list of messages. Here, one message from the `user` whose content is the full RAG prompt. |
| 169 | Comment explaining the next line. This was the fix for the `'ThinkingBlock' object has no attribute 'text'` error (see [§10](#10-bugs-we-hit-and-what-they-teach)). |
| 170 | `resp.content` is a list of blocks. The generator keeps only blocks whose `type` is `"text"` and joins their `.text`. Thinking blocks have no `.text`, so they must be skipped. |

```python
173 def cited_sources(answer: str, n_sources: int) -> list[int]:
174     """Return the 1-based source ids cited in the answer, e.g. '[1]', '[2, 3]', '[1][2]'."""
175     ids = set()
176     for group in re.findall(r"\[([\d,\s]+)\]", answer):
177         for num in re.findall(r"\d+", group):
178             if 1 <= int(num) <= n_sources:
179                 ids.add(int(num))
180     return sorted(ids)
```

| Line | Explanation |
|---|---|
| 173 | Takes the model's answer and how many sources were provided. |
| 175 | A `set` so a source cited three times is only counted once. |
| 176 | The regex `\[([\d,\s]+)\]` finds square brackets that contain only digits, commas and spaces, and captures what is inside. In `"Fee is $450 [1]. Also [2, 3]"` it yields `"1"` and `"2, 3"`. Brackets containing letters (like `[x]`) don't match. |
| 177 | Inside each group, `\d+` extracts each individual number (so `"2, 3"` becomes `"2"` and `"3"`). |
| 178 | Ignores numbers outside `1…n_sources`, protecting against a hallucinated `[9]`. |
| 179 | Records the id as an integer. |
| 180 | Returns the ids sorted, e.g. `[1, 2, 3]`. |

---

## 6. `app.py` — line by line

### How Streamlit works (read this first)

Streamlit has an unusual execution model: **every time the user interacts with a widget, the whole
script re-runs from top to bottom.** Widgets return their current value (a slider returns a number).
Two tools make this tolerable:

- `st.stop()` — halt the script at that point. Used as a polite "not ready yet": nothing below it
  renders, which is how the app reveals itself step by step.
- **Caching** (`@st.cache_data`, `@st.cache_resource`) — skip re-computing expensive work when the
  inputs haven't changed.

### Header and imports (lines 1–20)

```python
1   """
2   app.py — Streamlit UI that walks through RAG one visible step at a time.
3
4   Run:  streamlit run app.py
5   """
```
**Lines 1–5:** module docstring with the run command.

```python
7   import os
8
9   import numpy as np
10  import pandas as pd
11  import streamlit as st
12  from dotenv import load_dotenv
13
14  import rag
15
16  load_dotenv()  # reads ANTHROPIC_API_KEY from .env if present
```

| Line | Explanation |
|---|---|
| 7 | `os` gives access to environment variables (`os.getenv`). |
| 9 | NumPy, used here for displaying vectors and computing a norm. |
| 10 | pandas, used to make a small table for the bar chart. |
| 11 | Streamlit, aliased `st`. |
| 12 | `load_dotenv` reads a `.env` file. |
| 14 | Imports our own `rag.py` as a module; calls look like `rag.embed(...)`. |
| 16 | Reads `.env` and copies each `KEY=value` line into the process environment, so `os.getenv("ANTHROPIC_API_KEY")` works. It does nothing if the file is missing. |

```python
18  st.set_page_config(page_title="RAG from Scratch", page_icon="📄", layout="wide")
19  st.title("📄 RAG from Scratch — see every step")
20  st.caption("Upload a PDF → chunk → embed → semantic search → augment prompt → (optional) generate answer")
```

| Line | Explanation |
|---|---|
| 18 | Sets the browser-tab title and icon and uses the full browser width. Must be the first Streamlit call. |
| 19 | Large page title. |
| 20 | Small grey subtitle summarising the flow. |

### Sidebar (lines 23–42)

```python
24  with st.sidebar:
25      st.header("⚙️ Settings")
26      chunk_size = st.slider("Chunk size (characters)", 200, 1500, 500, 50)
27      overlap = st.slider("Chunk overlap (characters)", 0, 400, 100, 25)
28      top_k = st.slider("Top-K chunks to retrieve", 1, 10, 3)
29      min_score = st.slider("Minimum similarity (cutoff)", 0.0, 0.8, 0.25, 0.05,
30                            help="Chunks scoring below this are dropped. If none pass, "
31                                 "the LLM is not called. 0 disables the cutoff.")
```

| Line | Explanation |
|---|---|
| 24 | `with st.sidebar:` puts everything indented below into the left sidebar. |
| 25 | A heading. |
| 26 | `st.slider(label, min, max, default, step)`: 200–1500, starting at 500, in steps of 50. The variable always holds the current slider value. |
| 27 | Overlap: 0–400, default 100, step 25. |
| 28 | Top-K: 1–10, default 3. |
| 29–31 | The relevance cutoff: 0.0–0.8, default 0.25, step 0.05. Because the first three arguments are floats the slider returns floats. `help=` adds a tooltip; the two adjacent strings are concatenated. |

```python
32      st.divider()
33      st.subheader("🤖 Generation (optional)")
34      api_key = st.text_input("Anthropic API key", type="password",
35                              value=os.getenv("ANTHROPIC_API_KEY", ""),
36                              help="Loaded from .env if set. Leave empty to see retrieval only.")
37      llm_model = st.text_input("Model", "claude-haiku-5-5")
38      st.divider()
39      st.markdown(
40          "**Try this:** change chunk size and watch retrieval quality change. "
41          "Too small = fragments without context. Too big = vague matches."
42      )
```

| Line | Explanation |
|---|---|
| 32, 38 | Horizontal divider lines. |
| 33 | Section subheading. |
| 34 | A text box that masks what you type (`type="password"`). |
| 35 | Pre-fills it from the environment variable set by `.env`. The second argument `""` is the fallback if the variable is missing. You can overwrite it in the box. |
| 36 | Tooltip text. |
| 37 | A plain text box for the model id with a default. |
| 39–42 | A hint rendered as markdown. |

### Cached helpers (lines 45–60)

```python
45  @st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)…")
46  def get_embedder():
47      return rag.load_embedder()
```
`cache_resource` is for **objects that should exist once** (database connections, ML models). The
model loads on the first call and the same object is reused for every rerun and every user. Without
it, the 90 MB model would reload on every slider move.

```python
50  @st.cache_data(show_spinner=False)
51  def process_pdf(file_bytes: bytes, chunk_size: int, overlap: int):
52      import io
53      pages = rag.extract_pages(io.BytesIO(file_bytes))
54      chunks = rag.chunk_pages(pages, chunk_size, overlap)
55      return pages, chunks
```

| Line | Explanation |
|---|---|
| 50 | `cache_data` is for **data computed from inputs**. Streamlit remembers the return value keyed by the arguments. Same PDF bytes + same sizes → instant reuse; change a slider → recompute. |
| 51 | Takes the raw bytes (hashable, so cache-friendly), not the upload object. |
| 52 | `io` is imported locally; it is only needed here. |
| 53 | `io.BytesIO(file_bytes)` wraps bytes so they behave like an open file, which `PdfReader` accepts. |
| 54 | Chunks with the slider values. |
| 55 | Returns both pages and chunks. |

```python
58  @st.cache_data(show_spinner="Embedding chunks…")
59  def embed_chunks(texts: tuple[str, ...]) -> np.ndarray:
60      return rag.embed(get_embedder(), list(texts))
```
Embeds all chunks and caches the matrix. The parameter is a **tuple** (immutable, hashable) because
Streamlit needs to hash arguments to build the cache key. It's converted back to a list for the model.
Re-asking questions about the same PDF therefore doesn't re-embed anything.

### Step 1: Ingest (lines 63–95)

```python
64  st.header("1️⃣ Ingest — read the PDF")
65  uploaded = st.file_uploader("Upload a PDF", type="pdf")
66  if not uploaded:
67      st.info("Upload any text-based PDF to begin (a policy doc, spec, manual, paper…).")
68      with st.expander("📘 What is RAG and why does it exist?", expanded=True):
69          st.markdown("""...""")
83      st.stop()
```

| Line | Explanation |
|---|---|
| 64 | Section heading. |
| 65 | The upload widget, limited to `.pdf`. It returns `None` until a file is chosen. |
| 66 | If nothing is uploaded: |
| 67 | show a blue info message; |
| 68–82 | show an expander (open by default) with a markdown explanation of RAG and the fine-tuning vs RAG table; |
| 83 | `st.stop()` ends this run, so nothing below renders until a file exists. |

```python
85  pages, chunks = process_pdf(uploaded.getvalue(), chunk_size, overlap)
86  if not chunks:
87      st.error("No text found. This PDF is probably scanned images — it would need OCR first.")
88      st.stop()
```
`uploaded.getvalue()` returns the file's bytes. The cached function does ingest + chunk. If there are
zero chunks, the PDF has no extractable text; show a red error and stop.

```python
90  total_chars = sum(len(p["text"]) for p in pages)
91  c1, c2 = st.columns(2)
92  c1.metric("Pages with text", len(pages))
93  c2.metric("Characters extracted", f"{total_chars:,}")
94  with st.expander("See extracted text from page 1"):
95      st.write(pages[0]["text"][:1500] + ("…" if len(pages[0]["text"]) > 1500 else ""))
```

| Line | Explanation |
|---|---|
| 90 | Adds up the text length of every page. |
| 91 | Two side-by-side columns. |
| 92–93 | Big-number "metric" tiles. `:,` formats with thousands separators (2396 → `2,396`). For the reference PDF: 2 pages, 2,396 characters. |
| 94–95 | A collapsible preview of page 1, truncated to 1,500 characters with an ellipsis if longer. |

### Step 2: Chunk (lines 98–110)

```python
99  st.header("2️⃣ Chunk — split into small pieces")
100 st.markdown(f"""
101 Created **{len(chunks)} chunks** of up to **{chunk_size}** characters with **{overlap}** characters of overlap.
...
106 """)
107 with st.expander("Inspect the first 3 chunks (notice the overlapping text)"):
108     for c in chunks[:3]:
109         st.markdown(f"**Chunk {c.id}** · page {c.page} · {len(c.text)} chars")
110         st.code(c.text, language=None)
```
An f-string markdown block reports the chunk count and settings (6 chunks for the defaults), then an
expander shows the first three chunks in code boxes (`language=None` means no syntax colouring) so
you can see the repeated overlap text.

### Step 3: Embed (lines 113–140)

```python
115 chunk_vecs = embed_chunks(tuple(c.text for c in chunks))
```
Builds a tuple of chunk texts and calls the cached embedder. `chunk_vecs` has shape `(6, 384)` for
the reference PDF.

```python
116 st.markdown(f"""
117 Each chunk is now a list of **{chunk_vecs.shape[1]} numbers** (model: `{rag.EMBED_MODEL_NAME}`).
118 Matrix shape: **{chunk_vecs.shape[0]} chunks × {chunk_vecs.shape[1]} dimensions**.
...
123 """)
```
`.shape` is a tuple `(rows, columns)`; `shape[1]` is 384 and `shape[0]` is the chunk count.

```python
124 with st.expander("Peek at a real embedding vector"):
125     st.write(f"First 12 of {chunk_vecs.shape[1]} values for chunk 0:")
126     st.code(np.array2string(chunk_vecs[0][:12], precision=4), language=None)
127     st.caption(f"Vector length (norm) = {np.linalg.norm(chunk_vecs[0]):.3f} → normalized to 1, "
128                "so cosine similarity is just a dot product.")
```
`chunk_vecs[0][:12]` is the first 12 of chunk 0's 384 numbers; `array2string(..., precision=4)`
prints them with four decimals. `np.linalg.norm` computes the vector length, which prints `1.000`,
proving the normalisation worked.

```python
130 with st.expander("🧪 Mini-lab: see semantic similarity with your own sentences"):
131     colA, colB = st.columns(2)
132     s1 = colA.text_input("Sentence A", "The customer's card was declined at checkout.")
133     s2 = colB.text_input("Sentence B", "The issuer rejected the transaction.")
134     s3 = st.text_input("Sentence C (unrelated)", "I baked a chocolate cake on Sunday.")
135     v = rag.embed(get_embedder(), [s1, s2, s3])
136     m1, m2 = st.columns(2)
137     m1.metric("Similarity A ↔ B", f"{float(v[0] @ v[1]):.3f}")
138     m2.metric("Similarity A ↔ C", f"{float(v[0] @ v[2]):.3f}")
```
Three editable sentences are embedded together in one call. `v[0] @ v[1]` is the dot product of two
vectors, i.e. their cosine similarity. With the defaults the app shows **A↔B = 0.460** and
**A↔C = 0.084**: related meaning despite no shared vocabulary, versus unrelated.

### Step 4: Retrieve (lines 143–185)

```python
144 st.header("4️⃣ Retrieve — semantic search")
145 query = st.text_input("Ask a question about your PDF", placeholder="e.g. What is the refund policy?")
146 if not query:
147     st.stop()
```
A text box with grey placeholder text. Empty string means no question yet, so stop.

```python
149 query_vec = rag.embed(get_embedder(), [query])[0]
150 top, all_scores = rag.semantic_search(query_vec, chunk_vecs, top_k)
151 retrieved = [chunks[i] for i, score in top if score >= min_score]
```

| Line | Explanation |
|---|---|
| 149 | Embeds the question. `embed` expects a list and returns a matrix, so `[query]` wraps it and `[0]` picks the single resulting vector. |
| 150 | Scores it against every chunk. `top` = list of `(chunk_index, score)`, best first; `all_scores` = scores for all chunks. |
| 151 | **The cutoff.** A list comprehension turns each `(index, score)` pair into the actual `Chunk`, but only if `score >= min_score`. `retrieved` is what proceeds to the prompt. |

```python
159 for rank, (i, score) in enumerate(top, start=1):
160     c = chunks[i]
161     with st.container(border=True):
162         status = "" if score >= min_score else " · ⛔ below cutoff"
163         st.markdown(f"**#{rank} · Chunk {c.id} · page {c.page} · similarity `{score:.3f}`{status}**")
164         st.progress(max(0.0, min(1.0, score)))
165         st.write(c.text)
```

| Line | Explanation |
|---|---|
| 159 | Loops over the top-K results with ranks 1, 2, 3. `(i, score)` unpacks each pair. |
| 160 | Looks up the chunk. |
| 161 | A bordered card. |
| 162 | A conditional expression: empty text if the chunk passed the cutoff, else a "below cutoff" flag. |
| 163 | Heading line showing rank, chunk id, page, score (3 decimals) and any flag. |
| 164 | A progress bar needs a value between 0 and 1. `max(0.0, min(1.0, score))` *clamps* the score into that range (negative scores would otherwise crash it). |
| 165 | The chunk's text. |

```python
167 with st.expander("📊 Similarity score of every chunk (how the ranking was decided)"):
168     df = pd.DataFrame({"chunk": range(len(chunks)), "similarity": all_scores})
169     st.bar_chart(df, x="chunk", y="similarity")
```
Builds a table with one row per chunk and plots it as a bar chart. You should see a few tall bars
(relevant chunks) among low ones.

```python
172 with st.expander("⚖️ Semantic search vs. keyword search on the same query"):
173     kw = rag.keyword_search(query, chunks, top_k)
174     left, right = st.columns(2)
175     left.markdown("**Semantic (meaning)**")
176     for i, s in top:
177         left.markdown(f"- Chunk {i} (p.{chunks[i].page}) — score {s:.3f}")
178     right.markdown("**Keyword (word counts)**")
179     if kw:
180         for i, s in kw:
181             right.markdown(f"- Chunk {i} (p.{chunks[i].page}) — {s} word hits")
182     else:
183         right.warning("No chunk contains your query words — keyword search finds nothing.")
```
Runs the naive keyword search and lists both result sets in two columns. If keyword search returns
nothing, it shows a warning: the situation semantic search handles.

### Step 5: Augment (lines 188–203)

```python
189 st.header("5️⃣ Augment — build the prompt")
190 if not retrieved:
191     st.warning(f"No chunk reached the minimum similarity of {min_score:.2f} "
192                f"(best score: {top[0][1]:.3f}). The question is probably not covered by "
193                "this PDF, so no prompt is built and the LLM will not be called. "
194                "Lower the cutoff in the sidebar to override.")
195     st.stop()
196 prompt = rag.build_prompt(query, retrieved)
```

| Line | Explanation |
|---|---|
| 190 | `retrieved` is empty when every top-K chunk scored below the cutoff. |
| 191–194 | Warning message. `top[0][1]` is the best chunk's score (first pair, second element). |
| 195 | Stops the script here: step 6 (the LLM call) can never run. This is the cost-saving behaviour. |
| 196 | Otherwise, builds the prompt from the survivors. |

```python
202 with st.expander("See the exact prompt sent to the LLM"):
203     st.code(prompt, language="xml")
```
Shows the exact string that will be sent, highlighted as XML-like text. Open this whenever an answer
looks wrong.

### Step 6: Generate (lines 206–229)

```python
207 st.header("6️⃣ Generate — grounded answer")
208 if not api_key:
209     st.info("Add an Anthropic API key in the sidebar to generate an answer. "
210             "Everything above (the 'R' and 'A' of RAG) already works without it.")
211 else:
212     if st.button("Generate answer", type="primary"):
213         with st.spinner("Asking the LLM…"):
214             try:
215                 answer = rag.generate_answer(prompt, api_key, llm_model)
216                 st.markdown(answer)
```

| Line | Explanation |
|---|---|
| 208–210 | No key → explain how to enable generation; retrieval still works. |
| 212 | `st.button` returns `True` only on the single run triggered by the click. Making the LLM call depend on a button prevents a paid API call on every slider move. |
| 213 | Shows a spinner while the block runs. |
| 214 | `try` so a network or key error doesn't crash the page. |
| 215 | Calls the LLM. |
| 216 | Renders the answer as markdown. |

```python
217                 cited = rag.cited_sources(answer, len(retrieved))
218                 st.subheader("Sources used")
219                 if not cited:
220                     st.info("The answer cites no sources (e.g. the model said it doesn't know).")
221                 for n, c in enumerate(retrieved, start=1):
222                     label = f"[{n}] Chunk {c.id} · page {c.page}"
223                     if n in cited:
224                         st.success(f"**✅ Cited — {label}**\n\n{c.text}")
225                     else:
226                         with st.expander(f"Not cited — {label}"):
227                             st.write(c.text)
228             except Exception as e:
229                 st.error(f"LLM call failed: {e}")
```

| Line | Explanation |
|---|---|
| 217 | Parses citations from the answer, bounded by the number of sources actually sent. |
| 218–220 | Sub-heading, plus a note when no citation was found. |
| 221 | Walks the sources in prompt order; `n` matches the `[n]` the model used. |
| 222 | A label tying the prompt id to the real chunk id and page. |
| 223–224 | Cited → a green box with the full text. |
| 225–227 | Not cited → collapsed, still inspectable. |
| 228–229 | Any exception (bad key, no internet, rate limit) is shown as a red message instead of a stack trace. |

**Behaviour to know:** the answer exists only during the run triggered by the click. If you move a
slider afterwards, the script re-runs, the button is no longer "clicked", and the answer disappears.
Click again to regenerate. (Storing it in `st.session_state` would keep it.)

---

## 7. Supporting files — line by line

### `requirements.txt`

```
streamlit>=1.36        the web UI framework (version 1.36 or newer)
pypdf>=4.0             PDF text extraction
sentence-transformers>=3.0   the embedding model library (installs PyTorch)
numpy                  vector maths
pandas                 tables for the bar chart
anthropic              the official Claude API client
python-dotenv          loads .env files
watchdog               file watcher so Streamlit notices edits to imported modules
```
`>=` sets a minimum version; a bare name accepts any version.

### `.env` and `.env.example`

```
ANTHROPIC_API_KEY=sk-ant-...
```
One `NAME=value` per line, no quotes or spaces around `=`. `.env` holds your real secret.
`.env.example` has the same line empty and is safe to share, so others know what to create.
Never paste a real key into chat, code or version control.

### `.gitignore`

```
.env
.venv/
```
Tells git never to track your secret file or the virtual environment (large and machine-specific).

### `run.sh`

```bash
1   #!/usr/bin/env bash
2   # Start the RAG app. Creates the venv and installs dependencies on first run.
3   set -euo pipefail
4   cd "$(dirname "$0")"
5
6   if [ ! -d .venv ]; then
7     echo "Creating virtual environment..."
8     python3 -m venv .venv
9   fi
10  source .venv/bin/activate
11
12  # Reinstall only when requirements.txt changes.
13  if ! cmp -s requirements.txt .venv/.requirements.installed 2>/dev/null; then
14    echo "Installing dependencies..."
15    pip install -q -r requirements.txt
16    cp requirements.txt .venv/.requirements.installed
17  fi
18
19  [ -f .env ] || echo "Note: no .env file found (copy .env.example to .env to set ANTHROPIC_API_KEY)."
20
21  exec streamlit run app.py "$@"
```

| Line | Explanation |
|---|---|
| 1 | *Shebang*: run this file with `bash` found on the PATH. |
| 3 | Safety flags: `-e` exit on any error, `-u` treat unset variables as errors, `-o pipefail` fail if any command in a pipeline fails. |
| 4 | `$0` is the script's path; `dirname` gets its folder; `cd` moves there, so the script works no matter where you launch it from. |
| 6–9 | If the `.venv` folder doesn't exist, create a virtual environment (an isolated Python with its own packages). |
| 10 | Activates it, so `pip` and `streamlit` refer to the venv's copies. |
| 13 | `cmp -s` silently compares `requirements.txt` with a saved copy from the last install. `!` negates: run the block if they differ or the saved copy doesn't exist. `2>/dev/null` hides the error about a missing file. |
| 14–16 | Install dependencies quietly, then save a copy of `requirements.txt` as the marker for "already installed". |
| 19 | `A || B` runs B only if A fails: if there is no `.env`, print a reminder. |
| 21 | `exec` replaces the shell with Streamlit (so Ctrl+C reaches it directly). `"$@"` forwards any extra arguments, e.g. `./run.sh --server.port 8502`. |

Run it with `./run.sh`.

---

## 8. Worked example: your pricing question

**Question:** `what is the monthly base  fee for production tier`

(The double space is in your original question; embedding models ignore it.)

### Step 4 — retrieval scores (real output)

| Rank | Chunk | Page | Similarity | Passes cutoff 0.25? |
|---|---|---|---|---|
| #1 | **2** | 1 | **0.514** | ✅ |
| #2 | 1 | 1 | 0.365 | ✅ |
| #3 | 0 | 1 | 0.149 | ⛔ below cutoff |

Chunk 2 wins because it contains the pricing table ("Tier Name Monthly Base Fee … Production $450").
Chunk 1 ranks second because it ends with the "Service Tiers & Pricing Structure" heading. Chunk 0
is the document header.

**Keyword search** on the same query counted word hits: chunk 2 had **7**, chunks 0 and 3 had **5**
each. It also works here because the question reuses the document's own words ("monthly base fee",
"production", "tier").

### Step 5 — the exact prompt

With the default cutoff (0.25) chunk 0 is dropped, so only two sources are sent. (The prompt below
shows the three-chunk version, which is what you get with the cutoff set to 0 or an earlier version
of the app.)

```xml
Answer the question using ONLY the sources below. Cite sources like [1], [2]. If the answer is not in the sources, say you don't know — do not make anything up.

<sources>
<source id="1" page="1">
ations can select from three primary subscription tiers based on throughput requirements and compliance needs. Tier Name Monthly Base Fee Included Compute Vector Index Limit Uptime SLA Developer $0 100,000 vCPU-sec 1 Million vectors 99.5% Production $450 2,500,000 vCPU- sec 50 Million vectors 99.95% Enterprise $2,200 15,000,000 vCPU- sec Unlimited 99.99% 3. Security & Data Retention Policies All data ingested into ACP is encrypted at rest using AES-256-GCM and in transit via TLS 1.3. Customer-ma
</source>

<source id="2" page="1">
ally scales container instances across four global availability zones while maintaining strict tenant isolation. Unlike legacy virtual machine architectures, ACP bills strictly by millisecond execution time and active memory allocation. The default workspace quota includes 500 GB of NVMe block storage and up to 10,000 concurrent API requests per second. 2. Service Tiers & Pricing Structure Organizations can select from three primary subscription tiers based on throughput requirements and complia
</source>

<source id="3" page="1">
Aetheris Cloud Platform: Technical & Policy Reference (2026) Document ID: ACP-REF-2026-04 Effective Date: October 15, 2026 Author: Enterprise Architecture Group, NovaCore Systems Inc. 1. Executive Overview Aetheris Cloud Platform (ACP) is a distributed serverless compute and vector storage environment launched in Q1 2025 by NovaCore Systems Inc. Designed for low-latency AI workloads, ACP automatically scales container instances across four global availability zones while maintaining strict tenant isolation. Unlike legacy virtual machine architectures, ACP bills strictly by millisecond execution time and active memory allocation. The default workspace quota includes 500 GB of NVMe block storage and up to 10,000 concurrent API requests per second. 2. Service Tiers & Pricing Structure Organizations can select from three primary subscription tiers based on throughput requirements and compliance needs. Tier Name Monthly Base Fee Included Compute Vector Index Limit Uptime SLA Developer $0 100,000 vCPU-sec 1 Million vectors 99.5% Production $450 2,500,000 vCPU- sec 50 Million vectors 99.95% Enterprise $2,200 15,000,000 vCPU- sec Unlimited 99.99% 3. Security & Data Retention Policies All data ingested into ACP is encrypted at rest using AES-256-GCM and in transit via TLS 1.3. Customer-ma
</source>
</sources>

Question: what is the monthly base  fee for production tier
```

> Note on source 3 above: in a three-source prompt the third source is chunk 0 (the document
> header). Chunk 0's text is shown here only up to its 500-character boundary, as the app stores it.

### Step 6 — the LLM's answer (your actual result)

```
The monthly base fee for the Production tier is $450 [1].
```

**Why this is correct and verifiable:**

- `[1]` points at `<source id="1">`, which is chunk 2: the highest-scoring chunk, the one containing
  "Production $450".
- The new "Sources used" panel shows chunk 2 in a green **✅ Cited** box so you can read the table
  text yourself.
- The model could not have known this number from training: "Aetheris Cloud Platform" is a synthetic
  document. The $450 had to come from the retrieved text. That is RAG working.

**What could have gone wrong, and didn't:** the table lists three prices ($0, $450, $2,200) in one
flat line. The model had to associate "Production" with "$450" from word order alone. A weaker
model, or a chunk that cut the table in half, could have returned the wrong tier.

---

## 9. Worked example: a question that is not in the PDF

Your own off-topic question isn't recorded in this conversation, so this uses an illustrative one:
**`What is the capital of France?`** The numbers below are real output for that question.

### Step 4 — retrieval

| Rank | Chunk | Similarity | vs cutoff 0.25 |
|---|---|---|---|
| #1 | 0 | 0.081 | ⛔ below |
| #2 | 1 | 0.044 | ⛔ below |
| #3 | 2 | 0.015 | ⛔ below |

Top-K still returns three chunks; they are just the least irrelevant. Their scores are close to 0
("unrelated"), compared with 0.514 for the pricing question. Keyword search found only hits on
common words ("the", "what", "is"), not meaningful ones.

### Step 5 — the cutoff fires

`retrieved` is empty, so the app shows:

> ⚠️ No chunk reached the minimum similarity of 0.25 (best score: 0.081). The question is probably
> not covered by this PDF, so no prompt is built and the LLM will not be called.

`st.stop()` ends the run. **No tokens spent, no API call.**

### What if you lower the cutoff to 0?

The three weak chunks are sent. This is the prompt (identical structure to §8, different question):

```xml
Answer the question using ONLY the sources below. Cite sources like [1], [2]. If the answer is not in the sources, say you don't know — do not make anything up.

<sources>
<source id="1" page="1"> …chunk 0 text… </source>
<source id="2" page="1"> …chunk 1 text… </source>
<source id="3" page="1"> …chunk 2 text… </source>
</sources>

Question: What is the capital of France?
```

Now the second safety net matters: the instruction "If the answer is not in the sources, say you
don't know". The model should reply that it doesn't know, with no citations. The "Sources used" panel
then shows the note *"The answer cites no sources"*. You tested this scenario earlier and confirmed
it worked.

**Two layers of protection:**

1. **Retrieval-side (cutoff):** cheap, deterministic, free. Catches clearly irrelevant questions.
2. **Prompt-side (instruction):** relies on the model's judgement. Catches questions where chunks
   look vaguely related but don't actually contain the answer.

The cutoff cannot replace the instruction: a question like "What is the fee for the Platinum tier?"
scores highly (it shares vocabulary with the pricing chunk) but the answer isn't there.

---

## 10. Bugs we hit and what they teach

### 10.1 `'ThinkingBlock' object has no attribute 'text'`

**Cause:** the original code was `return resp.content[0].text`. It assumed the first block of the
reply is always text. This model can return a `thinking` block first, and thinking blocks have no
`.text`.

**Fix (line 170):** keep only blocks whose `type == "text"`.

**Lesson:** API responses are lists of typed blocks. Never index by position; filter by type.

### 10.2 "Still failing after the fix"

**Cause:** Streamlit had already imported `rag.py` and kept the old version in memory. Streamlit
re-runs `app.py` on each interaction, but a module that's already imported is not re-read from disk.
Calling `generate_answer` directly in a fresh Python process proved the code was fine.

**Fix:** restart Streamlit, and install `watchdog` so Streamlit watches imported files for changes.

**Lesson:** when "the fix doesn't work", first confirm the running process has the new code.

### 10.3 Answers disappear after touching a slider

Not a bug, but a consequence of Streamlit's re-run model (see §6, end). A "result persists" feature
needs `st.session_state`.

---

## 11. Experiments to try

Use `rag_test_document.pdf` and the question *"what is the monthly base fee for production tier"*.

| Experiment | Setting | What to observe |
|---|---|---|
| **Tiny chunks** | chunk size 200, Top-K 1 | The table row gets cut into pieces; the top chunk may contain "Production" but not "$450", or the opposite. Answer may become "I don't know" or wrong. |
| **Huge chunks** | chunk size 1200 | Fewer chunks; scores become closer together because each chunk covers many topics. |
| **No overlap** | overlap 0 | The chunk 1/2 and 2/3 boundaries have no shared text; check whether any key phrase is split. |
| **Top-K 1 vs 8** | Top-K | With 1, no safety margin. With 8 (and cutoff 0), nearly the whole document is pasted in and noise grows. |
| **Paraphrase** | "How much does the prod plan cost each month?" | Keyword search finds almost nothing ("plan", "cost" aren't in the PDF); semantic search should still rank chunk 2 first. |
| **Wrong tier trap** | "What is the fee for the Platinum tier?" | Retrieval scores high (shared vocabulary), cutoff won't block it; only the prompt instruction can make the model say "not in the sources". |
| **Cutoff sweep** | cutoff 0 → 0.5 | At 0.5, only chunk 2 (0.514) survives for the pricing question: one source, a tighter prompt. At 0.55 nothing survives. |
| **Mini-lab** | your own sentences | Try sentences with the same meaning and different words, then same words and different meaning ("bank of a river" vs "bank account"). |

---

## 12. From demo to production

| This demo | Production |
|---|---|
| NumPy array in memory | Vector DB (FAISS, Chroma, pgvector, Pinecone) with approximate-nearest-neighbour indexes |
| Fixed-size character chunks | Structure-aware chunking (headings, paragraphs, sentences) |
| Flattened table text | Table extraction that preserves rows and columns (the pricing table here is a good example) |
| Pure vector search | **Hybrid** search (BM25 keywords + vectors) plus a **re-ranker** model |
| One fixed cutoff | Calibrated thresholds, per-collection |
| Raw query | Query rewriting and multi-query expansion |
| Answer vanishes on rerun | Conversation history and `st.session_state` |
| Parse `[n]` with a regex | Structured citations from the API |
| No evaluation | Retrieval metrics (recall@K, MRR) and answer-faithfulness evals on a labelled question set |
| Text PDFs only | OCR for scans |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation: retrieve relevant text, add it to the prompt, generate an answer from it |
| **LLM** | Large language model, here Claude |
| **Chunk** | A small piece of the document (here ≤500 characters) that is embedded and retrieved as a unit |
| **Overlap** | Characters repeated between consecutive chunks so boundary-crossing sentences survive |
| **Embedding** | A vector (384 numbers here) representing the meaning of a text |
| **Vector** | An ordered list of numbers; a point or arrow in high-dimensional space |
| **Normalised vector** | A vector scaled to length 1 |
| **Dot product** | Multiply matching entries and add them up |
| **Cosine similarity** | The cosine of the angle between two vectors; 1 = same direction, 0 = unrelated |
| **Top-K** | Keep only the K highest-scoring results |
| **Cutoff / threshold** | A minimum score below which results are discarded |
| **Semantic search** | Searching by meaning (embeddings) rather than by exact words |
| **Keyword search** | Searching by word matches |
| **Prompt** | The full text sent to the LLM |
| **Grounding** | Constraining the model to answer from supplied sources |
| **Hallucination** | A fluent but invented or unsupported answer |
| **Token** | The unit an LLM reads and writes (roughly ¾ of a word); limits and prices are counted in tokens |
| **Content block** | One item in an API reply (`text`, `thinking`, …) |
| **Context window** | The maximum amount of text a model can consider at once |
| **Virtual environment (`.venv`)** | An isolated folder of Python packages for one project |
| **Environment variable** | A named value in the process's environment, e.g. `ANTHROPIC_API_KEY` |
| **Streamlit rerun** | Streamlit re-executes the whole script after each interaction |
| **Cache** | Stored results reused when inputs haven't changed |

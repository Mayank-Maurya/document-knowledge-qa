# Document Q&A from scratch

Ask a question about a set of documents and get an answer in which every sentence points to the passage it came from, and is checked against it. Plain Python, no LangChain or LlamaIndex, so every step is visible. The full plan is in [document-qa-from-scratch.md](document-qa-from-scratch.md).

```mermaid
flowchart LR
    F["Files"] --> P["1. Parse"] --> C["2. Chunk"]
    C --> S["3. Find the right chunks"]
    Q["Question"] --> S
    S --> W["4. Write a cited answer"] --> K["Check every sentence"] --> A["Answer + sources"]
```

## Try it

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                  # scanned pages also need Tesseract: brew install tesseract
echo "OPENROUTER_API_KEY=sk-or-..." > .env        # your own key; git ignores this file

python -m answer.ask "How much is the security deposit on the office lease?"     # the sample documents
python -m answer.ask "What is the notice period?" contract.docx nda.pdf          # your own files
pytest                                                                           # tests that need the key skip without it
```

## 1. Parse: file → text

Docling turns PDFs, scans (with OCR), Word, Excel and PowerPoint into Markdown, and remembers where each page starts. Headings, numbered clauses and tables survive.

## 2. Chunk: text → passages

The text is cut into passages of up to 1,000 characters along headings and paragraphs, never across a page. Tables are cut into groups of whole rows, and each group keeps the table's header. Every chunk remembers its heading, page and exact characters.

## 3. Find the right chunks

```mermaid
flowchart LR
    Q["Question"] --> K["Keyword search"] --> H["Hybrid"]
    Q --> V["Vector search"] --> H
    H --> R["Reranker"] --> T["Top 5 chunks"]
```

- **Keyword search (BM25)**: chunks that share the question's words, with rare words counting more. Exact on codes like `INV-2026-0147`, blind to the same idea in other words.
- **Vector search**: a small model turns each chunk and the question into 384 numbers. Similar meaning gives similar numbers, even with no shared words, or in Arabic.
- **Hybrid**: the two scores can't be added, so the lists are merged by rank: each chunk gets `1 / (60 + rank)` from every list it is in.
- **Reranker**: a second model reads the question with each of the top 50 chunks and re-sorts them. Most accurate, and slowest.

"How much money must the occupier hand over upfront as a guarantee?" shares no words with its answer, "the Tenant shall pay a security deposit". Keyword search misses it, vector search finds it at rank 11, and the reranker lifts it to rank 3.

Measured on 48 made-up questions (`python -m eval.score`), each stored with the exact sentence that answers it. The 43 that have an answer are counted:

| Method | Answer in the top 5 | Time per question |
|---|---|---|
| Keyword | 59% | under 1 ms |
| Vector | 76% | 4 ms |
| Hybrid | 67% | 4 ms |
| Hybrid + reranker | **81%** | 1.7 s |

- Keyword is perfect on exact codes and table lookups, and finds nothing when an English question asks about an Arabic document.
- Hybrid does worse than vector alone because of those Arabic questions: keyword's wrong English chunks outvote the right Arabic one. The reranker fixes that.
- Tuning BM25's two settings moved the result by about 2 questions, so the defaults stay.

## 4. Write an answer you can prove

```mermaid
flowchart LR
    T["Top 5 chunks"] --> W["Writer"] --> C["Citations"] --> K["Checker"] --> A["Answer + a verdict per sentence"]
```

- **Writer** (Sonnet 5.5): sees the 5 chunks as `[P1]` to `[P5]` and must answer only from them, ending every sentence with its marker. If they don't answer the question it says exactly "The documents don't say."
- **Citations**: code checks every sentence has a marker for a passage it was really shown, asks once more if not, and maps each marker to its document, page and characters.
- **Checker**: every number in a sentence must appear in its passage, then a judge model (Haiku 5.5) decides whether the passage really says it.

A real run (10 s, under 1 cent):

```text
The security deposit is AZD 64,500, equal to three months' rent for the first lease year, and it is paid on signing [P1].
The Landlord returns it, without interest, within thirty days after the end of the lease [P1].
The Landlord may deduct amounts owed by the Tenant for unpaid rent, service charge or damage beyond fair wear and tear [P1].

[P1] office_lease.pdf, page 1, characters 1802 to 2131 (6. Security deposit)

supported · NOT SUPPORTED (leaves out the deductions) · supported
```

The middle flag is a false alarm: the deductions are in the next sentence, and the checker reads each sentence on its own.

**Which judge?** Measured on 51 sentences labelled by hand (`python -m eval.checker_score`):

| Judge | Bad sentences caught | Good sentences wrongly flagged | Time | Cost |
|---|---|---|---|---|
| Number check (code) | 3 of 25 | 3 of 26 | instant | free |
| **Haiku 5.5** | **25 of 25** | 3 of 26 | 1.3 s | half a cent for all 51 |
| Local entailment model (mDeBERTa-v3, on the laptop) | 16 of 25 | 3 of 26 | 0.09 s | free |

The local model is free and 14 times faster, but it missed every sentence that dropped a condition. Dropping an "only if" makes a sentence say *less* than its passage, and these models accept that. For tax advice that is the mistake that matters most, so the checker uses Haiku.

**Does the writer make things up?** `python -m eval.writer_experiments` skips search and hands the writer passages directly. Given the right passages, it answered 10 of 10 correctly. Given passages that don't hold the answer, it refused 7 times. The other 3 times it answered only part, or worked a figure out and said so. It never made up a fact.

## Where things are

| Folder | What it holds |
|---|---|
| `parsing/` | step 1: Docling parser |
| `chunking/` | step 2: chunker |
| `search/` | step 3: keyword, vector, hybrid, reranker |
| `answer/` | step 4: model call, writer, citations, checker, local judge, and the `ask` command |
| `eval/` | the made-up documents, labelled questions and sentences, and the scoring scripts |
| `tests/` | `pytest`, also run on GitHub for every push |

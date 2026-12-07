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

## 5. See inside it and measure it

```bash
python -m eval.trace paraphrase-05                                # one eval question, every step shown
python -m eval.trace "What is the notice period?" contract.docx   # any question, on any files
python -m eval.answer_score                                       # all 48 graded; or some: office_lease.pdf, table, two-04
```

**Trace.** Every step writes into one record of the question: each search's top 50 with ranks and scores, the passages shown to the writer, every model call (its exact prompt, reply, seconds and cost), the citations and the checker's verdicts. `eval.trace` prints it in pipeline order and saves it in `eval/runs/`. It starts with the journey of each chunk that mattered; ★ marks the one that holds the answer:

```text
paraphrase-05 (paraphrase): How much money must the occupier hand over upfront as a guarantee?
   keyword       vector        hybrid         reranked      shown  chunk
   —             13  0.763     25  0.0137     1   -4.25     P1     employment_contract.docx p1 2050-2390 7. Allowances and benefits
   —             15  0.762     29  0.0133     2   -4.83     P2     office_lease.pdf p2 2860-3058 10. Insurance
★  —             11  0.763     21  0.0141     3   -5.41     P3     office_lease.pdf p1 1802-2131 6. Security deposit
   …
   —             1   0.782     6   0.0164     29  -9.11            office_lease.pdf p1 1231-1405 4. Fit-out period
   1   6.04      24  0.755     2   0.0283     31  -9.31            expense_policy.md p1 152-378 1. Scope
   2   5.16      10  0.764     1   0.0304     38  -10.03           office_lease.pdf p2 4544-4810 16. Governing law
```

Then each stage's top 10, the prompt, the reply, the citations, the checker's verdicts, and a **diagnosis**: the plan's eight questions in order (is the answer whole in one chunk? did a search find it? did it reach the prompt? is the answer right? the citation? the checker?), stopping at the first "no", which names the step to fix.

**Answer scoring.** Each answerable question has a reference answer and the key facts it must contain. A grader model (Haiku 5.5) reads the answer and the passages it cites: correct means every key fact is there and none is contradicted, grounded means every sentence is backed by its passage. Code decides whether the answer cites the passage that holds the answer, and whether a refusal was right. All 48 took 6.4 minutes and $0.31:

| Type | Questions | Correct | Grounded | Citation exact | Refused when it should | Wrongly refused |
|---|---|---|---|---|---|---|
| Exact | 9 | 9 | 9 of 9 | 9 | | 0 |
| Paraphrase | 12 | 6 | 6 of 6 | 6 | | 6 |
| Two passages | 7 | 5 | 7 of 7 | 5 | | 0 |
| Table | 8 | 8 | 8 of 8 | 8 | | 0 |
| Arabic | 7 | 6 | 6 of 6 | 6 | | 1 |
| Unanswerable | 5 | 5 | | | 5 of 5 | |
| **All** | **48** | **39** | **36 of 36** | **34 of 43** | **5 of 5** | **7 of 43** |

Grounded counts only the answers that weren't refusals.

- All 9 wrong answers stop at step 5: the passage with the answer never reached the writer. The writer then refused 7 times and answered the other 2 only in part; the grader found nothing made up.
- In 5 of the 6 paraphrase misses, hybrid search had the answer in its top 6 and the reranker pushed it down, to between 9 and 33. For "Who will examine the company's books for 2026?" it filled its top 10 with invoice rows from the ledger, and the answer fell from hybrid rank 3 to 20.
- Checked against 30 answers graded by reading the documents (`eval/answer_grades.json`, run with `python -m eval.answer_score check-judge`), the grader agrees on 28 of 30 for correct and 30 of 30 for grounded. Both misses are answers that wrongly said "the documents don't say" whether the employee is an engineer: the hand grade counts that as wrong, the grader let it pass.

## Where things are

| Folder | What it holds |
|---|---|
| `parsing/` | step 1: Docling parser |
| `chunking/` | step 2: chunker |
| `search/` | step 3: keyword, vector, hybrid, reranker |
| `answer/` | step 4: model call, writer, citations, checker, local judge, and the `ask` command |
| `eval/` | the made-up documents, labelled questions and sentences, the scoring scripts, and the trace with its explain view; runs are saved in `eval/runs/` |
| `tests/` | `pytest`, also run on GitHub for every push |

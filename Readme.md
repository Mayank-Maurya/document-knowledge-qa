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
createdb docqa && createdb docqa_test             # Postgres with pgvector (section 9); docqa_test is the tests'
echo "DATABASE_URL=postgresql:///docqa?host=/tmp" >> .env
python -m store.db                                # the store's tables

python -m answer.ask "How much is the security deposit on the office lease?"     # the sample documents
python -m answer.ask "What is the notice period?" contract.docx nda.pdf          # your own files
pytest                                                                           # tests that need the key or the database skip without them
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

With the 11 questions section 6 adds (two separate facts, or one fact leading to the next), 54 are counted: keyword 62%, vector 74%, hybrid 69%, hybrid + reranker 78% in the top 5.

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

## 6. Harder questions

```bash
python -m answer.chat                                                   # a conversation: follow-ups work
python -m answer.ask --agent "Who takes over from the person who signed the office lease for the tenant?"
python -m eval.answer_score --no-rewrite follow_up                      # or --agent multi_hop table_math
```

Three kinds of question one search can't answer:

- **A follow-up.** "And in the third year?" means nothing on its own. A **rewrite** (Haiku 5.5, on every question) turns it into "What is the annual rent in the third lease year?" from the turns before it, and splits a question that asks two separate things into parts. Each part is searched, and each part's top 5 are merged.
- **One fact leading to the next.** "Who takes over from the person who signed the office lease?" needs the signer's name before it can look for her successor. The **agent** (Sonnet 5.5, `--agent`) gets tools instead of passages: search, read pages, list the documents. It asks for them; the code runs them and sends the results back as numbered passages, until it answers, or after 8 steps or about 60,000 tokens. The budget is checked after each step, so the final answer and its one retry can go past it.
- **A count or a sum.** The **tables tool** puts every sheet into DuckDB, and the agent writes SQL. Only a single SELECT runs, with no file access and at most 50 rows back. The result is a passage like any other, so it is cited and checked.

A real agent run (16 s, 3 cents):

```text
1. list_documents() → 10 documents
   search("office lease signed for the tenant; successor takes over") → P1 to P5
2. search("Priya Raman Chief Financial Officer successor appointed effective") → P6, P2 again, P7, P8, P5 again
   read("board_minutes.docx", pages [1]) → P9 to P17

Ahmed Karimi takes over from Priya Raman, but only as interim Chief Financial Officer [P6]. She signed the office
lease for the tenant, Qamar Lantern Trading LLC, as Chief Financial Officer [P2][P4]. ...
```

And a count, where one search listed the 14 overdue invoices it could see:

```text
[P1] client_ledger.xlsx, page 2
Query on Invoices
SQL: SELECT status, COUNT(*) FROM invoices GROUP BY status

| status | count_star() |
| - | - |
| Unpaid | 41 |
| Paid | 102 |
| Overdue | 37 |

There are 37 invoices with the status "Overdue" in the client ledger [P1].
```

Measured with `python -m eval.answer_score` on 24 new questions (5 follow-ups, 5 with two separate facts, 6 multi-hop, 8 counts and sums on the spreadsheet), plus the earlier ones:

| Questions | Searched as typed | Rewritten |
|---|---|---|
| Follow-ups | 1 of 5 | **5 of 5** |
| Two separate facts | 3 of 5 | **5 of 5** |
| The 48 earlier questions | 39 of 48 | 39 of 47 graded |

| Questions | One search | Agent |
|---|---|---|
| Two passages | 4 of 6 graded | **7 of 7** |
| Multi-hop | 1 of 6 | **5 of 6** |
| Counts and sums (agent with the tables tool) | 2 of 8 | **8 of 8** |
| Cost and time per question, passages and multi-hop | $0.008, 9 s | $0.029, 15 s, 1.5 tool steps |
| Cost and time per question, counts and sums | $0.023, 21 s | $0.015, 8 s, 1.1 tool steps |

- The rewrite fixes follow-ups and two-part questions for about 1 s and $0.0001 a question, and leaves standalone questions alone: it reworded 1 of 47 (adding "loss", which helped). The first version merged each part's whole top 50, and the passages that were fair for both parts pushed out one part's best; merging only each part's top 5 fixed it.
- The agent answers what one search can't, at 3.6 times the cost and 1.7 times the time, because the whole conversation is sent again at every step. It never needed the 8-step limit. Its one miss read the passage it needed and left the fact out.
- A model can't count rows it isn't shown. One search got only the two questions about the 40-client sheet right, which fits in 5 passages; the 180 invoices don't. With SQL all 8 were right, and cheaper, because the answer no longer lists rows. And only the agent cited where each number comes from, its query: 8 of 8 against 0 of 8 for one search, which cited rows.

Honest limits: 5 to 8 questions a kind, and answers vary between runs. 2 answers went ungraded because a judge's or the grader's JSON couldn't be read. 10 of 13 agent answers opened with a sentence without a marker and needed the retry. A sum cites the whole sheet and its SQL, not each row it added. The rewrite sees only the last 3 turns.

## 7. Head-to-head

The final exam: 41 questions the system was never tuned on, over 39 files it had never seen (PDF, Word and Excel: 8 public, 31 made up; `bench/`), sent to this system and to another company's document-Q&A service. The other app gets the files uploaded into one namespace, and each question in its own call, with its best settings. Grading is blind: both answers lose their citation markers, which would give the app away, and the judge (Haiku 5.5, step 12's rules for correct) sees only the question, its reference and key facts, and the answer. Code checks that the answer cites every file that holds the answer.

```bash
python -m eval.bench run bench/questions.json bench/documents eval/runs/bench/ours.json      # this system: agent + tables
# the other app's answers go in eval/runs/bench/other.json, in the same shape, from its own runner
python -m eval.bench grade bench/questions.json eval/runs/bench/ours.json eval/runs/bench/other.json
python -m eval.bench check-hand eval/runs/bench       # after filling in correct A / correct B in hand_grades.csv
python -m eval.bench run ... --model anthropic/claude-haiku-5.5                        # another model writing
```

`run` keeps the answers already saved and re-asks only the failed ones. `grade` writes the report, the judge's grades, a sheet to grade by hand with each question's answers as A and B in a seeded random order, and the key to which is which. Results of 10 December 2026 are in `bench/results/2026-12-10/`:

| Questions | n | This system | Other app |
|---|---|---|---|
| Exact | 5 | 5 | 5 |
| Paraphrase | 6 | 6 | 6 |
| Two files | 5 | 5 | 5 |
| Multi-hop | 5 | 5 | 5 |
| Counts and sums | 6 | 5 | 3 |
| Arabic | 4 | 4 | 4 |
| Long document | 3 | 3 | 3 |
| Not found | 7 | 6 | 7 |
| **All: correct** | **41** | **39 (95%)** | **38 (93%)** |
| Cites every right file | 34 | 33 | 34 |
| Seconds per answer: median, slowest 10% | | 15.2, 19.5 | 26.1, 56.9 |
| Cost per answer | | $0.043 | not reported |

- **The split:** only this system right on 3 (three counts and sums, where the other app's totals were off; one of its replies was mostly its own raw tool calls), only the other app on 2, both on 36, neither on none. Sign test: p = 1.0. The two systems can't be told apart on this set.
- **This system's 2 misses are runs that failed, not wrong answers:** a count and a not-found question stopped with "ran out of tokens" (the limit was 4,000) three times each, and no answer counts as wrong. The code wasn't changed during the run, because the set is held back; what came after is below.
- **Not yet trusted:** the blind judge agreed with hand grades on 28 of 30 when it saw the cited passages (section 5), but not yet in this blind form. Grade `hand_grades.csv` and run `check-hand` before believing these numbers.

What isn't the same for both:
- The other app reports no cost. This system's cost includes its checker.
- The other app answers with its own model (GPT-5.4); this one with Sonnet 5.5.
- This system's parser reads scanned pages in English only; the other app reads them itself.
- The other app's seconds include the network.
- Blind grading is imperfect: the other app writes Markdown, and this one ends a partial answer with "The documents don't say…".
- The other app is called directly, without the layer a product would put around it.

**After the fact: a higher limit, and Haiku.** Two experiments on the same, already-used set, so they are not a fresh benchmark: anything tuned on these questions would score well on them. Both are graded against the other app's same answers, each into its own folder (`*-sonnet-8k.*` and `*-haiku.*` in `bench/results/2026-12-10/`).
- **Sonnet 5.5, 8,000 tokens:** the writer's limit went to 8,000 and only the two failed questions were asked again. The count now answers, and right. The not-found question still fails, and not for tokens: its first answer leaves two sentences without a marker, and the retry, which offers no tools, comes back empty after the model reasons about searching once more. The model call reports an empty reply as running out of tokens.
- **Haiku 5.5** writes the answers and runs the agent on all 41, with the same 8,000 limit; the checker was Haiku already. The judge is Haiku 5.5 too, so it could favour these answers.

Each cell is Sonnet (8,000) · Haiku · the other app:

| Questions | n | Correct | Right file | Median s | 90th pct s | Cost per answer |
|---|---|---|---|---|---|---|
| Exact | 5 | 5/5 · 5/5 · 5/5 | 5/5 · 5/5 · 5/5 | 11 · 9 · 14 | 17 · 17 · 25 | $0.035 · $0.0016 · — |
| Paraphrase | 6 | 6/6 · 5/6 · 6/6 | 6/6 · 6/6 · 6/6 | 13 · 14 · 25 | 18 · 20 · 40 | $0.037 · $0.0022 · — |
| Two files | 5 | 5/5 · 5/5 · 5/5 | 5/5 · 5/5 · 5/5 | 14 · 10 · 24 | 18 · 15 · 35 | $0.039 · $0.0017 · — |
| Multi-hop | 5 | 5/5 · 5/5 · 5/5 | 5/5 · 4/5 · 5/5 | 19 · 16 · 31 | 24 · 21 · 37 | $0.056 · $0.0025 · — |
| Counts and sums | 6 | 6/6 · 6/6 · 3/6 | 6/6 · 6/6 · 6/6 | 14 · 10 · 70 | 25 · 18 · 100 | $0.032 · $0.0019 · — |
| Arabic | 4 | 4/4 · 0/3 · 4/4 | 4/4 · 2/4 · 4/4 | 23 · 24 · 37 | 33 · 31 · 80 | $0.060 · $0.0047 · — |
| Long document | 3 | 3/3 · 3/3 · 3/3 | 3/3 · 3/3 · 3/3 | 15 · 13 · 36 | 20 · 16 · 38 | $0.029 · $0.0022 · — |
| Not found | 7 | 6/7 · 7/7 · 7/7 | | 14 · 18 · 24 | 21 · 26 · 46 | $0.055 · $0.0038 · — |
| **All** | **41** | **40/41 · 36/40 · 38/41** | 34/34 · 31/34 · 34/34 | 15 · 13 · 26 | 21 · 21 · 57 | $0.043 · $0.0026 · — |

- **Sonnet (8,000) against the other app:** only Sonnet right on 3 (the same three counts and sums), only the other app on 1 (the not-found question that still fails), both on 37. Sign test: p = 0.625.
- **Haiku against the other app:** only Haiku right on 3 (the same counts and sums), only the other app on 4, both on 33; one Haiku answer is left out because the judge's reply couldn't be read. Sign test: p = 1.0.
- **Haiku against Sonnet:** about 16 times cheaper per answer and a little faster, and right on every count, sum and not-found question, including the one Sonnet's run fails. It loses the Arabic documents: on 2 of the 4 its searches never reached the Arabic file, so it said the documents don't say, or answered from the English ledger; on a third it found the guide but added a registration threshold the guide rules out; the fourth looks right, but its grade couldn't be read. It also answered "No" to a yes/no question whose facts it then gave right. One of its correct multi-hop answers cites only one of the two files it needed.

## 8. Ask every document

```bash
python -m eval.per_document_experiments OUT.json 1 2 3        # the step-16 experiment, with Haiku 5.5
python -m eval.per_document_experiments OUT.json 2-sonnet     # way 2 with Sonnet 5.5, added to OUT.json
```

The second job: a list of documents and a few questions, and every question answered for every document. `answer_document(document, questions)` in `answer/per_document.py` returns one `Cell` per question: a value in the question's type (yes/no, choice, date, amount or text), any condition the passage attaches to it, the characters it cites, and a status.

- **A short document** goes to the model whole, as its numbered passages, with all its questions, in one call (Haiku 5.5).
- **A long one**, over its questions × 4,000 tokens of passages (80,000 tokens for 20 questions), is searched inside itself for each question: keyword and vector search and the reranker, built from its own chunks only, then its best passages up to 4,000 tokens, one call per question.
- **Silence is never "No".** The model may answer *not found*, *not applicable* or *unclear*, and those cells keep no value. An answer keeps its value only if it fits its type, cites a passage it was shown, has its numbers in that passage, and the judge (step 10) agrees the passage backs it with its condition. Anything else becomes *needs review*: no value, and the reason.

**Experiment.** 10 made-up leases × 10 questions (`eval/make_leases.py`), every answer known by construction: 6 cells with nothing to find, 5 that don't apply, and 1 the lease contradicts itself on. Nine leases are 40,000 to 53,000 characters, the tenth 330,000 (about 150,000 tokens), so `answer_document` searches it at the real threshold. Three ways, with Haiku 5.5 answering, then way 2 again with Sonnet 5.5; Haiku 5.5 judges in all of them. Graded in code, so no model grades: exact for yes/no and choices, the same date or amount however it is written, the key word for text. Results are in `bench/results/2026-12-10/per-document.json`.

| Way | Right | Invented a value | Other wrong | Needs review | Calls | Tokens in | Seconds | Cost |
|---|---|---|---|---|---|---|---|---|
| 1. One call per question, the whole document | 99 | 0 | 0 | 1 | 100 | 3,510,770 | 270 | $0.97 |
| 2. One call per document, the whole document | 95 | 0 | 0 | 5 | 10 | 353,219 | 149 | $0.11 |
| 3. One call per question, passages found inside it | 99 | 0 | 1 | 0 | 100 | 513,376 | 415 | $0.06 |
| 2 with Sonnet 5.5 | 98 | 0 | 0 | 2 | 10 | 353,219 | 145 | $0.76 |

Calls and tokens are the answering calls. Seconds and cost include the checks: 87 or 88 judge calls a way, about 110 s one after another and under 1 cent. Way 3's seconds include 170 s of building each lease's search indexes. For way 3 only, the threshold was lowered to 0, so every lease was searched.

Per question, 8 of the 10 were right in all 40 cells. The other two:

| Question | 1 | 2 | 3 | 2 with Sonnet |
|---|---|---|---|---|
| May the tenant end the lease before the term ends? (yes/no) | 10 | 6 | 10 | 9 |
| How much notice must the tenant give to do that? (text) | 9 | 9 | 9 | 9 |

- **No way invented a value**, and none gave a wrong one. The 6 cells with nothing to find came back *not found* and the self-contradicting rent frequency *unclear*, every time. Every miss but one is a cell the checker refused: the value was right each time, and what failed was the condition beside it, missing or wrong. The other is a *not found* that should have been *not applicable*.
- **One call per document** reads each lease once: 10 times fewer tokens and 9 times cheaper than one call per question, and 4 times faster to answer (39 s against 158 s, before the checks).
- **What it costs is the break column.** Asked in one call whether the tenant may end the lease early and how much notice it must give, the model put the notice only in the notice answer, so the "Yes" lost a condition its passage attaches, and the judge refused it: 4 times in 10 with Haiku, once with Sonnet. Asked on its own, the "Yes" carried its whole condition every time. That is how one long call went wrong here: not swapped answers, but answers that lean on each other.
- **Searching inside the document** sent half again as many tokens as reading it once, but cost less, because the long lease read whole is a 150,000-token prompt, and above 100,000 tokens Haiku 5.5 costs five times as much per token: $0.50 a million instead of $0.10, by OpenRouter's price list. The recorded costs fit it: way 3, with no prompt that long, cost exactly the base price, while ways 1 and 2 cost 2.7 and 2.6 times it, which is what lease 10's whole-document prompts (ten in way 1, one in way 2) at five times the price add up to. That lease is about three quarters of way 1's cost. Way 3's one miss is a writing problem: search showed the clause saying the tenant has no right to end the lease second, and the model still said *not found*.
- **Haiku or Sonnet:** on way 2, Sonnet lost 2 cells to the checker where Haiku lost 5, neither was ever wrong, and Sonnet cost 7 times as much. Haiku stays the model for cells.
- **A token isn't 4 characters.** These prompts came to 2.5 characters per token, and Haiku's own counts gave 3.2 on prose and 2.6 on the schedules full of room numbers. With 4, the long lease counted as 82,000 tokens and each 4,000-token passage budget let about 6,000 through. The code now counts 2.5, on the passages as sent with their headings. Way 3 was run again at 3 ($0.06; its first run, at 4, got 100 right), and not at 2.5.
- **Spend:** $1.99 for every run, way 3's first included, by OpenRouter's per-call costs and by the key's usage before and after (which lags a few minutes behind).

Honest limits: one kind of document, made up from one template, so cleaner than real leases; one run of each way, and answers vary between runs. Grading looks at the value only, not the condition beside it, so "never wrong" is about values: the conditions are what the checker refused in 7 of the 8 refusals, and nothing graded the ones it let through. Ways 1 and 2 call `answer_from` directly, so lease 10 went whole, a 150,000-token prompt `answer_document` never sends, and that one lease is why way 3 is the cheapest: on the nine other leases, way 2 sends about 200,000 tokens and way 3 about 460,000. The judge refuses a right answer that leaves out any condition its passage attaches, even one another question in the grid asks about: 7 of the 8 refusals. The checks run one after another; running them side by side is step 17's job.

## 9. Index once: the store

Each file is parsed, chunked and embedded once, and kept in Postgres with pgvector; later work finds it by its document id. This is the storage part of step 21, built early: no job queue, workers or firms yet.

```bash
python -m store.db                                       # the tables, from store/schema.sql; safe to run again
python -m store.index eval/documents bench/documents     # files or folders; a file that fails is named at the end
python -m store.index --remove eval/documents/nda.md     # take a file out
```

- **`documents`**, one row per file: id, name, the path it came from, the sha256 of its bytes, the hash of the pipeline that indexed it, the parsed text, where each page starts (a spreadsheet's sheets are pages), when it was indexed. **`chunks`**, one row per chunk: its document, position, characters, page, heading, table header, text, and its 384-number vector. Loading them gives back exactly the Document and Chunks the parser and chunker made.
- **Skip what's done.** A file whose sha256 is stored is skipped, and the parser and the embedder aren't even loaded, unless the pipeline changed: each document keeps a hash of the code that makes its chunks and vectors (the parser, the chunker, `shapes.py` and `search/vector.py`) and of the Docling versions, and a different hash indexes the file again. A changed file replaces the version from the same path in one transaction, its chunks written with one `COPY`: a failure part way leaves the earlier version whole.
- **Search by id.** `build_search(doc_ids)` searches those documents and no others. Vector search runs in Postgres (`<=>`, cosine distance) with the filter inside the query, and compares every vector: 3 ms for 2,800 chunks. An HNSW index would be faster at hundreds of thousands, but it filters after it searches, so it can return fewer hits than asked for. BM25 is the same code, built from the documents' stored chunks (0.1 s for 2,800); fusion and the reranker are unchanged.
- `answer_document(document_id, questions)` reads the document from the store: whole when short, searched inside its id when long.
- **The tables tool** still loads each spreadsheet into DuckDB from its file, at the stored path, and refuses a spreadsheet whose bytes no longer match the stored sha256. The file is already there, so saving its rows too would only add a table. A file indexed again after a move or a rename isn't parsed again, but its document takes the new path and name.
- Every command that takes files (`ask`, `chat`, `--agent`, `eval.trace`, `eval.score`, `eval.answer_score`, `eval.bench run`) indexes them first, which does nothing for files already stored.

There are no migrations. After a change to `store/schema.sql`, drop the tables and index again: `psql docqa -c 'DROP TABLE chunks, documents'`, `python -m store.db`, then `python -m store.index` on your folders, about 5 minutes for the eval and bench folders. The tests make their tables afresh each time.

**Same results.** `eval.score` before and after the store gives the same recall@5, recall@20 and MRR for every method and question type. Hit by hit, the top 50 of keyword, vector and hybrid search are identical on all 59 questions; scores differ by at most 0.0000003, pgvector's cosine in 32-bit numbers against NumPy's dot product of the same unit vectors.

**Second runs do nothing.** Indexing the 10 eval documents took 9.9 s, the 39 bench documents 254 s (108 s of it the 186-page annual report). Run again, both take 0.1 s, nothing parsed or embedded. `eval.score` no longer parses (5.5 s) or embeds (3.4 s) before it starts.

## Where things are

| Folder | What it holds |
|---|---|
| `parsing/` | step 1: Docling parser |
| `chunking/` | step 2: chunker |
| `search/` | step 3: keyword, vector, hybrid, reranker |
| `store/` | the store: schema, the index command, loading and the document filter (section 9) |
| `answer/` | steps 4, 6 and 8: model call, writer, citations, checker, local judge, rewrite, agent, tables tool, per-document answers, and the `ask` and `chat` commands |
| `eval/` | the made-up documents, labelled questions and sentences, the scoring scripts, and the trace with its explain view; runs are saved in `eval/runs/`, one folder per run and mode |
| `tests/` | `pytest`, also run on GitHub for every push |

# Document question-answering from scratch

A private learning plan. This file is local only: `~/Code/onesig` is not a repository.

Atlas paths below are under `OneSigAtlasBackend-extracts/onesig_atlas/`.

---

## The goal

Given a folder of files and a question, return an answer in which every statement points to the
exact passage that backs it. And when an answer is wrong, be able to name the step that made it
wrong.

This is what Lab0 does for Atlas. The common name for the technique is **RAG**,
"retrieval-augmented generation": find (retrieve) the right passages, then have a language model
write (generate) the answer from those passages only.

## The one idea under everything

A language model knows nothing about your files. It sees only the text you put in its prompt, plus
whatever it memorised in training. So the whole system does one thing: **put the right few
passages in front of the model, then prove the answer came from them.**

Every wrong answer is one of two kinds:

- **A finding problem.** The right passage never reached the model.
- **A writing problem.** The passage reached the model and it still wrote something else.

Each component below either makes one of those less likely or tells you which one happened.

## How the pieces connect

There are two separate jobs. Job 1 runs once for each file. Job 2 runs once for each question,
and it reads what job 1 saved. The number in brackets is the component that does the step.

**Job 1: prepare a file (once per file)**

1. A file goes into the **Parser (1)**, which gives plain text.
2. The text goes into the **Chunker (2)**, which cuts it into small passages.
3. Every passage is saved in two places:
   - the **Keyword index (3)**, which remembers the words in it;
   - the **Vector index (5)**, which remembers its meaning as numbers.

**Job 2: answer a question (once per question)**

1. The question comes in. If it is a follow-up ("and for 2024?"), **Rewrite (13)** first turns it
   into a full question.
2. Two searches run on the same question: **Keyword search (3)** looks in the keyword index,
   **Vector search (5)** looks in the vector index. Each returns its own list of passages.
3. **Fuse (6)** merges the two lists into one.
4. **Rerank (7)** sorts that one list more carefully and keeps the best few.
5. The **Writer (8)**, a language model, reads those few passages and writes the answer.
6. **Citations (9)** ties each sentence to the passage it came from.
7. The **Checker (10)** confirms each passage really backs its sentence.
8. The answer is shown.

**The loop (14).** At step 5 the model may decide the passages are not enough. Instead of
writing, it asks for another search in different words, and steps 2 to 4 run again. That is the
Agent loop. You build it late; until then the path is a straight line from 1 to 8.

**The tables tool (15)** is a second thing the model can ask for at step 5: a count or a sum
from a spreadsheet, worked out by a database.

**Three tools that stand outside and watch**

- **Search scoring (4)** grades steps 2 to 4: did the right passage come back?
- **Answer scoring (12)** grades step 8: is the final answer right?
- **Trace (11)** records what every step received and produced for one question.

**Two wrappers you add at the end**

- **Indexing and permissions (16)** runs job 1 whenever a file is added, changed or removed, and
  tells the searches which files the asker may see.
- **Serving (17)** runs job 2 behind a web address and streams the answer as it is written.

## Ground rules

1. **Plain Python. No LangChain, no LlamaIndex.** Those libraries do components 2 to 14 in one
   call, which hides exactly what you want to see.
2. **One folder per component**, each runnable on its own from the command line on a small sample.
3. **Dumbest version first, then measure, then improve.** Every improvement is a number that moved.
4. **Components talk only through five data shapes** (next section). That is what lets you build
   them apart and join them at the end.
5. **Public or made-up documents and your own API key.** No client files and no OneSig keys.
6. **Keep a lab notebook.** For each experiment: what you expected, what happened, why.

## The five data shapes

| Shape | Fields | Made by |
|---|---|---|
| Document | id, name, text, page_starts | Parser |
| Chunk | id, doc_id, start, end, page, heading, text | Chunker |
| Hit | chunk_id, score, rank, found_by | Search, fusion, reranker |
| Answer | text, citations (marker → chunk id), verdicts | Writer, citations, checker |
| Trace | all of the above for one question, in order, with timings and token counts | Every step |

`start` and `end` are character positions in the document's text. They are what lets a citation
highlight the exact lines later.

## Your documents

Pick 20 to 30 files and get to know them by heart. Knowing the documents is what lets you see
that an answer is wrong.

- Public tax guides, in English and in Arabic (the same guide in both is ideal).
- One PDF with tables and one with two columns.
- One scanned page (a photo of a printed page is enough).
- One spreadsheet with a few thousand rows and several sheets.

---

# Stage A — Understand the model

## 0. One model call, with and without the document

**What it is.** The smallest possible experiment: ask a model a question about a file.

**Build.** A script that sends one question three ways: (a) alone, (b) with the whole document
pasted above it, (c) with the wrong document pasted above it.

**Learn.**
- *Token*: the unit a model reads and writes, roughly three quarters of a word.
- *Context window*: the most tokens it can read at once.
- *System prompt* and *user message*: the standing instructions and the question.
- *Temperature*: how much randomness is in its word choice. 0 for this project.
- *Hallucination* in its purest form: in (a) the model answers confidently because it predicts
  likely text. It is not looking anything up.

**Experiment.** Now paste 10 documents, then all 30. Note where it breaks: too long for the
window, slower, costlier, and facts in the middle of a long prompt get missed.

**Done when.** You can explain why "paste everything" works for 1 file and not for 500. That
breaking point is the reason every later component exists.

---

# Stage B — Turn files into searchable text

## 1. Parser

**What it is.** Turns a file into plain text and remembers where each page starts.

**Build.** `parse(path) -> Document`. PDF first, then Word, then Excel, then a scanned page.

**Learn.**
- A PDF holds no paragraphs or tables. It holds characters placed at coordinates on a page. The
  library guesses reading order, columns and table cells.
- A scanned PDF is a picture. It has no text until *OCR* (optical character recognition) reads
  it, with mistakes.
- Word and Excel files are zip archives of XML. Their structure (headings, cells) is real, so
  keep it.
- Why you keep page starts and character positions: without them a citation can't point anywhere.

**Experiment.** Parse the PDF with a table and the two-column one. Open the output and mark
everything lost or scrambled. Run a second library on the same pages and compare.

**Wrong answers that start here.** A number attached to the wrong label because a table became
one flat line. Missing text from a scan. A footer repeated on every page that later pollutes
search.

**Done when.** For any file you can show the exact text the system "sees". That is the first
thing to open for any wrong answer.

**In Atlas.** `workflows/ask/services/extraction.py`, `core/ocr.py`. This part Atlas already has.

## 2. Chunker

**What it is.** Cuts a document's text into passages small enough to search and to cite.

**Build.** `chunk(document) -> [Chunk]`, three versions:
- A: fixed 800 characters with 100 of overlap.
- B: along paragraphs and headings, each chunk carrying its heading.
- C: for tables, groups of rows with the header row repeated in every chunk.

**Learn.**
- Why cut at all: a 50-page document matches every question a little; the model's window and
  cost; a citation should point at a passage, not a file.
- The size trade-off. Small chunks match precisely but lose meaning ("it shall not exceed 5%":
  what is "it"?). Large chunks keep meaning but blur the match.
- *Overlap*: repeating the end of one chunk at the start of the next, so a sentence on the
  boundary survives.
- *Context carrying*: putting the document title and heading in front of each chunk's text.

**Experiment.** Find a fact that version A splits across two chunks and check that B keeps it
whole. Keep all three versions; component 4 will score them.

**Wrong answers that start here.** Half an answer, because the condition sat in the next chunk.
A table row cited without its header, so the model guesses what a column means.

**Done when.** Every chunk maps back to exact characters in its document.

**In Atlas.** Nothing. Lab0 does this inside.

---

# Stage C — Find the right passages

## 3. Keyword search

**What it is.** Finds chunks containing the question's words and ranks rarer words higher.

**Build.**
- By hand, about 100 lines: a tokeniser (lowercase, split into words), an *inverted index*
  (word → the chunks containing it), and BM25 scoring.
- Then the same job in Postgres: a `tsvector` column, a GIN index, `ts_rank` (Postgres's own
  ranking, a similar idea to BM25 but not the same formula).

**Learn.**
- *Term frequency*: how often the word appears in the chunk.
- *Inverse document frequency*: a word in every chunk tells you nothing; a rare one tells you a
  lot.
- *Length normalisation*: a long chunk shouldn't win just for being long.
- BM25 and its two knobs, `k1` (how fast repeats stop counting) and `b` (how much length matters).
- *Stemming* ("invoices" = "invoice") and *stop words*. Arabic needs its own tokenising.

**Experiment.** Search for an exact identifier (a registration number, a clause number): it works
perfectly. Search with a paraphrase ("when must I register" against text that says "the deadline
for registration"): it may fail. Write down both.

**Wrong answers that start here.** "The documents don't say", when they do, in other words.

## 4. Search scoring

**What it is.** A fixed list of questions with the passages that answer them, and a script that
scores any search method against it.

**Build.**
- 40 to 50 questions over your documents. For each, the document and character range holding the
  answer. Store ranges, not chunk ids, so the chunker can change.
- Mix the types: exact term, paraphrase, an answer spread over two passages, a table lookup, an
  Arabic document asked in English, and 5 questions the documents can't answer.
- `score(search_fn)` printing recall@5, recall@20 and MRR.

**Learn.**
- *Recall@k*: was the right passage in the top k results?
- *MRR* (mean reciprocal rank): how near the top was it?
- Why this comes before improving search: without it you tune by feeling.

**Experiment.** Score chunkers A, B and C with keyword search. This is your first real table of
numbers.

**Done when.** One command prints the table and you trust it.

**In Atlas.** `evals/` and `tests/evals/ask/` score whole answers. Scoring search alone is new,
because today search happens inside Lab0.

## 5. Embeddings and vector search

**What it is.** Turns each chunk into a list of numbers (a *vector*) so that texts with similar
meaning get nearby vectors, then finds the chunks nearest the question's vector.

**Build.**
- Embed every chunk with a small model that runs on your laptop, and keep the vectors in one
  NumPy array.
- Search by brute force: compare the question's vector with every row, take the top k. Exact,
  and fast enough up to about 100,000 chunks.
- Then the same in Postgres with the pgvector extension and an HNSW index.

**Learn.**
- *Embedding* and *dimension* (how many numbers per text).
- *Cosine similarity*: the angle between two vectors; small angle means similar meaning.
- Why a question and its passage land close with no shared words, and across languages.
- Why it is weak on exact numbers and rare codes.
- *Approximate nearest neighbour* indexes (HNSW is one): they give up a little recall for speed.
- Changing the embedding model means embedding everything again.

**Experiment.** Score it with component 4, then compare with keyword search by question type.
Each should win on different questions. That table is the argument for component 6.

**Wrong answers that start here.** A passage "about the same topic" that doesn't hold the fact,
so the model answers from a nearly-right passage (last year's threshold instead of this year's).

**In Atlas.** Embeddings are already called through `model_gateway` (`embed`), used by
`workflows/mapping/services/alignment.py`. Not used for Ask.

## 6. Hybrid search

**What it is.** Runs keyword and vector search together and merges the two result lists.

**Build.** *Reciprocal rank fusion*, about 20 lines: each chunk scores the sum of `1 / (60 + rank)`
over the lists it appears in.

**Learn.** Why you can't add a BM25 score to a cosine score (different scales), and why merging
by rank avoids that.

**Experiment.** Score it. Expect it to match or beat each method alone on every question type.

## 7. Reranker

**What it is.** A second, slower, more careful model that reads the question and each candidate
passage together and re-orders the top 50.

**Build.** `rerank(question, hits) -> hits` with a small open cross-encoder run locally. As a
comparison, ask a language model to score each passage instead.

**Learn.**
- *Two-stage retrieval*: a cheap wide net, then a precise sort.
- *Bi-encoder* (embeddings: question and passage encoded apart, fast) against *cross-encoder*
  (read together, accurate, far too slow to run over every chunk).

**Experiment.** recall@5 before and after, and the seconds it adds.

**Wrong answers that start here.** The right chunk sat at rank 30 and was never shown to the
model.

---

# Stage D — Write an answer you can prove

## 8. Answer writer

**What it is.** Builds the prompt (instructions, numbered passages, the question) and has the
model write the answer from those passages only.

**Build.** `write(question, hits) -> text`.

**Learn.**
- The parts of a prompt and what each is for.
- *Grounding*: "answer only from the passages; if they don't say, say so".
- *Context budget*: how many passages fit, and how many actually help.
- Order effects: facts in the middle of a long prompt are missed more often.
- Why the model goes wrong even with the passage present:
  1. it fills a gap from memory;
  2. it blends two passages (one year's rule with another year's number);
  3. it misreads a table;
  4. it answers a slightly different question;
  5. it drops a condition ("only if…").

**Experiment.** The most useful debugging trick in the project: skip search. Hand the writer the
correct passages for 10 questions yourself. Any wrong answer now is purely a writing problem.
Then hand it deliberately wrong passages and see whether it refuses or invents.

**In Atlas.** `agents/ask/answer.py` (the instructions sent to Lab0), `agents/write/writer.py`.

## 9. Citations

**What it is.** Makes each sentence of the answer point to the passage it came from.

**Build.** Passages are shown with ids (`[P1]`, `[P2]`…). The model ends each sentence with the
ids it used. Code parses the markers, rejects ids that were never shown, maps each to its
document, page and characters, and asks once more when markers are invalid.

**Learn.**
- Three ways to cite: ids (this one); quote-and-verify (the model copies a quote and code checks
  the quote exists); citations returned by the model provider itself.
- A citation shows where the model *says* it got something. It does not show that the passage
  supports it. That is component 10.

**Wrong answers that start here.** A correct fact with the wrong source. A real passage cited for
a claim it doesn't make.

**In Atlas.** `workflows/ask/services/citations.py`, `matching.py`, `evidence.py`; the `[P1]`
markers in `agents/write/writer.py`.

## 10. Checker

**What it is.** For each cited sentence, decides whether its passage really backs it.

**Build.** `check(sentence, passage) -> supported or not, with a reason`.
- First in code: every number, date and amount in the sentence must appear in the passage.
- Then a judge model for meaning.
- Label 50 sentence-passage pairs by hand and measure the judge on them: how many bad ones it
  catches, how many good ones it wrongly flags.

**Learn.**
- *Entailment*: does the passage imply the sentence?
- *LLM-as-judge*, and why a judge needs its own test set.
- False alarms against misses, and which is worse for a tax adviser.
- What to do with a failed check: hold the answer back, flag the sentence, or ask again.

**In Atlas.** `agents/ask/support.py`, `workflows/ask/services/support.py`,
`manage.py ask_support_benchmark`.

> **Milestone.** After component 10 you have a working system: a question in, a cited and checked
> answer out.

---

# Stage E — See inside it and measure it

This stage is the one that delivers your goal.

## 11. Trace and diagnosis

**What it is.** A complete record of one answer, and a fixed routine for walking backwards
through it to the step that failed.

**Build.**
- Every component appends to a Trace, saved as one JSON file per question: the question, its
  rewrite, each search's hits with scores per method, the list after fusion, after reranking, the
  exact prompt sent, the model's raw output, the parsed citations, the checker's verdicts, timings
  and token counts.
- A viewer: one plain HTML page or a pretty-printer.
- `diagnose(trace, gold)`: for a scored question, it answers the eight questions below by itself.

**The routine.** For any wrong answer, ask in order and stop at the first "no":

| # | Question | If no, the cause is |
|---|---|---|
| 1 | Is the fact in the source file at all? | The writer should have refused (8) |
| 2 | Is it in the parsed text? | Parser (1) |
| 3 | Is it whole inside one chunk? | Chunker (2) |
| 4 | Did keyword or vector search return that chunk in its top 50? | Search (3, 5), or the rewrite changed the question (13) |
| 5 | Did it survive fusion and reranking into the prompt? | Ranking (6, 7) or the context budget (8) |
| 6 | It was in the prompt. Is the answer right? | Writer (8): look for a competing passage, memory, or a misread table |
| 7 | Is the citation on the right passage? | Citations (9) |
| 8 | Did the checker judge it correctly? | Checker (10) |

**Learn.**
- "Hallucination" is not one thing. It is eight different failures with eight different fixes.
- *Error analysis*: read 50 failed traces, label each with its stage, count, and fix the biggest
  bucket first.

**Done when.** For any wrong answer you can name the stage in under two minutes.

**In Atlas.** `model_gateway.ProviderCall` logs every model call, but there is no record of what
was searched and found, because that happens inside Lab0. This is the main thing owning the
search gives you.

## 12. Answer scoring

**What it is.** Scores whole answers, the way component 4 scores search.

**Build.**
- For each question in your set, a reference answer and the key facts it must contain.
- Four scores per answer: correct (key facts present, none contradicted); grounded (every
  sentence backed by its citation); citation exact; refused when it should have.
- A judge model does the grading. Check the judge against your own grades on 30 answers before
  trusting it.
- Run after every change and keep each run's results to compare.

**Learn.**
- Component scores against end-to-end scores, and why you need both.
- *Regression*: a change that fixes one question and breaks three.
- Averages hide things. Always read the failures.

**In Atlas.** `evals/`, `manage.py eval_golden`, the Jev judge.

---

# Stage F — Harder questions

## 13. Question rewriting and conversation

**What it is.** Turns what the person typed into what should be searched.

**Build.** `rewrite(history, question) -> a standalone question`. Then split a question with
several parts into sub-questions.

**Learn.**
- A follow-up ("and for 2024?") can't be searched on its own.
- *Query expansion* (adding likely wordings) and *decomposition* (splitting).
- The risk: a rewrite that changes the question's meaning. It looks like a search failure and
  isn't one.

**In Atlas.** `agents/ask/rewrite.py`, `workflows/ask/services/context.py`.

## 14. Agent loop

**What it is.** Instead of searching once, the model is given tools and decides what to do next:
search again in other words, read a whole document, list the files, until it can answer.

**Build.** The loop by hand, about 100 lines. Send the messages and the tool definitions. If the
reply is a tool call, run it, append the result, send again. Stop on a final answer, after 8
steps, or at a token budget. Three tools: `list_documents`, `search(query)`,
`read(document, pages)`.

**Learn.**
- *Tool calling*: the model runs nothing. It writes a request; your code runs it and reports
  back.
- Single-shot search against agentic search.
- *Multi-hop* questions: you need fact A before you know what to search for fact B.
- Stopping rules, and how cost and time grow with every step.
- New failures: it searches for the wrong thing, or stops too early.

**Experiment.** Questions that need two passages from different files: one search against the
loop.

**In Atlas.** Lab0 runs these same three tools; their names show in its stream events. The
gateway's `Tool` type is in `model_gateway/types.py`.

## 15. Tables tool

**What it is.** For questions that need counting, summing or filtering rows, lets the model ask a
database instead of reading the rows.

**Build.** Load each sheet into DuckDB. A tool `query_table(sql)`: the model writes SQL from the
sheet's column names and a few sample rows; the result comes back with the rows behind it, for
the citation.

**Learn.**
- Why a model can't count 5,000 rows reliably.
- *Text-to-SQL*, and making it safe: read-only, a row limit.
- *Routing*: a lookup goes to search, a count or a sum goes to SQL.

**In Atlas.** `agents/mapping/text_to_sql.py` already writes DuckDB expressions. In the 5 Nov
big-spreadsheet test, counts through Lab0 were unreliable.

> **Milestone.** After component 15 your system does everything Atlas uses Lab0 for.

---

# Stage G — Make it real

## 16. Indexing pipeline and permissions

**What it is.** Keeps the index in step with the files, and keeps people out of what they may not
see.

**Build.**
- `index(file)`, `reindex(file)` when it changes, `remove(file)`.
- A status per file: reading, ready, failed.
- A content hash, so an unchanged file is skipped.
- Each chunk row carries its firm, space and folder. Every search takes the list of documents
  the asker may see and filters inside the query.

**Learn.**
- *Idempotent*: running it twice leaves the same result as once.
- What must be rebuilt when the chunker or the embedding model changes.
- Access control belongs in the search filter. "Don't reveal the Internal folder" written in a
  prompt is not security.

**In Atlas.** `workflows/ask/services/indexing.py`, `spaces.services.hidden_folder_ids`, and the
open Internal-folder leak in Ask.

## 17. Serving

**What it is.** The part a person waits on: the answer arriving on screen.

**Build.** A small web endpoint that streams the answer as it is written (server-sent events),
with progress steps. A time and token-cost breakdown per answer in the trace. Timeouts, one
retry, a cap on steps.

**Learn.**
- Time to first word against total time.
- Where the seconds go: search takes milliseconds, the model takes seconds.
- Input tokens, output tokens, and what one answer costs.
- *Prompt caching*.
- What to do when the provider fails halfway through an answer.

**In Atlas.** `workflows/ask/services/asking.py`, `model_gateway/`.

---

# Stage H — Combine and present

## 18. Join it to Atlas and compare with Lab0

**Join.** One class with the six methods Atlas already uses for Lab0 (`KnowledgeProvider` in
`model_gateway/types.py`): `upload`, `list_files`, `get_file`, `delete_file`, `delete_namespace`,
`stream`. Put it behind a per-firm switch. Ask and Write don't change. At this point Atlas's own
parser replaces yours.

**Compare.** The same golden questions through both: correctness, citation exactness, seconds per
answer, cost per answer.

**Present.**
- The comparison table.
- Three wrong answers walked through the trace to their cause. Lab0 can't show this.
- The limits, stated plainly.

---

## Milestones

| After | You have |
|---|---|
| 4 | Search you can score |
| 10 | Cited, checked answers |
| 12 | The ability to name the cause of any wrong answer |
| 15 | Everything Atlas uses Lab0 for |
| 18 | A measured comparison inside Atlas |

## What you will be able to say you built

From scratch, without a framework: BM25 keyword search, vector search, hybrid retrieval with
reranking, an agentic retrieval loop, verified citations, a per-answer trace with automatic
failure diagnosis, and an evaluation harness covering both search and answers.

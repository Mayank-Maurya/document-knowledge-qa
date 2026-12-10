# Document question-answering from scratch

A private learning plan.

---

## The goal

Given a folder of files and a question, return an answer in which every statement points to the
exact passage that backs it. And when an answer is wrong, be able to name the step that made it
wrong.

This is what hosted document-Q&A services do. The common name for the technique is **RAG**,
"retrieval-augmented generation": find (retrieve) the right passages, then have a language model
write (generate) the answer from those passages only.

There is a second job built from the same parts: given a list of chosen documents (1,000 to
10,000) and a few questions, answer every question for every document, giving a table with a
cited answer in each cell. Search across files doesn't help there, because every document has to
be read. What matters is cost, speed, and whether you can trust 10,000 answers you will never read
one by one. Stage G builds it.

## Two plans, one benchmark

This file holds two different ways to answer a question over your files. Both end in the same
benchmark, which decides between them.

- **Plan A, index first** (Stages A to I). Cut every file into small passages, index them for
  keyword and meaning search, search on each question, and answer from the best few passages with
  your own citations.
- **Plan B, agent first** (after Stage I). Build no passages and no search index. Give a model a
  short card for every file; it picks files, searches inside them for exact words, reads whole
  pages, and answers with the model provider's own citations.

Both plans share the parser (1), the golden questions and their scoring (4, 12), the trace (11) and
the checker (10). So the only difference the benchmark measures is how each plan finds and
answers. Plan B can start any time after step 12.

## The one idea under everything

A language model knows nothing about your files. It sees only the text you put in its prompt, plus
whatever it memorised in training. So the whole system does one thing: **put the right few
passages in front of the model, then prove the answer came from them.**

Every wrong answer is one of two kinds:

- **A finding problem.** The right passage never reached the model.
- **A writing problem.** The passage reached the model and it still wrote something else.

Each component below either makes one of those less likely or tells you which one happened.

## How the pieces connect (Plan A)

There are three separate jobs. Job 1 runs once for each file. Job 2 runs once for each question.
Job 3 runs once for each grid of documents × questions. Jobs 2 and 3 read what job 1 saved. The
number in brackets is the component that does the step.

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

**Job 3: fill a grid (once per set of documents × questions)**

1. You pick the documents and the questions. For a request typed in plain words ("check these
   leases for break clauses"), the **Router (20)** first decides whether it is job 2 or job 3.
2. **Triage (18)** labels each document's type and picks the questions that apply to it.
3. The **Job runner (17)** queues one task per document and keeps the run going through failures.
4. **Per-document answers (16)** answers all of a document's questions in one call: the whole text
   for a short document, passages found inside it (3, 5, 7) for a long one.
5. **Routing (18)** sends yes/no and fixed-choice questions to a small model that returns a
   confidence, and text, dates and amounts to a bigger one.
6. **Citations (9)** and the **Checker (10)** run on every cell. A low confidence or a failed check
   becomes *Needs review*.
7. The cells are saved. The **Tables tool (15)** answers questions about the finished grid.

**Four tools that stand outside and watch**

- **Search scoring (4)** grades steps 2 to 4: did the right passage come back?
- **Answer scoring (12)** grades step 8: is the final answer right?
- **Grid scoring (19)** grades job 3, column by column.
- **Trace (11)** records what every step received and produced for one question or one cell.

**Two wrappers you add at the end**

- **Bulk indexing and permissions (21)** runs job 1 for thousands of files at once, whenever files
  are added, changed or removed, and tells the searches which files the asker may see.
- **Serving (22)** runs jobs 2 and 3 behind a web address: it streams an answer as it is written,
  and reports a grid's progress.

## Ground rules

1. **Plain Python. No LangChain, no LlamaIndex.** Those libraries do components 2 to 14 in one
   call, which hides exactly what you want to see.
2. **One folder per component**, each runnable on its own from the command line on a small sample.
3. **Dumbest version first, then measure, then improve.** Every improvement is a number that moved.
4. **Components talk only through seven data shapes** (next section). That is what lets you build
   them apart and join them at the end.
5. **Public or made-up documents and your own API key.** No private or work files, and no work keys.
6. **Keep a lab notebook.** For each experiment: what you expected, what happened, why.

## The seven data shapes

| Shape | Fields | Made by |
|---|---|---|
| Document | id, name, text, page_starts | Parser |
| Chunk | id, doc_id, start, end, page, heading, text | Chunker |
| Hit | chunk_id, score, rank, found_by | Search, fusion, reranker |
| Answer | text, citations (marker → doc_id, start, end), verdicts | Writer, citations, checker (Plan B: native citations) |
| Cell | doc_id, question_id, value, answer_type, status, confidence, citations, model, prompt_version, source_hash | Per-document answers |
| Card | doc_id, text, source_hash | File cards (Plan B) |
| Trace | all of the above for one question or one cell, in order, with timings and token counts | Every step |

`start` and `end` are character positions in the document's text. They are what lets a citation
highlight the exact lines later.

## Your documents

Pick 20 to 30 files and get to know them by heart. Knowing the documents is what lets you see
that an answer is wrong.

- Public tax guides, in English and in Arabic (the same guide in both is ideal).
- One PDF with tables and one with two columns.
- One scanned page (a photo of a printed page is enough).
- One spreadsheet with a few thousand rows and several sheets.

## Language and scale

The target is **10,000 documents**: roughly 300,000 to 500,000 chunks, at 30 to 50 chunks per
document (an estimate; count yours). **Python** is fast enough for that, and this is why:

- Search is not the slow part. Brute-force vector search over 500,000 chunks in NumPy, with no
  index, measured on an Apple M5: 15 ms per question with 384-number vectors (0.77 GB) and 29 ms
  with 1,024-number vectors (2.05 GB).
- The language model takes seconds per answer, so search is under 1% of the wait.
- Python's lock (the GIL) lets one thread run Python code at a time. It doesn't block the three
  kinds of work here:
  1. Waiting on model APIs: a waiting thread doesn't hold the lock, and `asyncio` keeps hundreds
     of calls in flight.
  2. Maths (NumPy, PyTorch, ONNX): it runs in C code that releases the lock and uses every core.
  3. Parsing thousands of files: `ProcessPoolExecutor` runs one process per core, each with its
     own lock.
- Ingest time is set by the parsing, OCR and embedding libraries (C and C++) and by API rate
  limits, not by Python.
- Where Rust could come in later: one hot piece called from Python through PyO3. The obvious one
  is the hand-written keyword search from step 3, if it gets slow at 500,000 chunks.
- How the work is split into processes and machines, and how it holds 10 firms × 10,000
  documents: step 21.

Not measured yet: how long parsing, OCR and embedding take for 10,000 real files. Time them in
steps 1 and 5.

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

## 5. Embeddings and vector search

**What it is.** Turns each chunk into a list of numbers (a *vector*) so that texts with similar
meaning get nearby vectors, then finds the chunks nearest the question's vector.

**Build.**
- Embed every chunk with a small model that runs on your laptop, and keep the vectors in one
  NumPy array.
- Search by brute force: compare the question's vector with every row, take the top k. Exact,
  and fast enough at this project's scale: 500,000 chunks took 15 to 29 ms on an M5 (see
  Language and scale).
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

> **Milestone.** After component 10 you have a working system: a question in, a cited and checked
> answer out.

## 10b. Local judge

**What it is.** The checker's judge again, as a small *entailment* model on your laptop instead of a
paid model behind an API. It reads a passage and a sentence and gives three chances that add up to
1: the passage implies the sentence, says nothing either way, or says the opposite.

**Build.**
- `LocalJudge.judge(sentence, passage) -> supported or not, with a reason`: the same shape as the
  component 10 judge. It is supported when the chance of entailment is at least a threshold.
- Use a multilingual model, so it can read the Arabic documents.
- Score it next to the paid judge on component 10's labelled pairs: bad caught, good wrongly
  flagged, time per pair and cost, and how the result moves as the threshold moves.

**Learn.**
- *Natural language inference*: entailment, neutral, contradiction. The passage goes first, as the
  *premise*; the sentence is the *hypothesis*.
- A score is not a decision. Where you draw the line (the threshold) trades misses for false
  alarms, and only labelled pairs tell you where to draw it.
- What a small model gives up against a large one: it can't explain its verdict, and it struggles
  with conditions, because a sentence that drops an "only if" says *less* than its passage.
- What it gains: no cost per call, no data leaving the laptop, and roughly 10 times the speed.

**Experiment.** Score the local judge, then an English-only larger model, against the paid judge,
by error type. Decide which one the checker should use.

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

> **Milestone.** After component 15 your system does everything a hosted document-Q&A service does.

---

# Stage G — Ask every document

The second job. You give it a list of documents, 1,000 to 10,000, and a few questions. It answers
every question for every document and returns a table with a citation in each cell.

This stage needs only steps 1, 2 and 8 to 12, so you can do it straight after step 12. It sits here
because the tables tool (15) answers questions about the finished grid.

**What a grid costs.** Cost is tokens, so the rule is: read each document once, with the cheapest
model that scores well. An example: 10,000 documents × 20 questions, one call per document, through
a batch API at half price. The prices are one provider's list prices on 3 Nov 2026 (Anthropic's
Haiku 5.5 and Sonnet 5.5); check current prices for the provider you use.

| Document length | Small model | Mid-size model |
|---|---|---|
| About 10 pages (5,000 tokens) | ~$8 | ~$160 |
| About 50 pages (25,000 tokens) | ~$18 | ~$360 |

One call per question instead of one per document costs about 20 times more. A live run, with
someone watching the cells fill, costs about twice the batch price. Thinking tokens come on top.
These are estimates: count your real documents' tokens before trusting them.

**How others do it.** None of them publish how a cell is answered.
- Harvey processes each document once at upload (chunks and embeddings, kept and reused) and
  reportedly caps a review at 10,000 documents.
- Legora reportedly caps a review at about 10,000 cells and meters use with credits.
- Kira uses no language model per cell: over 1,000 small trained models, one per clause type,
  which lawyers extend by highlighting examples.
- legalwork (open source, `github.com/eigenweltlabs/legalwork`) sends yes/no and fixed-choice
  columns to a classifier that returns a probability, with an 80% threshold, and only text
  columns to a language model. Its chat agent picks what to do by reading one-line skill
  descriptions; there is no separate decision model.

## 16. Per-document answers

**What it is.** Answers all the questions for one document, and returns one typed, cited answer per
question.

**Build.** `answer_document(document, questions) -> [Cell]`.
- A short document goes into the prompt whole, with all its questions, in one call.
- A long document is searched inside itself for each question, with components 3, 5 and 7
  filtered to that document's id. "Long" means longer than questions × passage budget: about
  80,000 tokens for 20 questions with 4,000 tokens of passages each. Below that, the whole
  document in one call is cheaper.
- The model returns structured output: for each question a value, its type (yes/no, choice, date,
  amount, text) and a citation. Every question allows *Not found*, *Not applicable* and *Unclear*.

**Learn.**
- Why one call per document: the document is read once instead of once per question, about 20
  times fewer tokens.
- *Structured output*: the model fills a fixed JSON shape, so 10,000 answers can be sorted and
  filtered.
- Silence must not become "No". Missing information is never a zero or a substantive answer.
- Ask unambiguous questions: name the party ("the landlord"), not "we".
- How one long call goes wrong: two questions' answers swapped, later questions answered worse
  than earlier ones.

**Experiment.** 10 documents × 10 questions, three ways: one call per question with the whole
document; one call per document; one call per question with passages found inside the document.
Compare correctness, tokens and seconds.

**Wrong answers that start here.** A value invented for a document that doesn't contain one. The
right clause attributed to the wrong party. A date read from a draft's cover page instead of the
signed clause.

## 17. Job runner

**What it is.** Runs a grid of thousands of cells to the end, through crashes, rate limits and
failed calls, without paying twice for the same cell.

**Build.**
- A Postgres table with one row per cell: status (queued, running, done, failed, needs review),
  attempts, the saved answer, tokens and cost.
- `asyncio` with a limit on calls in flight, set from your provider's rate limits. Retries with
  backoff on rate-limit and server errors, and a deadline per call.
- Resume: on start, anything left *running* goes back to *queued*.
- A cost cap that stops the run, and a progress count.
- Each cell stores its prompt version and a hash of the source text, so a re-run only does new
  documents and changed questions.
- Two cheaper paths: a batch API (about half price, results arrive later) when nobody is waiting,
  and prompt caching (the document as a cached prefix) when a question is added to a finished
  grid.

**Learn.**
- *Idempotent*: running it twice leaves the same result, and the same bill, as running it once.
- Rate limits count both requests and tokens per minute.
- A retry after a timeout may be a second paid call. A crash must never redo finished work.
- Waiting on the network doesn't hold Python's lock, so one process with `asyncio` keeps hundreds
  of calls in flight.

**Experiment.** Start 1,000 cells, kill the process halfway, restart. Check that no cell ran twice
and none was lost.

**Done when.** You can stop a 10,000-document grid at any point and resume it, and the bill matches
one clean run.

## 18. Triage and model routing

**What it is.** Two cheap decisions that keep the expensive model for the questions that need it.

**Build.**
- *Triage*: a small model reads each document's first pages and labels its type (for example NDA,
  lease, employment contract, other). The type picks the question set, so lease questions never
  run on an NDA.
- *Routing by answer type*: yes/no and fixed-choice questions go to a small model that returns the
  answer with a confidence. Below a threshold (start at 80%) the cell becomes *Needs review*. Text,
  dates and amounts go to a bigger model, with citations (9) and the checker (10).
- The confidence comes from token probabilities ("logprobs"), if your model returns them. Many
  reasoning models don't, so check before you choose one.

**Learn.**
- Classification against extraction, and why classification can use a far smaller model.
- *Abstention*: "not sure" is a valid answer, and much cheaper than a wrong one.
- *Calibration*: does 80% confidence mean right 80% of the time? Until you measure it, the
  threshold is only a cut-off.
- *Cascade*: cheap model first, escalate when it's unsure.

**Experiment.** The same grid with the big model everywhere, then routed. Accuracy per column and
cost for each.

**Wrong answers that start here.** A document triaged as the wrong type, so its questions never
ran. A confident wrong "Yes" above the threshold.

## 19. Grid scoring

**What it is.** Scores a grid, the way component 4 scores search and component 12 scores answers.

**Build.**
- Fill in 30 documents × 10 questions by hand, including documents that don't contain some of the
  answers.
- Score each column on its own: correct value, correct *Not found*, exact citation.
- Score the triage labels on 50 hand-labelled documents.
- Print cost and seconds per 100 cells next to the scores.

**Learn.**
- Averages hide a broken column. Always read the scores per column.
- An invented value and a wrong *Not found* are different failures with different fixes.
- At 10,000 documents nobody reads every cell, so the checker (10) runs on all of them and a person
  looks only at the flagged ones.

**Done when.** One command prints the per-column table, and changing a prompt or a model shows which
columns moved.

## 20. Router

**What it is.** For a request typed in plain words, decides which job to run: ask the library (job
2) or fill a grid (job 3).

**Build.** One small-model call with structured output: `{job: ask_library | review_each | unclear,
files, questions}`. On *unclear*, ask the person one question. When the files and questions are
given explicitly, skip the router. Log every decision in the trace (11).

**Learn.**
- Routing is classification, so score it like classification: 50 hand-labelled requests.
- A wrong route fails silently: a confident answer to the wrong job.
- Why not an agent choosing among many skills: with two jobs, one call is enough.

**Experiment.** Score two or three models on the 50 requests, from any provider (a GPT model is
fine), and keep the cheapest one that gets them right.

> **Milestone.** After component 20 you can hand the system thousands of documents and a list of
> questions, and get back a cited, typed table whose cost you knew before it ran.

---

# Stage H — Make it real

## 21. Bulk indexing, architecture and permissions

*Built early, before step 17: the storage part. Documents and chunks with their vectors in Postgres, `python -m store.index` with a content hash per file, and search filtered by document id inside the query (Readme, section 9). The queue, lanes, firms and permissions are still to do.*

**What it is.** Indexes thousands of files at once, as fast as the hardware allows, for several
firms on one system, and keeps each person out of what they may not see.

**Scale target.** 10 firms × 10,000 documents: 100,000 documents, about 4 million chunks at 40 per
document (an estimate). The raw vectors take about 6 GB at 384 numbers each, or about 16 GB at
1,024, plus the index, so one Postgres server with roughly 32 to 64 GB of memory holds it.

**Architecture: one codebase, several kinds of worker.** Not microservices.

```
one codebase, one Docker image
 ├─ web     API, search, answers        ×2
 ├─ parse   parse + chunk (fast lane)   ×1 per core
 ├─ ocr     scans (slow lane)           ×N
 ├─ embed   batched embeddings          ×1–2
 └─ grid    the job runner (17)         ×N
        all share one Postgres: data + queue
```

Each kind is the same code started with a different command (`app worker --lane ocr`). To scale a
part, start more of that kind, on this machine or another. Split a part into its own service only
when another team owns it, it needs its own release schedule, or measurements show it can't scale
inside the monolith. Embeddings on a GPU don't need a split: run the `embed` worker on a GPU
machine.

**The pipeline.** Each file moves through the stages on its own, so thousands flow through at once
and the total time is about that of the slowest stage, not the sum.

```
upload ─► files table (the queue) ─► parse ─► OCR (pages with no text only) ─► chunk
                                                                               │
                                     keyword index  ◄──────────────────────────┤
                                     (findable by keyword)                     ▼
                                                                       embed in batches
                                                                               │
                                                                               ▼
                                                                         vector index
                                                                     (fully searchable)
```

**Build.**
- *Getting files in.* Never one at a time through the server. First a command, `ingest ./folder`
  (or a zip). Later, the browser uploads straight to file storage (MinIO locally, S3 in the
  cloud) with presigned URLs, several files at once, then one call registers the batch.
- *Skip what's done.* `index(file)`, `reindex(file)` when it changes, `remove(file)`. A content
  hash per file, so an unchanged file is skipped and re-uploading a folder only does new or
  changed files.
- *The queue is a Postgres table.* One row per file: firm, status (queued, parsing, OCR,
  embedding, ready, failed), attempts, error, timings. Workers claim files with
  `SELECT … FOR UPDATE SKIP LOCKED`, so two workers never take the same file, and a crashed
  worker's files go back to the queue. No Redis, Celery or Kafka.
- *Lanes.* A fast lane for text PDFs, Word and HTML; a slow lane for scans and huge spreadsheets;
  each with its own number of processes. A size and time limit per file: a file over it fails
  with a reason instead of holding a worker.
- *Fair between firms.* Workers take the next file round-robin across firms (or each firm gets a
  cap on files in progress), so one firm's 10,000-file upload doesn't make another firm's 5 files
  wait an hour.
- *Parse and OCR on every core*: `ProcessPoolExecutor`, one process per core. OCR is decided page
  by page: a page that already has text skips it.
- *Embeddings in batches* of 64 to 256 chunks, by one process that loads the model once (on a Mac,
  PyTorch's `mps` GPU device). With an embedding API instead: batched requests, several in
  flight, under the rate limit.
- *Bulk writes*: `COPY` or batched inserts of thousands of rows, not one `INSERT` per chunk. For
  the first big load, build the vector index after the data is in; later uploads go into the
  existing index.
- *One partition per firm.* Split the chunks table by firm (Postgres list partitioning), with a
  vector index per partition, so a search only looks at one firm's ~400,000 chunks.
- *Permissions.* Every row and every query carries the firm, space and folder. Every search takes
  the list of documents the asker may see and filters inside the query. The filter is what keeps
  firms apart; partitions alone don't.
- *Progress.* Per batch: "8,412 of 10,000 ready, 23 failed", each failure with its reason and a
  retry.

**How long it should take (an estimate; replace it with your measurements).** 10,000 documents,
400,000 chunks, 10% of the documents scans of about 10 pages:

| Stage | Work | Time on 10 cores |
|---|---|---|
| Parse text files | 9,000 files | A few minutes |
| OCR | 10,000 pages at roughly 2 s each | About 35 min |
| Embed | 400,000 chunks at 100 to 500 per second | 15 to 70 min |
| Write to Postgres | 400,000 rows with `COPY` | A few minutes |

About an hour on one laptop, almost all of it OCR and embedding. All 10 firms uploading at the
same moment would take about 10 hours on one machine; add machines running more `ocr` and `embed`
workers.

**Learn.**
- *Pipelining*: why overlapping stages finish in the time of the slowest one.
- *Backpressure*: when embedding is slower than parsing, chunks pile up, so cap how many may wait.
- *Batching*: why one call for 128 chunks is far faster than 128 calls.
- *Idempotent*: running it twice leaves the same result as once.
- What must be rebuilt when the chunker or the embedding model changes.
- Approximate vector indexes filter *after* searching: with one shared index and a firm filter, a
  search can return fewer results than asked for. One partition per firm avoids that.
- Access control belongs in the search filter. "Don't reveal the private folder" written in a
  prompt is not security.
- Why one codebase with several kinds of worker scales each part on its own, and what a service
  boundary would add: an API per service, versions to keep in step, retries on every call,
  separate deploys, and tracing across services.

**Experiment.** Time each stage on 1,000 of your files (files, pages and chunks per second) and
find the slowest. Add processes to that lane and time it again. Then upload 1,000 files for one
firm and 5 for another at the same moment: the 5 should be ready within seconds.

**Done when.** A folder of 10,000 files indexes without you watching it, a crash halfway through
loses nothing, the time per stage is measured and written down, and one firm's big upload doesn't
slow another firm's small one.

## 22. Serving

**What it is.** The part a person waits on: the answer arriving on screen.

**Build.** A small web endpoint that streams the answer as it is written (server-sent events),
with progress steps. A time and token-cost breakdown per answer in the trace. Timeouts, one
retry, a cap on steps. For grids: an endpoint that reports progress (cells done, failed, needing
review, cost so far) and returns the finished table.

**Learn.**
- Time to first word against total time.
- Where the seconds go: search takes milliseconds, the model takes seconds.
- Input tokens, output tokens, and what one answer costs.
- *Prompt caching*.
- What to do when the provider fails halfway through an answer.

---

# Stage I — Compare and present

## 23. Head-to-head eval against another company's app

**What it is.** The final exam. The same questions and the same documents go through your app and
another company's document-Q&A or tabular-review app, and both are scored the same way.

**Build.**
- *A frozen eval set.* The golden questions (4, 12) and the hand-filled grid (19), with their
  answers. Keep about a fifth of the questions aside and never tune your app on them; run them
  only for this comparison, so your score isn't inflated by practice.
- *Same inputs for both.* Upload the same documents to both apps (public or made-up ones, ground
  rule 5). Ask each question in the same words, each in a fresh conversation. Note each app's
  version, the date and the settings, and give both apps their best settings.
- *A results sheet.* One row per question per app: the answer, its citations, seconds and cost.
  The other app usually has no API, so you copy its answers in by hand and time them with a
  stopwatch; for grids, use its export if it has one. Its cost is its price divided by your use
  (a seat, or credits).
- *Blind grading.* Hide which app gave which answer (label them A and B and shuffle the order),
  then grade with the same rubric as 12 and 19: correct, grounded, citation exact, refused when it
  should have. Grade them yourself first; let a judge model help only after it agrees with you on
  30 answers.
- *The score table.* Per question type and per grid column: correctness, citation exactness,
  *Not found* accuracy, seconds per answer, cost per answer and per table.

**Learn.**
- *Paired comparison*: both apps answer the same questions, so compare them question by question.
  Only the questions where exactly one app is right tell you anything. Of 10 such questions, a 6–4
  split is a coin flip; 9–1 is not.
- Why a small eval set can't separate two close systems, and why you report the split, not just
  two percentages.
- *Overfitting to the test*: if you fixed your app on these exact questions, its score on them
  means little. That is what the held-back fifth is for.
- Fairness: same documents, same wording, each app at its best. Check that the other app's terms
  allow benchmarking before you publish any numbers.

**Done when.** One table scores both apps on the same frozen set, graded blind, with the
question-by-question split, and every question your app lost is walked through its trace (11) to
the step that failed.

**Present.**
- The score table and the question-by-question split.
- Three of your app's wrong answers walked through the trace to their cause. The other app can't
  show this.
- The limits, stated plainly: the size of the set, the other app's version and settings, anything
  you couldn't measure.

---

# Plan B — Agent first, no index

Plan A builds an index before any question arrives: passages, a keyword index and vectors. Plan B
builds none of that. Each file gets a short card. On each question a model reads the cards, picks
files, searches inside them for exact words, reads whole pages, and answers with the model
provider's own citations. It is simpler to build and reads documents the way a person does,
including layout and images. It is also slower and costs more per question. The final benchmark
decides which plan wins, and for which questions.

**What Plan B shares with Plan A**, so the benchmark compares only how each plan finds and answers:
the parser (1), the golden questions and their scoring (4, 12), the trace (11) and the checker
(10). Start it any time after step 12.

**How the pieces connect**

*Once per file:* the **Parser (1)** gives the text, and the **File card (B1)** describes the file in
a few lines. Both are saved.

*Once per question:*

1. The **File picker (B2)** reads every card and chooses the files worth opening.
2. The **Agent (B3)** searches inside those files for exact words and reads whole pages. It may
   pick more files and search again until it has enough.
3. The **Answer with native citations (B4)** is written from the pages it read.
4. The **Checker (10)** confirms each cited passage backs its sentence.
5. The answer is shown. **Cost and speed controls (B5)** keep each step within budget, and the
   **Trace (11)** records tokens, cost and seconds for every step.

## B1. File cards

**What it is.** A few lines describing one file, short enough that a model can read 10,000 of them:
what kind of document it is, who it is between, its dates, what it covers and its main headings.

**Build.** `card(document) -> str`, written once per file by a small model from the first pages and
the headings, about 40 to 80 tokens. Saved with the file's id and content hash, and rewritten only
when the file changes.

**Learn.**
- A card is an index that throws most of the file away. Whatever isn't on the card can't be found
  through it.
- What earns a place on a card: document type, parties, dates, defined terms, headings.
- The one-off cost of writing cards for 10,000 files, against Plan A's cost of chunking and
  embedding them.

**Experiment.** For each golden question, read the card of the file that holds the answer. Would a
person pick that file from the card alone? Count the misses: they are this plan's finding problem.

**Wrong answers that start here.** The detail the question asks about ("a 60-day notice period")
is on no card, so the right file is never opened.

## B2. File picker

**What it is.** One model call that reads every card and names the files worth opening.

**Build.** `pick(question, cards) -> [(doc_id, reason)]`, at most 10 files. The cards go first, in
a fixed order, so the provider can cache them; the question goes last.

**Learn.**
- *Prompt caching*: the cards are the same for every question, so after the first call they are
  read at a fraction of the normal input price (about 5% on Anthropic's current models).
- How big the card list gets: 10,000 cards at about 40 tokens each is about 400,000 tokens on
  every question.
- Long lists and "lost in the middle": items in the middle of a very long prompt get missed more
  often.
- When the list is too long: pick a folder first, or narrow the files with the agent's exact-word
  search (B3) before reading cards.

**Experiment.** File-level recall@10 on the golden questions: was the right file among the picks?
Repeat with 100, 1,000 and 10,000 cards and watch how recall falls.

**Done when.** One command prints the picker's recall, cost and seconds per question.

## B3. Agent with tools

**What it is.** The model works the way a person would: open the likely files, look for words, read
the pages around them, and stop when it has enough.

**Build.** The loop by hand, as in step 14, with three tools:
- `list_files(folder)`: the cards in a folder.
- `grep(pattern, doc_ids)`: every line that matches, with its file, page and a few lines around
  it. Plain matching over the parsed text, like the `grep` command, so there is no index to build
  or keep up to date.
- `read(doc_id, pages)`: those pages, either as parsed text or as the PDF pages themselves, so the
  model also sees layout, tables and images.

Limits on every question: at most 10 steps, a token cap and a time limit.

**Learn.**
- Scanning against indexing: grep reads all the text on every search. Measure how long that takes
  over 10,000 files.
- Exact words against meaning: grep finds "termination" but not "ending the contract", so the model
  has to try other wordings itself.
- Every tool result fills the model's context, and a full context costs more and misses more.
- Stopping rules, and how each extra step adds seconds and cost.

**Experiment.** Questions that need two files, and questions worded differently from the text. How
many steps does the agent take, and what does each question cost?

**Wrong answers that start here.** It searches for the wrong words and gives up. It reads only the
first page. It stops before reading the page that holds the answer.

## B4. Answer with native citations

**What it is.** The final answer, written from the pages the agent read, with the model provider's
own citation feature marking which text each sentence came from.

**Build.** Send the pages the agent read as documents with citations switched on. Turn each returned
citation (the quoted text, plus a page for PDFs or a character range for text) into the citations
of your `Answer`, so the checker (10) and the trace (11) work unchanged.

**Learn.**
- What a native citation contains, and that it shows where the model looked, not that the passage
  supports the sentence. That is why the checker still runs.
- Limits: Claude's citations can't be combined with structured output, and each provider does
  citations its own way, which ties you to that provider.

**Experiment.** On 20 golden questions, compare these citations with the ones from step 9. How
often is the quoted text exact and on the right page?

## B5. Cost and speed controls

**What it is.** What keeps Plan B affordable at 10,000 files.

**Build.**
- Cache the card list (B2), and a file's pages when the agent reads them more than once.
- Read pages, not whole files, wherever grep has already found the place.
- A small model for picking and searching; the bigger model only for the final answer.
- A cost cap and a time limit per question.

**Learn.** The rules of prompt caching (the cached part must be identical, and it expires after a
while); mixing models within one answer; where the seconds go (reading many pages is the slow
part).

**Done when.** Every answer's trace shows tokens, cost and seconds for each step.

> **Milestone.** After B5, Plan B answers the same golden questions as Plan A, with the cost and
> time of every answer recorded.

---

# Final benchmark — Plan A against Plan B

**What it is.** One run of the same frozen questions through both plans, scored the same way, to
decide which plan to keep, or how to combine them.

**Build.**
- *The frozen set from step 23*, including the held-back fifth that neither plan was tuned on. It
  must cover every question type: exact term, paraphrase, an answer spread over two files, a table
  lookup, an Arabic document asked in English, "which files…" questions, and questions the
  documents can't answer.
- *Same inputs:* the same files, the same parser output and the same checker for both plans.
- *One runner.* For every question and every plan, record: the answer and its citations; correct,
  grounded, citation exact, and refused when it should have; input and output tokens; cost;
  seconds to the first word; total seconds.
- *Blind grading,* as in step 23.
- *An optional third column:* the other company's app, run the step 23 way.

**The report.**
- Per plan: correctness, citation exactness, *Not found* accuracy, cost per answer (average, and
  the most expensive 10%) and seconds per answer (median, and the slowest 10%).
- The same numbers split by question type.
- The question-by-question split: the questions where exactly one plan was right.
- The cost of getting ready for 10,000 files per firm: chunking and embedding for Plan A, cards for
  Plan B.

**Learn.**
- Weighing correctness against cost and speed: a plan that is 2 points less correct but ten times
  cheaper may be the better choice.
- Results by question type often point to a mix, for example Plan A for exact lookups and Plan B
  for hard questions across several files. The router (20) can choose per question.

**Done when.** One command runs both plans on the frozen set and prints the report, and you can say
which plan to keep, for which questions, and why.

---

## Milestones

| After | You have |
|---|---|
| 4 | Search you can score |
| 10 | Cited, checked answers |
| 12 | The ability to name the cause of any wrong answer |
| 15 | Everything a hosted document-Q&A service does |
| 20 | A cited, typed table over thousands of documents, with its cost known up front |
| 23 | A blind, scored comparison with another company's app |
| B5 | Plan B answering the golden questions, with the cost and time of every answer |
| Final benchmark | Which plan to keep, for which questions, at what cost and speed |
| 24 | Every trace and eval run in a self-hosted web UI |

## What you will be able to say you built

From scratch, without a framework: BM25 keyword search, vector search, hybrid retrieval with
reranking, an agentic retrieval loop, verified citations, a per-answer trace with automatic
failure diagnosis, an evaluation harness covering both search and answers, and a resumable
document-review grid that sends each question to the cheapest model that can answer it, a blind
head-to-head evaluation against another company's app, and a second, index-free agent design
benchmarked against the first on correctness, cost and speed.

---

# Stage J — Tabular review at scale

Stage G's grid at 5,000 files, run so the user sees answers early and the bill stays low.

1. **First 100 files:** run live, so the user sees answers right away and can check the questions.
2. **Remaining files:** send by batch at half price. Results usually come within an hour, but the
   only guarantee is 24 hours. A 5,000-file build (20 questions) drops from about $291 to about
   $150.
3. **Added question:** use RAG inside each file, and re-read the whole file when RAG says "not
   found". Cost drops from about $163 to about $60–85 per question.

**Before you build it.**
- **The screen must load the table in pages.** Sending the whole table to the browser every few
  seconds does not work for 5,000 rows.
- **Batch has a privacy limit.** It cannot be used for a client who requires zero data retention,
  so their files run live at full price.

Costs are modelled on Sonnet 5.5 prices, not measured.

---

# Stage K — Monitoring with Langfuse

## 24. Langfuse

**What it is.** A web page for the traces and eval runs that steps 11 and 12 already record, so you
read them in a browser instead of the terminal. Langfuse is open source (the core is MIT) and you
host it yourself, next to the backend, so document text stays on your own machines. It only shows
what the pipeline records: every step that finds or writes an answer stays plain Python, so ground
rule 1 still holds.

**Build.**
- Run Langfuse with Docker Compose: its web server and worker, Postgres, ClickHouse, Redis and file
  storage (MinIO locally, S3 on a server). Keep its login on, set `TELEMETRY_ENABLED=false`, and put
  its keys in `.env` next to the OpenRouter key. On a server it runs beside step 22's endpoint.
- One new file sends each finished step 11 trace to Langfuse. The pipeline itself doesn't change.
  - One Langfuse trace per question.
  - Keyword, vector, fusion and rerank as steps, each with its hits and seconds.
  - Write, check and grade as model calls: the exact messages, the reply, the tokens, and the cost
    OpenRouter reported, not Langfuse's own estimate.
  - Step 12's grade (correct, grounded, citation exact, refused) and the step the diagnosis stopped
    at, as scores.
- Upload `eval/questions.json` as a Langfuse dataset, and record each `eval.answer_score` run as a
  run of it, so two runs sit side by side.
- Sending never breaks an answer: if Langfuse is down or its keys are missing, print one warning
  and go on.
- Keep `eval.trace show` for the two views Langfuse doesn't have: the chunk journey and the
  eight-question diagnosis.

**Learn.**
- What a monitoring tool adds to your own trace file: search, filters, and comparing runs across
  weeks.
- *OpenTelemetry*: the shared format most tracing tools read, so you can switch tools later.
- What hosting it costs: memory and disk, mostly for ClickHouse, against keeping document text in
  house.

**Done when.** One full `eval.answer_score` run is in the Langfuse UI: every question with its
steps, model calls, cost and scores, and you can put it next to the previous run and see which
questions flipped.

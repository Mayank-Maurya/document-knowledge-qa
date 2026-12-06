1. we have built document parsing using docling, which gives structured document.

```mermaid
flowchart LR
    A["PDF, Images, Word, Excel, PowerPoint"] --> B["Parser (Docling + OCR)"]
    B --> C["Document (Markdown text + pages)"]
```

Output (Markdown made by Docling):

```markdown
# Services Agreement

1. Definitions
    - 1.1. Agreement means this contract.
2. Termination
    - 2.1. The notice period is 60 days.

| Band | Rate |
| - | - |
| Up to 375,000 | 0% |
| Above 375,000 | 9% |
```

2. chunk the document based on headings, paragraphs and tables

```mermaid
flowchart LR
    A["Document (Markdown text + pages)"] --> B["Split into blocks"]
    B --> C["Heading: update the heading path"]
    B --> D["Paragraphs: group up to 1,000 characters, same page"]
    B --> E["Table: groups of whole rows, header kept"]
    C --> F["Chunks (exact text + heading + page)"]
    D --> F
    E --> F
```

Output (chunks of the document above):

```text
chunk 0 | page 1 | heading: Services Agreement
1. Definitions
    - 1.1. Agreement means this contract.
2. Termination
    - 2.1. The notice period is 60 days.

chunk 1 | page 1 | heading: Services Agreement | table header: | Band | Rate |
| Up to 375,000 | 0% |
| Above 375,000 | 9% |
```

3. find the right chunks for a question (stage C), and measure how well we find them

```mermaid
flowchart LR
    Q["Question"] --> K["Keyword search: matching words"]
    Q --> V["Vector search: matching meaning"]
    K --> H["Hybrid: merge both lists by rank"]
    V --> H
    H --> R["Reranker: re-sort the top 50 carefully"]
    R --> B["Best chunks for the answer"]
```

- **Keyword search**: finds chunks that share the question's words. Rare words count more. Great for exact codes like `INV-2026-0147`, blind to the same idea in other words.
- **Vector search**: a small model turns every chunk, and the question, into 384 numbers. Similar meaning gives similar numbers, even with no shared words or in another language (Arabic).
- **Hybrid**: the two methods' scores can't be added, so it merges by position: each chunk gets `1 / (60 + rank)` from every list it is in.
- **Reranker**: a second model reads the question and each of the top 50 chunks together and re-sorts them. The most accurate step, and the slowest.
- **Scoring**: 48 made-up questions, each with the exact sentence that answers it. `python -m eval.score` shows how often each method brings that sentence back.

Example: "How much money must the occupier hand over upfront as a guarantee?" shares no words with its answer, "the Tenant shall pay a security deposit".

```text
keyword search   not found
vector search    rank 11
hybrid           rank 21
reranker         rank 3
```

Results on all 43 answerable questions:

| Method | Answer in top 5 | Time per question |
|---|---|---|
| Keyword | 59% | under 1 ms |
| Vector | 76% | 4 ms |
| Hybrid | 67% | 4 ms |
| Hybrid + reranker | 81% | 1.7 s |

### Search scoring

```bash
python -m eval.score
```

- `eval/documents/`: 10 made-up files (Word, PDF, Excel, Markdown, one in Arabic) about an invented country, Azuria. `eval/make_documents.py` rebuilds the non-Markdown ones.
- `eval/questions.json`: 48 questions. Each answer is stored as the document name plus the exact quote, not a chunk id, so the chunker can change. The script finds the quote's character range in the parsed text, and a returned chunk counts as a hit if it overlaps that range.
- Question types: exact term (9), paraphrase (12), answer in two passages (7), table lookup (8), Arabic document asked in English (7), not answerable (5).

What the numbers mean (only the 43 answerable questions count):

- **Recall@k**: the share of a question's answer passages that are in the top k results, averaged over the questions. A question with two passages and one found scores 0.5.
- **R@5** is what the writer will read. **R@20** is what a reranker can still rescue. An answer missing from the top 20 needs a different search, not a reranker.
- **MRR** (mean reciprocal rank): 1 / the rank of the first correct chunk (rank 1 → 1, rank 2 → 0.5, not found → 0), averaged. It shows how near the top the answer is.
- Unanswerable questions are reported as the average top score. Keyword's top score is 10.0 with no answer against 14.3 with one, so a score cutoff can't say "the documents don't say this". That is the checker's job (Stage D).

Results by question type (R@5 / R@20 / MRR):

| Type | Keyword | Vector | Hybrid | Hybrid + reranker |
|---|---|---|---|---|
| All (43) | .59 / .70 / .52 | .76 / .88 / .63 | .67 / .80 / .61 | .81 / .90 / .74 |
| Exact (9) | 1.00 / 1.00 / .94 | .89 / .89 / .70 | .89 / 1.00 / .90 | 1.00 / 1.00 / 1.00 |
| Paraphrase (12) | .25 / .58 / .08 | .58 / .75 / .41 | .58 / .83 / .29 | .50 / .75 / .38 |
| Two passages (7) | .76 / .88 / .93 | .95 / 1.00 / 1.00 | .83 / .93 / 1.00 | .83 / .95 / .76 |
| Table (8) | 1.00 / 1.00 / .77 | 1.00 / 1.00 / .94 | 1.00 / 1.00 / .94 | 1.00 / 1.00 / .85 |
| Arabic (7) | 0 / 0 / 0 | .43 / .86 / .18 | 0 / .14 / .01 | .86 / .86 / .86 |

- Keyword wins on exact codes and tables, and finds nothing for Arabic: an English question shares no words with Arabic text.
- Vector fixes most paraphrases and the Arabic questions.
- Hybrid loses to vector alone on Arabic. A chunk in both lists gets two shares of `1 / (60 + rank)`. For an Arabic question, keyword returns only wrong English chunks, and those that vector also returns outrank the right Arabic chunk, which only vector finds. The reranker recovers them.
- BM25's `k1` and `b` barely matter on this set: 30 combinations moved R@5 between .57 and .62, about 2 questions. The defaults (1.5, 0.75) stay.
- Why score first: without a fixed set, every change is judged by feel on one question, and the questions it breaks go unseen.

4. write an answer you can prove (stage D)

- **Answer writer** (`answer/writer.py`):
  - The model sees the best 5 chunks as numbered passages `[P1]` to `[P5]`, each with its document and page, then the question.
  - Its rules: use only the passages; end every sentence with the marker of its passage; write numbers the way the passage does; keep every "only if" and "unless".
  - If the passages don't answer the question, it replies with exactly "The documents don't say."
- **The model call** (`answer/model.py`): one plain HTTP request to OpenRouter, using Sonnet 5.5. Put your key in a `.env` file in the repo folder (`OPENROUTER_API_KEY=...`); git ignores that file. Tests that need the key are skipped without it, as on GitHub.
- **Writer experiments**: `python -m eval.writer_experiments` skips search for 10 golden questions.
  - (a) The writer gets the right passages, so any wrong answer is a writing problem.
  - (b) It gets passages that share the question's words but not its answer, to see whether it refuses or makes something up.
- **Citations** (`answer/citations.py`):
  - Code cuts the answer into sentences and checks their markers.
  - A sentence with no marker is a problem, unless it says what the documents don't say.
  - A marker for a passage that was never shown (`[P7]` when 5 were shown) is a problem too.
  - If there is any problem, the model gets the list and is asked once more.
  - Each marker then maps to its chunk, which gives the document, page and characters.
  - A citation shows where the model *says* a fact came from, not that the passage really says it. That is the checker's job.
- **Checker** (`answer/checker.py`): each cited sentence is checked against the passages it cites.
  - First in code: every number, date and amount in the sentence must appear in those passages.
  - Then a cheaper judge model (Haiku 5.5) decides whether the passages really say it. It catches a changed number, a right given to the wrong party, a dropped "only if", a fact mixed in from elsewhere, or a claim the passage never makes.
  - Each sentence gets a verdict: supported or not, with a reason.
- **Checker scoring**: `python -m eval.checker_score` runs the code check and both judges (Haiku and the local one below) on 51 sentence-passage pairs, labelled by hand in `eval/checker_pairs.json` (26 supported, 25 not). It shows how many bad sentences each catches and how many good ones it wrongly flags.
- **Local judge** (step 10b, `answer/entailment.py`): the same job done by a small *entailment* model that runs on the laptop, at no cost per call.
  - It reads the passage and the sentence and gives three chances that add up to 1: the passage implies the sentence (entailment), says nothing either way (neutral), or says the opposite (contradiction).
  - A sentence is supported when the chance of entailment is at least 0.5.
  - It can't explain itself, so its "reason" is just the three chances.
  - Model: multilingual mDeBERTa-v3, 558 MB, so it reads the Arabic documents too.

```mermaid
flowchart LR
    Q["Question"] --> S["Search: hybrid + reranker"]
    S --> W["Writer: answer from the top 5, every sentence marked [P1]..[P5]"]
    W --> C["Citations: markers checked, asked again once if wrong, mapped to document + page"]
    C --> K["Checker: numbers in code, then a judge model"]
    K --> A["Answer + sources + a verdict per sentence"]
```

Run it (needs the key in `.env`):

```bash
python -m answer.ask "How much is the security deposit on the office lease?"     # the eval documents
python -m answer.ask "What is the notice period?" contract.docx nda.pdf          # your own files
```

A real run: 10 s, 4 model calls, under 1 cent.

```text
The security deposit is AZD 64,500, equal to three months' rent for the first lease year, and it is paid on signing [P1].
The Landlord returns it, without interest, within thirty days after the end of the lease [P1].
The Landlord may deduct amounts owed by the Tenant for unpaid rent, service charge or damage beyond fair wear and tear [P1].

[P1] office_lease.pdf, page 1, characters 1802 to 2131 (6. Security deposit)

supported:     sentence 1
NOT SUPPORTED: sentence 2 (drops the deductions)
supported:     sentence 3
```

The flag on sentence 2 is a false alarm. The deductions are in sentence 3, but the checker reads each sentence on its own.

Checker results on the 51 labelled pairs (`python -m eval.checker_score`, half a cent):

| Method | Bad sentences caught | Good sentences wrongly flagged |
|---|---|---|
| Code check (numbers) | 3 of 25 | 3 of 26 |
| Judge (Haiku 5.5) | 25 of 25 | 3 of 26 |
| Both (what `check()` does) | 25 of 25 | 6 of 26 |

- The judge caught every kind of error: changed number, wrong party, a fact from elsewhere, a dropped condition, and something the passage never says.
- The code check's false alarms come from numbers written differently: "30" for "thirty", "15" for "fifteen", and AZD 12,000 falling inside a range "AZD 5,001 to AZD 25,000". The writer's rule to copy numbers as the passage writes them avoids the first two.
- The judge's false alarms are strict calls, such as flagging a sentence for leaving out an exception the question didn't ask about.
- For a tax adviser a miss is worse than a false alarm, so a strict checker is the right side to err on.

Writer experiments (`python -m eval.writer_experiments`, 7 cents):

- **(a) right passages:** all 10 answered correctly from the passages. That includes a table lookup, a sum of two passages (AZD 41,500), and two Arabic passages answered in English.
- **(b) wrong passages:** 7 of 10 refused.
  - Two said what was missing and answered only the part they could.
  - One worked the third-year rent out from the deposit and the 3% yearly rise, and said it was its own calculation. The checker's number check catches that: AZD 273,712.20 is in no passage.
  - None made up a fact.

Local judge against Haiku (step 10b), on the same 51 pairs:

| Judge | Bad caught | Good wrongly flagged | Time per pair | Cost per run |
|---|---|---|---|---|
| Haiku 5.5 (paid, through OpenRouter) | **25 of 25** | 3 of 26 | 1.3 s | half a cent |
| Local, multilingual mDeBERTa-v3-base (the default) | 16 of 25 | 3 of 26 | 0.09 s | $0 |
| Local, English-only DeBERTa-v3-large | 18 of 25 | 2 of 26 | 0.2 s | $0 |

Bad caught, by kind of error (5 of each):

| Error | Haiku | Local multilingual | Local English large |
|---|---|---|---|
| Changed number | 5 | 4 | 3 |
| Wrong party | 5 | 4 | 5 |
| Not in the passage | 5 | 5 | 5 |
| Fact from somewhere else | 5 | 3 | 5 |
| Dropped condition | 5 | **0** | **0** |

- **Dropped conditions are the local judges' blind spot.** "The Employee is entitled to up to ninety days of sick leave" scored 0.99 entailment, though the passage allows it only after probation and with a medical certificate. Entailment models were trained to accept a sentence that says *less* than its passage, and dropping an "only if" says less. For a tax adviser this is the error that matters most.
- **The threshold is a choice.** For the multilingual model, raising it from 0.5 to 0.9 catches 18 instead of 16, but wrongly flags 6 good sentences instead of 3. No threshold catches a dropped condition.
- Adding the code check helps a local judge a little: it catches number changes the model misses (multilingual 17 of 25, English large 19 of 25).
- The English-only model is better on English, but can't read Arabic: it wrongly fails "The tax registration number has 15 digits" against the Arabic guide. Run it with `python -m eval.checker_score MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`.
- **Decision:** the checker keeps Haiku. The local judge is free and about 14 times faster, but it would let through more than a quarter of the bad sentences, including every dropped condition.
- The multilingual model's file is saved in half precision. On a CPU, loading it in full precision made it about 5 times faster, and its chances add up to exactly 1.

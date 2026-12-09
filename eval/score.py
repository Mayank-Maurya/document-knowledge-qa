"""Search scoring: how often each search method brings back the passages that answer the golden questions.

Run from the repo folder:

    python -m eval.score

The documents in eval/documents/ and the questions in eval/questions.json are made up.
Each answer is stored as a document name and an exact quote, not a chunk id, so the chunker can change:
the quote is looked up in the parsed text to get its character range.

A worked-out answer (type table_math: a count or a sum, step 15) has no quote. It names the sheets it is worked out
from instead, and its range is each sheet's characters.

Two kinds of question are left out here, and eval.answer_score scores them: follow-ups (type follow_up), because
"And in the third year?" means nothing without the turns before it and making it standalone is the rewrite's job
(step 13), which needs a model; and worked-out answers, because no passage holds them.
"""
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable

from chunking.chunker import chunk_document
from parsing.parser import Parser
from search.hybrid import fuse
from search.keyword import KeywordIndex
from search.rerank import Reranker
from search.vector import Embedder, VectorIndex
from shapes import Chunk, Document, Hit

EVAL = Path(__file__).parent
SearchFn = Callable[[str, int], list[Hit]]      # (question, top_k) -> hits, best first
Range = tuple[str, int, int]                    # (doc_id, start, end) of an answer in its document's text


def load_documents(folder: Path = EVAL / "documents") -> list[Document]:
    """Every file in the folder, parsed, in name order. Hidden files (".DS_Store") are skipped."""
    parser = Parser(ocr_lang=["eng"])
    return [parser.parse(path) for path in document_paths(folder)]


def document_paths(folder: Path) -> list[Path]:
    """The files in a documents folder, in name order, without hidden ones."""
    return [path for path in sorted(folder.iterdir()) if not path.name.startswith(".")]


def answer_range(document: Document, quote: str) -> Range:
    """Where the quote sits in the document. Fails loudly if it isn't there exactly once."""
    found = document.text.count(quote)
    if found != 1:
        raise ValueError(f"quote found {found} times in {document.name}, expected once: {quote!r}")
    start = document.text.index(quote)
    return document.id, start, start + len(quote)


def sheet_range(document: Document, sheet: str) -> Range:
    """Where a sheet of a spreadsheet is in the document's text. Fails loudly if there is no such sheet."""
    if sheet not in document.sheets():
        raise ValueError(f"no sheet named {sheet!r} in {document.name}")
    return document.id, *document.sheets()[sheet]


def load_questions(documents: list[Document], path: Path = EVAL / "questions.json") -> list[dict]:
    """The golden questions, each with a 'ranges' list: one Range per answer passage or sheet (empty if
    unanswerable, or if the question names no answer passages)."""
    by_name = {document.name: document for document in documents}
    questions = json.loads(path.read_text())
    for question in questions:
        question["ranges"] = [answer_range(by_name[answer["document"]], answer["quote"]) if "quote" in answer
                              else sheet_range(by_name[answer["document"]], answer["sheet"])
                              for answer in question.get("answers", [])]
    return questions


def computed(question: dict) -> bool:
    """Is the answer worked out from whole sheets (a count or a sum, step 15), not quoted from a passage?"""
    return any("sheet" in answer for answer in question["answers"])


def searchable(question: dict) -> bool:
    """Can search be scored on this question as it is typed? Not a follow-up, which needs the turns before it, and
    not a worked-out answer, which no passage holds."""
    return not question.get("history") and not computed(question)


def overlaps(chunk: Chunk, answer: Range) -> bool:
    """True if the chunk shares at least one character with the answer."""
    doc_id, start, end = answer
    return chunk.doc_id == doc_id and chunk.start < end and start < chunk.end


def score(search_fn: SearchFn, questions: list[dict], chunks: list[Chunk]) -> tuple[dict, dict]:
    """Average recall@5, recall@20 and MRR for each question type and for 'all' answerable questions,
    and the average top score for answerable and for unanswerable questions."""
    by_id = {chunk.id: chunk for chunk in chunks}
    rows = defaultdict(list)          # type -> [(recall@5, recall@20, reciprocal rank)] per question
    top_scores = defaultdict(list)    # "answerable" / "unanswerable" -> the first hit's score per question
    for question in questions:
        hits = search_fn(question["question"], 20)
        ranges = question["ranges"]
        top_scores["answerable" if ranges else "unanswerable"].append(hits[0].score if hits else 0.0)
        if not ranges:
            continue

        found = [by_id[hit.chunk_id] for hit in hits]

        def recall(k: int) -> float:
            """The share of the answer passages that some chunk in the top k overlaps."""
            return sum(any(overlaps(chunk, answer) for chunk in found[:k]) for answer in ranges) / len(ranges)

        first = next((rank for rank, chunk in enumerate(found, start=1)
                      if any(overlaps(chunk, answer) for answer in ranges)), None)
        row = (recall(5), recall(20), 1 / first if first else 0.0)
        rows["all"].append(row)
        rows[question["type"]].append(row)

    averages = {}
    for kind, values in rows.items():
        recall5, recall20, reciprocal_ranks = zip(*values)
        averages[kind] = (len(values), mean(recall5), mean(recall20), mean(reciprocal_ranks))
    return averages, {kind: mean(values) for kind, values in top_scores.items()}


def print_report(results: dict[str, tuple[dict, dict]], seconds: dict[str, float], questions: int) -> None:
    """One table grouped by question type, then the time each method took and its top scores."""
    print(f"{'type':<14}{'method':<16}{'n':>3}{'R@5':>7}{'R@20':>7}{'MRR':>7}")
    first_averages, _ = next(iter(results.values()))
    for kind in first_averages:        # 'all' first, then each type in the order the questions file lists them
        for number, (method, (averages, _)) in enumerate(results.items()):
            n, recall5, recall20, mrr = averages[kind]
            label = kind if number == 0 else ""
            print(f"{label:<14}{method:<16}{n:>3}{recall5:>7.2f}{recall20:>7.2f}{mrr:>7.2f}")
        print()

    print(f"{'method':<16}{'seconds':>8}{'ms/question':>13}   top score: answerable / unanswerable (average)")
    for method, (_, top_scores) in results.items():
        print(f"{method:<16}{seconds[method]:>8.2f}{1000 * seconds[method] / questions:>13.0f}"
              f"   {top_scores['answerable']:.3f} / {top_scores.get('unanswerable', 0):.3f}")


if __name__ == "__main__":
    started = time.perf_counter()
    documents = load_documents()
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    questions = [question for question in load_questions(documents) if searchable(question)]
    print(f"{len(documents)} documents, {len(chunks)} chunks, {len(questions)} questions, follow-ups and worked-out "
          f"answers left out "
          f"(parsed in {time.perf_counter() - started:.1f} s)")

    started = time.perf_counter()
    keyword = KeywordIndex(chunks)
    print(f"keyword index built in {time.perf_counter() - started:.2f} s")
    embedder, reranker = Embedder(), Reranker(chunks)     # loading the two models isn't timed
    started = time.perf_counter()
    vector = VectorIndex(chunks, embedder)
    print(f"vector index built in {time.perf_counter() - started:.1f} s (embedding {len(chunks)} chunks)\n")

    def hybrid(question: str, top_k: int) -> list[Hit]:
        return fuse([keyword.search(question, top_k=50), vector.search(question, top_k=50)])[:top_k]

    def hybrid_rerank(question: str, top_k: int) -> list[Hit]:
        return reranker.rerank(question, hybrid(question, 50))[:top_k]

    methods = {"keyword": keyword.search, "vector": vector.search, "hybrid": hybrid, "hybrid+rerank": hybrid_rerank}
    results, seconds = {}, {}
    for name, search_fn in methods.items():
        started = time.perf_counter()
        results[name] = score(search_fn, questions, chunks)
        seconds[name] = time.perf_counter() - started
    print_report(results, seconds, len(questions))

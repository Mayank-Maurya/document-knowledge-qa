"""The milestone after step 10: a question in, a cited and checked answer out.

    python -m answer.ask "How much is the security deposit on the office lease?"     # the eval documents
    python -m answer.ask "What is the notice period?" contract.docx nda.pdf          # your own files
    python -m answer.ask --agent "Who takes over from the person who signed the lease?"   # the agent (step 14)

Rewrite (step 13) -> search (hybrid + rerank) -> write (step 8) -> cite (step 9) -> check (step 10). With --agent,
the model searches, reads and lists the files itself until it can answer (step 14), and queries the spreadsheets with
SQL (step 15); its answer is cited and checked the same way.
"""
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from answer import agent
from answer.checker import check_answer
from answer.citations import write_cited
from answer.model import Model, call_model, usage
from answer.rewrite import rewrite
from answer.tables import Tables
from answer.writer import CONTEXT_BUDGET
from search.hybrid import fuse
from search.keyword import KeywordIndex
from search.rerank import Reranker
from search.vector import Embedder, VectorIndex
from shapes import Answer, Chunk, Hit
from store.db import load_chunks, source_files
from store.index import load_files

EVAL_DOCUMENTS = Path(__file__).parent.parent / "eval" / "documents"


def build_search(doc_ids: list[str]) -> Callable[..., list[Hit]]:
    """Hybrid search over these stored documents and no others (keyword and vector, fused by rank), then the reranker
    re-sorts the top 50."""
    # shortcut: the keyword index is built in memory from the documents' stored chunks each time, 0.1 s for 2,800
    # chunks; keep BM25's word counts in Postgres when one search covers hundreds of thousands.
    chunks = load_chunks(doc_ids)
    keyword, vector, reranker = KeywordIndex(chunks), VectorIndex(doc_ids, Embedder()), Reranker(chunks)

    def search(question: str, trace: dict | None = None) -> list[Hit]:
        """The reranked hits. Given a trace (step 11), each stage's hits are added to its list of searches, and each
        stage's seconds to its running times."""
        started = time.perf_counter()
        keyword_hits = keyword.search(question, top_k=50)
        after_keyword = time.perf_counter()
        vector_hits = vector.search(question, top_k=50)
        after_vector = time.perf_counter()
        hybrid_hits = fuse([keyword_hits, vector_hits])[:50]
        after_fusion = time.perf_counter()
        reranked = reranker.rerank(question, hybrid_hits)
        if trace is not None:
            trace.setdefault("searches", []).append({"query": question,
                                                     "keyword": [asdict(hit) for hit in keyword_hits],
                                                     "vector": [asdict(hit) for hit in vector_hits],
                                                     "hybrid": [asdict(hit) for hit in hybrid_hits],
                                                     "reranked": [asdict(hit) for hit in reranked]})
            seconds = trace.setdefault("seconds", {})
            for stage, spent in (("keyword", after_keyword - started), ("vector", after_vector - after_keyword),
                                 ("fusion", after_fusion - after_vector), ("rerank", time.perf_counter() - after_fusion)):
                seconds[stage] = seconds.get(stage, 0) + spent
        return reranked
    return search


def retrieve(question: str, search: Callable[..., list[Hit]], history: list[dict] = (), model: Model = call_model,
             trace: dict | None = None, rewrite_question: bool = True) -> tuple[str, list[Hit]]:
    """Rewrite the question (step 13) and search each of its parts. Returns the standalone question and the hits,
    best first: one part's reranked hits as they are, or each part's best CONTEXT_BUDGET merged by rank (step 6), so
    every part's best passage reaches the writer. rewrite_question=False searches the question as typed."""
    rewritten = rewrite(history, question, model) if rewrite_question else {"question": question, "parts": [question]}
    if trace is not None and rewrite_question:
        trace["rewrite"] = rewritten
    lists = [search(part, trace) for part in rewritten["parts"]]
    # Only each part's best: merging whole top-50 lists lifts chunks that are middling for both parts above one part's
    # best, and lost the penalty in two-05 ("the deadline to register for corporate tax, and the penalty for missing it").
    return rewritten["question"], lists[0] if len(lists) == 1 else fuse([hits[:CONTEXT_BUDGET] for hits in lists])


def ask(question: str, search: Callable[..., list[Hit]], by_id: dict[str, Chunk], names: dict[str, str],
        model: Model = call_model, history: list[dict] = (), trace: dict | None = None) -> Answer:
    """Rewrite the question with the conversation so far, search, write a cited answer, then check every cited
    sentence. Given a trace, the rewrite and the searches are recorded in it."""
    standalone, hits = retrieve(question, search, history, model, trace)
    return check_answer(write_cited(standalone, hits, by_id, names, model), by_id, model)


def show(answer: Answer, by_id: dict[str, Chunk], names: dict[str, str]) -> None:
    """Print the answer with its markers, each source it cites, and each sentence's verdict."""
    print(answer.text + "\n")
    for marker, chunk_id in answer.citations.items():
        chunk = by_id[chunk_id]
        print(f"[{marker}] {names[chunk.doc_id]}, page {chunk.page}, characters {chunk.start} to {chunk.end}"
              f" ({chunk.heading})")
        print("    " + chunk.text.replace("\n", "\n    ") + "\n")
    for problem in answer.problems:
        print(f"citation problem: {problem}")
    for verdict in answer.verdicts:
        print(f"{'supported' if verdict.supported else 'NOT SUPPORTED'}: {verdict.sentence}\n    {verdict.reason}")


if __name__ == "__main__":
    use_agent = "--agent" in sys.argv
    arguments = [argument for argument in sys.argv[1:] if argument != "--agent"]
    question, paths = arguments[0], [Path(path) for path in arguments[1:]] or sorted(EVAL_DOCUMENTS.iterdir())
    documents, chunks = load_files(paths)        # parses and embeds only files that aren't in the store yet
    by_id, names = {chunk.id: chunk for chunk in chunks}, {document.id: document.name for document in documents}
    search = build_search(list(names))

    started = time.perf_counter()
    if use_agent:
        answer = agent.answer(question, search, documents, by_id, tables=Tables(source_files(list(names)), documents))
    else:
        answer = ask(question, search, by_id, names)
    show(answer, by_id, names)
    print(f"\n{time.perf_counter() - started:.1f} s, {usage['calls']} model calls, {usage['prompt_tokens']:,} tokens in, "
          f"{usage['completion_tokens']:,} out, ${usage['cost']:.4f}")

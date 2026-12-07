"""The milestone after step 10: a question in, a cited and checked answer out.

    python -m answer.ask "How much is the security deposit on the office lease?"     # the eval documents
    python -m answer.ask "What is the notice period?" contract.docx nda.pdf          # your own files

Search (hybrid + rerank) -> write (step 8) -> cite (step 9) -> check (step 10).
"""
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from answer.checker import check_answer
from answer.citations import write_cited
from answer.model import Model, call_model, usage
from chunking.chunker import chunk_document
from parsing.parser import Parser
from search.hybrid import fuse
from search.keyword import KeywordIndex
from search.rerank import Reranker
from search.vector import Embedder, VectorIndex
from shapes import Answer, Chunk, Hit

EVAL_DOCUMENTS = Path(__file__).parent.parent / "eval" / "documents"


def build_search(chunks: list[Chunk]) -> Callable[..., list[Hit]]:
    """Hybrid search over the chunks (keyword and vector, fused by rank), then the reranker re-sorts the top 50."""
    keyword, vector, reranker = KeywordIndex(chunks), VectorIndex(chunks, Embedder()), Reranker(chunks)

    def search(question: str, trace: dict | None = None) -> list[Hit]:
        """The reranked hits. Given a trace (step 11), each stage's hits and seconds are recorded in it."""
        started = time.perf_counter()
        keyword_hits = keyword.search(question, top_k=50)
        after_keyword = time.perf_counter()
        vector_hits = vector.search(question, top_k=50)
        after_vector = time.perf_counter()
        hybrid_hits = fuse([keyword_hits, vector_hits])[:50]
        after_fusion = time.perf_counter()
        reranked = reranker.rerank(question, hybrid_hits)
        if trace is not None:
            trace["search"] = {"keyword": [asdict(hit) for hit in keyword_hits],
                               "vector": [asdict(hit) for hit in vector_hits],
                               "hybrid": [asdict(hit) for hit in hybrid_hits],
                               "reranked": [asdict(hit) for hit in reranked]}
            trace.setdefault("seconds", {}).update({
                "keyword": after_keyword - started, "vector": after_vector - after_keyword,
                "fusion": after_fusion - after_vector, "rerank": time.perf_counter() - after_fusion})
        return reranked
    return search


def ask(question: str, search: Callable[[str], list[Hit]], by_id: dict[str, Chunk], names: dict[str, str],
        model: Model = call_model) -> Answer:
    """Search, write a cited answer, then check every cited sentence."""
    return check_answer(write_cited(question, search(question), by_id, names, model), by_id, model)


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
    question, paths = sys.argv[1], [Path(path) for path in sys.argv[2:]] or sorted(EVAL_DOCUMENTS.iterdir())
    parser = Parser(ocr_lang=["eng"])
    documents = [parser.parse(path) for path in paths]
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    by_id, names = {chunk.id: chunk for chunk in chunks}, {document.id: document.name for document in documents}
    search = build_search(chunks)

    started = time.perf_counter()
    answer = ask(question, search, by_id, names)
    show(answer, by_id, names)
    print(f"\n{time.perf_counter() - started:.1f} s, {usage['calls']} model calls, {usage['prompt_tokens']:,} tokens in, "
          f"{usage['completion_tokens']:,} out, ${usage['cost']:.4f}")

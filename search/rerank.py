import sys
import time
from functools import cache
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from search.hybrid import fuse
from search.keyword import KeywordIndex
from search.vector import Embedder, VectorIndex
from shapes import Chunk, Hit
from store.index import load_files

# A small cross-encoder trained on question/passage pairs in many languages, Arabic included.
MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@cache
def load_model() -> tuple:
    """The tokenizer and the model, loaded once per process: every search shares them."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
    return AutoTokenizer.from_pretrained(MODEL_NAME), model


class Reranker:
    """Reads the question and each passage together and scores how well the passage answers it."""

    def __init__(self, chunks: list[Chunk]):
        self.by_id = {chunk.id: chunk for chunk in chunks}
        self.tokenizer, self.model = load_model()

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        """The same hits, re-ordered by the cross-encoder's score, ranks renumbered from 1."""
        if not hits:
            return []
        passages = [self.by_id[hit.chunk_id].search_text for hit in hits]
        # One batch: the question is paired with every passage. Fine for the top 50, not for thousands.
        batch = self.tokenizer([question] * len(passages), passages, max_length=512, padding=True,
                               truncation="only_second", return_tensors="pt")
        with torch.no_grad():
            scores = self.model(**batch).logits[:, 0].tolist()    # one number per pair: higher = better answer

        best = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
        return [Hit(chunk_id=hit.chunk_id, score=score, rank=rank, found_by=hit.found_by)
                for rank, (hit, score) in enumerate(best, start=1)]


if __name__ == "__main__":
    query, paths = sys.argv[1], [Path(path) for path in sys.argv[2:]]
    documents, chunks = load_files(paths)
    names = {document.id: document.name for document in documents}

    keyword, vector, reranker = KeywordIndex(chunks), VectorIndex(list(names), Embedder()), Reranker(chunks)
    by_id = {chunk.id: chunk for chunk in chunks}
    hits = fuse([keyword.search(query, top_k=50), vector.search(query, top_k=50)])[:50]
    started = time.perf_counter()
    reranked = reranker.rerank(query, hits)
    print(f"reranked {len(hits)} hits in {time.perf_counter() - started:.2f} s\n")
    for hit in reranked[:5]:
        chunk = by_id[hit.chunk_id]
        before = next(old.rank for old in hits if old.chunk_id == hit.chunk_id)
        print(f"#{hit.rank} (was #{before})  score {hit.score:.2f}  {names[chunk.doc_id]}  [{chunk.heading}]")
        print("    " + chunk.text[:200].replace("\n", " ") + "\n")

import sys
from collections import defaultdict
from pathlib import Path

from chunking.chunker import chunk_document
from parsing.parser import Parser
from search.keyword import KeywordIndex
from search.vector import Embedder, VectorIndex
from shapes import Hit

# The usual constant for reciprocal rank fusion. It keeps the gap between rank 1 and rank 2 small,
# so one list's first place can't outweigh a chunk that both lists rank fairly high.
RRF_K = 60


def fuse(result_lists: list[list[Hit]]) -> list[Hit]:
    """Merge ranked lists by rank alone (a BM25 score and a cosine can't be added): reciprocal rank fusion."""
    scores = defaultdict(float)
    found_by = defaultdict(list)
    for hits in result_lists:
        for hit in hits:
            scores[hit.chunk_id] += 1 / (RRF_K + hit.rank)
            found_by[hit.chunk_id].append(hit.found_by)

    best = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [Hit(chunk_id=chunk_id, score=score, rank=rank, found_by="+".join(found_by[chunk_id]))
            for rank, (chunk_id, score) in enumerate(best, start=1)]


if __name__ == "__main__":
    query, paths = sys.argv[1], sys.argv[2:]
    parser = Parser(ocr_lang=["eng"])
    chunks, names = [], {}
    for path in map(Path, paths):
        document = parser.parse(path)
        names[document.id] = document.name
        chunks += chunk_document(document)

    keyword, vector = KeywordIndex(chunks), VectorIndex(chunks, Embedder())
    by_id = {chunk.id: chunk for chunk in chunks}
    for hit in fuse([keyword.search(query, top_k=50), vector.search(query, top_k=50)])[:5]:
        chunk = by_id[hit.chunk_id]
        print(f"#{hit.rank}  score {hit.score:.4f}  found by {hit.found_by}  {names[chunk.doc_id]}  [{chunk.heading}]")
        print("    " + chunk.text[:200].replace("\n", " ") + "\n")

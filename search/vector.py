import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from shapes import Hit
from store.db import as_vector, connect

# Small (384 numbers per text), runs on a laptop, and was trained on about 100 languages, Arabic included.
MODEL_NAME = "intfloat/multilingual-e5-small"


@cache
def load_model() -> tuple:
    """The tokenizer and the model, loaded once per process: every search and index shares them."""
    return AutoTokenizer.from_pretrained(MODEL_NAME), AutoModel.from_pretrained(MODEL_NAME).eval()


class Embedder:
    """Turns texts into vectors: one row of 384 numbers per text, each row of length 1."""

    def __init__(self):
        self.tokenizer, self.model = load_model()

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Run the model over the texts in batches and average each text's word vectors into one vector."""
        vectors = []
        for first in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[first:first + batch_size], max_length=512, padding=True,
                                   truncation=True, return_tensors="pt")
            with torch.no_grad():
                word_vectors = self.model(**batch).last_hidden_state     # one vector per word piece
            mask = batch["attention_mask"].unsqueeze(-1)                  # 1 for real words, 0 for padding
            mean = (word_vectors * mask).sum(dim=1) / mask.sum(dim=1)
            vectors.append(torch.nn.functional.normalize(mean, dim=1).numpy())
        return np.concatenate(vectors)

    # The model was trained with these prefixes, and its model card says to always use them.
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.embed(["passage: " + text for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed(["query: " + text])[0]


class VectorIndex:
    """Vector search in Postgres, over the stored vectors of some documents only: nothing is embedded but the question."""

    def __init__(self, doc_ids: list[str], embedder: Embedder):
        self.doc_ids = list(doc_ids)
        self.embedder = embedder

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        """The chunks whose vectors point most nearly the same way as the question's vector."""
        # <=> is pgvector's cosine distance, 1 minus the cosine: 0 means the same direction. The documents are filtered
        # inside the query, so another document's chunks are never even compared.
        # shortcut: exact search, every vector of these documents compared: 3 ms for 2,800 chunks, about 1 ms per
        # 1,000. Add an HNSW index when one search covers hundreds of thousands. An approximate index filters after it
        # searches, so a filtered search can return fewer than top_k: step 21's one partition per firm answers that.
        with connect() as connection:
            rows = connection.execute("SELECT id, embedding <=> %s::vector AS distance FROM chunks "
                                      "WHERE document_id = ANY(%s) ORDER BY distance, id LIMIT %s",
                                      (as_vector(self.embedder.embed_query(query)), self.doc_ids, top_k)).fetchall()
        return [Hit(chunk_id=chunk_id, score=1 - distance, rank=rank, found_by="vector")
                for rank, (chunk_id, distance) in enumerate(rows, start=1)]


if __name__ == "__main__":
    from store.index import load_files      # here, not at the top: store.index imports this file's Embedder

    query, paths = sys.argv[1], [Path(path) for path in sys.argv[2:]]
    documents, chunks = load_files(paths)
    names = {document.id: document.name for document in documents}
    index = VectorIndex(list(names), Embedder())
    by_id = {chunk.id: chunk for chunk in chunks}
    print(f"{len(paths)} files, {len(chunks)} chunks\n")
    for hit in index.search(query, top_k=5):
        chunk = by_id[hit.chunk_id]
        print(f"#{hit.rank}  cosine {hit.score:.3f}  {names[chunk.doc_id]}, page {chunk.page}  [{chunk.heading}]")
        print("    " + chunk.text[:200].replace("\n", " ") + "\n")

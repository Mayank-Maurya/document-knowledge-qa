import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from chunking.chunker import chunk_document
from parsing.parser import Parser
from shapes import Chunk, Hit

# Small (384 numbers per text), runs on a laptop, and was trained on about 100 languages, Arabic included.
MODEL_NAME = "intfloat/multilingual-e5-small"


class Embedder:
    """Turns texts into vectors: one row of 384 numbers per text, each row of length 1."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).eval()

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
    """Brute-force vector search: every chunk's vector in one NumPy array, compared with the question's."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = embedder.embed_passages([chunk.search_text for chunk in chunks])   # one row per chunk

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        """The chunks whose vectors point most nearly the same way as the question's vector."""
        # Every vector has length 1, so the dot product is the cosine similarity: 1 means the same direction.
        scores = self.vectors @ self.embedder.embed_query(query)
        best = np.argsort(-scores)[:top_k]
        return [Hit(chunk_id=self.chunks[position].id, score=float(scores[position]), rank=rank, found_by="vector")
                for rank, position in enumerate(best, start=1)]


if __name__ == "__main__":
    query, paths = sys.argv[1], sys.argv[2:]
    parser = Parser(ocr_lang=["eng"])
    chunks, names = [], {}
    for path in map(Path, paths):
        document = parser.parse(path)
        names[document.id] = document.name
        chunks += chunk_document(document)

    index = VectorIndex(chunks, Embedder())
    by_id = {chunk.id: chunk for chunk in chunks}
    print(f"{len(paths)} files, {len(chunks)} chunks, vectors {index.vectors.shape}\n")
    for hit in index.search(query, top_k=5):
        chunk = by_id[hit.chunk_id]
        print(f"#{hit.rank}  cosine {hit.score:.3f}  {names[chunk.doc_id]}, page {chunk.page}  [{chunk.heading}]")
        print("    " + chunk.text[:200].replace("\n", " ") + "\n")

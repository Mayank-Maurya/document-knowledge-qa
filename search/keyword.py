import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from chunking.chunker import chunk_document
from parsing.parser import Parser
from shapes import Chunk, Hit

TOKEN = re.compile(r"\d+(?:[.,]\d+)*|\w+")              # a number like 375,000 or 1.2, or a word in any script
ARABIC_MARKS = re.compile(r"[\u064B-\u0652\u0640]")     # Arabic short-vowel marks and the stretching line
ARABIC_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})
# Filler words that say nothing about the topic. "no", "not", "must" and "may" stay: they change legal meaning.
STOP_WORDS = set("""a an and are as at be by do does for from has have how i in is it its my of on or
    that the this to was we what when where which who why will with you your""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without filler words, with Arabic spelling variants made the same."""
    text = ARABIC_MARKS.sub("", text.lower()).translate(ARABIC_LETTERS)
    return [token.replace(",", "") for token in TOKEN.findall(text) if token not in STOP_WORDS]


class KeywordIndex:
    """BM25 search over chunks, kept in memory."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.postings = defaultdict(dict)    # word -> {chunk position: times the word appears in that chunk}
        self.lengths = []                    # number of words in each chunk
        for position, chunk in enumerate(chunks):
            words = tokenize(chunk.search_text)
            self.lengths.append(len(words))
            for word, count in Counter(words).items():
                self.postings[word][position] = count
        self.average_length = sum(self.lengths) / len(chunks) if chunks else 0

    def idf(self, word: str) -> float:
        """High for a word found in few chunks, near zero for a word found in almost all of them."""
        found_in = len(self.postings.get(word, {}))
        return math.log(1 + (len(self.chunks) - found_in + 0.5) / (found_in + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        scores = defaultdict(float)
        for word in set(tokenize(query)):
            if word not in self.postings:
                continue
            idf = self.idf(word)
            for position, count in self.postings[word].items():
                length_factor = 1 - self.b + self.b * self.lengths[position] / self.average_length
                scores[position] += idf * count * (self.k1 + 1) / (count + self.k1 * length_factor)

        best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [Hit(chunk_id=self.chunks[position].id, score=score, rank=rank, found_by="keyword")
                for rank, (position, score) in enumerate(best, start=1)]


if __name__ == "__main__":
    query, paths = sys.argv[1], sys.argv[2:]
    parser = Parser(ocr_lang=["eng"])
    chunks, names = [], {}
    for path in map(Path, paths):
        document = parser.parse(path)
        names[document.id] = document.name
        chunks += chunk_document(document)

    index = KeywordIndex(chunks)
    by_id = {chunk.id: chunk for chunk in chunks}
    print(f"{len(paths)} files, {len(chunks)} chunks, {len(index.postings):,} different words\n")
    for hit in index.search(query, top_k=5):
        chunk = by_id[hit.chunk_id]
        print(f"#{hit.rank}  score {hit.score:.2f}  {names[chunk.doc_id]}, page {chunk.page}  [{chunk.heading}]")
        print("    " + chunk.text[:200].replace("\n", " ") + "\n")

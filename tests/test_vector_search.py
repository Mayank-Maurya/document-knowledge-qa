import numpy as np
import pytest

from search.keyword import KeywordIndex
from search.vector import Embedder, VectorIndex
from shapes import Chunk

TOPICS = ["tax", "rent", "leave"]


class FakeEmbedder:
    """Counts the words 'tax', 'rent' and 'leave' into a 3-number vector of length 1. No model needed."""

    def embed_query(self, text: str) -> np.ndarray:
        counts = np.array([text.lower().count(word) for word in TOPICS], dtype=float) + 0.01
        return counts / np.linalg.norm(counts)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.array([self.embed_query(text) for text in texts])


def make_chunk(number: int, text: str, heading: str = "") -> Chunk:
    return Chunk(id=f"c{number}", doc_id="doc1", start=0, end=len(text), page=1,
                 heading=heading, table_header="", text=text)


def ids(hits):
    return [hit.chunk_id for hit in hits]


def test_the_chunk_pointing_the_same_way_as_the_question_comes_first():
    index = VectorIndex([make_chunk(1, "tax tax"), make_chunk(2, "rent is due"), make_chunk(3, "annual leave")],
                        FakeEmbedder())
    hits = index.search("when is the rent paid")
    assert ids(hits)[0] == "c2"
    assert hits[0].score == pytest.approx(1.0)             # same direction: cosine 1
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_the_heading_is_embedded_with_the_text():
    # Without its heading, c1 would be about tax only and c2 (about nothing) would come first.
    index = VectorIndex([make_chunk(1, "Payable each tax quarter.", heading="Rent"),
                         make_chunk(2, "Payable each year.", heading="Tax")], FakeEmbedder())
    assert ids(index.search("rent")) == ["c1", "c2"]


def test_hits_are_ranked_from_one_limited_to_top_k_and_marked_vector():
    index = VectorIndex([make_chunk(n, f"tax note {n}") for n in range(1, 21)], FakeEmbedder())
    hits = index.search("tax", top_k=5)
    assert [hit.rank for hit in hits] == [1, 2, 3, 4, 5]
    assert all(hit.found_by == "vector" for hit in hits)


# The real model (downloaded once, then cached).

@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def test_real_vectors_have_384_numbers_and_length_one(embedder):
    vectors = embedder.embed_passages(["Rent is due quarterly.", "A much longer passage " * 50])
    assert vectors.shape == (2, 384)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)


def test_questions_and_passages_get_different_prefixes(embedder):
    assert not np.allclose(embedder.embed_query("corporate tax"), embedder.embed_passages(["corporate tax"])[0])


def test_a_paraphrase_keyword_search_misses_is_found_by_meaning(embedder):
    chunks = [make_chunk(1, "The deadline for registration is three months."),
              make_chunk(2, "The office is closed on public holidays."),
              make_chunk(3, "Invoices must show the supplier's address.")]
    question = "when must I register"
    assert "c1" not in ids(KeywordIndex(chunks).search(question))
    assert ids(VectorIndex(chunks, embedder).search(question))[0] == "c1"


def test_an_english_question_finds_the_arabic_passage(embedder):
    chunks = [make_chunk(1, "The annual rent is paid in four instalments."),
              make_chunk(2, "التسجيل في ضريبة الشركات مجاني، ولا تفرض الهيئة أي رسوم على تقديم الطلب."),
              make_chunk(3, "Employees get thirty days of annual leave.")]
    assert ids(VectorIndex(chunks, embedder).search("Is there a fee to register for corporate tax?"))[0] == "c2"

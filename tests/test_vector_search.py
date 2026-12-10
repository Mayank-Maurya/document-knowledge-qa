import numpy as np
import pytest

from search.keyword import KeywordIndex
from search.vector import Embedder, VectorIndex
from shapes import Chunk, Document
from store.db import save
from store.index import add


def make_chunk(number: int, text: str, heading: str = "", doc_id: str = "doc1") -> Chunk:
    return Chunk(id=f"c{number}", doc_id=doc_id, start=0, end=len(text), page=1,
                 heading=heading, table_header="", text=text)


def put(chunks: list[Chunk], embedder) -> None:
    """Save the chunks in the store under their documents, each with the embedder's vector of its search text."""
    for doc_id in dict.fromkeys(chunk.doc_id for chunk in chunks):
        own = [chunk for chunk in chunks if chunk.doc_id == doc_id]
        save(Document(id=doc_id, name=f"{doc_id}.md", text="", page_starts=[0]), own,
             embedder.embed_passages([chunk.search_text for chunk in own]), source=doc_id, sha256=doc_id,
             pipeline="test")


def ids(hits):
    return [hit.chunk_id for hit in hits]


def test_the_chunk_pointing_the_same_way_as_the_question_comes_first(store, topics):
    put([make_chunk(1, "tax tax"), make_chunk(2, "rent is due"), make_chunk(3, "annual leave")], topics)
    hits = VectorIndex(["doc1"], topics).search("when is the rent paid")
    assert ids(hits)[0] == "c2"
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)       # same direction: cosine 1
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_the_heading_is_embedded_with_the_text(store, topics):
    # Without its heading, the first chunk would be about tax only, and the second (about nothing) would come first.
    add(Document(id="doc1", name="doc1.md", text="# Rent\n\nPayable each tax quarter.\n\n# Tax\n\nPayable each year.\n",
                 page_starts=[0]), "doc1.md", "doc1", topics)
    assert ids(VectorIndex(["doc1"], topics).search("rent")) == ["doc1-0000", "doc1-0001"]


def test_hits_are_ranked_from_one_limited_to_top_k_and_marked_vector(store, topics):
    put([make_chunk(n, f"tax note {n}") for n in range(1, 21)], topics)
    hits = VectorIndex(["doc1"], topics).search("tax", top_k=5)
    assert [hit.rank for hit in hits] == [1, 2, 3, 4, 5]
    assert all(hit.found_by == "vector" for hit in hits)


def test_chunks_that_tie_come_in_the_order_of_their_ids(store, topics):
    put([make_chunk(number, "rent is due") for number in (5, 4, 3, 2, 1)], topics)     # the same vector five times
    assert ids(VectorIndex(["doc1"], topics).search("rent", top_k=5)) == ["c1", "c2", "c3", "c4", "c5"]


def test_another_documents_chunks_are_never_returned_even_when_nearer(store, topics):
    put([make_chunk(1, "rent and tax are due", doc_id="lease"), make_chunk(2, "annual leave", doc_id="lease"),
         make_chunk(3, "rent is due", doc_id="other")], topics)
    assert ids(VectorIndex(["lease"], topics).search("rent", top_k=10)) == ["c1", "c2"]
    assert ids(VectorIndex(["lease", "other"], topics).search("rent", top_k=10))[0] == "c3"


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


def test_a_paraphrase_keyword_search_misses_is_found_by_meaning(store, embedder):
    chunks = [make_chunk(1, "The deadline for registration is three months."),
              make_chunk(2, "The office is closed on public holidays."),
              make_chunk(3, "Invoices must show the supplier's address.")]
    put(chunks, embedder)
    question = "when must I register"
    assert "c1" not in ids(KeywordIndex(chunks).search(question))
    assert ids(VectorIndex(["doc1"], embedder).search(question))[0] == "c1"


def test_an_english_question_finds_the_arabic_passage(store, embedder):
    put([make_chunk(1, "The annual rent is paid in four instalments."),
         make_chunk(2, "التسجيل في ضريبة الشركات مجاني، ولا تفرض الهيئة أي رسوم على تقديم الطلب."),
         make_chunk(3, "Employees get thirty days of annual leave.")], embedder)
    assert ids(VectorIndex(["doc1"], embedder).search("Is there a fee to register for corporate tax?"))[0] == "c2"


def test_postgres_ranks_like_the_dot_products_of_the_vectors_in_memory(store, embedder):
    """The order the search had before the store: every vector has length 1, so a dot product is the cosine."""
    texts = ["The Tenant shall pay a security deposit of AZD 64,500 on signing.",
             "The lease is for five years from the start date.", "The Landlord insures the building.",
             "Rent is paid quarterly in advance.", "Either party may end the agreement with 60 days' notice.",
             "Corporate tax registration is free of charge.", "Employees get thirty days of annual leave.",
             "التسجيل في ضريبة الشركات مجاني.", "Invoices must show the supplier's address.",
             "The fee is 5% of the amount overdue."]
    chunks = [make_chunk(number, text) for number, text in enumerate(texts, start=1)]
    put(chunks, embedder)
    vectors = embedder.embed_passages([chunk.search_text for chunk in chunks])
    for question in ("How much is the deposit?", "When can I end the contract?", "Is registration free?"):
        scores = vectors @ embedder.embed_query(question)
        hits = VectorIndex(["doc1"], embedder).search(question, top_k=len(chunks))
        assert ids(hits) == [chunks[position].id for position in np.argsort(-scores)]
        assert [hit.score for hit in hits] == pytest.approx(sorted(scores, reverse=True), abs=1e-6)

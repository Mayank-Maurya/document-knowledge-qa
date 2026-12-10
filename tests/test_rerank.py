import pytest

from search.rerank import Reranker
from search.vector import Embedder
from shapes import Chunk, Hit


def make_chunk(number: int, text: str) -> Chunk:
    return Chunk(id=f"c{number}", doc_id="doc1", start=0, end=len(text), page=1, heading="", table_header="", text=text)


CHUNKS = [make_chunk(1, "Normal working hours are forty hours a week."),
          make_chunk(2, "The basic salary is reviewed each January."),
          make_chunk(3, "The Employee is entitled to thirty working days of paid annual leave each year."),
          make_chunk(4, "التسجيل في ضريبة الشركات مجاني، ولا تفرض الهيئة أي رسوم على تقديم الطلب.")]


@pytest.fixture(scope="module")
def reranker():
    return Reranker(CHUNKS)


def test_the_answer_moves_to_the_top_and_keeps_who_found_it(reranker):
    hits = [Hit("c1", 0.9, 1, "keyword"), Hit("c2", 0.8, 2, "vector"), Hit("c3", 0.7, 3, "keyword+vector")]
    reranked = reranker.rerank("How many days of annual leave does the employee get?", hits)
    assert [hit.chunk_id for hit in reranked][0] == "c3"
    assert reranked[0].found_by == "keyword+vector"
    assert [hit.rank for hit in reranked] == [1, 2, 3]
    assert sorted(hit.chunk_id for hit in reranked) == ["c1", "c2", "c3"]


def test_an_english_question_puts_the_arabic_answer_first(reranker):
    hits = [Hit("c1", 0.9, 1, "keyword"), Hit("c2", 0.8, 2, "keyword"), Hit("c4", 0.7, 3, "vector")]
    reranked = reranker.rerank("Is there a fee to register for corporate tax?", hits)
    assert reranked[0].chunk_id == "c4"


def test_nothing_to_rerank_gives_nothing(reranker):
    assert reranker.rerank("any question", []) == []


def test_the_model_is_loaded_once_for_every_reranker_and_embedder():
    assert Reranker(CHUNKS).model is Reranker([]).model
    assert Embedder().model is Embedder().model

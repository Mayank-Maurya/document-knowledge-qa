import pytest

from search.hybrid import fuse
from shapes import Hit


def ranked(found_by: str, *chunk_ids: str, score: float = 0.0) -> list[Hit]:
    return [Hit(chunk_id=chunk_id, score=score, rank=rank, found_by=found_by)
            for rank, chunk_id in enumerate(chunk_ids, start=1)]


KEYWORD = ranked("keyword", "a", "b")
VECTOR = ranked("vector", "b", "c")


def test_each_chunk_scores_the_sum_of_one_over_60_plus_its_rank():
    scores = {hit.chunk_id: hit.score for hit in fuse([KEYWORD, VECTOR])}
    assert scores == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 62})


def test_a_chunk_found_by_both_lists_beats_a_first_place_in_one():
    assert [hit.chunk_id for hit in fuse([KEYWORD, VECTOR])] == ["b", "a", "c"]


def test_found_by_names_every_list_and_ranks_start_from_one():
    assert [(hit.found_by, hit.rank) for hit in fuse([KEYWORD, VECTOR])] == [
        ("keyword+vector", 1), ("keyword", 2), ("vector", 3)]


def test_only_ranks_count_not_the_original_scores():
    # A BM25 score of 50 and a cosine of 0.9 are on different scales; both are first, so they tie.
    fused = fuse([ranked("keyword", "a", score=50.0), ranked("vector", "b", score=0.9)])
    assert fused[0].score == fused[1].score == pytest.approx(1 / 61)


def test_nothing_to_fuse_gives_no_hits():
    assert fuse([]) == []
    assert fuse([[], []]) == []

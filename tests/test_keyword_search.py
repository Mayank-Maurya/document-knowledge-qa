from pathlib import Path

import pytest

from chunking.chunker import chunk_document
from parsing.parser import Parser
from search.keyword import KeywordIndex, tokenize
from shapes import Chunk


def make_chunk(number: int, text: str, heading: str = "") -> Chunk:
    return Chunk(id=f"c{number}", doc_id="doc1", start=0, end=len(text), page=1,
                 heading=heading, table_header="", text=text)


def ids(hits):
    return [hit.chunk_id for hit in hits]


def test_tokenize_lowercases_and_keeps_numbers_whole():
    assert tokenize("Clause 1.2(b): AED 375,000 for ID-0042") == ["clause", "1.2", "b", "aed", "375000", "id", "0042"]


def test_tokenize_drops_filler_words_but_keeps_negation():
    assert tokenize("What is the penalty if you do not register?") == ["penalty", "if", "not", "register"]


def test_tokenize_treats_arabic_spelling_variants_as_one_word():
    assert tokenize("ضَرِيبَة أعلى") == tokenize("ضريبه اعلي")


def test_an_exact_identifier_finds_its_chunk_first():
    index = KeywordIndex([make_chunk(1, "Customer list for Dubai."),
                          make_chunk(2, "Registration number TRN-100234567 is on file."),
                          make_chunk(3, "Registration is required within three months.")])
    assert ids(index.search("TRN-100234567"))[0] == "c2"


def test_a_rare_word_counts_more_than_a_common_one():
    index = KeywordIndex([make_chunk(1, "tax tax tax return"),
                          make_chunk(2, "tax penalty"),
                          make_chunk(3, "tax rates"),
                          make_chunk(4, "tax rules")])
    assert ids(index.search("tax penalty"))[0] == "c2"


def test_a_long_chunk_does_not_win_just_for_being_long():
    index = KeywordIndex([make_chunk(1, "penalty " + "filler words here " * 50),
                          make_chunk(2, "penalty applies"),
                          make_chunk(3, "nothing related")])
    assert ids(index.search("penalty")) == ["c2", "c1"]


def test_repeating_a_word_helps_less_and_less():
    index = KeywordIndex([make_chunk(1, "audit"), make_chunk(2, "audit audit"),
                          make_chunk(3, "audit audit audit audit audit audit audit audit"),
                          make_chunk(4, "other"), make_chunk(5, "other")])
    one, two, eight = (next(h.score for h in index.search("audit") if h.chunk_id == c) for c in ("c1", "c2", "c3"))
    assert two - one > eight - two


def test_heading_words_are_searchable():
    index = KeywordIndex([make_chunk(1, "Within three months.", heading="Registration"),
                          make_chunk(2, "Nine percent.", heading="Rates")])
    assert ids(index.search("registration")) == ["c1"]


def test_hits_are_ranked_from_one_and_limited_to_top_k():
    index = KeywordIndex([make_chunk(n, f"tax note {n}") for n in range(1, 21)])
    hits = index.search("tax", top_k=5)
    assert [hit.rank for hit in hits] == [1, 2, 3, 4, 5]
    assert all(hit.found_by == "keyword" for hit in hits)


def test_no_matching_word_gives_no_hits():
    index = KeywordIndex([make_chunk(1, "corporate tax rates")])
    assert index.search("weather forecast") == []
    assert KeywordIndex([]).search("tax") == []


def test_a_paraphrase_with_no_shared_words_is_missed():
    # The known weakness of keyword search: vector search (step 5) is what fixes this.
    index = KeywordIndex([make_chunk(1, "The deadline for registration is three months.")])
    assert index.search("when must I register") == []


@pytest.fixture(scope="module")
def real_index():
    parser = Parser(ocr_lang=["eng"], document_timeout=600)
    files = Path(__file__).parent / "files"
    chunks = []
    for name in ["text_multipage.pdf", "scan.png", "workbook.xlsx", "everything.docx", "arabic.docx"]:
        chunks += chunk_document(parser.parse(files / name))
    return KeywordIndex(chunks), {chunk.id: chunk for chunk in chunks}


def test_search_across_real_parsed_files(real_index):
    index, by_id = real_index
    top = by_id[index.search("penalty for late registration")[0].chunk_id]
    assert "AED 10,000" in top.text

    top = by_id[index.search("ID-1234")[0].chunk_id]
    assert "| ID-1234 |" in top.text and top.heading == "Sheet: Customers"

    top = by_id[index.search("What is the notice period for termination?")[0].chunk_id]
    assert "60 days" in top.text

    top = by_id[index.search("ضريبة الشركات")[0].chunk_id]
    assert "تسعة بالمئة" in top.text

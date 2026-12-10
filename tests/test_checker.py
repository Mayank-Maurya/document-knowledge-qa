import os

import pytest

from answer.checker import check, check_answer, judge, missing_numbers
from answer.model import JUDGE_MODEL
from shapes import Answer, Chunk

LEASE = "On signing, the Tenant shall pay a security deposit of AZD 64,500 within 05 days. Dated 2026-08-05."


class FakeJudge:
    """Stands in for the judge model: remembers what it was sent and gives one fixed reply."""

    def __init__(self, reply: str = '{"supported": true, "reason": "The passage says so."}'):
        self.reply = reply
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        self.calls.append((model, messages[-1]["content"]))
        return self.reply


def no_model(model: str, messages: list[dict], max_tokens: int) -> str:
    raise AssertionError("the judge should not have been asked")


def test_numbers_match_with_or_without_thousands_separators():
    assert missing_numbers("The deposit is AZD 64500.", LEASE) == []
    assert missing_numbers("The deposit is AZD 64,500.", "a deposit of AZD 64500") == []


def test_a_changed_number_is_caught():
    assert missing_numbers("The deposit is AZD 65,400.", LEASE) == ["65,400"]
    assert missing_numbers("The fee is AZD 4.50.", "The fee is AZD 4.80.") == ["4.50"]


def test_every_part_of_a_date_must_be_in_the_passage():
    assert missing_numbers("It is dated 5 August 2026.", LEASE) == []          # "05" and "5" are the same number
    assert missing_numbers("It is dated 5 August 2027.", LEASE) == ["2027"]


def test_a_number_in_words_does_not_match_digits():
    # A known limit of the code check: the judge has to catch these, and it flags some good sentences.
    assert missing_numbers("Leave is 30 days.", "Leave is thirty days.") == ["30"]


def test_a_missing_number_fails_without_asking_the_judge():
    verdict = check("The deposit is AZD 65,400 [P1].", LEASE, no_model)
    assert not verdict.supported
    assert verdict.reason == "not in the passage: 65,400"
    assert verdict.sentence == "The deposit is AZD 65,400 [P1]."


def test_markers_are_not_numbers_and_the_judge_gets_the_sentence_without_them():
    judge_model = FakeJudge()
    verdict = check("The deposit is AZD 64,500 [P2].", LEASE, judge_model)      # "2" is in no passage
    assert verdict.supported and verdict.reason == "The passage says so."
    (model, prompt), = judge_model.calls
    assert model == JUDGE_MODEL
    assert prompt == f"Passage:\n{LEASE}\n\nSentence:\nThe deposit is AZD 64,500 ."


def test_the_judges_json_is_read_even_inside_a_code_block():
    reply = 'Here you go:\n```json\n{"supported": false, "reason": "The Landlord returns the deposit."}\n```'
    assert judge("The Tenant returns the deposit.", LEASE, FakeJudge(reply)) == (False, "The Landlord returns the deposit.")


def test_only_the_judges_first_json_object_is_read():
    reply = ('{"supported": false, "reason": "The Landlord returns the deposit."}\n\n'
             '{"supported": true, "reason": "A second try."} Note: {checked}')
    assert judge("The Tenant returns the deposit.", LEASE, FakeJudge(reply)) == (False, "The Landlord returns the deposit.")


def test_a_line_break_inside_the_judges_reason_is_read():
    reply = '{"supported": false, "reason": "The passage names\nthe Landlord."}'
    assert judge("The Tenant returns the deposit.", LEASE, FakeJudge(reply)) == (False, "The passage names\nthe Landlord.")


def test_only_a_real_true_from_the_judge_counts_as_supported():
    for supported in ('"false"', '"true"', '"no"', '1', 'null'):
        reply = f'{{"supported": {supported}, "reason": "Unsure."}}'
        assert judge("The Tenant returns the deposit.", LEASE, FakeJudge(reply)) == (False, "Unsure."), supported


def test_each_cited_sentence_is_checked_against_all_the_passages_it_cites():
    chunks = {"c1": Chunk(id="c1", doc_id="d", start=0, end=9, page=1, heading="Rent", table_header="",
                          text="Rent is AZD 9."),
              "c2": Chunk(id="c2", doc_id="d", start=9, end=99, page=1, heading="Deposit", table_header="",
                          text="Deposit is AZD 64,500.")}
    answer = Answer(text="Rent is AZD 9 [P1]. Deposit and rent are AZD 64,500 and AZD 9 [P1][P2]. "
                         "Interest is 5% [P7]. The documents don't say who holds it.",
                    citations={"P1": "c1", "P2": "c2"}, problems=["[P7] was never shown"], verdicts=[])
    judge_model = FakeJudge()
    check_answer(answer, chunks, judge_model)
    assert [verdict.sentence for verdict in answer.verdicts] == [
        "Rent is AZD 9 [P1].", "Deposit and rent are AZD 64,500 and AZD 9 [P1][P2]."]
    assert judge_model.calls[1][1].startswith("Passage:\nRent\nRent is AZD 9.\n\nDeposit\nDeposit is AZD 64,500.\n\n")


live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


@live
def test_live_the_judge_catches_the_wrong_party_and_passes_a_faithful_sentence():
    passage = ("The Tenant may end this lease on 31 December 2029, at the end of the third lease year, "
               "by giving the Landlord at least six months' written notice.")
    # "at least" must stay: dropping it is a dropped condition, and the judge rightly fails that.
    assert judge("The Tenant may end the lease on 31 December 2029 with at least six months' written notice "
                 "to the Landlord.", passage)[0]
    assert not judge("The Landlord may end the lease on 31 December 2029.", passage)[0]

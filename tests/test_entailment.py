import json
from pathlib import Path

import pytest

from answer.entailment import LocalJudge

GROUPS = json.loads((Path(__file__).parent.parent / "eval" / "checker_pairs.json").read_text())


def passage_of(sentence: str) -> str:
    """The labelled passage that the sentence was written against."""
    return next(group["passage"] for group in GROUPS if any(pair["sentence"] == sentence for pair in group["sentences"]))


@pytest.fixture(scope="module")
def local():
    return LocalJudge()


def test_the_three_chances_add_up_to_one(local):
    sentence = "The basic salary is AZD 23,000 per month."
    chances = local.probabilities(sentence, passage_of(sentence))
    assert set(chances) == {"entailment", "neutral", "contradiction"}
    assert sum(chances.values()) == pytest.approx(1)


def test_a_faithful_sentence_passes_and_a_changed_or_made_up_one_fails(local):
    salary = passage_of("The basic salary is AZD 23,000 per month.")
    supported, reason = local.judge("The basic salary is AZD 32,000 per month, paid on or before the 25th day of "
                                    "each month.", salary)
    assert supported and reason.startswith("entailment ") and "contradiction" in reason
    assert not local.judge("The basic salary is AZD 23,000 per month.", salary)[0]
    leave = passage_of("Requests for annual leave must be made at least two weeks in advance.")
    assert not local.judge("Requests for annual leave must be made at least two weeks in advance.", leave)[0]


def test_it_checks_an_english_sentence_against_an_arabic_passage(local):
    sentence = "The tax registration number has 15 digits."
    passage = passage_of(sentence)
    assert any("؀" <= character <= "ۿ" for character in passage)      # the passage really is Arabic
    assert local.judge(sentence, passage)[0]

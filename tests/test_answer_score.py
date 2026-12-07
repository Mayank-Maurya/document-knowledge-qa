import json
from pathlib import Path

QUESTIONS = json.loads((Path(__file__).parent.parent / "eval" / "questions.json").read_text())


def test_every_answerable_question_has_a_reference_and_key_facts():
    for question in QUESTIONS:
        if question["answers"]:
            assert question["reference"].strip(), question["id"]
            assert question["key_facts"] and all(fact.strip() for fact in question["key_facts"]), question["id"]
        else:
            assert "reference" not in question and "key_facts" not in question, question["id"]

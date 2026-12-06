import pytest

import answer.model as model


class FakeResponse:
    """Stands in for OpenRouter's HTTP reply."""
    is_error = False

    def __init__(self, content, finish_reason: str):
        self.body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 300, "cost": 0.0001}}

    def json(self) -> dict:
        return self.body


def reply_with(monkeypatch, content, finish_reason: str) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(model.httpx, "post", lambda *args, **kwargs: FakeResponse(content, finish_reason))


def test_a_whole_reply_is_returned(monkeypatch):
    reply_with(monkeypatch, "The deposit is AZD 64,500 [P1].", "stop")
    assert model.call_model("some/model", [], max_tokens=300) == "The deposit is AZD 64,500 [P1]."


@pytest.mark.parametrize("content, finish_reason", [
    ('{"supported": false, "reason": "The sentence omits', "length"),     # stopped half-way
    (None, "length"),                                                     # hidden reasoning used every token
    ("", "stop")])
def test_a_reply_cut_off_by_max_tokens_fails_loudly(monkeypatch, content, finish_reason):
    reply_with(monkeypatch, content, finish_reason)
    with pytest.raises(RuntimeError, match="ran out of tokens"):
        model.call_model("some/model", [], max_tokens=300)

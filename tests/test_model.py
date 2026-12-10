import json
import os

import pytest

import answer.model as model


class FakeResponse:
    """Stands in for OpenRouter's HTTP reply."""
    is_error = False

    def __init__(self, content, finish_reason: str, tool_calls: list | None = None):
        message = {"content": content} | ({"tool_calls": tool_calls} if tool_calls else {})
        self.body = {"choices": [{"message": message, "finish_reason": finish_reason}],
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


SEARCH = [{"type": "function", "function": {"name": "search", "description": "Search the documents.", "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]


def test_tools_go_with_the_request_and_a_reply_that_only_asks_for_tools_is_not_empty(monkeypatch):
    sent = []
    asks = [{"id": "call-1", "type": "function", "function": {"name": "search", "arguments": '{"query": "deposit"}'}}]

    def post(url: str, headers: dict, json: dict, timeout: int) -> FakeResponse:
        sent.append(json)
        return FakeResponse(None, "tool_calls", asks)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(model.httpx, "post", post)
    message = model.call_with_tools("some/model", [{"role": "user", "content": "q"}], 300, SEARCH)
    assert message == {"content": None, "tool_calls": asks}
    assert sent[0]["tools"] == SEARCH
    model.call_with_tools("some/model", [{"role": "user", "content": "q"}], 300)
    assert "tools" not in sent[1]                   # no tools: the model can only answer in text


live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


@live
def test_live_the_model_asks_for_a_tool_then_answers_from_its_result():
    messages = [{"role": "user", "content": "Use the search tool once to find the security deposit, then answer in "
                                            "one sentence."}]
    first = model.call_with_tools(model.JUDGE_MODEL, messages, 2000, SEARCH)
    call, = first["tool_calls"]
    assert call["function"]["name"] == "search" and "deposit" in json.loads(call["function"]["arguments"])["query"]
    messages += [first, {"role": "tool", "tool_call_id": call["id"],
                         "content": "[P1] lease.pdf, page 1\nThe Tenant shall pay a security deposit of AZD 64,500."}]
    assert "64,500" in model.call_with_tools(model.JUDGE_MODEL, messages, 2000)["content"]


def test_first_json_reads_the_first_object_around_fences_notes_and_line_breaks():
    reply = '```json\n{"supported": false, "reason": "Two\nlines."}\n```\n{"second": true} Note: {checked}'
    assert model.first_json(reply) == {"supported": False, "reason": "Two\nlines."}
    with pytest.raises(ValueError):
        model.first_json("No JSON here.")

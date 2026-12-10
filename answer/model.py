"""One call to a language model through OpenRouter, written out by hand: a POST request with JSON in and JSON out.

Step 14 adds tools: the same request with tool definitions, and the reply may be a request to run some of them."""
import json
import os
import sys
from pathlib import Path
from typing import Callable

import httpx
from dotenv import load_dotenv

URL = "https://openrouter.ai/api/v1/chat/completions"
WRITER_MODEL = "anthropic/claude-sonnet-5.5"     # writes the answers
JUDGE_MODEL = "anthropic/claude-haiku-5.5"       # the cheap checker (step 10)
# No temperature: OpenRouter's model list shows Sonnet 5.5 and Haiku 5.5 don't accept one, so answers can
# vary a little between runs.

load_dotenv(Path(__file__).parent.parent / ".env")      # reads OPENROUTER_API_KEY from the repo's .env file

# Running totals for this run, added to by every call. "cost" is in US dollars, as OpenRouter reports it.
usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
Model = Callable[[str, list[dict], int], str]    # (model name, messages, max_tokens) -> reply; tests pass a fake
ToolModel = Callable[[str, list[dict], int, list[dict]], dict]    # the same plus tools -> the assistant's message


def call_with_tools(model: str, messages: list[dict], max_tokens: int, tools: list[dict] = ()) -> dict:
    """Send a conversation, and the tools the model may ask for, and return the assistant's message: its text in
    "content", or the tools it wants run in "tool_calls" (each with an id, a name and its arguments as a JSON
    string), or both. Tools are definitions in OpenAI's shape, which OpenRouter accepts. Given no tools, the model can
    only answer in text, even when the conversation holds earlier tool calls (tried on OpenRouter, 8 Dec 2026)."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("No OpenRouter key: create a file named .env in the repo folder containing OPENROUTER_API_KEY=...")
    request = {"model": model, "messages": messages, "max_tokens": max_tokens} | ({"tools": tools} if tools else {})
    response = httpx.post(URL, headers={"Authorization": f"Bearer {key}"}, json=request, timeout=120)
    if response.is_error:
        raise RuntimeError(f"OpenRouter said {response.status_code}: {response.text}")
    reply = response.json()
    usage["calls"] += 1
    for name in ("prompt_tokens", "completion_tokens", "cost"):
        usage[name] += reply["usage"][name]
    choice = reply["choices"][0]
    message = choice["message"]
    # The model's hidden reasoning counts toward max_tokens, so a reply can stop half-written or come back empty.
    # Fail loudly: a half-written answer would otherwise be cited and checked as if it were whole. A reply that only
    # asks for tools has no text, and that is not empty.
    if not (message.get("content") or message.get("tool_calls")) or choice.get("finish_reason") == "length":
        raise RuntimeError(f"{model} ran out of tokens before finishing its reply (max_tokens={max_tokens})")
    return message


def call_model(model: str, messages: list[dict], max_tokens: int) -> str:
    """Send a conversation to the model and return the text of its reply."""
    return call_with_tools(model, messages, max_tokens)["content"]


def first_json(reply: str):
    """The first JSON object in a reply asked for "JSON only", ignoring what comes around it: ``` fences, a note, or
    a second object (seen once in about 150 judge calls, and taking everything up to the last "}" then failed).
    strict=False accepts a line break inside a string, which Haiku sometimes writes and strict JSON refuses. Raises
    ValueError when there is no JSON object."""
    found, _ = json.JSONDecoder(strict=False).raw_decode(reply, reply.index("{"))
    return found


if __name__ == "__main__":
    print(call_model(JUDGE_MODEL, [{"role": "user", "content": "Say hello in five words."}], max_tokens=50))
    print(usage)

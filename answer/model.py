"""One call to a language model through OpenRouter, written out by hand: a POST request with JSON in and JSON out."""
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


def call_model(model: str, messages: list[dict], max_tokens: int) -> str:
    """Send a conversation to the model and return the text of its reply."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("No OpenRouter key: create a file named .env in the repo folder containing OPENROUTER_API_KEY=...")
    response = httpx.post(URL, headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": messages, "max_tokens": max_tokens}, timeout=120)
    if response.is_error:
        raise RuntimeError(f"OpenRouter said {response.status_code}: {response.text}")
    reply = response.json()
    usage["calls"] += 1
    for name in ("prompt_tokens", "completion_tokens", "cost"):
        usage[name] += reply["usage"][name]
    choice = reply["choices"][0]
    # The model's hidden reasoning counts toward max_tokens, so a reply can stop half-written or come back empty.
    # Fail loudly: a half-written answer would otherwise be cited and checked as if it were whole.
    if not choice["message"]["content"] or choice.get("finish_reason") == "length":
        raise RuntimeError(f"{model} ran out of tokens before finishing its reply (max_tokens={max_tokens})")
    return choice["message"]["content"]


if __name__ == "__main__":
    print(call_model(JUDGE_MODEL, [{"role": "user", "content": "Say hello in five words."}], max_tokens=50))
    print(usage)

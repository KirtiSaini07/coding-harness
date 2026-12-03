"""
My Coding Harness - Python starter (Phase 0)
============================================

This file makes ONE call to an LLM and prints the answer. That's all.
Your job over the day is to grow it into a full coding agent.

Run it:
    python main.py

Before running, set three environment variables (or put them in a .env file
in the folder you run from - see .env.example in the repo root):
    LLM_BASE_URL   e.g. https://api.groq.com/openai/v1
    LLM_API_KEY    your key from the provider's website
    LLM_MODEL      a model name from the provider, e.g. openai/gpt-oss-120b

Only the Python standard library is used, so there is nothing to install.
(You may switch to the `requests` or `openai` package later if you prefer -
 but doing it by hand first teaches you what those libraries hide.)
"""

import json
import os
import sys
import urllib.error
import urllib.request
#argparse reads -p from the command line.
import argparse
#time lets you wait before retrying a rate limit.
import time


def load_dotenv(path):
    """
    Tiny .env loader: reads KEY=VALUE lines into os.environ.

    IMPORTANT: it never overwrites a variable that is already set. The test
    runner sets LLM_BASE_URL etc. to point at a fake server, and your .env
    must not override that.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))  #if a variable is already set, it will not overwrite that variable

class LLMError(Exception):
    """Raised for any problem when talking to the model."""

def call_llm(base_url, api_key, model, messages):
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key,
        "User-Agent": "my-coding-harness/0.1",   # keep this one
    }

    max_tries = 3
    for attempt in range(max_tries):
        request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:            # server answered with 4xx/5xx
            error_text = e.read().decode("utf-8", errors="replace")
            if e.code == 429 and attempt < max_tries - 1:
                time.sleep(2)                          # rate limited: wait, then retry
                continue
            raise LLMError(f"API error {e.code}: {error_text}")
        except (urllib.error.URLError, OSError, TimeoutError) as e:   # server not reachable
            raise LLMError(f"Could not reach the server: {e}")


def main():
    load_dotenv(".env")
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
    base_url = os.environ.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    if not base_url or not model:
        print("Error: please set LLM_BASE_URL and LLM_MODEL (see .env.example).", file=sys.stderr)
        return 1

    # Task 1: read the prompt from -p
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--prompt", required=True, help="the prompt to send")
    args = parser.parse_args()

    messages = [
        {"role": "user", "content": args.prompt},
    ]

    try:
        data = call_llm(base_url, api_key, model, messages)
    except LLMError as e:
        print("Error: " + str(e), file=sys.stderr)
        return 1

    reply = data["choices"][0]["message"]["content"]
    print(reply)

    # Task 5: token usage goes to stderr
    usage = data.get("usage", {})
    print(
        f"[tokens: {usage.get('prompt_tokens', '?')} in, "
        f"{usage.get('completion_tokens', '?')} out]",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#runs main() and uses its return value as the program's exit code 
# 0 means success, 1 means error

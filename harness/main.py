"""
My Coding Harness - Python (Phase 0 + Phase 1)
==============================================

Run it:
    python harness/main.py -p "your prompt"

Settings (from environment variables or a .env file):
    LLM_BASE_URL   e.g. https://api.groq.com/openai/v1
    LLM_API_KEY    your key from the provider's website
    LLM_MODEL      a model name from the provider, e.g. openai/gpt-oss-120b
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def load_dotenv(path):
    """
    Tiny .env loader: reads KEY=VALUE lines into os.environ.
    It never overwrites a variable that is already set (the test runner
    sets LLM_BASE_URL etc. to point at a fake server).
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LLMError(Exception):
    """Raised for any problem when talking to the model."""


# ---------------------------------------------------------------------------
# Tools (Phase 1)
# ---------------------------------------------------------------------------

# The "menu" we show the model: name, description and argument schema.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the project and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file, relative to the project folder",
                    }
                },
                "required": ["path"],
            },
        },
    }
]


def read_file(path):
    """Return the text of a file, or an error message (never crash)."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        return f"Error: could not read {path}: {e}"


# Maps a tool name to the real Python function.
TOOL_FUNCTIONS = {"read_file": read_file}


def execute_tool(name, arguments_json):
    """Parse the arguments string, run the tool, and return its result as a string."""
    try:
        args = json.loads(arguments_json)
        if name not in TOOL_FUNCTIONS:
            return "Error: unknown tool " + name
        return TOOL_FUNCTIONS[name](**args)
    except (json.JSONDecodeError, TypeError) as e:
        return f"Error: bad arguments for {name}: {e}"


# ---------------------------------------------------------------------------
# Talking to the model (Phase 0)
# ---------------------------------------------------------------------------

def call_llm(base_url, api_key, model, messages, tools=None):
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
    }
    if tools:
        body["tools"] = tools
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

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--prompt", required=True, help="the prompt to send")
    args = parser.parse_args()

    messages = [
        {"role": "user", "content": args.prompt},
    ]

    try:
        # First request: question + the tools menu
        data = call_llm(base_url, api_key, model, messages, TOOLS)
        message = data["choices"][0]["message"]

        if message.get("tool_calls"):
            # 1. Put the assistant's tool-call message into the history,
            #    exactly as received (only role, content, tool_calls).
            messages.append({
                "role": message["role"],
                "content": message.get("content"),
                "tool_calls": message["tool_calls"],
            })

            # 2. Run each requested tool and add a "tool" message with the result.
            for call in message["tool_calls"]:
                name = call["function"]["name"]
                arguments = call["function"]["arguments"]
                print(f"  -> {name}({arguments})", file=sys.stderr)
                result = execute_tool(name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                })

            # 3. Second request: the model now sees the tool result.
            data = call_llm(base_url, api_key, model, messages, TOOLS)
            message = data["choices"][0]["message"]
    except LLMError as e:
        print("Error: " + str(e), file=sys.stderr)
        return 1

    print(message.get("content") or "")

    usage = data.get("usage", {})
    print(
        f"[tokens: {usage.get('prompt_tokens', '?')} in, "
        f"{usage.get('completion_tokens', '?')} out]",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
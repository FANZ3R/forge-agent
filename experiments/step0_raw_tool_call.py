"""Step 0: see a raw tool call, with no framework and no agent.

Run this first. It proves the one thing the whole project rests on:

    The model does not call tools. It emits structured text that *requests* a
    call. The runtime parses that text into JSON. Your code executes it. The
    result goes back as a message with role "tool".

What happens inside Ollama when this script runs:

  1. Training  - the model was trained to emit a special format when a tool
                 would help.
  2. Template  - Ollama renders the JSON schemas below into the prompt as
                 text, using the model's chat template.
  3. Generation- the model emits something like
                 <tool_call>{"name": "read_file", "arguments": {...}}</tool_call>
  4. Parsing   - Ollama turns that text into the `tool_calls` field.
  5. Execution - nothing. Look at the output: no file was read. That step is
                 ours, and it is what agent/loop.py adds.

Homework (the answers are in the comments at the bottom):
  1. Run it and read the raw output.
  2. Change the prompt to "Say hi". Does a tool call still appear?
  3. Replace the description with "does stuff". Is the right tool still picked?
  4. Add the second tool and ask "Which files are in this project?".

    python experiments/step0_raw_tool_call.py
    python experiments/step0_raw_tool_call.py --prompt "Say hi"
    python experiments/step0_raw_tool_call.py --break-description
    python experiments/step0_raw_tool_call.py --two-tools --prompt "Which files are in this project?"
"""

from __future__ import annotations

import argparse
import json
import os

import requests

MODEL = os.environ.get("FORGE_LOCAL_MODEL", "qwen2.5-coder:7b")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file from the project and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"}
            },
            "required": ["path"],
        },
    },
}

LIST_FILES = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List the files in the project directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory to list"}
            },
        },
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="What is inside calc.py?")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--two-tools", action="store_true", help="Homework 4.")
    parser.add_argument("--break-description", action="store_true", help="Homework 3.")
    parser.add_argument("--no-tools", action="store_true", help="Send no tools at all.")
    args = parser.parse_args()

    read_file = json.loads(json.dumps(READ_FILE))
    if args.break_description:
        read_file["function"]["description"] = "does stuff"

    tools = [] if args.no_tools else [read_file]
    if args.two_tools:
        tools.append(LIST_FILES)

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    if tools:
        payload["tools"] = tools

    print(f"POST {HOST}/api/chat")
    print(f"model  : {args.model}")
    print(f"prompt : {args.prompt}")
    print(f"tools  : {[t['function']['name'] for t in tools] or 'none'}")
    print("-" * 70)

    response = requests.post(f"{HOST}/api/chat", json=payload, timeout=600)
    response.raise_for_status()
    body = response.json()
    print(json.dumps(body, indent=2))
    print("-" * 70)

    message = body.get("message", {})
    calls = message.get("tool_calls") or []
    if calls:
        print(f"The model requested {len(calls)} tool call(s):")
        for call in calls:
            function = call["function"]
            arguments = function["arguments"]
            print(f"  name      : {function['name']}")
            print(f"  arguments : {arguments!r}")
            print(f"  type      : {type(arguments).__name__}  <- a dict, on Ollama's native API")
        print("\nNothing was executed. Executing it is our job, and that is the agent loop.")
    else:
        print("No tool call. The model answered with plain text:")
        print(f"  {message.get('content', '')[:500]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Homework answers
# ----------------
# 2. "Say hi" produces no tool call. Tools are offered, not forced: the model
#    decides. This is why a tool set is a prompt-engineering artefact.
# 3. With "does stuff" the model often still guesses right from the tool NAME
#    and its parameter names, but it gets less reliable and picks wrong more
#    often once a second tool exists. The description is what disambiguates
#    siblings, which is why every tool in agent/tools/ says when to use it
#    *instead of* its neighbour.
# 4. "Which files are in this project?" should select list_files. If it picks
#    read_file instead, the descriptions are not doing their job.

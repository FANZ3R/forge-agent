"""Step 1: the whole agent, in about 40 lines, with no framework.

This is the file to read before agent/loop.py. Everything in the real loop is
a hardening of what happens here; nothing in it is a different idea.

The loop:

    while True:
        reply = llm(messages, tools)       # the model asks for a tool
        messages.append(reply)
        if not reply.tool_calls:           # or it answers, and we stop
            return reply.content
        for call in reply.tool_calls:
            result = TOOLS[call.name](**call.arguments)
            messages.append({"role": "tool", "content": result})

Three things to notice while it runs:

  * The model never touches a file. It emits a request; line 'result = ...'
    is where the work actually happens.
  * The tool result goes back as a message with role "tool". That is the
    entire feedback channel.
  * Nothing here handles a bad tool name, broken JSON, a file that is not
    there, or a model that asks for the same thing forever. That is the gap
    between this file and agent/loop.py, and it is most of the engineering.

    python experiments/step1_minimal_loop.py "What does calc.py do?"
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests

MODEL = os.environ.get("FORGE_LOCAL_MODEL", "qwen2.5-coder:7b")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
WORKSPACE = Path(os.environ.get("FORGE_DEMO_DIR", ".")).resolve()

# -- the tools: a name, a schema for the model, a python function -----------


def read_file(path: str) -> str:
    target = WORKSPACE / path
    if not target.is_file():
        return f"ERROR: {path} does not exist"
    return target.read_text(encoding="utf-8", errors="replace")[:4000]


def list_files(path: str = ".") -> str:
    base = WORKSPACE / path
    if not base.is_dir():
        return f"ERROR: {path} is not a directory"
    return "\n".join(
        str(p.relative_to(WORKSPACE))
        for p in sorted(base.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    )


TOOLS = {"read_file": read_file, "list_files": list_files}

SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the project and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List every file in the project. Use this before guessing a path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Directory to list"}},
            },
        },
    },
]


def chat(messages: list[dict]) -> dict:
    response = requests.post(
        f"{HOST}/api/chat",
        json={
            "model": MODEL,
            "messages": messages,
            "tools": SCHEMAS,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["message"]


# -- the loop ---------------------------------------------------------------


def run(task: str, max_steps: int = 10) -> str:
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a coding agent. Use the tools to look at the project "
                "before answering. When you are done, reply with plain text."
            ),
        },
        {"role": "user", "content": task},
    ]

    for step in range(1, max_steps + 1):
        reply = chat(messages)
        messages.append(reply)

        calls = reply.get("tool_calls") or []
        if not calls:
            return reply.get("content", "")

        for call in calls:
            name = call["function"]["name"]
            #  Ollama's native API gives a dict here. An OpenAI-compatible
            #  endpoint would give a JSON string needing json.loads.
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)

            print(f"  step {step}: {name}({arguments})")
            result = TOOLS[name](**arguments)
            messages.append({"role": "tool", "name": name, "content": result})

    return "(hit the step limit without an answer)"


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "What files are in this project, and what do they do?"
    print(f"workspace: {WORKSPACE}")
    print(f"task     : {task}\n")
    print("\n--- answer ---")
    print(run(task))

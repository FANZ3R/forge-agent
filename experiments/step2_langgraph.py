"""Step 2: the same agent as a LangGraph graph, with a human-in-the-loop pause.

Read this after agent/loop.py. The lesson is subtraction, not addition: once
you have written the loop by hand, LangGraph does not teach you a new idea. It
gives you three mechanical things the raw loop kept in local variables:

  * state      - a typed AgentState instead of `messages = [...]`
  * checkpoint - the run is saved per thread_id, so you can pause and resume it
  * interrupt  - the graph stops BEFORE a tool runs, which is exactly the
                 approval gate our sandbox does by hand

This script uses the scriptable MockProvider so it runs with no model and no
network: the "model" asks to edit a file, the graph pauses before the edit,
we look at what it wants to do, approve it, and only then does the file change.

    python experiments/step2_langgraph.py

See agent/graph.py for the graph itself and tests/test_graph.py for the
assertions that it matches the raw loop.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from agent.config import Config
from agent.graph import LangGraphAgent
from agent.providers.mock import MockProvider, call, say
from agent.sandbox import Sandbox


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        target = repo / "main.py"
        target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

        config = Config(workspace=repo, trace_dir=None, approval_mode="allow")
        agent = LangGraphAgent(
            MockProvider(
                script=[
                    call(
                        "edit_file",
                        path="main.py",
                        search="    return a - b",
                        replace="    return a + b",
                    ),
                    say("Fixed the operator: add now returns a + b."),
                ]
            ),
            config=config,
            sandbox=Sandbox(workspace=repo, approval_mode="allow", timeout=20),
            interrupt_before_tools=True,
        )

        print("Before:", target.read_text(encoding="utf-8").strip())

        # Run until the graph wants to touch a tool. It stops itself.
        agent.start("Fix the bug in add.", thread_id="demo")
        pending = agent.pending_tool_calls("demo")
        print("\nGraph paused before running tools. It wants to call:")
        for c in pending:
            print(f"  {c.name}({c.arguments})")
        print("File on disk is still:", target.read_text(encoding="utf-8").strip())

        # A human approves. Resuming lets the tool fire and the run finish.
        print("\n[approved] resuming...")
        state = agent.resume(thread_id="demo")

        print("After: ", target.read_text(encoding="utf-8").strip())
        print("Answer:", agent.answer(state))


if __name__ == "__main__":
    main()

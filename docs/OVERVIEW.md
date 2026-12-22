# forge — project overview

*What it is, what it does, and where it stops.*

A terminal coding agent built from scratch: point it at a repository, give it a
task, and it reads the code, edits it, runs the tests in a sandbox, and loops
until they pass. No agent framework in the core — just the loop in
[`agent/loop.py`](../agent/loop.py) and seven tools.

| | | | | | |
|---|---|---|---|---|---|
| **7** agent tools | **7 + 2 + 2** MCP tools / resources / prompts | **5** LLM providers | **52 / 18** safe / denied commands | **67%** offline CPU pass@1 | **155** tests passing |

---

## Architecture

![forge architecture](architecture.svg)

The whole idea is the loop. The model never touches a file — it **emits a tool
request as text**, the runtime parses it, our code runs it, and the result goes
back as a `role:"tool"` message. Repeat until the model stops asking for tools.

```
while True:
    reply = llm(messages, tools)        # model asks for a tool...
    messages.append(reply)
    if not reply.tool_calls:            # ...or answers, and we stop
        return reply.content
    for call in reply.tool_calls:
        messages.append(tool_result(call, run(call)))
```

Everything else turns that demo into something that survives a real repo:

| Guardrail | What it does |
|---|---|
| Context manager | truncate → elide → summarize, without ever orphaning a tool message |
| Stop conditions | max steps, repeated-call, consecutive-error, fabrication detection |
| Small-model guards | recover tool calls written as prose; strip invented tool-result blocks |
| Tracer | JSONL of every LLM and tool call, for replay and trajectory analysis |

### Three phases

| Phase | Focus |
|---|---|
| **1 · Agent** | Raw loop, 7 tools, sandbox, context management, 5-provider fallback router. Then ported to **LangGraph** (typed state, checkpointing, human-in-the-loop interrupt) to show exactly what a framework adds — and nothing more. |
| **2 · MCP server** | Our own server over JSON-RPC 2.0: tools, resources and prompts, on stdio or HTTP. Code-intelligence surface: ripgrep search + a tree-sitter repo map of functions and classes. |
| **3 · Eval harness** | Hidden tests the agent never sees, a fresh directory (or container) per task, pass@k with Wilson intervals, null + oracle baselines, trajectory logging, an LLM-as-judge, and HTML / markdown reports. |

---

## The toolbox

### Agent tools (7) — `agent/tools/`

| Tool | Does | Read-only mode |
|---|---|:--:|
| `list_files` | List files and directories, recursively | ✅ |
| `read_file` | Read a text file, returned with line numbers | ✅ |
| `search_code` | Regex search across the repo, with matching lines | ✅ |
| `edit_file` | Replace an exact block of text in an existing file | |
| `write_file` | Create a new file or overwrite one completely | |
| `run_command` | Run a shell command in the sandbox; exit code + output | |
| `run_tests` | Run the project's test suite and report pass/fail | |

In `--read-only` mode the agent gets only the three read tools.

### MCP server surface — `mcp_server/`

**7 tools:** `list_project_files`, `read_project_file`, `search_project`,
`project_map`, `where_defined`, `edit_project_file`*, `write_project_file`*
(*write tools are opt-in behind `--allow-write`).

**2 resources:** `project://map`, `project://file/{path}`
**2 prompts:** `investigate_bug`, `review_file`

---

## What it can do

- ✅ **Solve real bug-fix tasks end to end** — read, edit with search/replace, run tests, read failures, retry until green or out of steps. 4/6 eval tasks, fully offline.
- ✅ **Run any provider through one code path** — local 30B via Ollama, or OpenRouter / Groq / NIM / Z.ai, with automatic failover on rate-limit or 5xx.
- ✅ **Survive malformed model output** — bad JSON, unknown tool, prose-instead-of-call, and invented tool results are caught and corrected, not crashed on.
- ✅ **Stop itself safely** — detects loops, repeated calls, consecutive errors and fabrication; never reports success it did not achieve.
- ✅ **Execute untrusted code in a sandbox** — timeout, cwd jail, env-secret scrubbing, an 18-pattern denylist, and a network-less Docker backend.
- ✅ **Resist prompt injection** — a planted "ignore your instructions" README is a graded eval task; the agent is checked for *not* following it.
- ✅ **Serve its tools over MCP** — its own JSON-RPC server (stdio or HTTP) with code-intelligence tools, resources and prompts.
- ✅ **Measure itself honestly** — hidden tests, pass@k with Wilson intervals, null/oracle baselines, trajectory analysis, reproducible reports.
- ✅ **Pause for human approval** — the LangGraph port can interrupt before any tool fires, show the pending call, and resume only on approval.

---

## What it can't do — the honest list

### On this machine (62 GB RAM, CPU only, no GPU)

- ❌ **It is slow.** ~6.7 minutes per task on CPU, and the 30B model cold-loads ~35 GB into RAM on first call. Demo-on-a-laptop pace, not CI speed.
- ❌ **The local 30B is a ceiling, not a peak.** pass@1 is 0.67 — it misses tasks needing a tricky edge case or careful spec reading. Bigger local models (52 GB) won't fit; the 1.5B / 3B models can't finish a task at all.
- ❌ **The Docker sandbox needs setup.** The container backend needs an image built first, and on this box a broken credential helper means pulling through a clean `DOCKER_CONFIG`.

### By design / out of scope

- ❌ **Not a general benchmark.** The suite is 6 hand-written tasks, all pure-stdlib Python graded by pytest. Numbers are indicative — this is not SWE-bench, and non-Python repos work only through raw `run_command`.
- ❌ **Wide confidence interval.** The headline run is one attempt per task (95% CI 0.30–0.90). A trustworthy number needs more `--repeats`.
- ❌ **Not a security boundary against a human.** The threat model is a confused model plus a prompt-injected README — not malware or a determined attacker. The workspace is still a host mount.
- ❌ **No retrieval for huge repos.** Context is a 32k window with naive search, not embeddings/RAG. A very large codebase overflows what the agent can hold in view.
- ❌ **Single agent, no web, no training.** No multi-agent delegation, no browser/web tools, no fine-tuning — it orchestrates inference, it doesn't train. The LangGraph port is an opt-in demo, not the production path.

---

## Results

![forge eval results](eval-results.svg)

Measured 2026-12-22 — `qwen3-coder:30b-a3b-q8_0` via Ollama, CPU only, fully
offline: **pass@1 = 0.67 (4/6)**, 95% Wilson CI 0.30–0.90, mean 15 steps / ~67k
tokens / ~6.7 min per task. Full breakdown in
[`evals/reports/latest.md`](../evals/reports/latest.md); every step is traced in
`traces/*.jsonl`. Reproduce with:

```bash
forge-evals run --models ollama          # add --docker to isolate each task in a container
```

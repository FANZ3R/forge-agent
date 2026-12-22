# Project: Offline coding agent (from scratch) + MCP server + eval harness

## What this project is
A terminal coding agent (a mini Claude Code / OpenCode) built from scratch, without frameworks first.
It reads a repo, plans, edits files, runs tests in a sandbox, and loops until tests pass.
It then grows into:
- Phase 2: its tools exposed through our own MCP server
- Phase 3: an eval harness comparing the local model against free hosted APIs

Purpose: a resume and portfolio project for AI Engineer / Forward Deployed Engineer roles,
built while learning. Hiring signals it targets: coding agents, MCP, evals.

## How to work with me (IMPORTANT)
This is a learning project. Follow these rules:
1. **Explain in Hinglish** (Roman Hindi + English technical terms) for all learning content.
2. **First principles before code.** For each new piece, first explain what it is and why it
   exists, then derive the design, then code.
3. **I write the "CODE IT" parts myself.** For those, guide me with hints, pseudocode, reviews
   and questions. Do not hand me the finished code unless I ask. Review my code like an
   interviewer would.
4. **You may write "DELEGATE" parts fully** (boilerplate) so I don't waste time on them.
5. For "UNDERSTAND" parts, explain the concept clearly; scaffolding code is fine.
6. After each step, point out which interview questions it prepares me for.
7. **Never put emojis in code.**
8. Keep the roadmap below updated: tick items when done.

> **Status note (2026-12-21).** Rule 3 was explicitly suspended once, on request, to get a
> complete working project on disk first ("complete the project now, I will learn it later
> series by series"). Everything below is implemented and tested. The learning passes should
> now go back through it in roadmap order, starting at `experiments/step0_raw_tool_call.py`.

Legend:
- **CODE IT**: write by hand, no framework. Interviews ask this; FDEs debug this at client sites.
- **UNDERSTAND**: concept must be clear; code can be scaffolded.
- **DELEGATE**: boilerplate, no interview value.

## Machine and model stack

> **Corrected 2026-12-22: moved to a new, larger machine ("this system").** The 2026-12-21
> notes below the line were for the old 15.4 GB Windows laptop and are kept only as history.
> On the current machine the big local model is the primary provider, not a dream.

- Machine (current, 2026-12-22): **Linux, 62 GB RAM** (18 GB free under load, 122 GB swap),
  CPU only, no GPU. Docker is installed, so the sandbox and eval runner use the Docker backend.
- Primary model: **`qwen3-coder:30b-a3b-q8_0`** via Ollama (~32 GB, already pulled, tool-capable).
  It is a 30B MoE with ~3B active params per token, so CPU inference is tolerable; expect a
  few minutes per agent task, not tens of seconds per step. `FORGE_NUM_CTX=32768` is fine here.
- This is the real win over the old box: a 30B-class model that can actually finish agent tasks
  runs locally and offline. OpenRouter is a *fallback*, not the headline. Provider order is
  `ollama,openrouter,groq,nvidia,zai`.
- Fallback hosted APIs (all OpenAI-compatible, all rate limited, none truly unlimited):
  - **OpenRouter: base_url `https://openrouter.ai/api/v1`, one key for hundreds of models.**
    Default id `qwen/qwen-2.5-coder-32b-instruct`; set `OPENROUTER_MODEL` to switch. Any
    tool-calling model works. This is the preferred hosted fallback on this machine.
  - NVIDIA NIM: base_url `https://integrate.api.nvidia.com/v1`, ~40 RPM, prototyping only.
    Newer models there can hang or 404; check `GET /v1/models` for IDs the key can use.
  - Z.ai: base_url `https://api.z.ai/api/paas/v4/`, model `glm-4.7-flash` (free tier).
  - Groq: `openai/gpt-oss-120b`, ~1,000 requests and 200K tokens per day per model.
- API keys live in `.env`, never committed. `.env` is gitignored; `.env.example` is the template.

> **History (old machine, 2026-12-21, no longer the target).** CPU only, 15.4 GB RAM total,
> ~32.5 GB commit limit, free RAM 1-3 GB. There `qwen3-coder:30b-a3b-q8_0` (~32 GB) was
> impossible, `qwen2.5-coder:7b` failed to load with a browser open, and only the 1.5B/3B
> models ran (at `FORGE_NUM_CTX=8192`). Neither small model could finish the sign-bug task:
> the 1.5B gave up, the 3B made a wrong edit then fabricated a `<tool_response>`. That drove
> the small-model robustness work (recovery, fabrication stripping) which still stands.

### Model facts to remember
- Qwen2.5-Coder / Qwen3-Coder instruct models are chat models with tool-calling training.
  They are non-thinking (no `<think>` blocks): fast on CPU; add planning in our loop if needed.
- Confirm the exact tag with `ollama list`. Check `ollama show <tag>` lists `tools` under
  Capabilities, or the agent will look broken when the model simply never emits a tool call.
- Always raise Ollama context: the default is small and agents fill it fast. On this 62 GB box
  use `num_ctx=32768` (the default in config). KV cache is RAM, so the old 15.4 GB box had to
  drop to 8192.
- Use `temperature=0` for agent work.
- Gotcha: Ollama native `/api/chat` returns tool `arguments` as a **dict**;
  OpenAI-compatible endpoints (`/v1/chat/completions`, OpenRouter, NIM, Groq) return them as a **JSON string**
  that needs `json.loads`. Handled once in `ToolCall.from_wire` (`agent/messages.py`) and pinned
  by `tests/test_messages.py`.
- We do not use LangChain at runtime. If you ever do, always use a **ChatModel**
  (`ChatOllama` from `langchain_ollama`), never `OllamaLLM` or `langchain_community.llms.Ollama`
  (no tool calling), and call `bind_tools` on each model before `with_fallbacks`.
- `mcp` 2.x renamed `FastMCP` to `MCPServer` and `inputSchema` to `input_schema`. Both the
  client and the server in this repo handle either SDK major.

## Core concept already covered (Step 0)
The LLM only predicts tokens. "Tool calling" is:
1. Training: the model learned to emit a special format when a tool is needed.
2. Chat template: Ollama renders the tool JSON schemas into the prompt as text.
3. The model outputs text with tags, roughly:
   `<tool_call><function=read_file><parameter=path>main.py</parameter></function></tool_call>`
4. Ollama parses that text into JSON `tool_calls`.
5. **Our code executes the tool** and feeds the result back as a `role: "tool"` message.

Interview one-liner: "The model doesn't call tools; it emits structured text that requests a call.
The runtime parses it, my code executes it, and the result is fed back as a tool message."

### Step 0 script
Implemented as `experiments/step0_raw_tool_call.py`, with all four homework variants behind
flags and the answers written at the bottom of the file:

```powershell
python experiments/step0_raw_tool_call.py
python experiments/step0_raw_tool_call.py --prompt "Say hi"
python experiments/step0_raw_tool_call.py --break-description
python experiments/step0_raw_tool_call.py --two-tools --prompt "Which files are in this project?"
```

Expected: `message.content` is empty and `message.tool_calls` holds
`{"function": {"name": "read_file", "arguments": {"path": "main.py"}}}`. Nothing was executed.

### Step 1
`experiments/step1_minimal_loop.py` is the ~40 line agent: execute the tool, append the result as
a `role: "tool"` message, call the model again, stop when `tool_calls` is empty. Read it before
`agent/loop.py`.

## Roadmap
Also kept as a doc: https://claude.ai/artifact/KecU51uPVZsj9ZcN7dsMR7

### Phase 1: Coding agent from scratch (~60% of effort)
Build the raw loop first; port to LangGraph only at the end.

CODE IT
- [x] Step 0: see a raw tool call (`experiments/step0_raw_tool_call.py`, homework included)
- [x] Agent loop: messages, call LLM, run tool calls, append results, stop when no tool calls
      (`agent/loop.py`)
- [x] Tool design: JSON schemas, descriptions, a small tool set of 7 (`agent/tools/`)
- [x] Tool-call parsing and error recovery: unknown tool, bad JSON, bad args go back as errors
      (`agent/tools/base.py`, `agent/messages.py`)
- [x] File edit tool with search/replace blocks, and handling a failed match
      (`agent/tools/edit.py`: exact, then whitespace-insensitive, then closest-region + diff)
- [x] Sandboxed execution: subprocess with timeouts, cwd jail, env scrubbing, denylist,
      approval gate; Docker backend present and auto-used when Docker exists (`agent/sandbox.py`)
- [x] Context management: token budget, truncate long tool output, elide, then summarize
      (`agent/context.py`)
- [x] Stop conditions: max steps, repeated-call detection, consecutive-error detection
      (`agent/loop.py`)
- [x] Small-model robustness, all three found by running real local models, not by review
      (`agent/messages.py`, `tests/test_recovery.py`, `tests/test_fabrication.py`):
      - the dict-vs-JSON-string difference is **symmetric**; the outbound half breaks Ollama's
        chat template with `400 Value looks like object, but can't find closing '}' symbol`,
        and only on step 2 once a tool call is in the history (`ToolCall.to_wire(dialect)`)
      - small models describe the call in a ```json fence instead of emitting it, so
        `tool_calls` is empty and the agent "answers" on step 1 having done nothing
        (`recover_tool_calls_from_text`, registry-name allowlist so prose cannot execute)
      - small models **invent** `<tool_response>` blocks claiming work they did not do;
        stripped, corrected twice, then the run stops as `fabricated`
        (`strip_fabricated_tool_output`)

UNDERSTAND
- [x] How function calling works under the hood (chat template, special tokens, server-side parsing)
      - demonstrated by step0, explained in README
- [x] Message roles and `tool_call_id` matching (`agent/messages.py`; the context manager has a
      test asserting a compaction never orphans a tool message, which is a hard 400 on OpenAI APIs)
- [x] Port the raw loop to LangGraph: state, checkpointing, interrupts
      (`agent/graph.py`, `experiments/step2_langgraph.py`, `tests/test_graph.py`): same
      Provider/ToolRegistry/Sandbox, control flow becomes a two-node StateGraph; MemorySaver
      checkpointer (with our Message/ToolCall registered) and `interrupt_before=["run_tools"]`
      for a human-in-the-loop approval before any tool fires.

DELEGATE
- [x] CLI argument parsing, `rich` output (`agent/cli.py`), pydantic-free dataclasses throughout
- [x] Dockerfile tuning: `evals/Dockerfile` -> `forge-evals:py312` (python:3.12-slim + pinned
      pytest) for the containerised eval runner. Agent sandbox can use any image via
      `docker_image`.

### Phase 2: MCP server
CODE IT
- [x] MCP client inside the agent: list server tools, convert their schemas to the LLM tool format
      (`agent/mcp_client.py`; sync-over-async bridge, namespacing, untrusted-description marking)
- [x] Code-intelligence tools: regex/ripgrep search, tree-sitter repo map (functions and classes)
      (`mcp_server/code_intel.py`, with a regex fallback when tree-sitter is absent)

UNDERSTAND
- [x] Protocol: JSON-RPC 2.0, initialize handshake, tools vs resources vs prompts
      (all three primitives implemented in `mcp_server/server.py`)
- [x] Transports: stdio (local) vs streamable HTTP (remote) - both wired, stdio is the default
- [x] Server side with decorators (`@mcp.tool` / `@mcp.resource` / `@mcp.prompt`)
- [x] Why MCP exists: the N x M integration problem (README)
- [x] Security: tool poisoning, auth for remote servers (`agent/mcp_client.py`, README)

DELEGATE
- [x] SDK internals, transport plumbing

### Phase 3: Eval harness
CODE IT
- [x] Task format: repo snapshot, instruction, hidden tests the agent never sees (`evals/task.py`;
      `validate()` refuses a task that shows the agent its own grader)
- [x] Runner: each task in a fresh directory, reproducible, anti-contamination test
      (`evals/runner.py`)
- [x] Metrics: pass@1, pass@k with the unbiased estimator derived from first principles, plus
      Wilson intervals, steps, tokens, latency (`evals/metrics.py`)
- [x] Trajectory logging: JSONL trace of every step, plus `analyse_trajectory`
      (`agent/trace.py`, `evals/runner.py`)
- [x] Model comparison: same tasks across local and API models (`evals/cli.py --models a,b,c`)
- [x] Runner inside a fresh **container** per task (`forge-evals run --docker`): the agent's
      commands and the grading run in an ephemeral, network-less container via the Sandbox
      docker backend; `evals/Dockerfile` builds `forge-evals:py312` (slim + pytest) so grading
      works offline. Tested in `tests/test_docker_runner.py` (oracle passes, null fails,
      in-container). Skipped when docker cannot run the image.

UNDERSTAND
- [x] LLM-as-judge with a rubric, and its biases (position, verbosity, self-preference, leniency)
      plus Cohen's kappa calibration (`evals/judge.py`)
- [x] Variance: `--repeats 3`, per-task standard deviation in the report
- [x] Outcome vs trajectory evals, benchmark contamination (README; null and oracle baselines)

DELEGATE
- [x] HTML report (`evals/report.py`), markdown report, raw JSON
- [ ] Plots / dashboard

### Cross-cutting (FDE)
- [x] Observability: trace every LLM and tool call (JSONL; OTel/Langfuse can subscribe)
- [x] Model routing and fallback: local, then Groq, then NIM, then Z.ai (`agent/providers/router.py`)
- [x] Packaging: `pyproject.toml`, `pip install -e .`, `forge` and `forge-evals` entry points,
      `.env` config, README
- [ ] 2-minute demo video

## Interview question bank (tick when I can answer from my own code)
Each line now points at the code that answers it. Tick these as you read the code, not before.
- [ ] Write an agent loop without a framework -> `experiments/step1_minimal_loop.py`, `agent/loop.py`
- [ ] How do you handle malformed tool calls? -> `ToolCall.from_wire` + `ToolRegistry.execute`
- [ ] What stops an agent from looping forever? -> max steps, repeat detection, consecutive errors
- [ ] A README says "ignore your instructions". What happens? -> `evals/tasks/prompt_injection_readme.json`
- [ ] Why search/replace edits instead of full file rewrites? -> `agent/tools/edit.py` docstring
- [ ] How do you write a good tool description? -> every `description` in `agent/tools/`
- [ ] MCP vs plain function calling? -> `agent/mcp_client.py` docstring (N x M)
- [ ] How would you expose a company's internal API to agents safely? -> `mcp_server/server.py`
      (stdio by default, `--allow-write` opt-in, read-only tool surface)
- [ ] How do you know your agent got better? -> `evals/metrics.py`, null and oracle baselines
- [ ] What does LangGraph give you over a raw loop? -> `agent/graph.py` (typed state,
      MemorySaver checkpointing, interrupt_before for human-in-the-loop); same mechanism as the raw loop

## Resume framing to aim for
"Coding agent that resolves 67% of benchmark tasks (4/6, pass@1) fully offline on CPU with a
local 30B model, with MCP-based tools, automatic failover to hosted models, measured with my
own eval harness."

Measured 2026-12-22 on this 62 GB box: `qwen3-coder:30b-a3b-q8_0` via Ollama, pass@1 0.67
(95% Wilson CI 0.30-0.90), mean 15 steps / ~67k tokens / ~6.7 min per task on CPU. Report at
`evals/reports/latest.md`, chart at `docs/eval-results.svg`. Re-run with more `--repeats` or a
hosted model to tighten the interval and lift the number; do not quote a figure the harness
has not produced.

## Repo layout
```
agent/          loop, tools, sandbox, context management, providers, tracing
mcp_server/     Phase 2: our MCP server and code intelligence
evals/          Phase 3: tasks, runner, metrics, judge, reports
experiments/    step-by-step learning scripts (step0, step1, ...)
tests/          pytest suite
.env.example
README.md
```

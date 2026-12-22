# forge — Learning Guide (Hinglish)

> Ye file project ko **basics se, step by step** samajhne ke liye hai: kya hai,
> kaise banaya, kya use kiya, kya banaya, aur **har cheez kyun zaroori thi.**
> Roman Hindi + English technical terms. Padhne ka order yahi rakha gaya hai
> jaise humne banaya tha.

## Table of contents
1. [Project kya hai](#1-project-kya-hai)
2. [Kyun banaya (purpose)](#2-kyun-banaya-purpose)
3. [Core concept: "tool calling" asal mein kya hai](#3-core-concept-tool-calling-asal-mein-kya-hai)
4. [Step 0: raw tool call dekhna](#4-step-0-raw-tool-call-dekhna)
5. [Step 1: 40-line minimal loop](#5-step-1-40-line-minimal-loop)
6. [Asli loop: demo se real tak](#6-asli-loop-demo-se-real-tak)
7. [Tools (7)](#7-tools-7)
8. [Sandbox: untrusted code safely chalana](#8-sandbox-untrusted-code-safely-chalana)
9. [Context management](#9-context-management)
10. [Stop conditions](#10-stop-conditions)
11. [Small-model robustness (3 asli bugs)](#11-small-model-robustness-3-asli-bugs)
12. [Providers aur fallback router](#12-providers-aur-fallback-router)
13. [Step 2: LangGraph port](#13-step-2-langgraph-port)
14. [Phase 2: MCP server](#14-phase-2-mcp-server)
15. [Phase 3: Eval harness](#15-phase-3-eval-harness)
16. [Is machine ki kahani (62 GB)](#16-is-machine-ki-kahani-62-gb)
17. [Tech stack: kya kya use kiya](#17-tech-stack-kya-kya-use-kiya)
18. [File map: kahan kya hai](#18-file-map-kahan-kya-hai)
19. [Chalana aur test karna](#19-chalana-aur-test-karna)
20. [Ek-line summaries (interview ke liye)](#20-ek-line-summaries-interview-ke-liye)

---

## 1. Project kya hai

**forge** ek terminal coding agent hai — ek chhota Claude Code / Cursor jaisa tool
— jo **bina kisi framework ke, scratch se** bana hai. Tum isko ek repo pe point
karte ho aur ek task dete ho; ye khud repo padhta hai, plan banata hai, files
edit karta hai, tests **sandbox** mein chalata hai, aur **jab tak tests pass na ho**
(ya steps khatam na ho) loop chalata rehta hai.

Teen parts (phases) hain:
- **Phase 1 — Agent:** raw loop + tools + sandbox + context + provider fallback.
- **Phase 2 — MCP server:** humara apna MCP server jo tools expose karta hai.
- **Phase 3 — Eval harness:** measure karne ke liye ki agent kitna sahi kaam karta hai.

## 2. Kyun banaya (purpose)

Ye ek **resume / portfolio project** hai, AI Engineer / Forward Deployed Engineer
roles ke liye, **seekhte hue banaya gaya.** Ye teen hiring signals target karta hai:
**coding agents, MCP, aur evals** — aaj inteview mein yahi poocha jaata hai.

Framework (LangChain/LangGraph) pehle se use karna aasaan tha, par tab ye **samajh
nahi aata** ki andar hota kya hai. Interview mein aur client site pe (FDE role) yahi
knowledge chahiye — "loop kaise likhoge", "malformed tool call kaise handle karoge",
"agent infinite loop mein kyun nahi fasta". Isliye **pehle sab haath se likha**,
framework (LangGraph) sirf **ant mein** add kiya — taaki pata chale framework kya
extra deta hai.

## 3. Core concept: "tool calling" asal mein kya hai

Ye poore project ka **dimaag** hai.

LLM asal mein sirf **next token predict** karta hai — bas. "Model ne file padhi" ye
technically galat hai. Hota ye hai:

1. **Training:** model ko sikhaya gaya ki jab tool chahiye, ek **special text format** emit karo.
2. **Chat template:** Ollama/API tool ke JSON schemas ko prompt mein **text** ki tarah daal deta hai.
3. **Generation:** model text output karta hai, jaise
   `<tool_call>{"name":"read_file","arguments":{"path":"main.py"}}</tool_call>`
4. **Parsing:** runtime us text ko parse karke JSON `tool_calls` bana deta hai.
5. **Execution:** **humara code tool ko run karta hai**, aur result wapas ek
   `role:"tool"` message ki tarah model ko feed karta hai.

> **Yaad rakho:** model tool ko call nahi karta. Wo ek structured text emit karta hai
> jo call *request* karta hai. Runtime parse karta hai, humara code execute karta hai,
> result wapas tool message ban ke jaata hai. Yahi poora mechanism hai.

## 4. Step 0: raw tool call dekhna

**File:** `experiments/step0_raw_tool_call.py`
**Kyun:** sabse pehle **apni aankhon se** dekhna tha ki tool call hota kaisa hai —
bina kisi abstraction ke. Ye script ek LLM ko ek tool schema ke saath prompt bhejti
hai, aur dikhati hai ki `message.tool_calls` mein kya aata hai (aur `content` khaali
hota hai). **Kuch execute nahi hota** — sirf mechanism dikhta hai.

Seekha: bada tool-capable model proper `tool_calls` emit karta hai; chhota model
kabhi-kabhi usko **plain text** mein likh deta hai — yahi aage ek bug banta hai (point 11).

## 5. Step 1: 40-line minimal loop

**File:** `experiments/step1_minimal_loop.py`
**Kyun:** poora agent, ~40 lines mein, bina kisi framework ke. Ye dikhata hai ki
"agent" koi jaadu nahi — bas ek `while` loop hai:

```
while True:
    reply = llm(messages, tools)        # model tool maangta hai...
    messages.append(reply)
    if not reply.tool_calls:            # ...ya answer deta hai -> ruk jao
        return reply.content
    for call in reply.tool_calls:
        messages.append(tool_result(call, run(call)))   # humara code chalata hai
```

Ismein **koi error handling nahi** — galat tool name, broken JSON, missing file,
infinite loop — kuch handle nahi hota. **Yahi gap** step1 aur asli loop
(`agent/loop.py`) ke beech ki poori engineering hai.

## 6. Asli loop: demo se real tak

**File:** `agent/loop.py`
Yahi project ka core hai. Same idea jaise step1, par ab ye **real repo pe tikta** hai:
- malformed tool calls ko **error message** banake wapas bhejta hai (crash nahi)
- unknown tool pe real tools ki list deta hai
- same call baar-baar ho toh detect karke rokta hai
- progress ruk jaaye toh jaan-boojh ke stop karta hai
- har request se pehle context compact karta hai
- har step trace karta hai

**Kyun zaroori:** ek LLM galtiyan karta hai. Agar har galti pe agent crash kare, toh
wo kabhi kaam nahi karega. Asli engineering = galtiyon ko **recoverable feedback**
banana.

## 7. Tools (7)

**Folder:** `agent/tools/`
Agent ke paas 7 tools hain. Har tool = ek **naam + JSON schema + python function**.

| Tool | Kaam | read-only |
|---|---|:--:|
| `list_files` | files/dirs recursively list karo | ✅ |
| `read_file` | file padho (line numbers ke saath) | ✅ |
| `search_code` | regex se repo mein search | ✅ |
| `edit_file` | exact text block replace karo | |
| `write_file` | nayi file banao / overwrite | |
| `run_command` | sandbox mein shell command | |
| `run_tests` | test suite chalao, pass/fail batao | |

`--read-only` mode mein sirf teen read tools milte hain (safe exploration).

**Kyun `edit_file` (search/replace) na ki poori file rewrite:** poori file dobara
likhwana mehenga (zyada tokens) aur risky hai (model baaki file bigaad sakta hai).
Ek chhota exact block replace karna precise aur sasta hai. (`agent/tools/edit.py`:
pehle exact match, phir whitespace-insensitive, phir closest-region + diff.)

**Kyun achhi descriptions:** model tool ko **sirf uske description se** samajhta hai.
Ganda description = galat ya missing tool calls. Isliye har `description` dhyan se likha.

## 8. Sandbox: untrusted code safely chalana

**File:** `agent/sandbox.py`
Agent ko tests chalane padte hain = **model ka likha arbitrary code chalana**. Threat
model: determined hacker nahi, balki **confused model + prompt-injected README**.

Defenses (har command se pehle):
- **cwd jail** — command workspace ke andar, upar nahi ja sakti
- **hard timeout** — atka hua process maar do
- **env scrubbing** — API keys child env se hata do (koi test `os.environ` print karke leak na kare)
- **denylist (18 patterns)** — `rm -rf /`, `mkfs`, fork bomb, `curl|sh`, `git push --force`, `sudo`... kabhi nahi
- **allowlist (52 commands)** — `pytest`, `python`, `ls`... bina pooche; baaki approval gate se
- **output truncation** — 50 MB output context nahi phodega
- **Docker backend** — jab Docker ho: `--network none`, memory/pid capped, alag container (sabse strong)

**Kyun zaroori:** warna ek galat command tumhari real machine todd sakti ya secrets leak kar sakti.

## 9. Context management

**File:** `agent/context.py`
LLM ka context window limited hai (yahan `num_ctx=32768`). Agent har step pe messages
badhata jaata hai — jaldi window bhar jaata hai. Context manager har request se pehle
transcript ko budget mein **fit** karta hai: lambi tool output **truncate**, phir
purane cheezein **elide**, phir **summarize**.

**Ek critical detail:** compaction kabhi bhi ek `tool` message ko uske assistant
`tool_call` se alag (orphan) nahi karta — warna OpenAI APIs **hard 400** deti hain.
Iska ek test bhi hai.

**Kyun zaroori:** bina iske lambe tasks pe agent "context overflow" se mar jaata.

## 10. Stop conditions

**File:** `agent/loop.py`
Agent ko **kabhi infinite loop** mein nahi fasna chahiye. Teen brakes:
- **max steps** — ek limit (default 40)
- **repeated-call detection** — same exact call baar-baar → warn, phir abort
- **consecutive-error detection** — lagataar errors → "stuck" declare karke ruk jao

Plus **fabrication stop** (point 11).

**Kyun zaroori:** ek stuck agent bina iske hamesha ke liye tokens/time jalata rahega.

## 11. Small-model robustness (3 asli bugs)

Ye teeno bugs **asli chhote models chala ke** mile (review se nahi) — isliye khaas hain:

1. **dict vs JSON-string (symmetric):** Ollama native `/api/chat` tool `arguments`
   ko **dict** deta hai; OpenAI-compatible endpoints **JSON string**. Outbound half
   bhi tutata hai (Ollama chat template 400 deta). Ek jagah handle:
   `ToolCall.from_wire` / `to_wire` (`agent/messages.py`).
2. **prose instead of tool_call:** chhota model call ko ```json fence mein likh deta,
   `tool_calls` khaali reh jaata, aur agent step 1 pe hi "answer" de deta bina kuch
   kiye. Fix: `recover_tool_calls_from_text` (registry-name allowlist ke saath, taaki
   koi random prose execute na ho).
3. **fabricated tool results:** chhota model khud `<tool_response>` blocks bana leta
   jaise usne kaam kiya ho (jabki nahi kiya). Fix: `strip_fabricated_tool_output` —
   strip karo, do baar correct karo, phir run ko `fabricated` keh ke roko.

**Kyun zaroori:** chhote/local models ke bina in guards ke agent "jhooth" bol dega ki
kaam ho gaya. Ye honesty hi project ka strong point hai.

## 12. Providers aur fallback router

**Files:** `agent/providers/`, `agent/config.py`
Agent **provider-agnostic** hai — wahi code kisi bhi LLM se baat kar leta hai.

- `ollama.py` — local, native `/api/chat` (dict arguments)
- `openai_compat.py` — ek hi class **saare OpenAI-compatible endpoints** ke liye:
  **OpenRouter, Groq, NVIDIA NIM, Z.ai** (Bearer token + `/chat/completions`)
- `router.py` — providers ko **order** mein try karta hai; retryable failure
  (network/429/5xx/missing key) pe agle pe jaata hai, fatal (humara payload galat) pe
  turant rukta hai. Har step record karta hai ki kaun sa provider chala.

Order: `ollama,openrouter,groq,nvidia,zai`. Matlab pehle **local offline**, phir
hosted fallback.

**OpenRouter kaise add hua:** sirf `config.py` ke catalogue mein **ek entry** — kyunki
wo bhi OpenAI-compatible hai, loop mein **zero** change aaya. Yahi achhe abstraction
ka proof hai.

**Kyun zaroori:** local model slow/kamzor ho toh hosted pe failover; ek hi code path
se kai models compare bhi kar sakte ho (eval mein kaam aata hai).

## 13. Step 2: LangGraph port

**Files:** `agent/graph.py`, `experiments/step2_langgraph.py`, `tests/test_graph.py`
Phase 1 ka **aakhri** item. Wahi agent, ab ek **LangGraph graph** ki tarah. Lesson
addition nahi, **subtraction** hai — framework koi naya idea nahi deta, sirf teen
mechanical cheezein:
- **typed state** (AgentState) — local variables ki jagah
- **checkpointing** (MemorySaver) — run save hota hai per thread_id, pause/resume ho sakta
- **interrupt** — `interrupt_before=["run_tools"]` se tool chalne se **pehle** graph
  ruk jaata hai → human approval (human-in-the-loop)

Same Provider / ToolRegistry / Sandbox reuse hote hain — sirf control flow graph ban
jaata hai (do nodes: `call_model` → `run_tools` → wapas).

**Kyun zaroori:** interview mein "LangGraph raw loop se kya extra deta hai?" ka jawab
ab apne code se de sakte ho. Aur ye saaf dikhta hai ki mechanism wahi hai.

## 14. Phase 2: MCP server

**Files:** `mcp_server/`, `agent/mcp_client.py`
**MCP (Model Context Protocol)** ek standard hai jisse tools/data ko LLMs se jodte hain.

**Kyun MCP exist karta hai — N × M problem:** maan lo N agents hain aur M tools/data
sources. Bina standard ke har agent ko har tool ke liye alag integration likhna padta
= N × M kaam. MCP ek **common protocol** deta hai (JSON-RPC 2.0) → har tool ek baar
MCP server banata hai, har agent ek baar MCP client → **N + M**.

Humne banaya:
- **Server** (`mcp_server/server.py`): **7 tools, 2 resources, 2 prompts**, stdio +
  HTTP transport. Tools: `list_project_files`, `read_project_file`, `search_project`,
  `project_map`, `where_defined`, aur opt-in (`--allow-write`) `edit/write`.
- **Code intelligence** (`mcp_server/code_intel.py`): ripgrep search + **tree-sitter**
  repo map (functions/classes), tree-sitter na ho toh regex fallback.
- **Client** (`agent/mcp_client.py`): server ke tools list karke unke schemas ko
  LLM tool format mein badalta hai; untrusted descriptions mark karta hai (**tool
  poisoning** se bachne ke liye).

**Kyun zaroori:** ek company apne internal API ko agents ke saamne **safely** kaise
khole? Jawab: MCP server, read-only by default, write opt-in. Ye FDE interview ka
classic sawaal hai.

## 15. Phase 3: Eval harness

**Files:** `evals/`
Sawaal: **"tumhe kaise pata agent behtar hua?"** Bina measurement ke sab guesswork hai.

- **Task format** (`task.py`): har task ek repo snapshot + instruction + **hidden
  tests** rakhta hai jo agent **kabhi nahi dekhta** (warna wo test hi edit kar deta).
  `validate()` aisa task reject karta hai jo apne grader ko agent ko dikha de.
- **Runner** (`runner.py`): har task **fresh directory** (ya `--docker` se fresh
  **container**) mein; agent chalta hai, phir hidden tests likhe jaate hain, phir
  grade. Fresh env isliye kyunki shared env mein attempt 2, attempt 1 ki edits se
  shuru ho jaata aur numbers jhoothe ho jaate.
- **Metrics** (`metrics.py`): **pass@k** (unbiased estimator, first principles se),
  **Wilson confidence intervals**, steps, tokens, latency.
- **Baselines** (`scripted.py`): **null** (kuch nahi karta, 0 aana chahiye) aur
  **oracle** (sahi patch lagata hai, 1.0 aana chahiye) — ye batate hain ki eval **khud**
  toota toh nahi. Broken eval, no eval se bura hai.
- **Judge** (`judge.py`): LLM-as-judge rubric ke saath, aur uske biases (position,
  verbosity, self-preference) + Cohen's kappa calibration.
- **Reports** (`report.py`): markdown + HTML + JSON.
- **Containerized runner**: `forge-evals run --docker` + `evals/Dockerfile`
  (`forge-evals:py312` = slim + pytest) — network-less isolation per task.

**Kyun zaroori:** resume pe "67% resolve karta hai" bolne ke liye ek **honest number**
chahiye — guess nahi. Aur contamination/baselines samajhna khud ek skill hai.

## 16. Is machine ki kahani (62 GB)

Pehle wali machine 15.4 GB Windows thi — wahan bada model chal hi nahi sakta tha, aur
chhote models task finish nahi kar paate the.

**Ye machine 62 GB Linux hai.** Isliye:
- **Primary model local:** `qwen3-coder:30b-a3b-q8_0` (Ollama) — OpenRouter sirf
  fallback (key blank, default offline).
- Humne OpenRouter ko first-class provider banaya, config/`.env` is machine ke liye
  set kiya, aur **live** dekha ki 30B model sign-bug ko **7 steps** mein solve karta hai.
- **Measured result:** pass@1 **0.67 (4/6)**, 95% CI 0.30–0.90, mean 15 steps / ~67k
  tokens / ~6.7 min per task — **fully offline, CPU pe.**

## 17. Tech stack: kya kya use kiya

| Cheez | Kyun |
|---|---|
| **Python 3.13** | project language |
| **requests** | LLM HTTP calls (koi bhaari SDK nahi) |
| **Ollama** | local model serve karne ke liye |
| **qwen3-coder:30b-a3b-q8_0** | primary local model (MoE, ~3B active, tool-capable) |
| **OpenRouter / Groq / NIM / Z.ai** | hosted fallbacks (OpenAI-compatible) |
| **mcp SDK** | Phase 2 MCP server/client |
| **tree-sitter** | repo map (functions/classes), regex fallback |
| **langgraph** | Step 2 port (state/checkpoint/interrupt) — opt-in |
| **Docker** | sandbox + eval container isolation |
| **pytest** | 155 tests + eval grading |
| **rich** | terminal UI (sirf display) |
| **dataclasses** | pydantic-free, saaf data models |

**Khaas baat:** runtime mein **koi agent framework nahi** — loop, tools, sandbox,
context, router sab haath se likha. LangGraph sirf demonstrate karne ke liye.

## 18. File map: kahan kya hai

```
agent/
  loop.py            <- THE agent loop (dil)
  messages.py        <- Message/ToolCall, from_wire/to_wire, recovery, fabrication strip
  config.py          <- saari settings + provider catalogue (yahan OpenRouter add hua)
  context.py         <- token budget / compaction
  sandbox.py         <- safe command execution (jail/timeout/denylist/docker)
  graph.py           <- LangGraph port (step 2)
  prompts.py         <- system prompt
  trace.py           <- JSONL tracing
  tools/             <- 7 tools (files, edit, search, shell)
  providers/         <- ollama, openai_compat, router, mock, base
mcp_server/          <- Phase 2: MCP server + code intelligence
evals/               <- Phase 3: task, runner, metrics, judge, report, Dockerfile, tasks/
experiments/         <- step0, step1, step2 (padhne ke liye, order mein)
tests/               <- 155 tests
docs/                <- architecture.svg, eval-results.svg, demo-run.svg, OVERVIEW.md, ye guide
```

## 19. Chalana aur test karna

`.venv` activate karke, `forge-agent-main` folder se:

```bash
source .venv/bin/activate

# concept scripts (order mein padho)
python experiments/step0_raw_tool_call.py
python experiments/step1_minimal_loop.py "What does calc.py do?"
python experiments/step2_langgraph.py

# agent kisi repo pe (pehle --read-only se safe try)
forge -C /path/to/repo --read-only "Is repo ka overview do"
forge -C /path/to/repo --approval allow "Failing test fix karo"

# saare tests
python -m pytest -q                 # 155 pass

# eval (asli number)
forge-evals run --models null,oracle   # eval khud sahi hai confirm karo
forge-evals run --models ollama        # local model, 0.67
```

## 20. Ek-line summaries (interview ke liye)

- **Agent loop:** "Model tool call nahi karta; wo structured text emit karta hai jo
  call request karta hai. Runtime parse karta hai, mera code execute karta hai, result
  tool message ban ke wapas jaata hai."
- **Malformed calls:** "Bad JSON / unknown tool / prose-call / fabricated result — sab
  feedback ban ke wapas jaate hain, crash nahi hote."
- **Infinite loop:** "max steps + repeated-call + consecutive-error detection."
- **Search/replace edit:** "Poori file rewrite mehnga aur risky; exact block replace
  precise aur sasta."
- **MCP:** "N×M integration problem ko N+M banata hai — ek common protocol."
- **Evals:** "Hidden tests, fresh env per task, pass@k + Wilson, null/oracle baselines —
  taaki number honest ho."
- **LangGraph:** "Mechanism wahi; framework typed state, checkpointing aur interrupts deta hai."

---

*Ye guide seekhne ke liye hai. Ek chhota visual overview `docs/OVERVIEW.md` mein hai,
aur poora technical detail `README.md` mein.*

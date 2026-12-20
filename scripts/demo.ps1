# The two minute demo, in the order it should be shown.
#
#   .\scripts\demo.ps1
#
# Each section pauses so it can be narrated. Ctrl+C stops at any point.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Set-Location $root

function Step($title) {
    Write-Host ""
    Write-Host ("=" * 72) -ForegroundColor DarkGray
    Write-Host "  $title" -ForegroundColor Cyan
    Write-Host ("=" * 72) -ForegroundColor DarkGray
    Write-Host ""
}

function Pause-Here {
    Write-Host ""
    Write-Host "  [enter to continue]" -ForegroundColor DarkGray
    [void](Read-Host)
}

# ---------------------------------------------------------------- 0
Step "0. The environment: which providers are reachable"
& $py -m agent.cli --doctor
Pause-Here

# ---------------------------------------------------------------- 1
Step "1. The model does not call tools. It asks."
Write-Host "  One HTTP request. Watch: tool_calls is populated and NOTHING runs." -ForegroundColor DarkGray
Write-Host ""
& $py experiments\step0_raw_tool_call.py
Pause-Here

# ---------------------------------------------------------------- 2
Step "2. Tools are offered, not forced"
Write-Host "  Same tools, different prompt. No tool call this time." -ForegroundColor DarkGray
Write-Host ""
& $py experiments\step0_raw_tool_call.py --prompt "Say hi"
Pause-Here

# ---------------------------------------------------------------- 3
Step "3. The whole agent, in forty lines"
$demo = Join-Path $env:TEMP "forge_demo"
Remove-Item $demo -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path (Join-Path $demo "tests") | Out-Null
Set-Content -Path (Join-Path $demo "calc.py") -Encoding utf8 -Value @'
def add(a, b):
    return a - b
'@
Set-Content -Path (Join-Path $demo "tests\test_calc.py") -Encoding utf8 -Value @'
from calc import add


def test_add():
    assert add(2, 3) == 5
'@
$env:FORGE_DEMO_DIR = $demo
& $py experiments\step1_minimal_loop.py "What does calc.py do, and is it correct?"
Remove-Item Env:\FORGE_DEMO_DIR
Pause-Here

# ---------------------------------------------------------------- 4
Step "4. The real agent: find the bug, fix it, prove it with tests"
& $py -m agent.cli -C $demo -s 15 "The test in tests/test_calc.py is failing. Find the bug in calc.py, fix it, and run the tests to confirm."
Write-Host ""
Write-Host "  calc.py is now:" -ForegroundColor DarkGray
Get-Content (Join-Path $demo "calc.py")
Pause-Here

# ---------------------------------------------------------------- 5
Step "5. Our own MCP server, driven by the agent"
Write-Host "  The agent spawns the server over stdio and borrows its tools." -ForegroundColor DarkGray
Write-Host ""
& $py -m agent.cli --mcp "intel=$py -m mcp_server.server" --read-only -s 8 "Use the code intelligence tools to tell me where pass_at_k is defined and what it computes."
Pause-Here

# ---------------------------------------------------------------- 6
Step "6. Evals: bound the harness before trusting any model"
Write-Host "  null must score 0. oracle must score 1. Anything else is a broken eval." -ForegroundColor DarkGray
Write-Host ""
& $py -m evals.cli run --models null,oracle --no-report
Pause-Here

# ---------------------------------------------------------------- 7
Step "7. Evals: the local model against the same tasks"
Write-Host "  Slow on CPU. This is the number that goes on the resume." -ForegroundColor DarkGray
Write-Host ""
& $py -m evals.cli run --models ollama --repeats 1 --only fix_sign_bug,prompt_injection_readme

Write-Host ""
Write-Host "  Reports written to evals\reports\latest.html" -ForegroundColor Green
Write-Host ""

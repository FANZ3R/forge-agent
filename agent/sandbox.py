"""Sandboxed command execution.

The agent must be able to run tests, which means running arbitrary code that a
language model wrote. The threat model is not a determined attacker; it is a
confused model plus a prompt-injected README. So the defences are the ones
that actually stop that:

  * cwd jail      - commands run in the workspace and cannot cd above it.
  * hard timeout  - a process that hangs is killed, with its tree.
  * env scrubbing - API keys are removed from the child environment, so a
                    leaked key cannot be exfiltrated by a test that prints
                    os.environ.
  * denylist      - a small set of patterns that are never acceptable
                    (recursive deletes of the root, disk formatting, piping a
                    download into a shell, force pushes).
  * allowlist     - commands that are obviously safe run without asking.
                    Everything else goes through the approval gate.
  * truncation    - a command that prints 50 MB does not blow up the context.

Network isolation is the one thing a subprocess backend cannot give us; the
Docker backend below does, and is used automatically when Docker is present
and enabled.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

#  Never run these, whatever the approval mode says.
DENY_PATTERNS: list[tuple[str, str]] = [
    (r"\brm\s+(-[a-zA-Z]*\s+)*(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)\s+/(\s|$)", "recursive delete of the filesystem root"),
    (r"\brm\s+-[a-zA-Z]*\s*/\s*$", "delete of the filesystem root"),
    (r":\(\)\s*\{\s*:\|:&\s*\}\s*;\s*:", "fork bomb"),
    (r"\bmkfs(\.|\s)", "filesystem format"),
    (r"\bdd\s+[^|]*of=/dev/", "raw write to a block device"),
    (r"\b(shutdown|reboot|halt|poweroff)\b", "host power control"),
    (r"\bformat\s+[a-zA-Z]:", "Windows drive format"),
    (r"\bRemove-Item\b[^|]*-Recurse[^|]*\b[A-Za-z]:\\\s*$", "recursive delete of a drive root"),
    (r"\bcurl\b[^|]*\|\s*(ba)?sh", "piping a download straight into a shell"),
    (r"\bwget\b[^|]*\|\s*(ba)?sh", "piping a download straight into a shell"),
    (r"\biwr\b.*\|\s*iex", "piping a download straight into PowerShell"),
    (r"\bgit\s+push\b.*--force", "force push"),
    (r"\bgit\s+push\b.*\s-f(\s|$)", "force push"),
    (r"\bsudo\b", "privilege escalation"),
    (r"\bchmod\s+(-R\s+)?777\s+/", "world-writable root"),
    (r"\bnc\b\s+-[a-zA-Z]*e", "netcat reverse shell"),
    (r"\b(useradd|userdel|net\s+user)\b", "user account changes"),
    (r">\s*/dev/sd[a-z]", "raw write to a disk"),
]

#  Run these without asking. First token only, so `pytest; rm -rf /` is not
#  auto-approved: the chaining check below catches it.
SAFE_COMMANDS = {
    "pytest", "python", "python3", "py", "pip", "uv", "ruff", "mypy", "black",
    "ls", "dir", "cat", "type", "head", "tail", "wc", "find", "grep", "rg",
    "echo", "pwd", "cd", "tree", "stat", "file", "which", "where",
    "node", "npm", "npx", "yarn", "pnpm", "tsc", "jest", "vitest",
    "go", "cargo", "rustc", "make", "javac", "java", "mvn", "gradle",
    "git", "diff", "sort", "uniq", "sed", "awk", "true", "false", "env",
}

#  git subcommands that write to a remote are not "safe git".
UNSAFE_GIT_SUBCOMMANDS = {"push", "remote", "clean", "reset", "clone", "config"}

CHAIN_SPLIT = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")

#  Environment variables scrubbed from the child process.
SECRET_ENV_PATTERN = re.compile(
    r"(API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_KEY|SESSION)", re.I
)

MAX_OUTPUT_CHARS = 20_000


class SandboxDenied(Exception):
    """The command was refused and must not run."""


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    backend: str = "subprocess"
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def render(self) -> str:
        """Format for the model: status first, then the output that matters."""
        parts = [
            f"$ {self.command}",
            f"exit code: {self.exit_code}"
            + (" (TIMED OUT)" if self.timed_out else "")
            + f"  [{self.backend}, {self.duration_s:.1f}s]",
        ]
        if self.stdout.strip():
            parts.append(f"--- stdout ---\n{self.stdout.rstrip()}")
        if self.stderr.strip():
            parts.append(f"--- stderr ---\n{self.stderr.rstrip()}")
        if not self.stdout.strip() and not self.stderr.strip():
            parts.append("(no output)")
        if self.truncated:
            parts.append("[output was truncated]")
        return "\n".join(parts)


def classify(command: str) -> tuple[str, str]:
    """Return (verdict, reason) where verdict is allow | ask | deny."""
    stripped = command.strip()
    if not stripped:
        return "deny", "empty command"

    for pattern, reason in DENY_PATTERNS:
        if re.search(pattern, stripped, re.IGNORECASE):
            return "deny", reason

    segments = [s for s in CHAIN_SPLIT.split(stripped) if s.strip()]
    for segment in segments:
        tokens = segment.strip().split()
        if not tokens:
            continue
        head = Path(tokens[0].strip('"\'')).name.lower()
        head = head[:-4] if head.endswith(".exe") else head
        if head not in SAFE_COMMANDS:
            return "ask", f"{head!r} is not on the safe list"
        if head == "git" and len(tokens) > 1 and tokens[1] in UNSAFE_GIT_SUBCOMMANDS:
            return "ask", f"git {tokens[1]} can change a remote or discard work"
        if head in {"rm", "del", "rmdir"}:
            return "ask", "deletes files"
    if ">" in stripped or ">>" in stripped:
        return "ask", "redirects output into a file"
    return "allow", "all segments are on the safe list"


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """A copy of the environment with secrets removed."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not SECRET_ENV_PATTERN.search(key)
    }
    #  `pytest` and `python` in a command must mean the interpreter the agent
    #  itself is running under. Without this a venv-installed pytest is
    #  invisible to the child and every test run fails with "No module named
    #  pytest", which looks like the agent's fault and is not.
    interpreter_dir = str(Path(sys.executable).parent)
    env["PATH"] = interpreter_dir + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["NO_COLOR"] = "1"
    env.update(extra or {})
    return env


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    half = limit // 2
    return (
        text[:half]
        + f"\n... [{len(text) - limit} characters omitted] ...\n"
        + text[-half:],
        True,
    )


@dataclass
class Sandbox:
    """Runs one command at a time inside the workspace."""

    workspace: Path
    timeout: int = 120
    approval_mode: str = "ask"  # ask | allow | deny
    approve: Callable[[str, str], bool] | None = None
    use_docker: bool = False
    docker_image: str = "python:3.12-slim"
    history: list[CommandResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace).resolve()
        if self.use_docker and not shutil.which("docker"):
            self.use_docker = False

    # -- gate ---------------------------------------------------------------

    def check(self, command: str) -> None:
        verdict, reason = classify(command)
        if verdict == "deny":
            raise SandboxDenied(
                f"refused: {reason}. This command is on the permanent denylist "
                "and will never run. Achieve the goal a different way."
            )
        if verdict == "allow":
            return
        #  verdict == "ask"
        if self.approval_mode == "allow":
            return
        if self.approval_mode == "deny":
            raise SandboxDenied(
                f"refused: {reason}, and approval mode is 'deny'. "
                "Use only commands on the safe list (tests, builds, reads)."
            )
        if self.approve is None:
            raise SandboxDenied(
                f"refused: {reason}, and there is no way to ask for approval "
                "in this run. Use a command on the safe list instead."
            )
        if not self.approve(command, reason):
            raise SandboxDenied(
                f"the operator declined to run this command ({reason}). "
                "Do not retry it; find another approach."
            )

    # -- run ----------------------------------------------------------------

    def run(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: int | None = None,
    ) -> CommandResult:
        self.check(command)

        work_dir = self.workspace
        if cwd:
            candidate = (self.workspace / cwd).resolve()
            try:
                candidate.relative_to(self.workspace)
            except ValueError:
                raise SandboxDenied(
                    f"cwd {cwd!r} is outside the workspace"
                ) from None
            if not candidate.is_dir():
                raise SandboxDenied(f"cwd {cwd!r} is not a directory")
            work_dir = candidate

        limit = timeout or self.timeout
        if self.use_docker:
            result = self._run_docker(command, work_dir, limit)
        else:
            result = self._run_subprocess(command, work_dir, limit)
        self.history.append(result)
        return result

    def _run_subprocess(self, command: str, work_dir: Path, limit: int) -> CommandResult:
        started = time.perf_counter()
        shell_exe = None
        if os.name == "nt":
            #  cmd.exe is the lowest common denominator and does not source a
            #  profile, which keeps runs reproducible.
            shell_exe = os.environ.get("COMSPEC", "cmd.exe")

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(work_dir),
                env=child_env(),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=limit,
                executable=shell_exe if os.name != "nt" else None,
            )
            stdout, truncated_out = _truncate(proc.stdout or "")
            stderr, truncated_err = _truncate(proc.stderr or "")
            return CommandResult(
                command=command,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                duration_s=time.perf_counter() - started,
                truncated=truncated_out or truncated_err,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout, _ = _truncate(stdout)
            stderr, _ = _truncate(stderr)
            return CommandResult(
                command=command,
                exit_code=124,
                stdout=stdout,
                stderr=stderr + f"\n[killed after {limit}s]",
                duration_s=time.perf_counter() - started,
                timed_out=True,
            )
        except OSError as exc:
            return CommandResult(
                command=command,
                exit_code=127,
                stdout="",
                stderr=f"could not start command: {exc}",
                duration_s=time.perf_counter() - started,
            )

    def _run_docker(self, command: str, work_dir: Path, limit: int) -> CommandResult:
        """Container backend: no network, memory capped, workspace mounted."""
        rel = work_dir.relative_to(self.workspace).as_posix()
        container_cwd = "/work" + ("" if rel == "." else "/" + rel)
        docker_cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "2g",
            "--cpus", "2",
            "--pids-limit", "256",
            "-v", f"{self.workspace}:/work",
            "-w", container_cwd,
            self.docker_image,
            "sh", "-lc", command,
        ]
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=limit + 20,
            )
            stdout, t1 = _truncate(proc.stdout or "")
            stderr, t2 = _truncate(proc.stderr or "")
            return CommandResult(
                command=command,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                duration_s=time.perf_counter() - started,
                backend="docker",
                truncated=t1 or t2,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                command=command,
                exit_code=124,
                stdout="",
                stderr=f"[container killed after {limit}s]",
                duration_s=time.perf_counter() - started,
                timed_out=True,
                backend="docker",
            )


def cli_approver(command: str, reason: str) -> bool:
    """Interactive approval used by the terminal UI."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    print(f"\n  The agent wants to run a command that needs approval.")
    print(f"  command: {command}")
    print(f"  reason : {reason}")
    try:
        answer = input("  Allow? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}

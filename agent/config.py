"""Configuration loading.

Everything the agent needs to run is read once, here, from the environment
(optionally seeded by a .env file). No module below this one reads os.environ
directly, so tests can build a Config by hand and never touch the real
environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def find_dotenv(start: str | os.PathLike[str] | None = None) -> Path | None:
    """Nearest .env, walking up from `start`.

    The agent is usually run against some *other* directory
    (`forge -C ../their-repo "..."`), so looking only in the current working
    directory finds nothing and every setting silently falls back to its
    default. Walking up from where the command was launched finds the
    project's own .env the way git finds .git.
    """
    current = Path(start or Path.cwd()).resolve()
    for folder in [current, *current.parents]:
        candidate = folder / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_dotenv(path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Minimal .env reader.

    We do not depend on python-dotenv: the format we need is three lines of
    parsing, and one fewer dependency is one fewer thing to explain. Existing
    environment variables always win, so `GROQ_API_KEY=... python -m agent`
    overrides the file.
    """
    env_path = Path(path) if path else find_dotenv()
    loaded: dict[str, str] = {}
    if env_path is None or not env_path.is_file():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


@dataclass
class ProviderConfig:
    """One LLM endpoint the router may use."""

    name: str
    kind: str  # "ollama" (native API) or "openai" (OpenAI-compatible)
    model: str
    base_url: str
    api_key: str = ""

    @property
    def usable(self) -> bool:
        if self.kind == "openai":
            return bool(self.api_key and self.base_url and self.model)
        return bool(self.base_url and self.model)


@dataclass
class Config:
    workspace: Path = field(default_factory=Path.cwd)
    providers: list[ProviderConfig] = field(default_factory=list)
    num_ctx: int = 32768
    temperature: float = 0.0
    max_steps: int = 40
    token_budget: int = 24000
    command_timeout: int = 120
    approval_mode: str = "ask"  # ask | allow | deny
    trace_dir: Path | None = None
    max_tool_output_chars: int = 8000

    @classmethod
    def from_env(
        cls,
        workspace: str | os.PathLike[str] | None = None,
        *,
        env_file: str | os.PathLike[str] | None = None,
    ) -> "Config":
        load_dotenv(env_file)
        ws = Path(workspace or os.getcwd()).resolve()

        catalogue = {
            "openrouter": ProviderConfig(
                name="openrouter",
                kind="openai",
                model=os.environ.get(
                    "OPENROUTER_MODEL", "qwen/qwen-2.5-coder-32b-instruct"
                ),
                base_url=os.environ.get(
                    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
                ),
                api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            ),
            "ollama": ProviderConfig(
                name="ollama",
                kind="ollama",
                model=os.environ.get("FORGE_LOCAL_MODEL", "qwen3-coder:30b-a3b-q8_0"),
                base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            ),
            "nvidia": ProviderConfig(
                name="nvidia",
                kind="openai",
                model=os.environ.get("NVIDIA_MODEL", "qwen/qwen2.5-coder-32b-instruct"),
                base_url=os.environ.get(
                    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
                ),
                api_key=os.environ.get("NVIDIA_API_KEY", ""),
            ),
            "groq": ProviderConfig(
                name="groq",
                kind="openai",
                model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
                base_url=os.environ.get(
                    "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
                ),
                api_key=os.environ.get("GROQ_API_KEY", ""),
            ),
            "zai": ProviderConfig(
                name="zai",
                kind="openai",
                model=os.environ.get("ZAI_MODEL", "glm-4.7-flash"),
                base_url=os.environ.get(
                    "ZAI_BASE_URL", "https://api.z.ai/api/paas/v4"
                ),
                api_key=os.environ.get("ZAI_API_KEY", ""),
            ),
        }

        order = [
            name.strip()
            for name in os.environ.get(
                "FORGE_PROVIDER_ORDER", "ollama,openrouter,groq,nvidia,zai"
            ).split(",")
            if name.strip()
        ]
        providers = [catalogue[name] for name in order if name in catalogue]

        trace_dir_raw = os.environ.get("FORGE_TRACE_DIR", "traces")
        trace_dir = (ws / trace_dir_raw) if trace_dir_raw else None

        return cls(
            workspace=ws,
            providers=providers,
            num_ctx=_int("FORGE_NUM_CTX", 32768),
            temperature=_float("FORGE_TEMPERATURE", 0.0),
            max_steps=_int("FORGE_MAX_STEPS", 40),
            token_budget=_int("FORGE_TOKEN_BUDGET", 24000),
            command_timeout=_int("FORGE_COMMAND_TIMEOUT", 120),
            approval_mode=os.environ.get("FORGE_APPROVAL_MODE", "ask").lower(),
            trace_dir=trace_dir,
        )

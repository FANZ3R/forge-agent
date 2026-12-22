"""forge - a coding agent built from scratch.

    from agent import Agent, Config, build_agent

The loop has no framework in it. Providers, tools, sandbox and context
management are each one small module, and every one of them is replaceable.
"""

from .config import Config, ProviderConfig
from .context import ContextManager
from .loop import Agent, RunResult, build_agent
from .messages import Message, ToolCall, assistant, system, tool_result, user
from .sandbox import CommandResult, Sandbox, SandboxDenied
from .tools import ToolContext, ToolRegistry, default_registry
from .trace import Tracer

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "CommandResult",
    "Config",
    "ContextManager",
    "Message",
    "ProviderConfig",
    "RunResult",
    "Sandbox",
    "SandboxDenied",
    "ToolCall",
    "ToolContext",
    "ToolRegistry",
    "Tracer",
    "assistant",
    "build_agent",
    "default_registry",
    "system",
    "tool_result",
    "user",
]

"""Run a throwaway read-only sub-agent against a conversation snapshot.

Backs the ``/btw`` slash command. The side agent is built and awaited
directly rather than through :class:`SubAgentManager` so it leaves no job
record, no session capture, and no controller notification behind: a side
question must not alter the conversation it was asked about.
"""

from typing import Any

from kohakuterrarium.bootstrap.llm import _create_from_profile
from kohakuterrarium.llm.profiles import get_profile
from kohakuterrarium.modules.subagent.base import SubAgent
from kohakuterrarium.modules.subagent.config import SubAgentConfig
from kohakuterrarium.modules.subagent.result import SubAgentResult
from kohakuterrarium.modules.subagent.runtime_builders import (
    build_plugin_manager,
    load_and_wrap_plugins,
)
from kohakuterrarium.utils.logging import get_logger

logger = get_logger(__name__)

SIDE_QUESTION_TOOLS = [
    "read",
    "glob",
    "grep",
    "tree",
    "json_read",
    "notebook_read",
    "search_memory",
    "info",
]

# Named explicitly so a package- or plugin-supplied tool that re-enters the
# parent registry under one of these names is still refused at call time.
SIDE_QUESTION_BLOCKED_TOOLS = [
    "write",
    "edit",
    "multi_edit",
    "json_write",
    "notebook_edit",
    "bash",
    "python",
    "image_gen",
    # Creature-to-creature comms. ``send_channel`` is registered on every
    # creature, so it is the one that actually matters here.
    "send_channel",
    "send_message",
    "group_send",
    "ask_user",
    "delete_trigger",
    "scratchpad",
    "stop_task",
    "show_card",
    "canvas_preview",
    # An MCP server can do anything, so the meta-tools are an escape hatch.
    "mcp_list",
    "mcp_call",
    "mcp_connect",
    "mcp_disconnect",
    "drive_create",
    "drive_update",
    "drive_transition",
    "drive_report",
    "group_drive",
    "group_add_node",
    "group_remove_node",
    "group_start_node",
    "group_stop_node",
    "group_spawn_child",
    "group_pause_node",
    "group_resume_node",
    "group_kill_node",
    "group_channel",
    "group_wire",
    "group_status",
]

SIDE_QUESTION_PROMPT = """You are answering a side question.

The user is watching another agent work and paused to ask you something \
without interrupting it. You are given a snapshot of that agent's \
conversation as read-only background, followed by the user's question.

- Answer the question directly and concisely. Two or three sentences is \
usually right; never pad.
- The transcript is context, not a task list. Do not continue, critique, or \
take over the other agent's work.
- You are strictly read-only: you cannot modify files, run commands, or \
contact other agents. Say so plainly if the question requires any of that.
- Nothing you write reaches the other agent. You are talking to the user."""

_TRANSCRIPT_HEADER = (
    "## Background: the other agent's conversation so far (read-only)\n"
)
_EMPTY_TRANSCRIPT = (
    f"{_TRANSCRIPT_HEADER}\n(The conversation is empty — there is no prior "
    "context to draw on.)"
)


def build_side_question_config() -> SubAgentConfig:
    """Build the read-only sub-agent config used for one side question."""
    return SubAgentConfig(
        name="btw",
        description="Read-only side question about the current conversation",
        tools=list(SIDE_QUESTION_TOOLS),
        system_prompt=SIDE_QUESTION_PROMPT,
        can_modify=False,
        stateless=True,
        max_turns=6,
        timeout=120.0,
        notify_controller_on_background_complete=False,
        plugins=[
            {
                "name": "sandbox",
                "options": {
                    "profile": "READ_ONLY",
                    "blocked_tools": list(SIDE_QUESTION_BLOCKED_TOOLS),
                },
            }
        ],
    )


def _part_text(part: Any) -> str:
    """Extract displayable text from one multimodal content part."""
    if isinstance(part, str):
        return part
    text = getattr(part, "text", None)
    if isinstance(text, str):
        return text
    if isinstance(part, dict):
        for key in ("text", "content"):
            if isinstance(part.get(key), str):
                return part[key]
        kind = part.get("type")
        if kind:
            return f"<{kind}>"
    return ""


def _message_text(message: Any) -> str:
    """Flatten one message's content, whatever shape it arrived in."""
    content = (
        message.get("content")
        if isinstance(message, dict)
        else getattr(message, "content", "")
    )
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(t for t in (_part_text(p) for p in content) if t)
    return ""


def render_context_preamble(
    messages: list[Any],
    *,
    max_turns: int = 20,
    max_chars: int = 12000,
) -> str:
    """Render the tail of a conversation snapshot as a labelled transcript.

    The system message is dropped (the side agent has its own) and the
    oldest lines are shed first so the most recent exchange always survives
    the character cap.
    """
    body = [m for m in messages if _role_of(m) != "system"]
    if not body:
        return _EMPTY_TRANSCRIPT

    lines: list[str] = []
    for message in body[-max_turns:]:
        text = _message_text(message).strip()
        # A bare tool announcement carries no text but still marks that the
        # agent acted, which is often the whole point of the question.
        if not text and _tool_call_names(message):
            text = f"(calling {', '.join(_tool_call_names(message))})"
        if not text:
            continue
        lines.append(f"[{_role_of(message)}] {text}")

    if not lines:
        return _EMPTY_TRANSCRIPT

    transcript = "\n\n".join(lines)
    if len(transcript) > max_chars:
        transcript = "…\n\n" + transcript[-max_chars:]
    return f"{_TRANSCRIPT_HEADER}\n{transcript}"


def _role_of(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("role") or "")
    return str(getattr(message, "role", "") or "")


def _tool_call_names(message: Any) -> list[str]:
    """List native tool names announced by a message, if any."""
    calls = (
        message.get("tool_calls")
        if isinstance(message, dict)
        else getattr(message, "tool_calls", None)
    )
    if not isinstance(calls, list):
        return []
    names: list[str] = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def build_side_question_task(messages: list[Any], question: str) -> str:
    """Combine the transcript snapshot and the question into one task string."""
    return (
        f"{render_context_preamble(messages)}\n\n## The user's question\n\n{question}"
    )


async def run_side_question(agent: Any, question: str) -> SubAgentResult:
    """Answer ``question`` in a read-only sub-agent forked off ``agent``.

    Reads a detached snapshot of the agent's conversation and never writes
    back to it, so this is safe to call while a turn is streaming.
    """
    manager = getattr(agent, "subagent_manager", None)
    if manager is None:
        return SubAgentResult(
            success=False,
            error="This creature has no sub-agent runtime.",
        )

    controller = getattr(agent, "controller", None)
    conversation = getattr(controller, "conversation", None)
    messages = conversation.to_messages() if conversation is not None else []

    config = build_side_question_config()
    # A tool the host never registered would otherwise append an "Unavailable
    # Tools" block to every side-question prompt.
    registry = manager.parent_registry
    config.tools = [t for t in config.tools if registry.get_tool(t) is not None]

    llm = _isolated_llm(agent, manager)
    owns_llm = llm is not manager.llm
    if not owns_llm and _is_processing(agent):
        return SubAgentResult(
            success=False,
            error=(
                "A side question needs its own model connection while a turn "
                "is running. Retry once the current turn finishes."
            ),
        )

    # Everything past this point may fail, and a provider we built is ours to
    # release either way.
    try:
        # The host's default plugins are deliberately NOT inherited: permgate
        # would prompt for approval in the middle of someone else's turn, and
        # budget would charge the side question to the host's turn allowance.
        plugin_manager = build_plugin_manager(config, manager._loader, [])
        subagent = SubAgent(
            config,
            registry,
            llm,
            agent_path=manager.agent_path,
            tool_format=manager._tool_format,
            plugin_manager=plugin_manager,
        )
        # Without the parent's tool context, read/glob/grep resolve relative
        # paths against the process cwd, not the creature's working directory.
        executor = getattr(manager, "_parent_executor", None)
        if executor is not None:
            subagent._build_tool_context = executor._build_tool_context
        # The sandbox gate is installed by plugin setup, so it must load first.
        await load_and_wrap_plugins(plugin_manager, subagent, llm, manager.agent_path)

        logger.debug(
            "Running side question",
            host_agent=getattr(getattr(agent, "config", None), "name", ""),
            context_messages=len(messages),
            isolated_llm=owns_llm,
        )
        return await subagent.run(build_side_question_task(messages, question))
    finally:
        if owns_llm:
            await _close_llm(llm)


def _isolated_llm(agent: Any, manager: Any) -> Any:
    """Build a provider instance the side agent can call concurrently.

    Providers keep ``_last_tool_calls`` / ``_last_usage`` as instance state
    that every ``chat()`` resets, and the host controller reads them right
    after its own stream ends. Sharing one provider across two live
    conversations would let a side question blank the host turn's tool
    calls, so the host's profile is rebuilt into a separate instance.

    Only a profile-built provider qualifies. A ``with_model`` sibling is
    deliberately not used: it would both retarget the model and share the
    host's HTTP client, which the caller must never close.
    """
    identifier = ""
    getter = getattr(agent, "llm_identifier", None)
    if callable(getter):
        try:
            identifier = (getter() or "").strip()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Could not read host LLM identifier", error=str(exc))
    if not identifier:
        return manager.llm
    try:
        profile = get_profile(identifier)
        if profile is None:
            return manager.llm
        return _create_from_profile(profile)
    except Exception as exc:
        logger.debug(
            "Side question falling back to the host provider",
            model=identifier,
            error=str(exc),
        )
        return manager.llm


def _is_processing(agent: Any) -> bool:
    """Whether the host agent currently has a turn in flight."""
    task = getattr(agent, "_processing_task", None)
    return task is not None and not task.done()


async def _close_llm(llm: Any) -> None:
    """Release a provider this side question created."""
    close = getattr(llm, "close", None)
    if close is None:
        return
    try:
        await close()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Side-question provider close failed", error=str(exc))

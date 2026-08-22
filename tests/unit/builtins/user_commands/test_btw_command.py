"""Unit tests for ``/btw`` (:mod:`kohakuterrarium.builtins.user_commands.btw`).

Behavior-first: the command answers from a real read-only side agent, it
never lets its output be fed back as a new agent turn, and every failure
path reports rather than raises.
"""

from typing import Any

from kohakuterrarium.builtins.user_commands import get_builtin_user_command
from kohakuterrarium.core.conversation import Conversation
from kohakuterrarium.core.registry import Registry
from kohakuterrarium.llm.deferred_provider import DeferredLLMProvider
from kohakuterrarium.modules.subagent.manager import SubAgentManager
from kohakuterrarium.modules.user_command.base import (
    UserCommandContext,
    resolve_registered_command,
)
from kohakuterrarium.testing.llm import ScriptedLLM


def _cmd():
    return get_builtin_user_command("btw")


class _HostAgent:
    """Stand-in exposing only what ``/btw`` reads off a live Agent."""

    def __init__(self, llm: Any, conversation: Conversation | None = None) -> None:
        self.llm = llm
        self.conversation = conversation or Conversation()
        self.subagent_manager = SubAgentManager(Registry(), llm)
        self.controller = type("_C", (), {"conversation": self.conversation})()
        self.config = type("_Cfg", (), {"name": "host"})()


def _ctx(agent: Any = None) -> UserCommandContext:
    return UserCommandContext(agent=agent)


class TestRegistration:
    def test_registered_under_btw_with_no_aliases(self):
        cmd = _cmd()
        assert cmd is not None
        assert cmd.name == "btw"
        # An alias would shadow a same-named user skill.
        assert cmd.aliases == []

    def test_declares_itself_non_interrupting(self):
        assert _cmd().non_interrupting is True

    def test_resolves_out_of_a_command_registry(self):
        registry = {"btw": _cmd()}
        assert resolve_registered_command(registry, "btw") is registry["btw"]
        assert resolve_registered_command(registry, "nope") is None


class TestAnswering:
    async def test_answers_from_the_conversation_without_changing_it(self):
        conversation = Conversation()
        conversation.append("user", "we are editing engine.py")
        agent = _HostAgent(ScriptedLLM(["engine.py"]), conversation)
        before = conversation.to_messages()

        result = await _cmd().execute("which file are we in?", _ctx(agent))

        assert result.success is True
        assert result.output == "engine.py"
        assert result.data == {"type": "text", "message": "engine.py"}
        # The side question must not join the main conversation.
        assert conversation.to_messages() == before

    async def test_output_is_always_consumed(self):
        """A non-consumed result is re-injected as a new agent turn by the
        CLI, which would turn every side answer into real work."""
        agent = _HostAgent(ScriptedLLM(["an answer"]))
        result = await _cmd().execute("anything?", _ctx(agent))
        assert result.consumed is True


class TestFailureModes:
    async def test_missing_question_reports_usage(self):
        result = await _cmd().execute("   ", _ctx(_HostAgent(ScriptedLLM(["x"]))))
        assert result.error == "usage: /btw <question>"
        assert result.consumed is True

    async def test_no_focused_creature(self):
        result = await _cmd().execute("why?", _ctx(None))
        assert result.error == "no focused creature"
        assert result.consumed is True

    async def test_unconfigured_model_reports_instead_of_calling_it(self):
        agent = _HostAgent(DeferredLLMProvider())
        result = await _cmd().execute("why?", _ctx(agent))
        assert "no model configured" in result.error
        assert result.consumed is True

    async def test_side_agent_failure_surfaces_as_an_error(self):
        agent = _HostAgent(ScriptedLLM(["ignored"]))

        # ``chat`` is consumed as an async generator, so the stub must be one.
        async def _boom(*_args: Any, **_kwargs: Any):
            raise RuntimeError("provider exploded")
            yield ""  # pragma: no cover

        agent.subagent_manager.llm.chat = _boom
        result = await _cmd().execute("why?", _ctx(agent))
        assert "provider exploded" in result.error
        assert result.consumed is True

    async def test_empty_answer_is_reported_not_returned_blank(self):
        agent = _HostAgent(ScriptedLLM(["   "]))
        result = await _cmd().execute("why?", _ctx(agent))
        assert result.error == "side question returned no answer"
        assert result.consumed is True

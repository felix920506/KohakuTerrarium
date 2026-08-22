"""Unit tests for :mod:`kohakuterrarium.modules.subagent.side_question`.

Behavior-first: the side agent is read-only by construction, the
transcript renderer survives every message shape the conversation can
hold, and running a side question leaves the host conversation untouched.
"""

import asyncio
from typing import Any

import pytest

from kohakuterrarium.core.conversation import Conversation
from kohakuterrarium.core.registry import Registry
from kohakuterrarium.modules.sandbox.parse import parse_profile
from kohakuterrarium.modules.subagent.base import SubAgent
from kohakuterrarium.modules.subagent.manager import SubAgentManager
from kohakuterrarium.modules.subagent.side_question import (
    SIDE_QUESTION_BLOCKED_TOOLS,
    SIDE_QUESTION_TOOLS,
    build_side_question_config,
    build_side_question_task,
    render_context_preamble,
    run_side_question,
)
from kohakuterrarium.modules.tool.base import BaseTool, ExecutionMode, ToolResult
from kohakuterrarium.testing.llm import ScriptedLLM


class _NamedTool(BaseTool):
    """A minimal real tool used to populate a parent registry."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name

    @property
    def tool_name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"stub {self._name}"

    @property
    def execution_mode(self) -> ExecutionMode:
        return ExecutionMode.DIRECT

    async def _execute(self, args: dict[str, Any], **kwargs: Any) -> ToolResult:
        return ToolResult(output=self._name)


class _HostAgent:
    """Stand-in for the fields ``run_side_question`` reads off an Agent."""

    def __init__(self, manager: SubAgentManager, conversation: Conversation) -> None:
        self.subagent_manager = manager
        self.controller = type("_C", (), {"conversation": conversation})()
        self.config = type("_Cfg", (), {"name": "host"})()


def _registry(*names: str) -> Registry:
    registry = Registry()
    for name in names:
        registry.register_tool(_NamedTool(name))
    return registry


class TestReadOnlyConfig:
    def test_allowlist_contains_no_mutating_tool(self):
        overlap = set(SIDE_QUESTION_TOOLS) & set(SIDE_QUESTION_BLOCKED_TOOLS)
        assert overlap == set()
        config = build_side_question_config()
        assert config.tools == SIDE_QUESTION_TOOLS
        assert config.can_modify is False

    def test_blocked_list_covers_writes_shells_and_agent_comms(self):
        blocked = set(SIDE_QUESTION_BLOCKED_TOOLS)
        assert {"write", "edit", "multi_edit", "json_write"} <= blocked
        assert {"bash", "python"} <= blocked
        assert {"send_message", "group_send", "group_add_node"} <= blocked
        # Every graph-mutating tool the terrarium layer can register.
        assert len([n for n in blocked if n.startswith("group_")]) >= 10

    def test_sandbox_plugin_pins_a_read_only_profile(self):
        config = build_side_question_config()
        specs = [p for p in config.plugins if p["name"] == "sandbox"]
        assert len(specs) == 1
        options = specs[0]["options"]
        profile = parse_profile(options["profile"])
        assert profile.fs_write == "deny"
        assert profile.network == "deny"
        assert set(options["blocked_tools"]) == set(SIDE_QUESTION_BLOCKED_TOOLS)

    def test_mutating_parent_tools_are_absent_from_the_side_registry(self):
        """The allowlist is the first gate: a parent that owns ``write`` and
        ``bash`` must not hand either to the side agent."""
        parent = _registry("read", "grep", "write", "bash", "send_message")
        subagent = SubAgent(build_side_question_config(), parent, ScriptedLLM(["x"]))
        exposed = set(subagent.registry.list_tools())
        assert "read" in exposed and "grep" in exposed
        assert exposed.isdisjoint({"write", "bash", "send_message"})


class TestContextPreamble:
    def test_empty_conversation_is_labelled_not_dropped(self):
        rendered = render_context_preamble([])
        assert "conversation is empty" in rendered

    def test_system_message_is_dropped_and_roles_are_labelled(self):
        rendered = render_context_preamble(
            [
                {"role": "system", "content": "you are the host agent"},
                {"role": "user", "content": "fix the parser"},
                {"role": "assistant", "content": "on it"},
            ]
        )
        assert "you are the host agent" not in rendered
        assert "[user] fix the parser" in rendered
        assert "[assistant] on it" in rendered

    def test_only_the_most_recent_turns_survive_the_turn_cap(self):
        messages = [{"role": "user", "content": f"msg-{i}"} for i in range(10)]
        rendered = render_context_preamble(messages, max_turns=3)
        assert "msg-9" in rendered and "msg-7" in rendered
        assert "msg-6" not in rendered

    def test_char_cap_sheds_the_oldest_text_first(self):
        messages = [
            {"role": "user", "content": "OLDEST" + "x" * 500},
            {"role": "assistant", "content": "NEWEST" + "y" * 500},
        ]
        rendered = render_context_preamble(messages, max_chars=300)
        # The newest text survives intact; the oldest turn is shed entirely.
        assert rendered.endswith("y" * 300)
        assert "OLDEST" not in rendered
        assert rendered.count("x") == 0
        assert "…" in rendered

    def test_multimodal_parts_flatten_to_their_text(self):
        rendered = render_context_preamble(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look at this"},
                        {"type": "image_url", "image_url": {"url": "data:…"}},
                    ],
                }
            ]
        )
        assert "look at this" in rendered
        assert "<image_url>" in rendered

    def test_bare_tool_announcement_is_still_reported(self):
        """A tool call with no assistant text is the whole content of that
        turn; dropping it would hide what the agent actually did."""
        rendered = render_context_preamble(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "grep"}}],
                }
            ]
        )
        assert "(calling grep)" in rendered

    def test_task_string_carries_both_transcript_and_question(self):
        task = build_side_question_task(
            [{"role": "user", "content": "earlier work"}], "what is a creature?"
        )
        assert "earlier work" in task
        assert "what is a creature?" in task
        assert task.index("earlier work") < task.index("what is a creature?")


class TestRunSideQuestion:
    async def test_answers_and_leaves_the_host_conversation_untouched(self):
        conversation = Conversation()
        conversation.append("system", "host prompt")
        conversation.append("user", "refactor the parser")
        conversation.append("assistant", "starting now")
        before = conversation.to_messages()

        manager = SubAgentManager(_registry("read", "grep"), ScriptedLLM(["42"]))
        agent = _HostAgent(manager, conversation)

        result = await run_side_question(agent, "how many creatures are running?")

        assert result.success is True
        assert result.output == "42"
        # The whole point: a side question is invisible to the main turn.
        assert conversation.to_messages() == before
        assert manager.get_running_jobs() == []
        assert manager.list_subagents() == []

    async def test_question_and_context_reach_the_side_agent(self):
        conversation = Conversation()
        conversation.append("user", "we are editing agent_turn.py")
        manager = SubAgentManager(_registry("read"), ScriptedLLM(["answered"]))
        agent = _HostAgent(manager, conversation)

        await run_side_question(agent, "which file?")

        joined = " ".join(
            str(m.get("content", "")) for m in manager.llm.last_messages or []
        )
        assert "agent_turn.py" in joined
        assert "which file?" in joined

    async def test_missing_subagent_runtime_fails_without_raising(self):
        result = await run_side_question(object(), "anything?")
        assert result.success is False
        assert "sub-agent runtime" in result.error

    async def test_runs_against_an_empty_conversation(self):
        manager = SubAgentManager(_registry("read"), ScriptedLLM(["nothing yet"]))
        agent = _HostAgent(manager, Conversation())
        result = await run_side_question(agent, "what is going on?")
        assert result.success is True
        assert result.output == "nothing yet"


class _ClosableLLM(ScriptedLLM):
    """A provider that records whether it was closed."""

    def __init__(self, script):
        super().__init__(script)
        self.closed = False

    async def close(self):
        self.closed = True


class _RecordingReadTool(_NamedTool):
    """A stand-in ``read`` that records the ToolContext it was handed."""

    needs_context = True

    def __init__(self):
        super().__init__("read")
        self.contexts: list[Any] = []

    async def _execute(self, args, **kwargs):
        self.contexts.append(kwargs.get("context"))
        return ToolResult(output="file body")


class TestProviderIsolation:
    """A side question runs concurrently with the host turn, and providers
    keep per-call state on the instance — so the two must not share one."""

    async def test_profile_built_provider_is_used_and_closed(self, monkeypatch):
        from kohakuterrarium.modules.subagent import side_question as mod

        host = _ClosableLLM(["host never answers this"])
        side = _ClosableLLM(["side answer"])
        monkeypatch.setattr(mod, "get_profile", lambda name: object())
        monkeypatch.setattr(mod, "_create_from_profile", lambda profile: side)

        manager = SubAgentManager(_registry("read"), host)
        agent = _HostAgent(manager, Conversation())
        agent.llm_identifier = lambda: "test-provider/side-model"

        result = await run_side_question(agent, "why?")

        assert result.output == "side answer"
        # The host provider was never called, so its per-call state is intact.
        assert host.call_count == 0
        assert side.call_count == 1
        # A provider we built is a resource we own; the host's is not.
        assert side.closed is True
        assert host.closed is False

    async def test_borrowed_host_provider_is_never_closed(self, monkeypatch):
        """A ``with_model`` sibling would share the host's HTTP client, so the
        fallback shares the host provider outright and must not close it."""
        from kohakuterrarium.modules.subagent import side_question as mod

        host = _ClosableLLM(["answered"])
        monkeypatch.setattr(mod, "get_profile", lambda name: None)

        manager = SubAgentManager(_registry("read"), host)
        agent = _HostAgent(manager, Conversation())
        agent.llm_identifier = lambda: "unknown-provider/nope"

        result = await run_side_question(agent, "why?")

        assert result.output == "answered"
        assert host.closed is False

    async def test_a_failing_run_still_releases_the_provider(self, monkeypatch):
        from kohakuterrarium.modules.subagent import side_question as mod

        side = _ClosableLLM(["unused"])

        async def _boom(*_args, **_kwargs):
            raise RuntimeError("provider exploded")
            yield ""  # pragma: no cover

        side.chat = _boom
        monkeypatch.setattr(mod, "get_profile", lambda name: object())
        monkeypatch.setattr(mod, "_create_from_profile", lambda profile: side)

        manager = SubAgentManager(_registry("read"), _ClosableLLM(["host"]))
        agent = _HostAgent(manager, Conversation())
        agent.llm_identifier = lambda: "test-provider/side-model"

        result = await run_side_question(agent, "why?")

        assert result.success is False
        assert side.closed is True

    async def test_mid_turn_run_is_refused_when_the_provider_cannot_be_split(self):
        """ScriptedLLM has no ``with_model``, so isolation fails. Sharing the
        host provider mid-turn would let this run blank the host turn's
        ``last_tool_calls``, so refuse instead."""
        llm = ScriptedLLM(["should never run"])
        manager = SubAgentManager(_registry("read"), llm)
        agent = _HostAgent(manager, Conversation())
        agent.llm_identifier = lambda: "test-provider/side-model"
        agent._processing_task = asyncio.get_running_loop().create_future()

        result = await run_side_question(agent, "why?")

        assert result.success is False
        assert "turn is running" in result.error
        assert llm.call_count == 0
        agent._processing_task.cancel()

    async def test_idle_run_may_share_the_host_provider(self):
        llm = ScriptedLLM(["shared is fine when idle"])
        manager = SubAgentManager(_registry("read"), llm)
        agent = _HostAgent(manager, Conversation())

        result = await run_side_question(agent, "why?")

        assert result.output == "shared is fine when idle"
        # A borrowed provider must not be closed out from under the host.
        assert llm.call_count == 1

    async def test_finished_host_turn_does_not_count_as_processing(self):
        llm = ScriptedLLM(["answered"])
        manager = SubAgentManager(_registry("read"), llm)
        agent = _HostAgent(manager, Conversation())
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        agent._processing_task = done

        result = await run_side_question(agent, "why?")
        assert result.success is True


class TestRuntimeWiring:
    async def test_host_default_plugins_are_not_inherited(self, monkeypatch):
        """permgate would prompt for approval inside someone else's turn and
        budget would charge the host's allowance."""
        from kohakuterrarium.modules.subagent import side_question as mod

        seen: dict[str, Any] = {}
        real = mod.build_plugin_manager

        def spy(config, loader, default_plugin_specs):
            seen["defaults"] = default_plugin_specs
            seen["tools"] = list(config.tools)
            seen["plugins"] = [p["name"] for p in config.plugins]
            return real(config, loader, default_plugin_specs)

        monkeypatch.setattr(mod, "build_plugin_manager", spy)

        manager = SubAgentManager(_registry("read"), ScriptedLLM(["ok"]))
        manager._default_plugin_specs = [{"name": "permgate"}, {"name": "budget"}]
        await run_side_question(_HostAgent(manager, Conversation()), "why?")

        assert seen["defaults"] == []
        assert seen["plugins"] == ["sandbox"]

    async def test_tools_are_filtered_against_the_parent_registry(self, monkeypatch):
        """A tool the host never registered would otherwise add an
        'Unavailable Tools' block to every side-question prompt."""
        from kohakuterrarium.modules.subagent import side_question as mod

        seen: dict[str, Any] = {}
        real = mod.build_plugin_manager

        def spy(config, loader, default_plugin_specs):
            seen["tools"] = list(config.tools)
            return real(config, loader, default_plugin_specs)

        monkeypatch.setattr(mod, "build_plugin_manager", spy)

        # The host registers only two of the allowlisted tools.
        manager = SubAgentManager(_registry("read", "grep"), ScriptedLLM(["ok"]))
        await run_side_question(_HostAgent(manager, Conversation()), "why?")

        assert seen["tools"] == ["read", "grep"]

    async def test_tools_run_with_the_hosts_tool_context(self):
        """Without the host's context, read/glob/grep resolve relative paths
        against the process cwd instead of the creature's working dir."""
        from kohakuterrarium.core.executor import Executor

        tool = _RecordingReadTool()
        registry = Registry()
        registry.register_tool(tool)
        llm = ScriptedLLM(["[/read]notes.md[read/]", "the file says hello"])
        manager = SubAgentManager(registry, llm)
        manager._parent_executor = Executor()

        result = await run_side_question(_HostAgent(manager, Conversation()), "read it")

        assert tool.contexts and tool.contexts[0] is not None
        assert result.success is True

    async def test_setup_failure_still_releases_the_provider(self, monkeypatch):
        """The provider is built before the sub-agent is wired, so a failure
        in between must not leak an open client."""
        from kohakuterrarium.modules.subagent import side_question as mod

        side = _ClosableLLM(["unused"])
        monkeypatch.setattr(mod, "get_profile", lambda name: object())
        monkeypatch.setattr(mod, "_create_from_profile", lambda profile: side)

        async def _boom(*_args, **_kwargs):
            raise RuntimeError("plugin load failed")

        monkeypatch.setattr(mod, "load_and_wrap_plugins", _boom)

        manager = SubAgentManager(_registry("read"), _ClosableLLM(["host"]))
        agent = _HostAgent(manager, Conversation())
        agent.llm_identifier = lambda: "test-provider/side-model"

        with pytest.raises(RuntimeError):
            await run_side_question(agent, "why?")
        assert side.closed is True

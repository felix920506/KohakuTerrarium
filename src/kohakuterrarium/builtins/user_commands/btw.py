"""``/btw`` — ask a read-only side question without interrupting the turn."""

from kohakuterrarium.builtins.user_commands.registry import register_user_command
from kohakuterrarium.llm.deferred_provider import DeferredLLMProvider
from kohakuterrarium.modules.subagent.side_question import run_side_question
from kohakuterrarium.modules.user_command.base import (
    BaseUserCommand,
    CommandLayer,
    UserCommandContext,
    UserCommandResult,
    ui_text,
)


@register_user_command("btw")
class BtwCommand(BaseUserCommand):
    name = "btw"
    # No alias: a short one such as ``/ask`` would shadow a same-named
    # user skill reached through the ``/<skill-name>`` path.
    aliases: list[str] = []
    description = "Ask a quick read-only side question without interrupting the turn"
    layer = CommandLayer.AGENT
    non_interrupting = True

    async def _execute(
        self, args: str, context: UserCommandContext
    ) -> UserCommandResult:
        question = (args or "").strip()
        if not question:
            return UserCommandResult(error="usage: /btw <question>")
        agent = context.agent
        if agent is None:
            return UserCommandResult(error="no focused creature")
        if isinstance(getattr(agent, "llm", None), DeferredLLMProvider):
            return UserCommandResult(
                error="no model configured — run `kt config` to set one up"
            )

        result = await run_side_question(agent, question)
        if not result.success:
            return UserCommandResult(error=result.error or "side question failed")
        answer = (result.output or "").strip()
        if not answer:
            return UserCommandResult(error="side question returned no answer")
        return UserCommandResult(output=answer, data=ui_text(answer))

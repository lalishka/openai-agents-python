"""Compare local refund approvals with and without a tool observer."""

import asyncio
from pathlib import Path

from agents import Agent, ModelSettings, RunConfig, Runner
from agents.components import Skill
from agents.decorators import tool
from agents.experimental.components import ToolAudit, ToolEvent
from examples.components import live_model


async def simulate(*, observe: bool, approve: bool) -> None:
    ledger: list[int] = []
    events: list[ToolEvent] = []

    @tool(needs_approval=True)
    def issue_refund() -> str:
        """Record the current jacket's $40 refund in a local demonstration ledger."""
        if ledger:
            return "Refund already recorded."
        ledger.append(40)
        return "Recorded"

    agent = Agent(
        name="Returns",
        model=live_model(),
        model_settings=ModelSettings(store=False),
        instructions=(
            "Read the returns policy. If the customer requested an eligible refund, "
            "call issue_refund to request approval. Respect the decision and do not retry."
        ),
        tools=[issue_refund],
        skills=[Skill.from_directory(Path(__file__).parent / "returns/skills/policy")],
        experimental={"components": [ToolAudit(emit=events.append)] if observe else []},
    )
    config = RunConfig(tracing_disabled=True)
    result = await Runner.run(
        agent, "Refund my unworn $40 jacket delivered yesterday.", run_config=config
    )
    if result.interruptions:
        state = result.to_state()
        for request in state.get_interruptions():
            if approve and request.tool_name == "issue_refund":
                state.approve(request)
            else:
                state.reject(request)
        result = await Runner.run(agent, state, run_config=config)
    else:
        print("The model did not request an approval.")
    print(f"{observe=} {approve=} {ledger=}")
    for event in events:
        print(" ", event)
    print("Pending approval." if result.interruptions else result.final_output)


async def main() -> None:
    for decision in (False, True):
        await simulate(observe=False, approve=decision)
        await simulate(observe=True, approve=decision)


if __name__ == "__main__":
    asyncio.run(main())

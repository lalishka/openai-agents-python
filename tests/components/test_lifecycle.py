from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agents import Agent, AgentHooks, Runner, RunState, UserError, handoff
from agents.components import Skill
from agents.decorators import tool
from agents.experimental.components import SkillLoader, ToolAudit, ToolEvent
from agents.testing import ScriptedModel, assistant_message, function_call


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [True, False])
async def test_audit_with_hooks_and_restored_approval(approve: bool) -> None:
    ledger: list[int] = []
    hooks: list[str] = []
    events: list[ToolEvent] = []

    class Hooks(AgentHooks):
        async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
            hooks.append(tool.name)

    @tool(needs_approval=True)
    def refund(amount: int) -> str:
        ledger.append(amount)
        return "receipt-secret"

    def broken(event: ToolEvent) -> None:
        raise ValueError("observer-secret")

    model = ScriptedModel(
        [
            [function_call("refund", {"amount": 425}, call_id="debit")],
            [assistant_message("done")],
        ]
    )
    agent = Agent(
        name="Support",
        model=model,
        tools=[refund],
        hooks=Hooks(),
        experimental={"components": [ToolAudit(broken), ToolAudit(events.append)]},
    )
    result = await Runner.run(agent, "refund")
    assert not ledger and not events and not hooks
    state = await RunState.from_string(agent, result.to_state().to_string())
    (item,) = state.get_interruptions()
    if approve:
        state.approve(item)
    else:
        state.reject(item)
    await Runner.run(agent, state)
    assert ledger == ([425] if approve else [])
    assert hooks == (["refund"] if approve else [])
    assert events == (
        [
            ToolEvent("start", "Support", "refund", "debit"),
            ToolEvent("end", "Support", "refund", "debit"),
        ]
        if approve
        else []
    )
    assert "observer-secret" not in str(model.calls[-1].input)


@pytest.mark.asyncio
@pytest.mark.parametrize("same_document", [True, False])
async def test_same_name_handoff_checkpoint_reorders_skills(same_document: bool) -> None:
    @tool(needs_approval=True)
    def authorize() -> str:
        return "approved"

    model = ScriptedModel(
        [
            [function_call("shipping", {}, call_id="transfer")],
            [function_call("authorize", {}, call_id="decision")],
            [function_call("read_skill", {"skill_name": "status"}, call_id="read")],
            [assistant_message("done")],
        ]
    )

    def desk(source: str) -> Agent[Any]:
        compact = same_document and source == "shipping"
        if same_document:
            source = "shipping"
        return Agent(
            experimental={"components": [SkillLoader("compact")] if compact else []},
            name="Desk",
            model=model,
            tools=[authorize],
            skills=[Skill("status", "Check status", f"{source}-marker", source)],
        )

    def root(a: str, b: str) -> Agent[Any]:
        return Agent(
            name="Triage",
            model=model,
            handoffs=[handoff(desk(label), tool_name_override=label) for label in (a, b)],
        )

    paused = await Runner.run(root("returns", "shipping"), "Track shipment")
    snapshot = paused.to_state().to_string()
    assert "shipping-marker" not in snapshot
    restored = root("shipping", "returns")
    state = await RunState.from_string(restored, snapshot)
    (item,) = state.get_interruptions()
    state.approve(item)
    result = await Runner.run(restored, state)
    assert result.last_agent.skills[0].source == "shipping"
    assert ("list_skills" in [t.name for t in model.calls[-1].tools]) == same_document
    assert ("Check status" in str(model.calls[-1].system_instructions)) != same_document
    assert "shipping-marker" in str(model.calls[-1].input)
    assert "returns-marker" not in str(model.calls[-1].input)


@pytest.mark.asyncio
@pytest.mark.parametrize("restore", [False, True])
async def test_audit_requires_unambiguous_checkpoint_owners(restore: bool) -> None:
    @tool(needs_approval=True)
    def authorize() -> str:
        return "approved"

    events: list[ToolEvent] = []
    model = ScriptedModel(
        [
            [function_call("shipping", {}, call_id="transfer")],
            [function_call("authorize", {}, call_id="decision")],
        ]
    )
    desk = Agent(name="Desk", model=model, tools=[authorize])
    shipping = desk.clone(
        name="Shipping" if restore else "Desk",
        experimental={"components": [ToolAudit(events.append)]},
    )
    returns = handoff(desk, tool_name_override="returns")
    route = handoff(shipping, tool_name_override="shipping")
    root = Agent(name="Triage", model=model, handoffs=[returns, route])
    paused = await Runner.run(root, "help")
    if not restore:
        with pytest.raises(UserError, match="cannot distinguish same-name agents"):
            paused.to_state().to_string()
        return

    snapshot = paused.to_state().to_string()
    reversed_root = root.clone(
        handoffs=[
            handoff(shipping.clone(name="Desk"), tool_name_override="shipping"),
            returns,
        ]
    )
    with pytest.raises(UserError, match="cannot distinguish same-name agents"):
        await RunState.from_string(reversed_root, snapshot)
    assert not events


@pytest.mark.asyncio
async def test_nested_reader_does_not_replace_parent() -> None:
    child = ScriptedModel(
        [
            [function_call("read_skill", {"skill_name": "status"}, call_id="first")],
            [assistant_message("checked")],
        ]
    )
    parent = ScriptedModel(
        [
            [function_call("consult", {"input": "check"}, call_id="nested")],
            [function_call("read_skill", {"skill_name": "status"}, call_id="second")],
            [assistant_message("done")],
        ]
    )
    specialist = Agent(
        name="Worker", model=child, skills=[Skill("status", "Check", "child-marker")]
    )
    agent = Agent(
        name="Desk",
        model=parent,
        skills=[Skill("status", "Check", "parent-marker")],
        tools=[specialist.as_tool(tool_name="consult", tool_description="Ask a specialist")],
    )
    await Runner.run(agent, "help")
    assert "child-marker" in str(child.calls[-1].input)
    assert "parent-marker" in str(parent.calls[-1].input)
    assert "child-marker" not in str(parent.calls[-1].input)


@pytest.mark.asyncio
async def test_pending_app_call_cannot_be_redirected_to_a_new_skill_reader() -> None:
    @tool(needs_approval=True)
    def read_skill(skill_name: str) -> str:
        return "application"

    model = ScriptedModel(
        [[function_call("read_skill", {"skill_name": "policy"}, call_id="pending")]]
    )
    base = Agent(name="Support", tools=[read_skill], model=model)
    paused = await Runner.run(base, "help")
    replacement = base.clone(tools=[], skills=[Skill("policy", "Help", "new-source")])
    state = await RunState.from_string(replacement, paused.to_state().to_string())
    state.approve(state.get_interruptions()[0])
    with pytest.raises(UserError, match="pending direct skill"):
        await Runner.run(replacement, state)
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_cancel_during_observed_call() -> None:
    entered = asyncio.Event()
    released = asyncio.Event()
    events: list[ToolEvent] = []

    @tool
    async def wait_for_order() -> str:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()
        return "unused"

    model = ScriptedModel([[function_call("wait_for_order", {}, call_id="cancel")]])
    agent = Agent(
        name="Support",
        model=model,
        tools=[wait_for_order],
        experimental={"components": [ToolAudit(events.append)]},
    )
    task = asyncio.create_task(Runner.run(agent, "start"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert released.is_set()
    assert events == [ToolEvent("start", "Support", "wait_for_order", "cancel")]


@pytest.mark.parametrize("filtered", [False, True])
async def test_handoff_separates_retained_history_from_current_skill_access(filtered: bool) -> None:
    from agents.extensions.handoff_filters import remove_all_tools

    model = ScriptedModel(
        [
            [function_call("read_skill", {"skill_name": "status"}, call_id="old")],
            [function_call("transfer", {}, call_id="switch")],
            [function_call("read_skill", {"skill_name": "status"}, call_id="new")],
            [assistant_message("done")],
        ]
    )
    shipping = Agent(
        name="Shipping", model=model, skills=[Skill("status", "Track a parcel", "shipping-only")]
    )
    returns = Agent(
        name="Returns",
        model=model,
        skills=[Skill("status", "Track a refund", "returns-only")],
        handoffs=[
            handoff(
                shipping,
                tool_name_override="transfer",
                input_filter=remove_all_tools if filtered else None,
            )
        ],
    )
    await Runner.run(returns, "Check both")
    _, before, after, final = model.calls
    assert "returns-only" in str(before.input)
    assert ("returns-only" in str(after.input)) is not filtered
    assert "Track a parcel" in (after.system_instructions or "")
    assert "Track a refund" not in (after.system_instructions or "")
    assert "shipping-only" in str(final.input)
    assert str(final.input).count("returns-only") == int(not filtered)


async def test_resume_does_not_repeat_a_read_in_the_same_response_as_an_approval() -> None:
    events: list[ToolEvent] = []

    @tool(needs_approval=True)
    def submit() -> str:
        return "submitted"

    model = ScriptedModel(
        [
            [
                function_call("read_skill", {"skill_name": "policy"}, call_id="read"),
                function_call("submit", {}, call_id="send"),
            ],
            [assistant_message("done")],
        ]
    )
    agent = Agent(
        name="Desk",
        model=model,
        tools=[submit],
        skills=[Skill("policy", "Check eligibility", "policy-body")],
        experimental={"components": [ToolAudit(events.append)]},
    )
    paused = await Runner.run(agent, "Check and submit")
    assert [(e.phase, e.call_id) for e in events] == [("start", "read"), ("end", "read")]
    state = await RunState.from_string(agent, paused.to_state().to_string())
    (approval,) = state.get_interruptions()
    state.approve(approval)
    await Runner.run(agent, state)
    assert [(e.phase, e.call_id) for e in events] == [
        ("start", "read"),
        ("end", "read"),
        ("start", "send"),
        ("end", "send"),
    ]
    assert str(model.calls[-1].input).count("policy-body") == 1
    assert str(model.calls[-1].input).count("submitted") == 1

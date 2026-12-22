from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from typing_extensions import TypedDict

from .._tool_identity import get_function_tool_lookup_key_for_tool, get_function_tool_qualified_name
from ..exceptions import UserError
from ..tool import FunctionTool, Tool
from ._skills import Skill, SkillBinding, bind_skills


@dataclass(frozen=True)
class ToolEvent:
    """A FunctionTool event. The end phase does not imply business success."""

    phase: Literal["start", "end"]
    agent_name: str
    tool_name: str
    call_id: str


class _Loader(Protocol):
    def bind(self, skills: Sequence[Skill]) -> SkillBinding: ...


@dataclass(frozen=True)
class Contributions:
    loader: _Loader | None = None
    observers: tuple[Callable[[ToolEvent], None], ...] = ()


# TODO: Stabilize the author contract after testing independent implementations and run-wide scope.
class AgentComponent:
    """An internal registration. Only trusted application code can provide behavior."""

    def configure(self) -> Contributions:
        raise NotImplementedError


# TODO: Keep composition experimental while replacement and conflict rules are still evolving.
# Validate composition, replacement, conflicts, lifecycle and resume across multiple real uses
# and review the public API before graduating this setting.
class ExperimentalAgentConfig(TypedDict, total=False):
    """Opt-in agent settings whose contracts may change."""

    components: Sequence[AgentComponent]


def snapshot_experimental(config: ExperimentalAgentConfig | None) -> ExperimentalAgentConfig | None:
    if config is None:
        return None
    if not isinstance(config, dict):
        raise TypeError("Agent experimental must be a dictionary.")
    if any(key != "components" for key in config):
        raise UserError("Unknown experimental setting. Only 'components' is supported.")
    if "components" not in config:
        return {}
    items = config["components"]
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise TypeError("Agent experimental.components must be a sequence.")
    return {"components": tuple(items)}


@dataclass(frozen=True)
class ToolAudit(AgentComponent):
    """Observe only FunctionTool invocations dispatched by the Runner for this agent.

    The synchronous callback receives metadata on a best-effort basis.
    """

    emit: Callable[[ToolEvent], None]

    def configure(self) -> Contributions:
        if (
            not callable(self.emit)
            or inspect.iscoroutinefunction(self.emit)
            or inspect.iscoroutinefunction(type(self.emit).__call__)
        ):
            raise TypeError("ToolAudit.emit must be a synchronous callback.")
        return Contributions(observers=(self.emit,))


@dataclass(frozen=True)
class SkillLoader(AgentComponent):
    """Configure discovery for every direct skill on this agent."""

    catalog: Literal["full", "compact"] = "full"

    def configure(self) -> Contributions:
        if self.catalog not in ("full", "compact"):
            raise UserError("SkillLoader.catalog must be 'full' or 'compact'.")
        return Contributions(loader=self)

    def bind(self, skills: Sequence[Skill]) -> SkillBinding:
        return bind_skills(skills, compact=self.catalog == "compact")


@dataclass(frozen=True)
class ComponentPlan:
    skills: SkillBinding | None
    observers: tuple[Callable[[ToolEvent], None], ...]

    # A sandbox adapter owns these session-bound tools, including the explicit empty selection.
    sandbox_tools: tuple[Tool, ...] | None = None

    def check_tools(self, tools: Sequence[Tool]) -> None:
        if self.skills:
            reserved = {("bare", tool.name) for tool in self.skills.tools}
            if any(get_function_tool_lookup_key_for_tool(tool) in reserved for tool in tools):
                raise UserError("A tool conflicts with a skill tool. Rename the application tool.")

    def check_handoffs(self, names: Iterable[str]) -> None:
        if self.skills:
            reserved = {tool.name for tool in self.skills.tools}
            if not reserved.isdisjoint(names):
                raise UserError("Rename the handoff that conflicts with a direct skill tool.")

    def check_workspace_names(self, names: Iterable[str]) -> None:
        if self.skills and not self.skills.names.isdisjoint(names):
            raise UserError("Direct and workspace skills overlap. Use distinct skill names.")

    def append_instructions(self, prompt: str | None) -> str | None:
        if not self.skills:
            return prompt
        return f"{prompt}\n\n{self.skills.instructions}" if prompt else self.skills.instructions

    def notify(
        self, phase: Literal["start", "end"], agent_name: str, tool: FunctionTool, call_id: str
    ) -> None:
        if not self.observers:
            return
        event = ToolEvent(
            phase, agent_name, get_function_tool_qualified_name(tool) or tool.name, call_id
        )
        for emit in self.observers:
            try:
                emit(event)
            except Exception:
                # Optional observers cannot retry an action or expose callback exceptions.
                continue


def resolve_components(
    skills: Sequence[Skill], components: Sequence[AgentComponent]
) -> ComponentPlan:
    loader: _Loader | None = None
    owner: int | None = None
    observers: list[Callable[[ToolEvent], None]] = []
    for index, component in enumerate(components):
        if not isinstance(component, AgentComponent):
            raise TypeError(f"components[{index}] must be an agent component.")
        contribution = component.configure()
        if contribution.loader is not None:
            if owner is not None:
                raise UserError(
                    f"components[{owner}] and components[{index}] both provide a skill loader. "
                    "Keep only one explicit loader."
                )
            owner, loader = index, contribution.loader
        observers.extend(contribution.observers)
    binding = None
    if skills:
        binding = (loader if loader is not None else SkillLoader()).bind(skills)
    return ComponentPlan(binding, tuple(observers))

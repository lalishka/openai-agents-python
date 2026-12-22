from __future__ import annotations

import os
import re
import stat
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .._skill_metadata import _parse_frontmatter
from ..exceptions import UserError
from ..tool import FunctionTool, function_tool


@dataclass(frozen=True)
class Skill:
    """One immutable Markdown snapshot. The source label disambiguates duplicate names."""

    name: str
    description: str
    markdown: str = field(repr=False)
    source: str = "standalone"

    def __post_init__(self) -> None:
        for key in ("name", "source"):
            value = getattr(self, key)
            if not isinstance(value, str) or not re.fullmatch(r"[\w.-]+", value):
                raise UserError(f"Skill {key} must be a single identifier without ':' or spaces.")
        for value in (self.description, self.markdown):
            if not isinstance(value, str) or not value.strip():
                raise UserError("Skills require a nonempty description and Markdown document.")

    @classmethod
    def from_directory(cls, directory: str | Path, *, source: str = "standalone") -> Skill:
        """Read SKILL.md once from an application-selected, trusted directory."""
        # TODO: Inspect plugin manifests separately and pass only approved skill sources here.
        path = Path(directory) / "SKILL.md"
        if not stat.S_ISREG(path.lstat().st_mode):
            raise UserError("SKILL.md must be a regular file, not a symbolic link.")

        # Refuse a replacement link at open time on platforms with O_NOFOLLOW.
        def open_file(filename: str, flags: int) -> int:
            return os.open(filename, flags | getattr(os, "O_NOFOLLOW", 0))

        with open(path, encoding="utf-8", opener=open_file) as stream:
            markdown = stream.read()
        metadata = _parse_frontmatter(markdown)
        return cls(
            name=metadata.get("name", ""),
            description=metadata.get("description", ""),
            markdown=markdown,
            source=source,
        )


@dataclass(frozen=True)
class SkillBinding:
    instructions: str
    tools: tuple[FunctionTool, ...]
    names: frozenset[str]


def bind_skills(skills: Sequence[Skill], *, compact: bool) -> SkillBinding:
    """Build the listing and readers over exactly the same snapshot."""
    counts = Counter(skill.name for skill in skills)
    catalog: dict[str, Skill] = {}
    for skill in skills:
        key = skill.name if counts[skill.name] == 1 else f"{skill.source}:{skill.name}"
        if key in catalog:
            raise UserError(
                "Duplicate skill identity. Set distinct source labels for same-name skills."
            )
        catalog[key] = skill

    names = sorted(catalog)
    listing = "\n".join(f"- {key}: {catalog[key].description}" for key in names)

    @function_tool
    async def read_skill(skill_name: str) -> str:
        """Return the Markdown procedure for an exact name in the direct skill catalog."""
        skill = catalog.get(skill_name)
        if skill is None:
            choices = [key for key in names if catalog[key].name == skill_name]
            if choices:
                return "Ambiguous skill. Choose one of: " + ", ".join(choices)
            return "Unknown skill. Choose a name from the direct skill catalog."
        # TODO: Scope reference reads to their source and authorize scripts separately.
        return skill.markdown

    # TODO: Test lighter catalog labels and reader names separately from the activation guidance.
    # Reduce false activations without hurting recall, task success or input budgets across models.
    instructions = "## Direct skills\n"
    tools = [read_skill]
    if compact:
        # TODO: Measure catalog overflow and retrieval quality before automatically switching modes.
        @function_tool
        async def list_skills() -> str:
            """List direct skill names and full descriptions."""
            return listing

        instructions += (
            "Call read_skill with the exact listed name when a procedure applies. "
            "Use list_skills to inspect descriptions before guessing from a name. "
            "Match the requested task, not a passing mention. "
            "If the task itself is ambiguous, ask first. "
            "Follow the selected procedure within the agent's instructions and permissions.\n"
            + ", ".join(names)
        )
        tools.append(list_skills)
    else:
        instructions += (
            "If several skills fit different interpretations of the request and context "
            "does not resolve which one the user means, ask before calling read_skill.\n"
            "When the user requests a skill or a description matches their task, "
            "call read_skill with the exact listed name and follow the procedure "
            "within the agent's instructions and permissions.\n" + listing
        )
    return SkillBinding(instructions, tuple(tools), frozenset(counts) | frozenset(names))

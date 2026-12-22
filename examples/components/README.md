# Agent components

A component adds a reusable behavior to an agent. Imagine a support team with two requirements. The agent should consult the team's returns procedure when it needs it. The team should also be able to observe function calls without changing what the agent can do.

```python
from pathlib import Path

from agents import Agent
from agents.components import Skill
from agents.experimental.components import SkillLoader, ToolAudit

root = Path("examples/components")
policy = Skill.from_directory(root / "returns/skills/policy")
support = Agent(
    name="Support",
    instructions="Help customers with their orders.",
    skills=[policy],
    experimental={"components": [ToolAudit(emit=print)]},
)
```

For direct skills alone, use `Agent(name="Support", skills=[policy])`. You only need `Skill` from `agents.components`. The optional `experimental` settings and imports under `agents.experimental` may change as we learn how applications combine components. You can annotate a reusable settings dictionary with `ExperimentalAgentConfig` from `agents.experimental`.

Here the **skill** is the procedure, the **loader** makes that procedure available, and the **observer** receives notifications. The SDK supplies the loader because the agent has a skill. The application still decides which actions to expose, which orders the caller may access and when a refund needs approval.

## Choose a configuration point

| What you want to add | Where it belongs | What the SDK does |
| --- | --- | --- |
| An action such as looking up an order | `tools` | Exposes a callable with its existing checks and approval requirements. |
| A reusable Markdown procedure | `skills` | Advertises its name and description and supplies a reader. |
| A discovery strategy or an observer | `experimental["components"]` | Selects one loader and combines independent observers. |
| A workspace feature such as shell access | `SandboxAgent.capabilities` | Binds the selected capabilities to the sandbox session. |
| Another agent that should take over | `handoffs` | Switches to that agent and its own configuration. |

A tool can perform a refund. A skill can explain when to offer one. Reading a skill never grants permission to call the tool. Keep mandatory controls in application authorization, approvals and guardrails.

## Follow a skill through a turn

1. The application chooses a trusted directory. `Skill.from_directory` reads its regular `SKILL.md` file immediately. The document needs a name and description in its frontmatter. The app can also supply `Skill(name=..., description=..., markdown=...)` from memory.
2. The loader prepares the catalog and its tools together. With the default settings the first model request includes names and descriptions. The body stays out of that request.
3. The model may request `read_skill` with an exact catalog name. The reader returns the complete Markdown snapshot, including frontmatter. It accepts no host paths. A later file edit takes effect when the application creates a fresh snapshot.
4. With the default `run_llm_again` behavior, the next model request includes the tool result. The model can then apply the procedure or ask a follow-up question.

With the default full catalog, the SDK asks the model to read a requested or matching skill and follow its procedure within the agent's existing instructions and permissions. For example, "Where is my refund?" points to a refund lookup. "Rewrite the words refund pending" is an editing request. If the customer just asks for a status and both shipping and returns are possible, the model should ask which one they mean. These are instructions to the model. The SDK does not force a read or enforce the order of operations.

**Choose the stopping policy carefully.** These readers are ordinary function tools. With `tool_use_behavior="stop_on_first_tool"`, a first call to `read_skill` can make the entire document the run's `final_output`. A first call to `list_skills` can return the full catalog. Apply the same care with named stop conditions and custom tool-output handlers. Keep the default if the model should interpret the result before the application displays an answer.

Only supply documents that the model and the intended audience may see. Tool results can enter conversation history, sessions and traces according to the application's settings. Switching agents changes which readers can be called. It does not erase content already in the conversation. This direct reader does not execute scripts, follow references or install a plugin.

## Replace one behavior and keep the rest

```python
from agents.experimental.components import ToolEvent

events: list[ToolEvent] = []
compact = support.clone(
    experimental={"components": [SkillLoader(catalog="compact"), ToolAudit(emit=events.append)]},
)
```

An explicit loader replaces the implicit loader for every direct skill on this agent. Compact discovery initially lists names. It asks the model to match the requested task, check descriptions with `list_skills` when a name is unclear, and ask the user when the task itself is ambiguous. A passing mention alone is not a reason to open a procedure. Compact mode reduces the initial listing. It provides no hard token limit or guarantee of lower total cost. A browse call can leave both the short list and the full descriptions in the next request. Both modes use the same `read_skill` tool. An empty skill list produces no catalog or reader. Two explicit loaders are a configuration error even if they use identical settings.

The SDK snapshots the settings dictionary and the skill and component sequences at construction. Use `clone` to change the configuration. Omitting `experimental` retains all settings. Supplying a dictionary replaces the entire group, so include each observer you want to keep. Use `compact.clone(experimental=None)` to remove explicit settings and return to the default Full loader. Direct skills stay in place. Unknown keys and conflicting loaders fail during construction.

### When two skills have the same name

```python
returns = Skill.from_directory(root / "returns/skills/status", source="returns")
shipping = Skill.from_directory(root / "shipping/skills/status", source="shipping")
desk = support.clone(skills=[policy, returns, shipping])
```

With only one status procedure its name is `status`. With both, the choices are `returns:status` and `shipping:status`. An ambiguous request returns the choices without delivering either document. The unrelated `policy` name stays short. Choose distinct source labels for duplicate names. The label identifies an application-selected source and never selects a filesystem location.

## Observe calls without taking control

`ToolAudit` observes `FunctionTool` invocations that the Runner dispatches for this agent. These include the direct skill readers, the sandbox's `exec_command` and MCP tools that the SDK wraps as functions when your application connects to a server. The server can be remote.

The sandbox's `apply_patch` uses `CustomTool` and produces no `ToolAudit` events. Use run or agent hooks to observe that path. Server-side actions in hosted MCP also fall outside this observer's scope.

Each `ToolAudit` receives a `ToolEvent` with a phase, agent name, tool name and call ID. The callback receives no arguments or results from the observed tool. Use a fast synchronous callback. Multiple observers run in registration order alongside the existing hook system. An ordinary exception from one observer does not stop the next or repeat a tool action.

A start event indicates invocation. An end event can include a call whose error was converted to a tool result. Cancellation or a propagated error may leave a start without an end. An approval denial prevents invocation. Use the payment service's own records to establish whether money moved. A parent observer does not automatically subscribe to the internal calls of a nested agent.

For every run you might save and restore, give agents stable, unique names. Route a saved run to the same agent graph and skill revision that created it. When agents share a name, editing a skill body or changing its source can change which agent receives a pending approval. `RunState` rejects saving or restoring a graph when only traversal order would decide which agent receives the events. The application supplies the callbacks again when rebuilding the agents.

## Combine components with a sandbox

```python
from agents.sandbox import SandboxAgent
from agents.sandbox.capabilities import Shell

desk = SandboxAgent(
    name="Desk",
    skills=[policy],
    experimental={"components": [ToolAudit(emit=print)]},
)
shell_only = desk.clone(capabilities=[Shell()])
minimal = desk.clone(capabilities=[])
```

The sandbox selects filesystem, shell and compaction by default. An explicit capability list selects the whole set, including when it is empty. Adding an observer leaves that selection intact. All three agents above can read the supplied Markdown. The minimal agent gains no shell or filesystem tools from the reader.

Use the sandbox `Skills` capability when the procedure needs files in the workspace. Eager skills are staged through the manifest. The lazy `load_skill` tool returns a staging status and path. The agent still needs an authorized workspace reader to see the file. Keep workspace and direct skill names distinct when combining the two delivery methods.

## Keep file access and execution separate

A procedure may refer to a file such as `references/limits.txt`. In the [package example](package.py), the application selects a small set of files and takes an in-memory snapshot. Only the selected document includes its revision. The optional `read_skill_resource` function tool checks the revision against the active agent's documents. It looks up exact relative names in the snapshot. Model input never becomes a host file path. The revision identifies content and is not a permission grant. Treat every registered text file as visible to the model. Supply bytes for application-only assets. To continue a long file, pass the same revision and path with the returned `next_offset` until it is null.

Reading a script has no side effects. An application can register a separate operation when it trusts the exact program, its template, the requested inputs and the execution environment. The example runs one fixed SQL statement against a new in-memory database. A change to the package or batch size gives the operation a different tool name. The app also checks the grant at dispatch. These are application tools built on the SDK's normal approval mechanism. Registering a skill alone installs neither a filesystem reader nor a command runner.

Create a new `BadgeJob` for each operation and keep it through any approval pause. The example records one result in memory and stops repeated attempts on that instance. It cannot deduplicate across process restarts. Use durable application records to reconcile external effects before retrying them. The demo approves its own synthetic batch. A real application needs an independent approval decision.

## Try it with a live model

The examples use `gpt-6.3-astra` from `examples/components/__init__.py`. Model calls incur API charges and require an account with access to this model. Responses and tool choices can vary. The examples disable tracing and response storage. The refund ledger lives in memory and the sandbox session is simulated. No external payment or sandbox service is involved.

Each module checks for `OPENAI_API_KEY` and the `OPENAI_API_KEY_SOURCE=service-account` marker before starting. Use a shell that loads the service account key and sets the marker together. The marker alone cannot verify a credential's origin. Run the following command from the repository root.

```sh
/bin/zsh -ic '
  [[ "${OPENAI_API_KEY_SOURCE:-}" == "service-account" ]] || exit 78
  uv run python -m examples.components.standalone
'
```

Replace `standalone` with `skill_sources`, `returns_audit`, `sandbox_bridge` or `package` to explore the other component combinations. Use `uv run pytest tests/components` for deterministic checks without a model.

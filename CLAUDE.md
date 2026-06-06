# CLAUDE.md

Per-project guidance for Coworker3. The parent `MyProjects/CLAUDE.md` covers cross-cutting workspace conventions; this file covers what's specific to Coworker3.

## What this project is

Coworker3 is a **generic multi-agent AI coworker** that walks a user through the full lifecycle of an arbitrary "Job" (any task or project). It is the successor to `Coworker2/`, with the following deltas:

- **Dynamic per-job workflow phases** — the Planner defines a `WorkflowDefinition` (e.g. `Discovery → Analysis → Delivery`) per job, instead of a fixed pipeline.
- **ChromaDB** for RAG (vs. numpy in Coworker2), persisted under `chroma_db/` with one collection per job.
- **Document ingestion** for `.txt/.md/.rst/.pdf/.docx`, including recursive directory loading.
- **Manual-task-output flow** for tasks that have no automatable tool path (the system pauses, takes user input, ingests it back into the KB).
- **Plan refinement loop** on `/reject` at the plan-approval stage.
- **Post-execution review gates** (commit `29b063d`) — task gates fire after the work runs, not before.
- A `pytest` suite under `tests/` (167 tests as of last check) and `simulate.py` for non-interactive end-to-end demos with a `--dry-run` mode that requires no API calls.

## Run commands

```bash
# new job (interactive)
python main.py

# session management
python main.py --list                     # list saved sessions
python main.py --load <job_id>            # resume a session
python main.py --load-kb <path>           # ingest a file OR a directory of files
python main.py --list-skills              # list available skills (procedural knowledge)
python main.py --debug                    # verbose logging

# end-to-end demo
python simulate.py --dry-run              # scripted, no API calls (~free)
python simulate.py                        # real OpenAI API calls

# tests
python -m pytest                          # full suite
python -m pytest tests/test_<x>.py -v     # single file
```

The CLI is also installable via `pyproject.toml` as `coworker = "main:main"`.

## Architecture

Three agents in `coworker_agents/` (named `coworker_agents/` — **never** `agents/`, which would shadow the openai-agents SDK):

| Agent | Role | File |
|---|---|---|
| **Orchestrator** | Single user-facing agent. Holds shared `CoworkerContext`, exposes ~21 function tools, manages HITL gates, drives the conversation. Uses **dynamic instructions** (`instructions=` callable) to inject the skill catalog + active skill bodies each turn. | `coworker_agents/orchestrator.py` |
| **Planner** | Service-style (not handoff). Decomposes a job into `PlanWithPhases` via SDK structured output (`output_type=PlanWithPhases`). Receives RAG context from `create_plan`. | `coworker_agents/planner.py` |
| **Expert** | RAG-grounded Q&A over the per-job Chroma collection. Called as the `get_expert_answer` tool, not a handoff. | `coworker_agents/expert.py` |

Around them:

- `models/` — Pydantic v2 models. `JobState` (state machine + persistence), `Plan` / `PlanWithPhases` / `Task` / `WorkflowDefinition`, `HitlGate`.
- `tools/` — `code_executor`, `file_manager`, `document_generator` are real implementations; `tool_registry.py` also tracks **stub** tools (`call_api`, `run_simulation`) that emit a "tool unavailable" message with manual-step fallback instructions.
- `tools/function_tools.py` — `@function_tool` wrappers exposed to the SDK. Every tool's first param is `ctx: RunContextWrapper[CoworkerContext]`.
- `rag/` — `EmbeddingService` (OpenAI), `ChromaVectorStore`, `Retriever` (with chunking, default 500 chars / 50 overlap).
- `skills/` — `SkillRegistry` + `loader.py` (frontmatter parser) + `*.md` skill files. Procedural knowledge loaded on demand; see the **Skills** section below. Not part of the RAG store.
- `storage/session_manager.py` — JSON session save/load, checkpoints, `generate_job_id` (gap-filling sequential IDs).
- `utils/` — `document_reader.read_document`, `iter_supported_files` (recursive, sorted, skips hidden/Office lockfiles via `Path.glob`); `id_generator`; `logger`.
- `context.py` — the `CoworkerContext` dataclass. **The single shared-state object** threaded through every `Runner.run(..., context=ctx)` call. Tools mutate it directly.
- `config.py` — pydantic-settings, reads `.env`. Singleton `config` (don't re-instantiate).

## Two state-machine layers (important — easy to confuse)

Coworker3 has **two distinct phase concepts**. Don't conflate them.

1. **`SystemPhase`** (`models/job.py`) — fixed infrastructure phases of the job state machine: `IDLE → PLANNING → AWAITING_PLAN_APPROVAL → EXECUTING ↔ AWAITING_TASK_APPROVAL → COMPLETED|FAILED`. Transitions are validated against `_PHASE_TRANSITIONS`. Use `JobState.transition_to(SystemPhase.X)`.
2. **Domain phase** (`WorkflowDefinition.phases` + `JobState.current_domain_phase`) — job-specific labels the **Planner** invents per job (e.g. `Preparation → Authoring → Validation` for an SB job; `Discovery → Implementation → Testing` for a coding job). Advanced via `JobState.advance_domain_phase()` or the `advance_phase` function tool.

`SystemPhase` is enforced; domain phases are descriptive metadata (validated only for uniqueness and that every `Task.phase` references a declared phase).

`WorkflowPhase` is kept as a backwards-compatible alias for `SystemPhase` — prefer `SystemPhase` in new code.

## HITL is post-execution

Recent change (commit `29b063d`): **task-level review gates fire after the work runs**, not before. The Orchestrator executes the task, calls `mark_task_complete`, which (for `requires_approval=True`) opens a `REVIEW REQUIRED` gate; the user sees the actual output and responds `/approve` or `/reject [comment]`. Rejection resets the task to `PENDING` and asks the Orchestrator to re-execute.

Two other HITL flows that work differently:

- **Plan-approval gate** (`pending_gate_id == "plan-approval"`) — fires at `AWAITING_PLAN_APPROVAL`. `/reject` triggers `revise_plan` → `planner.refine_plan(plan, feedback)` → re-presented for approval. Loop until approved.
- **Manual task output** — when no tool can do the task, the Orchestrator calls `request_manual_task_output`; the system pauses (`awaiting_manual_output=True`), the user pastes content, the Orchestrator calls `submit_manual_output` (keyword-validates against `expected_outputs` and ingests the response into Chroma). Only then can `mark_task_complete` run.

The Orchestrator's prompt (`_ORCHESTRATOR_INSTRUCTIONS` in `coworker_agents/orchestrator.py`) is the **canonical workflow spec** — when behaviour seems wrong, read that prompt first; the LLM's compliance with it is what drives the system.

## Adding a new tool

1. Implement the logic class in `tools/` (mirror `tools/file_manager.py` shape).
2. Register the tool name in `tools/tool_registry.py:TOOL_REGISTRY` with `is_implemented=True` (stub it with `is_implemented=False` + `manual_steps` if not yet ready — the SDK call will return a graceful "tool unavailable" message).
3. Add a `@function_tool async def …(ctx: RunContextWrapper[CoworkerContext], …)` wrapper in `tools/function_tools.py`. Always check `TOOL_REGISTRY.is_available(name)` first.
4. Add the wrapper to the `tools=[…]` list in `coworker_agents/orchestrator.py:OrchestratorAgent.__init__`.

Stub tools currently in the registry: `call_api`, `run_simulation` (see `TODO.md`).

## RAG pipeline

- **Per-job collection:** `f"{config.chroma_collection_prefix}{job_id}"`, persisted under `chroma_db/`. Ingested via `--load-kb`, `submit_manual_output`, etc.
- **Shared (cross-job) collection:** `f"{config.chroma_collection_prefix}{config.chroma_shared_collection}"` (default `coworker_shared`). Ingested only via `--load-kb-global`. Every job's `Retriever` is constructed with this as its `shared_store`, so retrieval queries primary + shared, merges by ascending cosine distance, and returns top_k overall. Ingest still writes to the per-job store only — the shared KB is read-only to running jobs.
- `Retriever.ingest(text, source)` chunks → embeds via `text-embedding-3-small` (configurable) → stores. `Retriever.retrieve(query, top_k)` returns chunks with their `source` label.
- `Retriever.document_count()` returns primary + shared, so the `create_plan` "skip RAG if KB empty" guard correctly fires only when both are empty.
- `create_plan` queries the KB *before* calling the Planner so stored instructions / domain docs shape the plan. Test this end-to-end with the SB doc in `docs/`.
- `submit_manual_output` re-ingests the user's response with `source=f"manual_output:{task_id}"` so downstream tasks can RAG it. Manual output always lands in the per-job collection — never the shared one.

## Skills (procedural knowledge)

Skills are **whole procedures** ("how to plan an office relocation"), distinct from RAG, which holds **chunked facts**. A methodology must reach the model intact, so skills bypass the vector store entirely.

- **Location:** `skills/*.md`, one file per skill, each with YAML-ish frontmatter (`name`, `description`, `triggers` comma-separated, optional `phase_hint`) above a free-form markdown body. Parsed by a hand-rolled splitter in `skills/loader.py` (no PyYAML dependency).
- **`skills/skill_registry.py`** — twin of `tools/tool_registry.py`. `SkillRegistry.from_directory(config.skills_dir)` scans at startup; malformed/incomplete files are skipped with a warning, never raised. Holds lightweight metadata; bodies load lazily via `Skill.load()`.
- **Discovery is Option B (always-on injection).** The Orchestrator uses **dynamic instructions** (`coworker_agents/orchestrator.py:_build_instructions`, passed as `instructions=` callable to the SDK `Agent`). Every turn it appends (1) the skill **catalog** — descriptions only, cheap — and (2) the full **body** of every currently-active skill. The LLM doesn't have to call a tool to discover skills.
- **Activation:** three function tools — `list_skills`, `load_skill`, `unload_skill`. `load_skill` calls `ctx.activate_skill(name)`; loaded bodies live in `CoworkerContext.active_skills` (name → body) and the names persist on `JobState.active_skill_names`. Capped at `config.max_active_skills` (default 3) to bound prompt budget.
- **Planning integration:** `create_plan` and `revise_plan` pass `list(ctx.active_skills.values())` to `PlannerAgent.generate_plan(..., skill_bodies=)` / `refine_plan(..., skill_bodies=)`, which prepend the procedures to the Planner prompt. So a loaded skill shapes the plan's phases/tasks/dependencies — the deterministic replacement for the old "RAG-accidental" planning.
- **Resume:** `main.py` calls `ctx.rehydrate_skills()` after load, re-reading bodies from disk for each persisted name (dropping any that no longer resolve).
- **CLI:** `python main.py --list-skills` (offline) and the `/skills` slash command (in-session, shows which are active).
- **Toggle:** `config.skills_enabled=False` builds an empty registry → no catalog injection, tools become no-ops.

### Adding a new skill

1. Drop a `skills/<name>.md` file with frontmatter (`name`, `description`, `triggers`, optional `phase_hint`).
2. That's it — it's discovered at next startup. No code change. Verify with `--list-skills`.
3. If it mirrors a Word/PDF source, keep the original in `docs/` as canonical and generate the `.md` from it (don't duplicate maintenance). The two seed skills (`plan_office_relocation`, `plan_service_bulletin`) were derived from the `docs/` originals this way.

## Tests

- pyproject configures `asyncio_mode = "auto"` and `testpaths = ["tests"]`. No need to mark async tests.
- Per-test isolation pattern: `tmp_path` fixtures for filesystem, mocks for OpenAI calls. See `tests/test_document_reader.py` for `pypdf` patching pattern.
- `tests/conftest.py` holds shared fixtures.
- The 154 → 167 test count grew from the `iter_supported_files` directory-load work; the skills system added ~56 more (registry, context, tools, planner, integration) for **223 total**. Keep tests passing before committing.

## Conventions specific to this project

- **Pydantic v2 only.** Use `model_dump()` / `model_dump_json()`, not `.dict()`. `@model_validator(mode="after")` for cross-field validators (see `WorkflowDefinition`, `PlanWithPhases`).
- **Sessions are the source of truth.** Every state mutation goes through `JobState` and ends with `ctx.save()`. The conversation history is also persisted there for resume.
- **Don't add new top-level packages named `agents/`** — collides with the SDK. New agent code goes in `coworker_agents/`.
- **Tools never receive globals.** Everything they need is on `ctx.context`. Keep this discipline; it's what makes resume/checkpointing work.
- **The `requires_approval` field on `Task` defaults to `True`.** Set it `False` only for genuinely safe, reversible operations. The Planner prompt enforces this.
- **`hitl_enabled=False`** in `.env` skips all approval gates — useful for `simulate.py` and CI, but never the default.
- **Do not edit `_ORCHESTRATOR_INSTRUCTIONS` casually.** That prompt is what makes the post-execution gate / manual-output / plan-refinement / skill-loading flows actually work. Treat changes there as behaviour changes, not docs changes. Note the prompt is no longer passed as a static string — `_build_instructions` wraps it to append the skill catalog/bodies, so the SDK `Agent` receives `instructions=_build_instructions` (a callable), not the raw constant.

## Files at the repo root that are NOT part of the system

- `MyCoworkerPrompt.docx`, `fibonacci_module.py`, `test_fibonacci.py` — scratch / demo artifacts. The fibonacci files are generated by `simulate.py --dry-run`. Don't add them to the package.
- `chroma_db/`, `sessions/`, `workspace/`, `output/` — runtime state directories. Gitignored.
- `docs/` — sample knowledge-base documents for `--load-kb`. Currently holds an Airbus Service Bulletin planning guide used to demo RAG-grounded planning.

## Open work

See `TODO.md` for the live backlog. As of last update: stub tools (`call_api`, `run_simulation`), additional ingestion formats (`.csv/.html/.xlsx`), LLM-based manual-output validation, `/phase` slash command, job-completion report generator, and a few quality items (`.gitattributes`, conversation-history trim, session migration test, O(n) cleanup in `domain_phase_summary`).

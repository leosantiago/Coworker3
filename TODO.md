# Coworker3 — TODO

## Done (this session — 2026-04-01)

### Dynamic workflow phases
- `WorkflowDefinition` model: ordered, unique domain phases defined per job by the Planner
- `PlanWithPhases`: extends `Plan` with a `WorkflowDefinition`; validates that every task's `phase` field maps to a declared phase
- `Task.phase`: optional field tagging each task to its domain phase
- `SystemPhase` enum: renamed from `WorkflowPhase` (alias kept for backwards compat)
- `JobState.workflow_definition` + `current_domain_phase` fields persisted to JSON
- `advance_domain_phase()` / `domain_phase_summary()` methods on `JobState`
- Rollback resets `current_domain_phase` to the rolled-back task's phase
- `advance_phase` and `get_phase_status` function tools registered on the Orchestrator
- `get_job_status` now includes the domain phase summary block
- Planner system prompt instructs it to define phases and assign tasks to them

### PDF / Word ingestion
- `utils/document_reader.py`: `read_document(path)` extracts plain text from `.txt`, `.md`, `.rst`, `.pdf` (pypdf), `.docx` (python-docx)
- `main.py --load-kb` updated to use `read_document`; handles unsupported formats and missing libraries gracefully
- `pyproject.toml`: added `pypdf>=4.0.0` and `python-docx>=1.1.0` dependencies

### Manual task output (non-automatable tasks)
- `JobState.awaiting_manual_output` + `pending_manual_task_id` state fields
- `request_manual_task_output` tool: pauses execution and prompts the user to supply outputs
- `submit_manual_output` tool: validates user response against `expected_outputs`, stores it as task result, ingests it into the RAG knowledge base, and unblocks execution
- `mark_task_complete` now also blocks when `awaiting_manual_output` is True
- Orchestrator instructions updated with the manual-output workflow step

---

## TODO

### Testing
- [ ] Write unit tests for `WorkflowDefinition` validators (duplicate phases, empty names)
- [ ] Write unit tests for `advance_domain_phase()` edge cases (no definition, last phase, rollback)
- [ ] Write unit tests for `submit_manual_output` validation logic (empty output, missing keywords)
- [ ] Write unit tests for `document_reader` (txt, pdf, docx, unsupported format, missing file)
- [ ] Write integration tests for the full plan → execute → phase-advance flow using the dry-run simulator
- [ ] Update `simulate.py` to exercise `PlanWithPhases` and the manual-output path

### Features
- [ ] `--load-kb` directory support: ingest all supported files from a folder in one command
- [ ] Additional ingestion formats: `.csv`, `.html`, `.xlsx` (via `openpyxl`)
- [ ] `submit_manual_output` LLM-based validation: use a lightweight model call to semantically verify the user's response covers all `expected_outputs`, not just keyword matching
- [ ] `/phase` CLI slash command: display domain phase summary directly (currently only via `/status` or asking the Orchestrator)
- [ ] Implement the stub `call_api` tool in `tool_registry.py` (HTTP requests to external APIs)
- [ ] Implement the stub `run_simulation` tool in `tool_registry.py`
- [ ] Plan refinement loop: when the user rejects a plan (`/reject`), offer to revise it via `planner.refine_plan()` before re-presenting
- [ ] Job completion report: auto-generate a Markdown summary document at the end of a job listing phases traversed, tasks completed, decisions made, and artifacts produced

### Quality / robustness
- [ ] Add a `.gitattributes` file to enforce LF line endings and avoid CRLF warnings on Windows
- [ ] Conversation history serialisation: handle SDK message types that are not plain dicts more robustly (currently silently skipped)
- [ ] Session migration: handle loading old JSON sessions that pre-date `workflow_definition` / `current_domain_phase` fields (Pydantic defaults handle this, but add an explicit migration test)
- [ ] `domain_phase_summary()` uses `list.index()` twice — replace with a single O(n) pass
- [ ] Cap conversation history length to avoid token-limit errors on very long sessions (trim oldest non-system messages)

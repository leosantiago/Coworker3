---
name: plan_service_bulletin
description: End-to-end methodology for planning Airbus Service Bulletin (SB) production — 3 phases (Preparation/Authoring/Validation) with mandatory vs conditional tasks and complexity-driven effort ranges.
triggers: service bulletin, SB production, airbus SB, plan a service bulletin, RFA, PREPA-DI, authoring phase
phase_hint: Planning
---

# Planning a Service Bulletin (SB) Production

## Purpose

Generate a structured, realistic SB production plan: phases, tasks, inputs,
outputs, dependencies, and effort ranges. SB production has **three main phases**:
Preparation (RSE / PREPA-DI), Authoring (SLU), and Validation. Each phase has
mandatory and conditional activities, with effort ranges that scale with SB
complexity.

## Phase 1 — Preparation (RSE / PREPA-DI workflow)

**Objective:** prepare and validate all technical, configuration, and planning
inputs to reach **Ready for Authoring (RFA)** status.

Key outputs: SB CAD / technical baseline · SBCR (Service Bulletin Concurrent
Requirements) · Prepa Sheet · fully documented SB folder.

| # | Task | Mand./Cond. | Effort |
|---|---|---|---|
| 1.1 | SB Folder Creation (Excel workbook + macro) | Mandatory | ~0.25 h |
| 1.2 | Documentation Download (Effectivity Delta, SBO, TO, TRS, MAS, RDAF, SBCR, Prepa Sheet) | Mandatory | 0.5–1 h |
| 1.3 | SBCR Completion & Configuration Definition (iAMT, eVM exports; check CIN/Effectivity/request consistency) | Mandatory | 1–20 h |
| 1.4 | Electrical Analysis (Pre-Mod / Post-Mod; eDRS, CIRCE, IBM, AIRNAV, AIRINA, iAMT) | Conditional (if electrical impacts) | 1–200 h |
| 1.5 | Mechanical Analysis (PN focus) | Conditional (not done by PREPA-DI Spain) | — |
| 1.6 | Semi-Equipment Analysis | Conditional | 0.25–20 h |
| 1.7 | Equipment Analysis (FIN-based) | Conditional | 0.25–20 h |
| 1.8 | Prepa Sheet Completion | Mandatory | 0.5–2 h |
| 1.9 | Preparation Checklist Completion | Mandatory | 0.5–2 h |
| 1.10 | Cross-Check (X-Check) | Mandatory | 2–80 h |

## Phase 2 — Authoring (SLU workflow)

**Objective:** transform validated preparation inputs into a fully authored SB.

| # | Task | Effort |
|---|---|---|
| 2.1 | Input Reception — RFA confirmation (gate milestone) | ~0.5 h |
| 2.2 | Analysis of Inputs (Prepa Sheet, SBCR, electrical, mechanical, equipment/semi-equipment) | 10–500 h |
| 2.3 | Illustration Management (mockups + final illustrations) | 5–100 h |
| 2.4 | Structural Organization of the SB (config allocation, subtask breakdown, KIT/MATSET, zoning) | 5–60 h |
| 2.5 | Authoring Execution (SAMM DACAS + Arbortext) | 10–500 h |

## Phase 3 — Validation

**Objective:** ensure the SB is technically correct, compliant, and
publication-ready.

| # | Task | Effort |
|---|---|---|
| 3.1 | Auto-Check (technical + linguistic self-review, author checklist) | 10–20 h |
| 3.2 | Official Check (X-check by expert checker, IT check by author) | 10–60 h |
| 3.3 | Quality Control (QC) — full PREPA-DI review; comments may trigger rework loops | 1–100 h |

## How to apply this skill

When generating the SB production plan:

1. **Distinguish mandatory vs conditional** tasks — only add conditional tasks
   when their trigger (electrical/mechanical/equipment impacts) applies.
2. **Estimate effort** from complexity drivers: number of MSNs,
   electrical/mechanical scope, configuration variability.
3. **Track inputs → outputs → dependencies** for every task.
4. **Gate progress** explicitly via the **RFA** milestone (end of Preparation)
   and the validation checks (end of Validation). Authoring cannot start before
   RFA; publication cannot happen before QC passes.
5. Model rework loops at QC (3.3) as a possible return to authoring.

---
name: plan_office_relocation
description: Methodology for planning a corporate office relocation — 6 phases with conditional logic driven by office size, IT complexity, deadline, budget, and remote-work policy.
triggers: office relocation, office move, relocate office, move building, relocate the office, new office
phase_hint: Planning
---

# Planning an Office Relocation

## Scenario

A company needs to relocate its office from one building to another. Produce a
complete relocation plan based on these inputs: **office size, number of
employees, IT complexity, relocation deadline, budget, remote-work policy**.

The plan must include phases, tasks, dependencies, and conditional activities.

## Goal

The relocation must minimise business disruption and ensure:

- employees can continue working
- IT systems remain operational
- equipment is transferred safely
- the new office is fully functional before move-in

The work spans furniture transfer, IT setup, internet installation, employee
communication, packing & logistics, and cleaning & handover.

## Inputs that influence the plan

| Input | Values | Impact |
|---|---|---|
| **Office Size** | `SMALL` (≤30), `MEDIUM` (30–100), `LARGE` (100+) | Larger offices need phased moving waves; large offices need dedicated coordination teams. |
| **IT Complexity** | `BASIC`, `ADVANCED` | `ADVANCED` adds servers, VPN infrastructure, specialised networking, and cybersecurity checks. |
| **Relocation Deadline** | `FLEXIBLE`, `FIXED_DATE`, `URGENT` | `URGENT` allows parallel activities; `FIXED_DATE` requires contingency planning. |
| **Budget** | `LOW`, `STANDARD`, `HIGH` | `LOW` reduces external contractor usage; `HIGH` enables overnight movers and premium support. |
| **Remote Work Policy** | `NO_REMOTE`, `HYBRID`, `FULL_REMOTE_TEMPORARY` | `FULL_REMOTE_TEMPORARY` allows gradual migration; `NO_REMOTE` requires weekend relocation. |

## Constraints

### Business continuity rules (hard ordering constraints)

- Internet must be active **before** employees arrive.
- IT equipment must be tested **before** go-live.
- Employee communication must happen **before** packing starts.
- Security badges must be configured **before** move-in.
- Old office cannot be handed over **before** validation is completed.

### Resource constraints

Available resources: **1 Project Manager, 2 IT Technicians, 1 Office
Coordinator, 1 Logistics Supplier.**

## Required phase structure

### Phase 1 — Preparation
Tasks: confirm move date · inventory office assets · notify employees · assign
move coordinators.
Deliverables: relocation schedule · asset inventory.

### Phase 2 — Infrastructure Setup
Tasks: install internet connection · configure Wi-Fi · prepare workstations ·
test meeting rooms.
**Conditional:** IF IT complexity = `ADVANCED` → add server migration tasks and
VPN validation (and a cybersecurity validation task).

### Phase 3 — Packing And Logistics
Tasks: label equipment · pack desks · organise transport · backup critical systems.
**Dependency:** employee notification must be completed first.

### Phase 4 — Physical Move
Tasks: transfer furniture · move IT equipment · validate arrivals · handle incidents.
**Conditional:** IF remote work = `NO_REMOTE` → schedule weekend migration.

### Phase 5 — Go-Live
Tasks: test connectivity · validate employee access · resolve issues · open office.
Milestone: first operational business day.

### Phase 6 — Closure
Tasks: clean old office · return keys · final supplier review · post-move
feedback survey.

## How to apply this skill

1. Confirm the five inputs with the user before planning.
2. Generate the six phases above as the domain `WorkflowDefinition`.
3. Apply the conditional logic to add/remove tasks based on the inputs.
4. Encode the business-continuity rules as task `dependencies`, not just ordering.
5. Respect the resource constraints when assigning coordinators.

---
task: 2026-12-12-ufactory-850-cell3-docs
date: 2026-12-12
status: open
purpose: UFactory 850 cell 3 at the Forgis hackathon: robot, gripper, F/T sensor, cameras - technical documentation for C03 kitting
tracks: [ufactory-850-arm,gripper-and-ft-sensor]
tags: [ufactory,xarm,gripper,ft]
agents: 0
sources: 0
findings: 0
---

# Research task: UFactory 850 cell 3 at the Forgis hackathon: robot, gripper, F/T sensor, cameras - technical documentation for C03 kitting

## Goal
Technical documentation of the cell the team got for C03 kitting: UFactory 850 (cell "3", gateway 192.168.252.29, cell_api 0.4.0),
so the team knows reach, payload, joint limits, speeds, what joint torque / current and TCP force data exist, and the gripper and
F/T sensor on it (per the kick-off slide the UFactory 850 cells carry OnRobot RG2-FT, RG2-FT beta, or Schunk WSG 50 with F/T;
which one is on cell 3 is to be confirmed with cell_api capabilities()).

## Questions
1. UFactory 850 specs: DoF, reach, payload, repeatability, joint ranges and max speeds, TCP max speed/accel, weight, controller, IO.
2. What the controller exposes: joint torque estimate / motor current / external force estimate, rates (xArm SDK report ports), collision sensitivity.
3. Gripper candidates: OnRobot RG2-FT (stroke, force range, finger F/T, fingertip geometry, proximity), Schunk WSG 50 (stroke, force, speed, finger options), and the F/T sensor model on the WSG cell.
4. Grasping thin plates (10-15 mm terminal blocks) from a crate with these grippers: finger geometry, minimum width, force settings.
5. Safety: collision detection, reduced mode, TCP payload setting.

## Done when
- [ ] Q1-Q5 answered with sources or not-found-after-2-attempts
- [ ] datasheets/manuals saved in pdfs/
- [ ] index.md one-page summary for the team

## Scope
- In: ufactory.cc / docs.ufactory.cc / xArm-Python-SDK GitHub, OnRobot and Schunk product pages and datasheets.
- Out: anything requiring login; buying.

## Prior work to reuse
- ../../../_research/2026-12-10-forgis-hackathon-stack-offline/ (BB's workspace, not in this repo) (cell_api docs), ../../../_analysis/2026-12-11-hackathon-challenges/00-presentation/analysis.md (BB's workspace, not in this repo) (cell list).

## Tracks (agent split)
- ufactory-850-arm: UFactory 850 datasheet, user manual, xArm SDK (torque/current/force fields, report rates), safety (Q1, Q2, Q5).
- gripper-and-ft-sensor: OnRobot RG2-FT, Schunk WSG 50 and its F/T option; thin-part grasping (Q3, Q4).

## Acceptance
- [ ] sources.md lists every URL touched (rt capture / rt save / rt ingest)
- [ ] PDFs and attachments named by the sources are in pdfs/ and attachments/
- [ ] extracts/ holds parsed structured data
- [ ] rt audit green, or every red item has a reason in notes/close-reasons.md
- [ ] rt db built; index.md synthesis written with file:line evidence
- [ ] rt close succeeded (status: closed)

## Artifacts
pages/ text · raw/ HTML · extracts/ parsed · pdfs/ + attachments/ + screenshots/ binaries · candidates/ one .md per item · notes/ per-agent findings, worklists, pending links · research.sqlite database

## Not in git: pdfs/, raw/, pages/

The downloaded manuals (`pdfs/`, about 72 MB) and the scraped pages (`raw/`, `pages/`) are kept out of the repo:
they are third-party documents. Each source's URL is in `sources.md`, to download it again. A copy is kept on the PC
that moved them, in `local-only/research-ufactory-850-cell3-docs/` (git-ignored). The notes, extracts and findings
made from them stay here.

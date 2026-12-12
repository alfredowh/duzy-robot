# Team plan: cable insertion (high level)

What we build and who owns which piece, one section per version. This file holds the **what**, not the **how**: methods, models and parameters live in the ADRs (`_tasks/2026-12-12-c03-kitting/architecture/adr/`) and the plan packages (`_plans/`).

## Versions

| Version | Date | Status | Goal in one line |
|---|---|---|---|
| [v3](#v3--2026-12-12-proposed) | 2026-12-12 | proposed | A live Isaac Sim twin of the cell: the pick is rehearsed in sim and replayed on the real arm; a monitor stops or resyncs when sim and real disagree |
| [v2](#v2--2026-12-12-proposed) | 2026-12-12 | proposed | No scripted reach: the trajectory from plug to socket is computed from the estimated poses |
| [v1](#v1--2026-12-12) | 2026-12-12 | active | Take a cable out, move it to another socket, insert it; insertion runs as a closed loop |

To add a version: add a row above, then a new `## vN` section below **on top of** the older ones (newest first). Leave older sections as they were; say in the new section what changed from the previous one.

---

## v3 (2026-12-12, proposed)

Proposed by alfredo, 2026-12-12; the team has not agreed it yet. Decision record KIT-ADR-006 (PROPOSED); design in
`_analysis/2026-12-12-real2sim-v3-brainstorm/design.md`. For the pitch: concept + partial prototype; v2 is the demo
that must work.

Changed from v2: a digital twin of the cell runs live next to the real cell. Every object is in the twin. The pick
(pick, lift, move above the socket) is rehearsed in the twin first, then the real arm replays it. The plug-in stays with
the closed loop of v1/v2.

```
sync twin <- real (robot state, object poses)
      |
rehearse in sim -> replay on the real arm -> watch: sim vs real
      ^                                          |
      +-------- disagree: resync or stop --------+
```

### Work packages

| # | Package | Output | Owner |
|---|---|---|---|
| 6 | Twin | The scene in Isaac Sim kept in sync with the cell; the same control code drives sim and real | Alfredo, Michael |
| 7 | Disagreement monitor | Sim vs real: agree, resync, or stop | Alfredo |
| 8 | Demo UI | Start/stop, frames from the twin, live status panel (extends the orchestrator UI) | Alfredo |
| 9 | Pitch one-pager | Architecture and NVIDIA stacks used in development and rollout | Alfredo |
| 11 | Cloud GPU on demand | The twin on the Brev GPU only when the laptop is too slow; stops itself when idle | Alfredo |

### Open questions

- v4 = v2 + v3 (v2's poses feed the twin and the monitor): decided once v2's design is known.
- Does the fast stop check need to run on the cell's Jetson? Decided by the null run.

## v2 (2026-12-12, proposed)

Proposed 2026-12-12; Kosma's design is pending, so this section names only the what.

Changed from v1: the reach is no longer scripted. The 6-DoF poses of the plug and of the socket are estimated, and the
trajectory from one to the other is computed from them.

```
estimate poses (plug, socket) -> trajectory A -> B -> execute -> get error
```

### Work packages

| # | Package | Output | Owner |
|---|---|---|---|
| 3 | Estimate pose | 6-DoF pose of the plug and the socket, for the whole task | Kosma |
| 10 | Trajectory from poses | A -> B trajectory from the estimated poses | open |

### Open questions

- Pose accuracy reached, and its output format (shared with v3's monitor).

---

## v1 (2026-12-12)

Source: team whiteboard, 2026-12-12 ([photo](img/plan-v1-whiteboard.jpg)).

### Task

```
take cable out  ->  move between sockets  ->  insert
   (scripted)          (scripted)            (closed loop)
```

### Insertion loop

```
estimate poses ---------------------------------+
      |                                         |
      v                                         v
generate trajectory -> execute ------------> get error
      ^                                         |
      +------------- not yet success -----------+
```

Pose estimation feeds both the trajectory and the error. The loop ends when "get error" reports success.

### Work packages

| # | Package | Output | Owner |
|---|---|---|---|
| 1 | Get error | Success yes/no, plus the 6-DoF error | Michał |
| 2 | Scripted move | Script for "take cable out" and "move between sockets" (estimate 0.5 h) | Bart |
| 3 | Estimate pose | 6-DoF pose of the hole and of the connector | Kosma |
| 4 | Sim setup | The scene in Isaac Sim | Alfredo, Michael |
| 5 | Real setup | The same scene at the real cell | Bart |

### Open questions

- What runs in sim, and what on the real cell?
- Where do training, rollout and rehearsal each happen?
- Scene setup: build the scene in Isaac Sim, then set up the board to match it.
- 3D print a second batch: do we need anything?

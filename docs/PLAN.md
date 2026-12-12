# Team plan: cable insertion (high level)

What we build and who owns which piece, one section per version. This file holds the **what**, not the **how**: methods, models and parameters live in the ADRs (`_tasks/2026-12-12-c03-kitting/architecture/adr/`) and the plan packages (`_plans/`).

## Versions

| Version | Date | Status | Goal in one line |
|---|---|---|---|
| [v1](#v1--2026-12-12) | 2026-12-12 | active | Take a cable out, move it to another socket, insert it; insertion runs as a closed loop |

To add a version: add a row above, then a new `## vN` section below **on top of** the older ones (newest first). Leave older sections as they were; say in the new section what changed from the previous one.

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

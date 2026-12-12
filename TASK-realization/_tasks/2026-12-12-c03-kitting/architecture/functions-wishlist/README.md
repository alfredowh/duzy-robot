# Functions wishlist - TASK-realization

Functions thought up quickly that wait for implementation but were deferred by the owner. They did not carry enough weight to become a
plan task, far less an ADR. Nothing here is a commitment.

- One file per wish: `WISH-NNN-<slug>.md` (3-digit, chronological, never reused), or one list file per part (`NN-<part>.md`) with one
  `## WISH-NNN` entry per wish. Copy `WISH-TEMPLATE.md`; `st add-wish` (SKILL-session-tasks) writes the next file for you.
- Each entry has: a one-line description, the date, the origin (session / prompt) and the state:
  `waiting` | `promoted (<plan task id or ADR id>)` | `dropped (<reason>)`.
- A wish is promoted only on the owner's request (`st promote-wish WISH-NNN --to T5|<ADR id>`); the promotion is recorded in the
  wish, which is then kept, never deleted.

| ID | Wish | Part | State |
|---|---|---|---|

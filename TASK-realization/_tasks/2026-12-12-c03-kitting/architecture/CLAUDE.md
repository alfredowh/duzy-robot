# architecture/ - rules for agents

This folder is the architecture of the project: the whole (`ARCHITECTURE.md`), the parts (`parts/NN-*/README.md`), the decisions
(`adr/`), the file map and the wishlist. Rules (full text in `README.md`):

1. **Decisions go through SKILL-session-adr-write into `adr/`** at once, in the turn the owner gives them. One decision per file,
   `<PREFIX>-ADR-NNN-<slug>.md`, never renumbered, never reused. Amend with a dated `## Amendment N` section; reverse with a new ADR.
2. **After adding or changing an ADR run `python3 architecture/tools/adr-index.py`** (from the project root). Never hand-edit a row of
   `adr/INDEX.md`; hand text only between the `adr-index:keep` markers.
3. **Status vocabulary** (first word of the Status line): PROPOSED, ACCEPTED, IMPLEMENTED, SUPERSEDED, SUPERSEDED-IN-PART, REJECTED.
   ACCEPTED only when the owner decided; PROPOSED for your own idea; IMPLEMENTED only after it is built and checked.
4. **Keep part inventories current**: a commit that adds, renames or deletes a file updates the `parts/NN-*/README.md` row for it;
   check with `python3 architecture/tools/check-inventory.py`.
5. **Keep ARCHITECTURE.md and FILE-MAP.md true**: change them in the same commit as the structure they describe.
6. **Wishes are not tasks and not decisions**: a quick idea the owner does not ask to plan goes to `functions-wishlist/` (`WISH-NNN`);
   promote it only when the owner asks.
7. Never delete ADRs, wishes or archived parts; mark them SUPERSEDED, REJECTED or `dropped (<reason>)`.

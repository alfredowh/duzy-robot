# TASK-realization - what each folder is responsible for

Created 2026-12-12. The part inventories (`parts/NN-*/README.md`) hold the files with STATUS and evidence, and
`tools/check-inventory.py` proves each tracked file is in exactly one part. This file is the map of folders: who owns
them and how each is built and tested.

## How to fill this file

1. Section 0: draw the top-level tree of the project, one line per folder, with the part number that owns it.
2. Section 1: one table row per folder (or group of folders): the owning part and the command that builds or tests it.
3. Update both in the same commit that adds, moves or removes a folder.

## 0. The map

```
<project>/
  architecture/       THIS folder (outside the inventories by rule)
  <folder>/           part NN
```

## 1. Which part owns which folder

| path | part | how built / tested |
|---|---|---|

#!/usr/bin/env python3
# WHAT:   Checks that every tracked file under the configured roots is named by a part inventory (parts/NN-*/README.md).
# RISK:   read-only - runs `git ls-files` (or walks the tree when it is not a git repo) and reads Markdown; writes nothing.
# NEEDS:  python3 (standard library only); git is optional.
"""Inventory completeness check for an architecture folder.

Usage:  check-inventory.py [--untracked] [--arch DIR]

Configuration: architecture.json next to this tools/ folder:
  tree                    project tree, relative to the architecture folder (default ".."; "../.." for docs/03_architecture)
  parts_dir               folder of the parts (default "parts"); each part is parts_dir/NN-<name>/README.md
  inventory.roots         paths (relative to the tree) whose files must be inventoried; [] = nothing to check yet (exit 0)
  inventory.exclude       path prefixes never inventoried (the architecture folder itself is always excluded)
  inventory.statuses      allowed STATUS words (default DEPLOYED, EXPERIMENTAL, REFERENCE, GENERATED, RETIRED)

An inventory row is a Markdown table row whose first column holds backticked tokens and whose second column is a STATUS:
  | `path/to/file` | EXPERIMENTAL | what | evidence |
A token is `path/file` (exact file), `path/dir/` (every file below) or `path/*.h` (fnmatch glob; `*` also crosses `/`).
The MOST SPECIFIC token wins (exact file beats a folder or glob; a longer folder or glob beats a shorter one). Two different parts
with equally specific tokens for one file is an error, as is a file no token matches, and a live row that names no file.
Tokens that start with `../` are REFERENCE material and are not matched. Rows inside fenced code blocks are ignored.

Exit status: 0 = every file is in exactly one part and no live row is empty; 1 = otherwise.
"""
import fnmatch, glob, json, os, re, subprocess, sys

ROW = re.compile(r"^\|([^|]+)\|\s*\**([A-Z]+)\**\s*\|")
DEFAULT_STATUSES = ["DEPLOYED", "EXPERIMENTAL", "REFERENCE", "GENERATED", "RETIRED"]
DEFAULT_EXCLUDE = [".git/", "node_modules/", "__pycache__/"]


def load_config(arch):
    try:
        with open(os.path.join(arch, "architecture.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def list_files(tree, untracked):
    def git(*a):
        return subprocess.run(["git"] + list(a), cwd=tree, capture_output=True, text=True, check=True).stdout.split("\n")
    try:
        out = git("ls-files")
        if untracked:
            out += git("ls-files", "--others", "--exclude-standard")
        return {f for f in out if f}
    except (OSError, subprocess.CalledProcessError):
        found = set()
        for dp, dns, fns in os.walk(tree):
            dns[:] = [d for d in dns if d not in (".git", "node_modules", "__pycache__")]
            for fn in fns:
                found.add(os.path.relpath(os.path.join(dp, fn), tree).replace(os.sep, "/"))
        return found


def matches(token, path):
    if "*" in token:
        return fnmatch.fnmatchcase(path, token)
    if token.endswith("/"):
        return path.startswith(token)
    return path == token


def specificity(token):
    if "*" in token:
        return len(token.replace("*", ""))
    if token.endswith("/"):
        return len(token)
    return 10 ** 6


def load_rows(arch, parts_dir, statuses):
    rows = []
    for readme in sorted(glob.glob(os.path.join(arch, parts_dir, "[0-9][0-9]-*", "README.md"))):
        part = os.path.basename(os.path.dirname(readme))[:2]
        fenced = False
        with open(readme, encoding="utf-8") as fh:
            for n, line in enumerate(fh.read().split("\n"), 1):
                if line.lstrip().startswith("```"):
                    fenced = not fenced
                    continue
                m = None if fenced else ROW.match(line)
                if not m or m.group(2) not in statuses:
                    continue
                for tok in re.findall(r"`([^`]+)`", m.group(1)):
                    rows.append((part, tok.strip(), "%s/README.md:%d" % (os.path.basename(os.path.dirname(readme)), n)))
    return rows


def main(argv):
    arch = os.path.abspath(argv[argv.index("--arch") + 1]) if "--arch" in argv else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cfg = load_config(arch)
    default_tree = "../.." if os.path.basename(arch) == "03_architecture" and os.path.basename(os.path.dirname(arch)) == "docs" else ".."
    tree = os.path.abspath(os.path.join(arch, cfg.get("tree", default_tree)))   # docs/03_architecture: unit root (ADR-015)
    inv = cfg.get("inventory", {})
    roots = [r.strip("/") + "/" if r not in (".", "") else "" for r in inv.get("roots", [])]
    if not inv.get("roots"):
        print("inventory.roots is empty in architecture.json: nothing to check yet (set the roots to enforce)")
        return 0
    statuses = inv.get("statuses") or DEFAULT_STATUSES
    arch_rel = os.path.relpath(arch, tree).replace(os.sep, "/").rstrip("/") + "/"
    excluded = tuple(inv.get("exclude", [])) + tuple(DEFAULT_EXCLUDE) + (arch_rel,)
    allf = list_files(tree, True)
    files = sorted(f for f in list_files(tree, "--untracked" in argv) if f.startswith(tuple(roots)) and not f.startswith(excluded))
    rows = load_rows(arch, cfg.get("parts_dir", "parts"), statuses)
    live = [r for r in rows if not r[1].startswith("../")]
    problems = []
    best = {f: (-1, set()) for f in files}
    for part, tok, where in live:
        spec = specificity(tok)
        hit = [f for f in files if matches(tok, f)]
        if not hit and not any(matches(tok, f) for f in allf):
            problems.append("stale row (names no file): `%s` at %s" % (tok, where))
        for f in hit:
            cur, parts = best[f]
            if spec > cur:
                best[f] = (spec, {part})
            elif spec == cur:
                parts.add(part)
    per = {}
    for f in files:
        owners = best[f][1]
        if not owners:
            problems.append("in no part: " + f)
        elif len(owners) > 1:
            problems.append("in two parts (%s): %s" % (", ".join(sorted(owners)), f))
        else:
            p = next(iter(owners))
            per[p] = per.get(p, 0) + 1
    print("files checked: %d; inventory tokens: %d live, %d reference" % (len(files), len(live), len(rows) - len(live)))
    print("files per part: " + ", ".join("%s=%d" % (p, per[p]) for p in sorted(per)))
    for p in problems:
        print("FAIL " + p)
    print("OK" if not problems else "%d problem(s)" % len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

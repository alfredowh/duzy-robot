#!/usr/bin/env python3
"""Identity of a GR00T checkpoint directory: <name>-<12 hex of sha256 over its small config files and the size+mtime of its weight shards>.
stdlib only. eval_open_loop.py writes it into report.json, serve_policy.sh prints it, policy_client.py's closed-loop gate compares the two,
so a report of checkpoint-500 can never unlock checkpoint-2000.   python3 ckpt_id.py <checkpoint dir>"""
import hashlib
import pathlib
import sys

SMALL = ("config.json", "embodiment_id.json", "processor_config.json", "statistics.json", "model.safetensors.index.json")


def checkpoint_id(path):
    p = pathlib.Path(path).resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"checkpoint directory not found: {p}")
    h = hashlib.sha256()
    for f in SMALL:
        if (p / f).is_file():
            h.update(f.encode() + (p / f).read_bytes())
    for f in sorted(p.glob("*.safetensors")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    if h.digest() == hashlib.sha256().digest():
        raise ValueError(f"{p} holds none of the files of a GR00T checkpoint")
    return f"{p.name}-{h.hexdigest()[:12]}"


if __name__ == "__main__":
    print(checkpoint_id(sys.argv[1]))

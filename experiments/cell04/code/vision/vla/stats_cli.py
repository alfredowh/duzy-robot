#!/usr/bin/env python3
"""GR00T dataset statistics for our NEW_EMBODIMENT config on the n1.6 / n1.7 tags (runs in the line's environment on Brev).
`gr00t/data/stats.py` of n1.7 has --modality-config-path, the one of n1.6.1 does not (main(dataset_path, embodiment_tag) only), so this wrapper imports our config
(which registers NEW_EMBODIMENT) and calls the repo's own generate_stats / generate_rel_stats, identical in both tags.
    uv run python stats_cli.py --dataset-path <train|heldout> --config cell04_gr00t_config.py"""
import argparse
import importlib
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--dataset-path", required=True)
ap.add_argument("--config", required=True)
a = ap.parse_args()
cfg = pathlib.Path(a.config)
sys.path.insert(0, str(cfg.parent))
importlib.import_module(cfg.stem)                                    # registers the modality config under NEW_EMBODIMENT
from gr00t.data.embodiment_tags import EmbodimentTag                 # noqa: E402
from gr00t.data.stats import generate_rel_stats, generate_stats      # noqa: E402

generate_stats(a.dataset_path)
generate_rel_stats(a.dataset_path, EmbodimentTag.NEW_EMBODIMENT)
print("stats written under", pathlib.Path(a.dataset_path) / "meta")

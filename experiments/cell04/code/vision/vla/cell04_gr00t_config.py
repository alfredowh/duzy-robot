"""GR00T N1.7 modality config of cell 04 (UFactory 850, cam1 + cam2, 6 joints + gripper width) - KIT-ADR-010 am.2.

Used as `--modality-config-path` of gr00t/data/stats.py, launch_finetune.py and run_gr00t_server.py. The GR00T tooling imports this file by its
stem, so the name is unique (cell04_gr00t_config) and it registers under EmbodimentTag.NEW_EMBODIMENT (only one such config per process).
It needs the `gr00t` package (Brev); nothing else here imports it, and `modality.json` (same folder) is the matching dataset-side file.

Keys match meta/modality.json written by prepare_dataset.py:
  video   cam1, cam2            current frame only (delta [0])
  state   joints (6, rad), gripper (1, m)        absolute, current reading (delta [0])
  action  joints (6, rad)  RELATIVE to the current joints (GR00T converts; the dataset stores absolute next-joint targets)
          gripper (1, m)   ABSOLUTE target width
  action horizon 16 (delta 0..15) = the SO100 example of the n1.7-release tag, about 1 s at the cell's ~15 Hz dataset rate.
If you change the horizon, regenerate the statistics: finetune.sh runs gr00t/data/stats.py every time, so just run it again.
"""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

ACTION_HORIZON = 16

cell04_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["cam1", "cam2"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["joints", "gripper"]),
    "action": ModalityConfig(
        delta_indices=list(range(0, ACTION_HORIZON)),
        modality_keys=["joints", "gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(cell04_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)

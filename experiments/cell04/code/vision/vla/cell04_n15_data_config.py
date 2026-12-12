"""GR00T N1.5 data config of cell 04 (n1.5-release tag): the N1.5 equivalent of cell04_gr00t_config.py (N1.5 has no register_modality_config; it takes a
data_config CLASS, `--data-config cell04_n15_data_config:Cell04DataConfig`, with this folder on PYTHONPATH - the scripts set it).
Copied from the So100DualCamDataConfig + So100DataConfig of gr00t/experiment/data_config.py at that tag (video crop/resize/colour jitter, min-max
normalisation of state and action, GR00TTransform) with our keys: video cam1, cam2; state joints (6), gripper (1); action joints (6), gripper (1); language
annotation.human.task_description. Actions are ABSOLUTE targets here (N1.5's data config has no relative-action representation); horizon 16.
Needs the gr00t package of the N1.5 environment; nothing else imports this file. WRITTEN ONLY: not run (no install allowed in this task)."""
from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoColorJitter, VideoCrop, VideoResize, VideoToNumpy, VideoToTensor
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform


class Cell04DataConfig(BaseDataConfig):
    video_keys = ["video.cam1", "video.cam2"]
    state_keys = ["state.joints", "state.gripper"]
    action_keys = ["action.joints", "action.gripper"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self):
        return ComposedModalityTransform(transforms=[
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(apply_to=self.video_keys, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes={k: "min_max" for k in self.state_keys}),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes={k: "min_max" for k in self.action_keys}),
            ConcatTransform(video_concat_order=self.video_keys, state_concat_order=self.state_keys, action_concat_order=self.action_keys),
            GR00TTransform(state_horizon=len(self.observation_indices), action_horizon=len(self.action_indices), max_state_dim=64, max_action_dim=32),
        ])

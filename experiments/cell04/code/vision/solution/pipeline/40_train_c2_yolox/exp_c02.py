"""YOLOX experiment file of the C2 detector (KIT-ADR-008 am.2: Apache-2.0 detector, NOT Ultralytics). 6 classes, COCO-style input.

Used as `python -m yolox.tools.train -f exp_c02.py ...` ON the Brev instance (needs the YOLOX clone, `pip install -v -e .`).
Env: C2_DATA (dataset root, default ~/c02/c2_data), C2_MODEL (s | nano, default s), C2_EPOCHS (default 100), C2_INPUT (default 640).
Dataset layout (written by merge_coco.py):  <C2_DATA>/annotations/instances_{train,val}.json, <C2_DATA>/{train,val}/<images>
Deployment size: nano is for a busy Jetson Orin Nano (CPU/RAM shared with the cell); s is the default for accuracy.
NOTE: the nano branch here sets only depth/width; the official yolox_nano also needs depthwise convs (exps/default/yolox_nano.py), so its
COCO checkpoint does not load into it. P.T5 used s.
"""
import os

from yolox.exp import Exp as MyExp

CLASSES = ("sfp_plug", "sc_plug", "plug_holder", "port_a_cage", "port_b_adapter", "board")


class Exp(MyExp):
    def __init__(self):
        super().__init__()
        model = os.environ.get("C2_MODEL", "s")
        self.depth, self.width = (0.33, 0.50) if model == "s" else (0.33, 0.25)  # yolox-s / yolox-nano
        if model == "nano":
            self.act = "silu"
        size = int(os.environ.get("C2_INPUT", "640"))
        self.num_classes = len(CLASSES)
        self.input_size = self.test_size = (size, size)
        self.multiscale_range = 3
        self.data_dir = os.path.expanduser(os.environ.get("C2_DATA", "~/c02/c2_data"))
        self.train_ann, self.val_ann = "instances_train.json", "instances_val.json"
        self.max_epoch = int(os.environ.get("C2_EPOCHS", "100"))
        self.warmup_epochs = 3
        self.no_aug_epochs = 10
        self.eval_interval = 5
        self.data_num_workers = 4
        self.exp_name = "c2_yolox_" + model
        # synthetic + few real frames: keep the strong augmentation on, but no flip (ports are chiral on the board)
        self.flip_prob = 0.0

    # YOLOX's COCODataset defaults to the image folders train2017 / val2017; merge_coco.py and pullout_c2.py write train/ and val/.
    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        from yolox.data import COCODataset, TrainTransform
        return COCODataset(data_dir=self.data_dir, json_file=self.train_ann, name="train", img_size=self.input_size,
                           preproc=TrainTransform(max_labels=50, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob), cache=cache, cache_type=cache_type)

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset, ValTransform
        return COCODataset(data_dir=self.data_dir, json_file=self.val_ann, name="val", img_size=self.test_size,
                           preproc=ValTransform(legacy=kwargs.get("legacy", False)))

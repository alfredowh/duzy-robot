# 40_train_c2_yolox - the C2 detector (KIT-ADR-008 am.2)

YOLOX-s (or nano) detector, 6 classes (`classes.txt`): sfp_plug, sc_plug, plug_holder, port_a_cage, port_b_adapter, board.
Trained on Brev on the synthetic COCO set (stage 30, `code/vision/synth` `to_coco` output) plus a few hand-labelled real frames.

| File | Where | What |
|---|---|---|
| `merge_coco.py` | laptop (stdlib) | synth COCO + hand-label COCO -> `c2_data/` in the layout of `exp_c02.py`; fails on an unknown class name |
| `exp_c02.py` | Brev | YOLOX Exp: 6 classes, depth/width of s or nano, env `C2_*` |
| `train.sh` | Brev | clone YOLOX, licence gate, `pip install -v -e .`, train, export ONNX (decoded boxes) + `c2.json` |
| `../40_train_c2_yolox.sh` | laptop | copies data + this folder to the instance, runs `train.sh`, brings `c2.onnx` back to `local-only/models/c2/` |

## Hand-label hook
Frames come from stage 11 (`local-only/episodes_frames/<episode>/cam1|cam2/`) or from `c1`/live captures. Label them in any tool that exports COCO
json (CVAT, Label Studio, Roboflow-free: `labelme` + a converter) with exactly the class names of `classes.txt`; then
`python3 merge_coco.py --synth <synth coco dir> --hand <labels.json> --out local-only/c2_data`.
With 5 or more hand images, half of them form the validation set (real domain), the rest trains with the synthetic data.

## Export command (ONNX, on the instance)
```
python3 tools/export_onnx.py --output-name c2.onnx -f exp_c02.py -c YOLOX_outputs/c2_yolox_s/best_ckpt.pth --opset 11 --decode_in_inference --no-onnxsim
```
`--decode_in_inference` bakes the grid decode into the graph, so the Jetson server (`../jetson/c2_detect.py`) only needs score filter + NMS.
Input `images` (1,3,640,640) float32, BGR, 0-255, letterbox pad 114 (YOLOX convention, no mean/std).

## Licence check (KIT-ADR-008 am.2: Apache-2.0 / MIT / BSD only, no Ultralytics)
- Verified OFFLINE here: nothing about YOLOX itself (no network was allowed, no copy of the repo on this PC). What is verified is our own side:
  `exp_c02.py`, `merge_coco.py` and the ONNX post-processing in `../jetson/c2_detect.py` do not import or vendor Ultralytics code; the server
  uses only numpy / cv2 / onnxruntime.
- Stated by the project (from memory of its repo, to verify): code Apache-2.0 (Megvii-BaseDetection/YOLOX, `LICENSE`). `train.sh` enforces it:
  it stops with exit 3 unless the first lines of the cloned `LICENSE` say "Apache License".
- TO VERIFY by a person before shipping: (1) the weights `yolox_s.pth` / `yolox_nano.pth` of release 0.1.1rc0 are covered by the same Apache-2.0
  (the repo ships no separate weights licence; they were pretrained on COCO, whose images carry Flickr licences: CC BY 2.0 style, annotations CC BY 4.0);
  if the owner wants no COCO lineage, train from scratch (`-c` omitted, expect lower accuracy with few real frames); (2) the pip dependencies the
  install pulls (`requirements.txt`: torch BSD, opencv Apache-2.0, pycocotools BSD/FreeBSD, loguru MIT, thop MIT, tabulate MIT, onnx Apache-2.0, onnxsim Apache-2.0);
  (3) the RT-DETR alternative (lyuwenyu/RT-DETR, Apache-2.0) if YOLOX accuracy is not enough.
- Not verified: that `tools/export_onnx.py` still has the flags above in the cloned HEAD (`python3 tools/export_onnx.py -h` on the instance; pin `YOLOX_REF`
  to the commit that worked).

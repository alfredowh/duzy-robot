#!/usr/bin/env bash
# Train the C2 YOLOX detector ON the Brev instance and export ONNX. Run it THERE (stage 40 wrapper: ../40_train_c2_yolox.sh copies and calls it).
#   bash train.sh [s|nano]      env: C2_DATA=~/c02/c2_data  C2_EPOCHS=100  C2_BATCH=16  YOLOX_REF=main
# Steps: clone Megvii-BaseDetection/YOLOX, REFUSE unless its LICENSE is Apache-2.0, pip install -v -e ., fetch the COCO-pretrained weights,
# train with exp_c02.py (6 classes; no -o: on the shared L40S the occupy flag grabs ~18 GB next to the vLLM container), export ONNX with decoded boxes (--decode_in_inference) to out/c2.onnx + out/c2.json.
# The weights are the project's published checkpoints (trained on COCO): see README.md for the licence status and what to verify.
set -euo pipefail
MODEL="${1:-s}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${C2_WORK:-$HOME/c02/yolox_work}"
export C2_DATA="${C2_DATA:-$HOME/c02/c2_data}" C2_MODEL="$MODEL" C2_EPOCHS="${C2_EPOCHS:-100}"
mkdir -p "$W" && cd "$W"
[ -d YOLOX/.git ] || git clone https://github.com/Megvii-BaseDetection/YOLOX.git
cd YOLOX && git checkout "${YOLOX_REF:-main}" -q
if ! head -n 5 LICENSE | grep -qi "Apache License"; then
  echo "LICENCE CHECK FAILED: YOLOX/LICENSE is not Apache-2.0. Stop; tell the owner (KIT-ADR-008 am.2)." >&2; exit 3
fi
echo "licence ok: $(sed -n 1,4p LICENSE | tr '\n' ' ')"
python3 -m pip install -q -r requirements.txt
# `pip install -v -e .` fails at commit 6ddff48 with a current pip (setup.py backend has no PEP 660 build_editable hook): use the clone on PYTHONPATH
python3 -m pip install -q tqdm
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -c "import yolox" || { echo "yolox not importable" >&2; exit 5; }
WTS="yolox_${MODEL}.pth"
[ -f "$W/$WTS" ] || curl -L -sS -o "$W/$WTS" "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/$WTS"
[ -s "$W/$WTS" ] || { echo "weights download failed: $WTS" >&2; exit 4; }
[ -d "$C2_DATA/annotations" ] || { echo "MISSING: $C2_DATA (run merge_coco.py first)" >&2; exit 2; }
python3 -m yolox.tools.train -f "$HERE/exp_c02.py" -d 1 -b "${C2_BATCH:-16}" --fp16 -c "$W/$WTS"
CK="YOLOX_outputs/c2_yolox_${MODEL}/best_ckpt.pth"
mkdir -p "$W/out"
# input name images (1,3,S,S) float 0-255 BGR; output (1, N, 5+6): cx cy w h obj cls0..cls5 in input pixels (decoded)
python3 tools/export_onnx.py --output-name "$W/out/c2.onnx" -f "$HERE/exp_c02.py" -c "$CK" --opset 11 --decode_in_inference --no-onnxsim
cp "$HERE/classes.txt" "$W/out/classes.txt"
printf '{"model":"yolox-%s","classes":%s,"input":[1,3,%s,%s],"input_name":"images","format":"yolox-decoded","preproc":"bgr 0-255 letterbox pad 114"}\n' \
  "$MODEL" "$(python3 -c "import json;print(json.dumps(open('$HERE/classes.txt').read().split()))")" "${C2_INPUT:-640}" "${C2_INPUT:-640}" > "$W/out/c2.json"
echo "DONE c2: $W/out/c2.onnx $W/out/c2.json"

"""Build Cosmos3-Nano-Sim-Transfer edge- or blur-control requests from Isaac Sim stills.

One request per still: the still is letterboxed to the 480-tier canvas, the control (Canny edge, or Gaussian blur
that also carries the colour layout) is computed AFTER the resize (as the framework guide requires), and written as a
static control clip of --frames frames.
Output: <work>/controls/<control>/<cam>_<stem>.mp4, <work>/requests.jsonl (one request per line, one model
load for the whole batch), <work>/manifest.jsonl (letterbox parameters for collect.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from common import CANVASES, DEFAULT_ASPECT, EDGE_PRESETS, Letterbox, write_static_video

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--cam", default="cam2", choices=["cam1", "cam2"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--ids", default="", help="comma list of frame stems, e.g. 000000,000083")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--frames", type=int, default=1, help="static clip length (1 or 1+4k)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--control", default="edge", choices=["edge", "blur"])
    ap.add_argument("--edge", default="medium", choices=list(EDGE_PRESETS))
    ap.add_argument("--blur-kernel", type=int, default=31, help="odd Gaussian kernel on the canvas (recipe default 31)")
    ap.add_argument("--prompt-file", type=Path, default=None)
    args = ap.parse_args()

    aspect = DEFAULT_ASPECT[args.cam]
    cw, ch = CANVASES[aspect]
    prompt_file = args.prompt_file or HERE / "prompts" / f"{args.cam}.txt"
    prompt = " ".join(prompt_file.read_text().split())
    low, high = EDGE_PRESETS[args.edge]

    stems = sorted(p.stem for p in (args.dataset / args.cam).glob("*.jpg"))
    if args.ids:
        stems = [s for s in args.ids.split(",") if s]
    else:
        stems = stems[args.start :]
        if args.limit:
            stems = stems[: args.limit]

    args.work.mkdir(parents=True, exist_ok=True)
    n = 0
    with (args.work / "requests.jsonl").open("w") as rq, (args.work / "manifest.jsonl").open("w") as mf:
        for stem in stems:
            src = cv2.imread(str(args.dataset / args.cam / f"{stem}.jpg"), cv2.IMREAD_COLOR)
            if src is None:
                raise SystemExit(f"cannot read {stem}")
            lb = Letterbox.fit(src.shape[1], src.shape[0], cw, ch)
            rgb = lb.apply(src)
            if args.control == "edge":
                ctl_img = cv2.cvtColor(cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), low, high), cv2.COLOR_GRAY2BGR)
            else:
                ctl_img = cv2.GaussianBlur(rgb, (args.blur_kernel, args.blur_kernel), 0)
            name = f"{args.cam}_{stem}"
            ctrl = (args.work / "controls" / args.control / f"{name}.mp4").resolve()
            write_static_video(ctrl, ctl_img, args.frames, args.fps)
            req = {
                "name": name,
                "model_mode": "video2video",
                "prompt": prompt,
                "resolution": "480",
                "aspect_ratio": aspect,
                "num_frames": args.frames,
                "max_frames": args.frames,
                "fps": args.fps,
                "autoregressive": True,
                "num_steps": 4,
                "guidance": 1.0,
                "control_guidance": 1.0,
                "shift": 5.0,
                "num_first_chunk_conditional_frames": 0,
                "share_vision_temporal_positions": True,
                "emphasize_control_in_prompt": False,
                "negative_metadata_mode": "none",
                "negative_prompt_keep_metadata": False,
                "show_control_condition": False,
                "show_input": False,
                "prompt_upsampling": False,
                "num_video_frames_per_chunk": args.frames,
                "num_conditional_frames": 0,
                args.control: {"control_path": str(ctrl)},
            }
            rq.write(json.dumps(req) + "\n")
            mf.write(json.dumps({"name": name, "cam": args.cam, "stem": stem, "control": args.control,
                                 "letterbox": lb.to_dict()}) + "\n")
            n += 1
    print(f"prepared {n} requests in {args.work} (canvas {cw}x{ch}, frames {args.frames}, control {args.control})")


if __name__ == "__main__":
    main()

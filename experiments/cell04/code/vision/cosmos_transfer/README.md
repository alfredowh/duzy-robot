# cosmos_transfer - sim-to-real augmentation of the Isaac Sim bench frames (KIT-ADR-010 am.5, am.6)

Cosmos Transfer step of the NVIDIA pipeline: the Isaac Sim Replicator stills of `bench-pullout-synth-v1` are re-rendered
to look like the real cell cameras, with the scene geometry fixed by an edge control, so the COCO / bench labels stay valid
and C1/C2 can train on synthetic + transferred + real images.

## Model choice (no Hugging Face token)

The owner has no Hugging Face token. Checked on 2026-12-13 with anonymous requests (`curl -r 0-0`, sources in
`_research/2026-12-13-cosmos-transfer/`):

| Repo | `gated` | weight file without token | usable |
|---|---|---|---|
| nvidia/Cosmos-Transfer1-7B | auto | 401 (`edge_control.pt`) | no |
| nvidia/Cosmos-Transfer2.5-2B | auto | 401 (`general/edge/...ema_bf16.pt`) | no |
| nvidia/Cosmos-Guardrail1 (default guardrail) | auto | 401 | no, switched off with `--no-guardrails` |
| **nvidia/Cosmos3-Nano-Sim-Transfer** | false | 206 (transformer shard, VAE) | **yes** |
| nvidia/Cosmos3-Nano (text tokenizer, rev e59a53c) | false | 206 | yes |
| Wan-AI/Wan2.2-TI2V-5B (Wan2.2_VAE.pth, rev 921dbaf) | false | 206 | yes |

Third-party re-uploads of the gated Transfer1/2.5 weights exist on the Hub; they were NOT used (that would work around the gate).

**Model:** `nvidia/Cosmos3-Nano-Sim-Transfer` (NVIDIA, released 2026-10-20), 16B-parameter Mixture-of-Transformers,
post-trained and causal-distilled (4 steps) from Cosmos3-Nano for exactly this job: photorealistic RGB from simulator
controls (depth, segmentation, edge or blur) plus a text prompt, "while the underlying simulation and its ground-truth state
remain unchanged". Checkpoint 32 GB (bf16). Successor of the Cosmos-Transfer line in the Cosmos3 family.

**Licence:** model weights OpenMDW 1.1 (https://openmdw.ai/license/1-1/; "ready for commercial or non-commercial use");
cosmos-framework code OpenMDW-1.1 (SPDX headers); Wan2.2 VAE and Qwen3Guard Apache-2.0.

**Controls supported:** edge, blur, depth, segmentation (one per request). Used here: **edge** (Canny, framework preset
`medium` = 100/200, computed after resizing to the model canvas as the guide requires). Depth/segmentation of the Isaac
run were not needed and `vision-servo-l40s` was not touched.

**Style reference images:** not supported. Sim-Transfer runs with zero real RGB conditioning; the real cycle-pull frames
were used only to write the prompts (`prompts/`) and for the side-by-side images below.

**Hardware:** the model card lists Blackwell and Hopper; the framework's environment page says "Ampere or later". It ran
on the A100 80 GB (Ampere, sm_80) of `vision-cosmos-a100` with the native framework in eager mode, see the numbers below.

## Pipeline

Stills are not video: every still becomes its own one-frame request (`num_frames: 1`, output `vision.jpg`), so no
appearance or geometry leaks between unrelated frames. All requests of a batch go in one JSONL file = one model load.

1. `prepare.py` - letterbox the still into the 480-tier canvas (cam2 4:3 -> 736x544, cam1 16:10 -> 832x480 with side
   bars), Canny edge on the resized image, static control clip, `requests.jsonl` + `manifest.jsonl` (letterbox window).
2. `run_infer.sh` - `python -m cosmos_framework.scripts.inference` (seed 2025, 4 steps, guidance 1, `--no-guardrails`,
   no torch.compile), in tmux on the GPU host.
3. `collect.py` - crop the letterbox window out of the generated frame and resize it back to the source size
   (1024x768 / 1920x1200); file names unchanged, so every label file is reused unchanged.
4. `geom_check.py` - labels against the transferred images, with numbers (below).
5. `side_by_side.py` - synthetic | transferred | real.

### Commands

Instance: Brev `vision-cosmos-a100` (massedcompute_A100_sxm4_80G, 1x A100-SXM4-80GB, 14 vCPU, 98 GB RAM, driver 595.91,
about 1.72 USD/h), user `shadeform`. Brev ssh alias after `brev refresh`: `vision-cosmos-a100`.

```bash
# laptop: code, data and real reference frames to the host
tar cf - -C TASK-realization/code/vision cosmos_transfer | ssh vision-cosmos-a100 'mkdir -p ~/ct && tar xf - -C ~/ct'
tar cf - -C TASK-realization/local-only/datasets bench-pullout-synth-v1 | ssh vision-cosmos-a100 'mkdir -p ~/ct/data && tar xf - -C ~/ct/data'

# host, once: framework (cosmos-framework ec05337b), checkpoint 32 GB, opencv (no token; about 5 min)
bash ~/ct/cosmos_transfer/setup_remote.sh

# per batch
cd ~/ct/cosmos_transfer
python3 prepare.py --dataset ~/ct/data/bench-pullout-synth-v1 --cam cam2 --work ~/ct/work/full --frames 1
bash run_infer.sh ~/ct/work/full ~/ct/gen/full
python3 collect.py --work ~/ct/work/full --gen ~/ct/gen/full --out ~/ct/out/bench-pullout-synth-v1-cosmos
python3 geom_check.py --dataset ~/ct/data/bench-pullout-synth-v1 --transferred ~/ct/out/bench-pullout-synth-v1-cosmos --cam cam2 --report ~/ct/report/full
python3 side_by_side.py --dataset ~/ct/data/bench-pullout-synth-v1 --transferred ~/ct/out/bench-pullout-synth-v1-cosmos --cam cam2 \
  --stems 000083,000249,000415,000498 --real ~/ct/real/2026-12-13-cycle-pull-0022/cam2/r{1,2,3}_1_approach1.jpg --out side_by_side_cam2.jpg --width 360
python3 finalize.py --dataset ~/ct/data/bench-pullout-synth-v1 --out ~/ct/out/bench-pullout-synth-v1-cosmos --meta meta.json
```

`setup_remote.sh` is the corrected form of the setup that ran (the run first used `--exclude "assets/*" "images/*"`,
which hf rejects; the checkpoint was then downloaded again with one `--exclude` per pattern).
`examples/` also holds the provenance of the full cam2 run: `full_cam2_inference_config.json`,
`full_cam2_setup_args.json`, `full_cam2_cam2_000000_sample_args.json` / `_sample_outputs.json`, both `timing.json`.
`examples/` holds one generated request (`request_cam2_000000.json`, the spec the framework reads, one JSON object per
line of `requests.jsonl`) and its manifest line (letterbox window).

## Smoke test: 8 cam2 frames (000000, 000083, ..., 000581), 2026-12-13

Run: `vision-cosmos-a100`, A100-SXM4-80GB, driver 595.91, cosmos-framework ec05337b, torch from the `cu130-train`
group, eager. 8 one-frame requests = 32 s wall including the model load (model on GPU: about 23 GB).

### Geometry check (`geom_check.py`)

Pass rule fixed before the first run: small objects (sfp_plug, sc_plug, plug_holder, port_a, port_b) bbox shift
median <= 2 px and p90 <= 4 px, keypoint-patch shift median <= 2 px.

The first metric was phase correlation of the grey crops. It failed its own sanity check on the transferred images:
the model changes colours and often inverts contrast (a light-grey Isaac holder becomes dark, the black board top
becomes light), and phase correlation then locks onto a wrong peak (sfp_plug median 4.2 px with edge F1 0.94 and the
boxes visibly on the objects). The shift is therefore measured by edge-chamfer alignment (offset in +-12 px that best
aligns the Canny edges of the two crops); its baseline (synthetic vs its own letterbox round trip) is 0 px on all 40
annotations. Phase numbers are kept in `geom_check.json` (`phase_px`).

| Variant (8 frames) | small-object bbox shift median / p90 / max | keypoint shift median / p90 | edge F1 @3 px (ceiling 0.95-1.00) | rule |
|---|---|---|---|---|
| **edge, prompt v1 (`prompts/cam2.txt`)** | **0 / 0 / 1.0 px** | **1.0 / 5.2 px** | 0.89-0.94 | **pass** |
| edge, prompt v2 (`prompts/cam2_v2_rejected.txt`) | 0 / 0 / 3.2 px | 1.0 / 12.5 px | 0.87-0.94 | pass |
| blur (Gaussian 31) | 2.2 / 9.4 / 15.0 px | 2.2 / 7.3 px | 0.18-0.55 | fail |

Chosen: edge control, prompt v1. Blur lets the model move and reshape the holders and the plug (F1 0.18-0.55), so its
labels would be wrong. Prompt v2 (explicit colours) did not keep the board top black either and leaked "orange" onto a
holder, with a worse keypoint p90.

**Known limitation:** an edge map carries no colour, so object colours follow the prompt and the model's prior, not the
cell: the black board area under the tape often comes out light grey and the grey holders sometimes dark. Geometry is
preserved; colour realism is partial. For C1/C2 this is still useful as appearance augmentation (lighting, texture,
noise, lens look), mixed with the plain synthetic and the real frames.

## Full run (edge control, prompt v1, seed 2025), 2026-12-13

### cam2: 660 / 660 frames

660 requests in one model load: **635 s wall = 0.96 s per frame** (including about 20 s model load; A100 80 GB,
eager, peak GPU memory about 55 GB). Geometry check over all 660 frames: **pass**.

| Category | n | bbox shift median / p90 / max (px) | edge F1 median (round-trip ceiling) | phase_px median (reference only) |
|---|---|---|---|---|
| sfp_plug | 596 | 0 / 1.0 / 12.0 | 0.908 (0.966) | 2.3 |
| sc_plug | 660 | 0 / 1.0 / 2.2 | 0.875 (0.994) | 3.9 |
| plug_holder | 1320 | 0 / 1.0 / 2.2 | 0.920 (0.984) | 3.8 |
| port_b | 77 | 1.0 / 5.1 / 11.2 | 0.923 (0.980) | 1.6 |
| board | 660 | 0 / 0 / 1.0 | 0.911 (0.982) | 1.0 |
| **small objects (rule)** | 2653 | **0 / 1.0 / 12.0** | | |
| **keypoint patches (rule)** | 3124 | **1.0 / 2.0 / 17.0*** | | |

\* 16.97 (shown as 17.0) is the ceiling of the +-12 px search (sqrt(2) x 12): no alignment found in that patch (few
edges), not a measured shift. All shifts are in SOURCE pixels; one canvas pixel is 1.39 source px for cam2 and 2.5 for
cam1. The transferred cam2 images are generated at 736x544 and upscaled 1.39x to 1024x768, so their effective
resolution is below the source; keep this in mind for keypoint training.

Baseline (synthetic vs its own letterbox round trip) shift: median 0, p90 0, max 11.2 px over 3317 boxes; the max values
(port_b, sfp_plug) are small crops at the image border where the chamfer search is ambiguous even without the model.

### cam1: 660 frames generated, geometry FAILED (not label-valid)

660 requests, 634 s wall (0.96 s per frame). cam1 (1920x1200, 16:10) is letterboxed into the 16:9 canvas 832x480 with
side bars, i.e. scaled by 0.4: the small objects are only a few canvas pixels wide.

| | n | shift median / p90 / max (px) | edge F1 median (ceiling) |
|---|---|---|---|
| small objects (rule: <= 2 / <= 4) | 3866 | 1.4 / 8.2 / 17.0 | |
| keypoints (rule: median <= 2) | 9458 | 2.2 / 12.0 / 17.0 | |
| port_a | 648 | 9.1 / 14.9 / 17.0 | 0.74 (0.92) |
| sfp_plug | 578 | 1.4 / 5.1 / 14.4 | 0.75 (0.90) |
| plug_holder | 1320 | 1.0 / 2.2 / 15.6 | 0.84 (0.92) |
| board | 660 | 0 / 1.0 / 1.4 | 0.83 (0.92) |

Maxima of 17.0 are the search ceiling (see the cam2 note). In canvas pixels the cam1 numbers are 2.5x smaller (the
same rule is about twice as strict as for cam2), but port_a, median 9 px = about 3.6 canvas px, is a real failure.
cam1 fails the rule fixed in advance, so its images are kept only as `cam1_unverified/` in the output (no `cam1/`
folder, so no loader picks them up with the cam1 labels). Not investigated further (time box); likely causes are the
0.4 scale and the model redrawing small, low-contrast parts (port_a). A cam1 retry would tile or crop the board region.

## Output

`local-only/datasets/bench-pullout-synth-v1-cosmos/` (main checkout, not in git, 234 MB):
`cam2/` 660 transferred images (same names and size 1024x768 as the source), `cam1_unverified/` 660 (geometry failed),
`bench_labels.jsonl`, `bench_meta.json`, `meta.json`, `coco/`, `frames/` copied unchanged (bench_labels byte-identical),
`cosmos_meta.json` (model, prompts, timing, geometry summary; built from `examples/cosmos_meta_input.json` by
`finalize.py`), `reports/reports_small/` (full `geom_check.json` of the
smoke variants and both full runs).

## Side by side (synthetic | transferred | real)

![cam2 side by side](images/side_by_side_cam2.jpg)

Labels on a transferred frame (left: Isaac Sim, right: transferred with the unchanged COCO boxes and keypoints):

![overlay](images/overlay_cam2_000166.jpg)

**Finding for the synthetic generator:** the side-by-side shows that the biggest remaining gap is in the Isaac scene,
not in rendering style: on the real cam2 the foreground is the brown gripper plate with a printed logo, the hall is
strongly overexposed, and the board is black with grey tape; the Isaac frames have a black foreground plate and a white
dome. Cosmos keeps the Isaac geometry, so it cannot add what the scene lacks.

## Next steps

1. Re-train C1/C2 on the mix (load only the cam2 COCO files: `bench_labels.jsonl` and `coco/cam1_*` still point at
   `cam1/`, which is absent in the cosmos set on purpose): real frames + `bench-pullout-synth-v1` + `bench-pullout-synth-v1-cosmos/cam2` (same COCO
   files; the transferred images can replace or double the synthetic ones), and compare against the synthetic-only run
   on the real validation frames.
2. Fix the scene items above in the Isaac generator, then re-run this pipeline (about 11 min of A100 for 660 frames).
3. cam1: retry with a crop or tile around the board before letterboxing, then re-check geometry.

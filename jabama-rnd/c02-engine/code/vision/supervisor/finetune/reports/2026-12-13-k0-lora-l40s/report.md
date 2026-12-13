# K0 LoRA v1 served on the L40S: measured (KIT-ADR-008 am.7 / am.8), 2026-12-13

The live `cosmos-reason-vllm` on `vision-servo-l40s` was restarted at 01:50 UTC with the README command (same image v0.35.0, port, cache
mount and `--gpu-memory-utilization 0.55` as before, plus `--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules
k0-holder-v1=/adapters/k0-holder-v1`). `/v1/models` lists `nvidia/Cosmos-Reason1-7B` and `k0-holder-v1`. `cosmos_check.holder_state` reads
`COSMOS_HOLDER_MODEL` (default: the base model; `test_cosmos_check.py` 14 passed with the variable unset). One live call with
`COSMOS_HOLDER_MODEL=k0-holder-v1` and no explicit model answered FULL 5/5 with the trained reason sentence, so the environment path reaches the
adapter.

Eval: `eval.py --data local-only/datasets/k0-holder-eval-ext-v1 --base http://127.0.0.1:8000/v1 --tuned http://127.0.0.1:8000/v1
--tuned-model k0-holder-v1 --tuned-name lora_on_l40s` (tunnel to the L40S), base and tuned in ONE run against the SAME server, every call through
`holder_state` (5 votes, supermajority 4). Full table: `eval_numeric_base_lora_on_l40s.md` / `.json`.

## Result

| set | n (FULL / EMPTY) | numeric nearest-reference | base Cosmos-Reason1-7B (L40S) | LoRA k0-holder-v1 (L40S) |
|---|---|---|---|---|
| the 14 held-out frames of the v1 report | 14 (8 / 6) | 13/14 = 0.93 | 12/14 = 0.86 | **14/14 = 1.00** |
| new frames (adaptive-0051, -0056, -0104) | 24 (11 / 13) | **24/24 = 1.00** | 16/24 = 0.67 | 22/24 = 0.92 |
| new frames without `above` | 14 (11 / 3) | **14/14** | 11/14 | 12/14 |
| extended = 14 + new | 38 (19 / 19) | **37/38 = 0.97** | 28/38 = 0.74 | 36/38 = 0.95 |
| extended without `above` | 28 (19 / 9) | **27/28** | 23/28 | 26/28 |

Every vote of the tuned model was 5/5 (no "no supermajority"). Median latency of one `holder_state` call (5 votes): base 2.0 s, LoRA 6.1 s
on the L40S (A100: 2.2 s / 4.8 s). The LoRA call stays under the 10 s per-call limit but with less margin than on the A100.

**Recommendation: none.** The brief's condition (tuned >= numeric on the extended set) is not met: 36/38 vs 37/38. On the original 14 the
tuned model wins by one frame (13/14 -> 14/14), on the 24 new frames the numeric check wins by two. Both are one- or two-frame differences on
small sets; the honest reading is that the two are tied within noise and the tuned model makes different mistakes. KIT-ADR-008 amendment 7
(numeric check decides K0) is unchanged; nothing was edited there. The adapter is served and can be switched on by environment when the owner
decides.

## Where they differ

- Tuned model wrong (both FULL frames, both 5/5 EMPTY), numeric right:
  - `adaptive-0051 r1_1_approach1_jacref`: plug seated, gripper above it, a HAND in the lower left of the crop (the Jacobian reference was
    taken while someone reached into the cell). The training set teaches "a hand is over the board ... EMPTY" (the `hand` reason), so the
    adapter seems to read "hand in view" as EMPTY even when the plug stands in the holder. A real failure mode to fix in v2 training data.
  - `adaptive-0104 r1_3_put_back`: plug seated after the put-back, its orange cable draped across the holder. Not a picture the training set
    has.
- Numeric wrong: `cycle-pull-0033 r2_0_hover` (hand over the empty holder, d_full 26.86 vs d_empty 26.92, a coin toss; known from the v1 report).
- Base wrong 10 times: says FULL for an empty holder 8 times (lift_up 0051 / 0104, the plug held a few mm above the holder, the plug lying
  next to it) and EMPTY for 2 full ones (0032 r1_0_hover, 0038 clear_approach_r1_1).

## Base model on the LoRA-enabled server

The base model scored 12/14 on the original 14 here, vs 10/14 (twice, reproduced) on the same L40S before the restart and 13/14 on the A100.
The only change on the L40S is the server restart with `--enable-lora` (same weights snapshot 375e2400, same prompt). So enabling LoRA support
changes the base model's answers on knife-edge frames (vLLM uses other kernels with LoRA enabled). K1-K4 keep using the base model on this
server: their behaviour can shift slightly too; this has not been measured.

## New labels (eval only)

`../../labels_real_eval_ext.csv`: 27 cam1 frames of the real runs after the freeze (adaptive-0051 grasp + Jacobian probe, adaptive-0056
pull-out probe + put-back, adaptive-0104 grasp + put-back); adaptive-sim-* are simulation and excluded. Labelled by looking at the zoomed
right-holder crop with the labels_real.csv policy; 3 DROP (gripper pressing a tilted plug in, a hand covering the holder), 24 used. New flag
`above`: the plug held upright a few mm above the empty holder (just pulled out, or aligned for the put-back), labelled EMPTY. The strict
labels_real.csv policy would DROP the put-back variant of this picture, so every table above is also given without them. These rows must
never go into labels_real.csv (build_dataset.py trains on every row outside HOLDOUT_RUNS). `eval.jsonl` of the run was written before two
flags were refined (jacref `gripper` -> `gripper hand`, put_back -> `cable`); the labels themselves did not change.

## Not done / open

- The tuned model has not been measured inside a live K0 round (only offline frames).
- A v2 adapter would need real frames with a hand next to a FULL holder and with the cable across it; the 24 new frames are an eval set and
  are not used for training.

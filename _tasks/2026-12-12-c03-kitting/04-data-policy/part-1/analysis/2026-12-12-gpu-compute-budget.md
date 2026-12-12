# GPU compute budget: GR00T training and Isaac Sim (2026-12-12)

Author: alfredo, with Claude (Opus 5.5) on PC eeschner. Status: PROPOSED (team, not BB).
Purpose: where to train GR00T and run Isaac Sim, and what the Brev hackathon credit buys.

## Inputs

- Brev hackathon credit: about USD 1,000, redeemed into org `alfredowijaya-6e2f59-hq` (team captain: alfredo). The figure was
  stated by alfredo; read the actual balance in the Brev console before you plan around it.
- Local machine (alfredo): 2x RTX PRO 6000 (96 GB each). One GR00T fine-tuning run of 30,000 steps took about 18 h.
- Brev instance `duzy-gpu` (Crusoe `l40s-48gb.1x`, 1x L40S, USD 1.74/h), currently STOPPED. Start it with `brev start duzy-gpu`.
- Prices: from `brev search gpu`, 2026-12-12 10:40. They change, so look them up again before you launch anything.

## Findings

1. **About 18 h for 30k steps is normal on 2x RTX PRO 6000.** NVIDIA's reference run (20k steps, batch 96) takes 4-8 h on
   8x L40S. One RTX PRO 6000 is very roughly 1.5-2x an L40S, so 30k steps should take about 12-24 h. Checking GPU load and
   video decoding is still worthwhile (see Recommendations), but there is no large slowdown to find.
2. **One 30k-step run on Brev costs about USD 110-180, so the credit pays for 5-9 runs.**

   | Brev type | GPUs | USD/h | est. time | USD/run | runs per USD 1,000 |
   |---|---|---|---|---|---|
   | AWS `g7e.12xlarge` | 2x RTX PRO Server 6000 | 9.94 | ~18 h | ~180 | ~5 |
   | Crusoe `l40s-48gb.4x` | 4x L40S | 6.96 | ~18 h | ~125 | ~8 |
   | Crusoe `l40s-48gb.8x` | 8x L40S | 13.92 | ~8-10 h | ~110-140 | ~7-9 |

   The times are estimates: they assume 1 RTX PRO 6000 is about 1.5-2 L40S and that multi-GPU scaling is good.
   RTX PRO 6000 is offered on Brev only through AWS, at the high price. 8x L40S costs the least per run and finishes fastest.
3. **Isaac Sim / Replicator needs an RTX-class GPU** (L40S, L40, RTX 6000 Ada, RTX PRO). A100 and H100 cannot run it.
   1x L40S on Crusoe costs USD 1.74/h, so 100 h costs about USD 175. The cheapest L40S on the list (massedcompute,
   USD 1.18/h) cannot be stopped, so it is a poor fit for work that starts and stops.
4. On the local machine a run costs only electricity (about 25 kWh per 18 h run), so there is no limit on the number of runs.

## Recommendations (for planning)

- Train GR00T on the local 2x RTX PRO 6000 by default.
- Use the Brev credit for (a) Isaac Sim / Replicator scenes and data generation on `duzy-gpu`, and (b) a second training
  configuration in parallel on Crusoe 8x L40S, only while the local machine is busy.
- Suggested split of USD 1,000: about 300 for Isaac Sim (about 150 h on 1x L40S), about 500 for 4 parallel GR00T runs on
  8x L40S, and about 200 kept back for debugging, mistakes and disk.
- Evaluate checkpoints at 10k and 20k steps. If results have stopped improving, shorter runs cut each run's cost by 30-60%.
- Speed checks for a run: `nvidia-smi` during training (GPU use should stay above about 80%), the PyAV video-decode patch from
  NVIDIA's GR00T guide, more data-loader workers, a bigger batch (96 GB per card), and a frozen visual backbone.
- Stop Brev instances right after use. Idle GPUs use up the credit; stopped instances still cost a little for disk.

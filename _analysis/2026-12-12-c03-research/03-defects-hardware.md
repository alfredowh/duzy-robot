# Defects, inspection and hardware

## Hardware
**UFactory 850**: repeatability ±0.02 mm, payload 5 kg, reach 850 mm, TCP ≤1 m/s. Flange ISO 9409-1-50-4-M6. (Through cell-api servo: 0.5 rad/s cap.)
**WSG 50-110**: stroke 110 mm (55/jaw), force 5–80 N, 420 mm/s, repeatability ±0.005–0.03 mm, built-in grip states (HOLDING / NO PART / LOST PART).

**Width gauge = best non-visual check.** Close at 5–10 N, read `gripper_state()["width"]`:
- nominal ~5.2 mm (if real terminal blocks lying flat; measure ours!)
- +0.3 mm → flash/swelling; ~2x → **double pick**; ~0 → miss
- expect ~0.05–0.1 mm usable resolution; calibrate with printed 5.0/5.2/5.5 mm gauges
- missing metal (0.5–1.5 g of 5 g) → not visible in width; a 0.01 g scale (~€20) would catch it

## Terminal blocks
Phoenix PT 2,5: 5.2 x 48.6 x 35.3 mm. WAGO 2002-1201: 5.2 x 48.5 x 39.5 mm, 5.1 g. 4 mm² variants 6.2 mm wide.
Lying flat they show the 48x35 face; only 5.2 mm tall. **Our challenge blocks may be bigger 3D-printed stand-ins: measure on day 1.**

| Defect | Size | Best detector |
|---|---|---|
| Wrong colour | whole part | Lab colour stats, diffuse light |
| Missing clamp / screw | 4–8 mm | top / entry view, weight |
| Short shot (missing latch/rib/corner) | 1–5 mm | backlit silhouette, multi-view |
| Broken DIN foot / latch | 3–5 mm | silhouette |
| Crack | 0.1–0.3 mm wide, 2–10 mm long | low-angle light, ≥20 px/mm |
| Flash / burr | 0.1–0.5 mm | silhouette edge, width gauge |
| Warp | 0.3–1 mm over 48 mm | silhouette straightness, width |
| Missing marker / burn speck | 0.2–10 mm | diffuse light, anomaly map |
Black parts are hardest (low contrast, kill IR depth).

## Anomaly detection (image AUROC)
- PatchCore 99.6% MVTec AD (full shot), ~90% Real-IAD. EfficientAD ~99%, 2 ms. Dinomaly 99.6% / 98.7% VisA.
- **AnomalyDINO** (DINOv2 patch kNN, no training) 96.6% MVTec from **1 good image** → ideal for hackathon.
- Zero-shot: WinCLIP 91.8, AnomalyCLIP 91.5, MuSc 97.8.
- Small defects in big images (MVTec AD 2): SOTA < 60% AU-PRO → **crop tight**.
- VLMs on MMAD: GPT-4o 74.9% → use VLM to explain, not to gate.
- Library: `anomalib` (PatchCore, EfficientAD, Dinomaly, AnomalyDINO), ONNX/OpenVINO export.

Recommended gate: colour (Lab) → width gate → one-class model per colour per fixed view (20–50 good parts) → threshold for **zero false accepts**. One-class = handles never-seen defects by design.

## Pixels per mm
Need ≥3 px across a flaw (2 px absolute min).
- Overhead 600 mm FOV / 1920 px = 3.2 px/mm → 2 mm defect ≈ 6 px (marginal), cracks invisible. At 640x480 recordings: ~1 px/mm → useless for defects.
- Inspection station 60x50 mm FOV / 2448 px = ~40 px/mm → 2 mm = 80 px, 0.2 mm crack = 8 px.
- Models resize to 224–448 px → crop to part or tile.

## Bin picking (RGB only)
6-DoF grasp nets (AnyGrasp, Contact-GraspNet) need point clouds → poor fit (thin, black parts, no depth here).
Do: SAM 2 / YOLO-seg masks → top-down grasp across short axis, Z from known table height → thin chamfered printed fingertips → pick most isolated part (clearance ≥ finger + 3 mm). If none isolated: push/sweep to singulate. Verify every pick with grip state + width.
Pitfalls: hand-eye calib < 1 mm, finger vs bin walls (shallow bins 30–40 mm), stacked parts → double picks, specular grey PLA, lighting drift.

## 3D-printed inspection station
- Nest with chamfered lead-ins, 0.3 mm clearance → fixed pose → stable per-view model.
- Backlight (LED under 1.5–2 mm white PLA) + black shroud → silhouette metrology.
- Dome (diffuse) for colour/missing features; low-angle ring 10–30° for cracks/burrs; shroud ambient light.
- 4 views (J6 rotation or cheap turntable), regrasp to see hidden faces. Grey card in view for white balance.
- ~3–6 s per part.

# Grippers for UFactory 850 cell 3 (C03 thin terminal blocks) - summary

Status: RG2-FT and WSG 50 body from primary datasheets; Schunk F/T option and RG2-FT (beta) NOT documented in sources found.
Cell gripper unconfirmed: check cell_api capabilities() / gripper_state().

## Specs
| Item | OnRobot RG2-FT (v1.3 datasheet) | Schunk WSG 050-110 (manual 05.00, catalog) |
|---|---|---|
| Stroke / min-max width | 0-100 mm total, adjustable; resolution 0.1 mm, repeatability 0.1-0.2 mm, backlash 0.2-0.6 mm | 55 mm per finger, 110 mm total (0 mm min); repeatability +-0.03 mm; resolution 1.09 um |
| Grip force | 3-40 N adjustable | 5-80 N (120 N overdrive; min 5 N only at 5 mm/s) |
| Speed | 55-184 mm/s (typ 110); grip time 0.04-0.11 s for 8 mm | 5-420 mm/s; accel 100-5000 mm/s2 |
| Payload | 2 kg force fit, 4 kg form fit | 0.4 kg recommended (catalog; manual says 0.8) |
| Weight | 0.98 kg; 219x149x49 mm; IP54 | 1.15-1.2 kg; IP20; max finger length 170 mm, 0.3 kg per finger |
| Fingers | Custom fingertips possible (STEP on product page); default finger thickness fixed in software, compensate for custom tips | Interchangeable fingers; options ABF WSG32/50-DV (strain-gauge force-measurement finger) or GV (plain) |
| Sensing | One 6-axis F/T per finger, 150 Hz. Fxy 20 N / Fz 40 N / Txy 0.7 Nm / Tz 0.5 Nm capacity; noise-free resolution 0.1 N (Fxy), 0.4 N (Fz), 0.008 Nm (Txy), 0.005 Nm (Tz); nonlinearity <2% FS; 200% overload. Proximity per finger 0-100 mm, 2 mm precision, 12% non-linearity, 150 Hz. Grip and slip detection. | Gripper has no built-in F/T; "with F/T" sensor model on the cell is unknown (not found); DV finger gives grip-force feedback only |
| Interface | cell_api gripper_move(width, force), gripper_state() | Ethernet/Profinet/CAN; force and speed per command |

## Best for thin plates (10-15 mm)
- RG2-FT: lower minimum force (3 N, fine for 10-20 g parts), per-finger F/T plus proximity gives contact, slip and presence feedback. Preferred if on the cell. Caveat: 100 mm stroke and thick body make crate-wall approaches tight; fingertip geometry (thickness, length) is only in datasheet drawings (pages 5-9, images, not read).
- WSG 50: more stroke and speed, 0.03 mm repeatability, but 5 N floor and no sensing; adequate for a 10-20 g part, slower to give feedback.
- Grasp: pinch the 10-15 mm thickness (edge grasp across the plate), not the footprint; open to ~25-30 mm, lower with fingers straddling the part, close at low force (RG2-FT 5-8 N, WSG 5-10 N; a 20 g part needs well under 1 N friction force). Because parts touch, approach so fingers enter the gap from the free side or from the crate side; slide the part against a crate wall or a neighbour to create a pinch gap; thin or chamfered fingertip inserts (steel or hard plastic, 2-3 mm) help reach between touching plates; verify with gripper_state grip_detected and width (expect ~10-15 mm +- 0.5 mm; width outside this band = miss or double pick -> reject).
- Use width after closing as a free thickness measurement (RG2-FT 0.1 mm resolution, WSG 1 um but limited by compliance); use it to detect a double grasp.

## Weighing a 10-20 g block
- Weight = 0.098-0.196 N. RG2-FT tangential channel Fxy noise-free resolution 0.1 N per finger (two fingers sum, about 0.07 N): SNR about 1.4-2.8 at best, well below the 2% FS (0.4 N) nonlinearity and grip-force cross-talk. Fz (grip normal) 0.4 N resolution: useless.
- Conclusion (estimate, not a vendor claim): cannot weigh absolutely. A tared differential check (same pose, closed gripper empty vs loaded, average 1-2 s = 150-300 samples, arm static) may separate a 20 g part from empty at roughly 1-2 sigma only. A missing metal insert (about 1-3 g = 0.01-0.03 N) is not detectable by weight. Use vision/proximity or width instead.
- state()["wrench"] is the arm (flange/TCP) estimate, whose resolution is not in this track; the xArm track covers it. Fingertip F/T are not necessarily passed through cell_api; verify what the API exposes.

## Sources
- https://onrobot.com/en/products/rg2-ft-gripper (page; links datasheet, STEP)
- https://onrobot.com/storage/datasheets/rg2-ft/datasheet_rg2-ft_v1.3_en.pdf
- https://osnastik-robots.ru/f/wsg50.pdf (WSG 50 manual 05.00, mirror)
- https://www.hmkdirect.com/images/1_products/actuators___robotcs/cobots/schunk/wsg/wsg_cataligue.pdf (Schunk catalog)
- https://schunk.com/de/en/gripping-systems/parallel-gripper/wsg/wsg-050-110-p/p/000000000000306122

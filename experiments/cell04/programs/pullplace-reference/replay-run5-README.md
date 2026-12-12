# 2026-12-12-21-replay-run5

Replay of the taught run `experiments/cell04/_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-16-teach-run5` (KIT-ADR-004), mode key poses.

- Command line: `replay.py experiments/cell04/_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-16-teach-run5 --speed 0.15 --lin-speed 0.01 --force-limit 1000000 --force-jump 0 --yes`
- Operator: pc2b; PC pc2b-ThinkBook-15-G4-IAP
- Cell: UFactory_850_3 (label 04), host 192.168.252.29:5560
- Start / end: 2026-12-12T18:04:48.326+01:00 / 2026-12-12T18:08:14.065+01:00
- Code: copy in `code/` (`code/VERSION.txt`: git sha 339fd87463e8e70e8a082370e674f3a333ade9bb, dirty True, cell_api 0.4.0)
- Result: ok
- Steps: 28 (7 gripper events); polls: 4259 at about 21.4 Hz
- Recorder episode: UFactory_850_3-20261212-180450 (record_stop: UFactory_850_3-20261212-180450: 199.2 s, kept, success; uploaded to gcs:hackathon-nvidia/UFactory_850_3/UFactory_850_3-20261212-180450/)
- Parameters: speed 0.15 rad/s, lin speed 0.01 m/s, servo scale 1, force limit 1e+06 N

Per step:
  - start: ok, 0.7 s, max force 61.9 N, final error {'max_joint_deg': 0.00043713210688081606}
  - gripper_move: ok, 1.0 s, max force None N, final error None
  - pre_connector1: ok, 31.3 s, max force 673.3 N, final error {'max_joint_deg': 0.011645472534871741}
  - approach1: ok, 6.3 s, max force 61.1 N, final error {'max_joint_deg': 0.008790453461806411}
  - grasp1: ok, 0.6 s, max force 59.9 N, final error {'max_joint_deg': 0.0021959058181590992}
  - gripper_move: ok, 1.1 s, max force None N, final error None
  - pull_out: ok, 1.1 s, max force 37.1 N, final error {'max_joint_deg': 0.004282528609597995}
  - lift_up: ok, 1.8 s, max force 39.9 N, final error {'max_joint_deg': 0.007911066606167269}
  - align_j6: ok, 23.7 s, max force 73.2 N, final error {'max_joint_deg': 0.015600152064309123}
  - lin_pre_insert: ok, 14.6 s, max force 68.0 N, final error {'max_joint_deg': 0.010764378131940096}
  - lin_at_port2: ok, 18.3 s, max force 66.3 N, final error {'tcp_mm': 0.06318992720459163, 'max_joint_deg': 0.016911548384951573}
  - insert: ok, 25.9 s, max force 66.0 N, final error {'tcp_mm': 0.029787779715953394, 'max_joint_deg': 0.008032302463934994}
  - lin_insert_final: ok, 1.6 s, max force 65.6 N, final error {'tcp_mm': 0.12644101184363504, 'max_joint_deg': 0.030892945615967674}
  - lin_insert_deep: ok, 1.3 s, max force 41.6 N, final error {'tcp_mm': 0.05299746486513525, 'max_joint_deg': 0.007506377897844013}
  - gripper_move: ok, 0.4 s, max force None N, final error None
  - lin_retreat_up: ok, 1.8 s, max force 22.4 N, final error {'tcp_mm': 0.05986749477090262, 'max_joint_deg': 0.009022679893586844}
  - gripper_move: ok, 0.6 s, max force None N, final error None
  - lin_regrasp: ok, 0.2 s, max force 22.6 N, final error {'tcp_mm': 0.049522820099080184, 'max_joint_deg': 0.005006528661619347}
  - lin_press_1: ok, 1.4 s, max force 24.2 N, final error {'tcp_mm': 0.10894908877498415, 'max_joint_deg': 0.018059020165513712}
  - lin_press_2: ok, 0.1 s, max force 11.8 N, final error {'tcp_mm': 0.0531128112926157, 'max_joint_deg': 0.0030761464474444926}
  - gripper_move: ok, 0.6 s, max force None N, final error None
  - gripper_move: ok, 0.4 s, max force None N, final error None
  - lin_press_3: ok, 1.2 s, max force 28.0 N, final error {'tcp_mm': 0.07471077261389406, 'max_joint_deg': 0.005493179639982755}
  - gripper_move: ok, 0.7 s, max force None N, final error None
  - lin_release: ok, 0.1 s, max force 16.8 N, final error {'tcp_mm': 0.03230072648744089, 'max_joint_deg': 0.0032580002340960824}
  - lin_retreat_up2: ok, 2.4 s, max force 22.6 N, final error {'tcp_mm': 0.03851842542305761, 'max_joint_deg': 0.006475019333172088}
  - lin_retreat: ok, 32.6 s, max force 62.3 N, final error {'tcp_mm': 0.04641598480963961, 'max_joint_deg': 0.01109905740127072}
  - home: ok, 25.6 s, max force 872.8 N, final error {'max_joint_deg': 0.0030872455048457635}

Files: `poll_samples.csv` (t_s monotonic since the run start + wall ISO time per poll), `summary.json`, `code/`, `manifest.json` (written last), this README.

Run it again (someone at the E-stop; dry run first):

    ~/venvs/cell/bin/python experiments/cell04/code/cell/tools/replay.py experiments/cell04/_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-16-teach-run5 --dry-run
    ~/venvs/cell/bin/python experiments/cell04/code/cell/tools/replay.py experiments/cell04/_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-16-teach-run5

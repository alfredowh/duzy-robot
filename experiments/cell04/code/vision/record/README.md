# record - own episode recorder (KIT-ADR-010 amendment 3)

Records VLA / ACT training episodes without the organisers' GCS key: cam1 + cam2 from the Jetson MJPEG stream (http://127.0.0.1:8091, never the
cell gateway's image()), robot state and gripper read-only at 10 Hz. Layout, flags and the export step are in the docstring of `record_episode.py`.

    record_episode.py record --task "..." [--duration S]      # until SIGTERM; outcome via --outcome or --outcome-file
    record_episode.py export --out <intermediate> [--size 224] [--max-age-ms N]   # input of vla/prepare_dataset.py and episodes_to_lerobot.py lerobot
    code/vision/autorun/repeat_pull.sh --record-episode N     # one episode per pull-out run (start -> lift_up)
    code/vision/solution/runtime/c02_run.py --record-episode  # one episode per pass (S1..S3)

Measured 2026-12-13 (arm standing still): the stream delivers about 0.45 frames/s per camera (Jetson grab takes 3 s or more), so almost every tick is
flagged stale; the recorder keeps the flag, `export --max-age-ms` decides. Test: `~/venvs/cell/bin/python -m unittest test_record_episode` (in this folder).

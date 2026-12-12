# 2026-12-12-02-null-replay-wiggle

Goal: null run, free-space wiggle rehearsed in SimCell and replayed on the real arm.
Cell: UFactory_850_3.
Code: code/twin/rehearse_replay.py replay --path wiggle --repeat 1 --yes.

try 1: done, shift -100 ms, err 0.0255 rad

## Analysis (2026-12-12 20:30)

- Completed, no L0 stop. Rehearsed in SimCell from the real arm's joints, the same servo stream replayed on the cell.
- The real arm follows the stream about 0.1 s behind (J2 best shift +0.10 s, error there 0.002 rad); J1, J6 within
  0.007 rad of the plan at 0.05 rad/s.
- The 0.026 rad "max error" and the -100 ms fit are a logging artifact: state() calls over the Wi-Fi took up to 1.07 s,
  and the sample was stamped before the call. Fixed in code/twin/trajectory.py (stamped at the reply, cell stamp kept).
- Laptop-side state rate during the run: 10.1 Hz mean, one 1.07 s gap: the laptop's L0 can be blind for a second ->
  L0 moves to the Jetson (KIT-ADR-006 point 8).
- SimCell's lag default set to dead 0.05 s + tau 0.05 s.

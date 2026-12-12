# cell_api

A hackathon cell's robot, gripper and cameras from your laptop, in Python. Each cell runs a gateway on its own
computer; `cell_api` talks to it over the event's Wi-Fi, with your team's token. No ROS on your laptop, and the same
calls on every robot.

**Documentation: [cell-api.readthedocs.io](https://cell-api.readthedocs.io)**

## Install

Python 3.10 or newer:

```bash
pip install "cell-api @ https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/archive/refs/tags/v0.4.0.zip"
# or, for images as arrays (+ numpy and opencv-python):
pip install "cell-api[images] @ https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/archive/refs/tags/v0.4.0.zip"
```

This is the version the cells run (0.4.0). When the organisers announce a new one, run the same command with its
number: pip replaces the old one. No git needed.

## A first look

```python
from cell_api import Cell

cell = Cell("<the cell's address>", "<your team's token>")
print(cell.capabilities()["joint_names"])
print(cell.state()["position"])
```

Then `examples/first_steps.py`: it moves one joint 5° and back after you type `go` (the last one, at the wrist, unless
you name another), opens and closes the gripper after a second `go`, and
saves an image. It isn't installed by pip: download it
([first_steps.py](https://raw.githubusercontent.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/v0.4.0/examples/first_steps.py)) or clone
the repository. Someone at the cell's emergency stop, the first time and every time your program moves the arm in a
new way.

```bash
python examples/first_steps.py --host <the cell's address> --token <your team's token>
```

## From your first call to a policy

The examples, in the order a team meets them. They aren't installed by pip: clone the repository to have them all.

| | Example | What it is for |
| --- | --- | --- |
| 1 | `check_cell.py` | is your cell ready? What it has and whether each part answers. It moves nothing: run it first, and again when something stops answering |
| 2 | `first_steps.py` | your first motion: the wrist's last joint 5° and back, then the gripper, each after its own `go`; an image |
| 3 | `record_freedrive.py` | a demonstration by hand, recorded on the cell and uploaded ([with a gamepad](https://cell-api.readthedocs.io/en/latest/jogging/)) |
| 4 | `read_episode.py` | one downloaded episode as arrays, where your training dataset starts ([getting your episodes](https://cell-api.readthedocs.io/en/latest/guide/#getting-your-episodes)) |
| 5 | `policy_loop.py` | your trained policy driving the arm: observations in, targets out ([running a policy](https://cell-api.readthedocs.io/en/latest/guide/#running-a-policy)) |

`servo_wave.py` is the servo by itself, the piece `policy_loop.py` is built on.

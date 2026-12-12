# Switchgear kitting: challenge description

**Forgis × NVIDIA Physical AI Hackathon, Challenge 3**

> Converted from [`kitting_description.docx`](kitting_description.docx)
> ([Google Docs original](https://docs.google.com/document/d/1kVWgSGdBAhgm--pIcLurQ7eqxlUO6ZgG/edit)), downloaded 2026-12-12.

## 1  Challenge

Teams train a robot to kit terminal blocks for a control cabinet. In a panel shop this is done by hand, and a faulty block that slips through means rework later. Here the robot follows a kitting instruction and sorts out defective blocks, ideally with vision and a learned policy.

### Parts

20 plastic DIN-rail terminal blocks per team: 10 blue, 8 black and 2 beige. Seven of them are defective (3 blue, 3 black and 1 beige), for example a missing clamp screw, a cracked side or a snapped rail foot. Additional blocks are available on request.

### Kitting instructions

Each instruction lists five blocks by colour, for example 2 blue, 2 black and 1 beige. Teams receive two instructions at the start; during the demo they can ask the judges for new ones.

### Starting layout

Three bins: a source bin with all 20 blocks jumbled, an empty kit bin and an empty reject bin. The judges shuffle the source bin at the start of the demo.

### Policy

Teams are free to choose their approach. A learned policy (VLA and/or RL) is not required, but a solution without one will score poorly: the pipeline score is based on the NVIDIA tools that feed into a learned policy.

### What each team gets

- One set of 20 terminal blocks (more on request), three bins and the two starting instructions
- CAD models of the terminal blocks, for a simulation twin or synthetic data
- One robot cell with a gripper, two cameras, a Jetson Orin Nano and teleoperation
- Access to NVIDIA tools: Isaac Sim, Isaac Lab, GR00T, Cosmos Policy, Cosmos Transfer, Cosmos Curator and Flora

### How teams are evaluated

Every team gives one live demo of up to 10 minutes and is free to show what it wants; the demo is judged on a scoring sheet. The best team of each challenge goes to the final.

| Area | What the judges look at |
| --- | --- |
| Demonstration | Best result per instruction: correct and wrong blocks in the kit, defects rejected and defects in the kit, plus the number of tries and of successful tries |
| Run quality | How smooth, fast and consistent the robot looks, and whether it recovers from its own mistakes |
| Pipeline | NVIDIA tools that feed into the final policy |
| UI | How easily an operator can start, stop and monitor the robot |
| Creativity | Anything the team did beyond the brief |

## 2  Task

A try is successful when both checks pass for that instruction.

| Check | The robot | Pass check |
| --- | --- | --- |
| 1  Kit | Places five blocks in the kit bin, in the colours the instruction asks for | Exactly five blocks in the kit bin; colours match the instruction |
| 2  Defects | Puts every defective block it picks up into the reject bin, including any block the judges add | All defective blocks picked are moved to the reject bin |

### Success metrics

**Reasonable goal:** A correct kit of five, with no defective block in it.

**Stretch goal:** A correct kit on a new instruction, and/or rejecting a defect the robot has never seen.

## 3  Demo

The demo is a playground. Each team has its cell for up to 10 minutes and is free to show whatever it wants: the two starting instructions, new ones it asks the judges for, or a block with a new defect, as often as it likes, plus anything else it wants to highlight, which counts towards creativity. For each instruction, the judges record the best result reached in one run, and count every try and every successful try.

### Rules

- The robot runs fully autonomously; teams have unlimited tries within the 10 minutes.
- The team may reset the parts at any time; the clock keeps running.
- Teleoperation, or touching a part during a run, disqualifies that run.
- The team may ask the judges to drop one block with a new defect into the source bin during a run.
- A good block placed in the reject bin is noted, but does not fail the try if the kit is correct.
- The judge decides whether a block is defective or in the right colour.

## 4  Pipeline

This section is a blueprint of a full pipeline for switchgear kitting, from the first demonstration to a policy running on the robot. Not every step fits every challenge: teams can follow it as it is, skip steps or replace them with their own ideas. A learned policy is not mandatory, but without one the pipeline score will be low.

### Blueprint

The steps follow the pipeline NVIDIA proposes: collect demonstrations, prepare and augment the data, build and test in simulation, train the policy, and deploy it on the robot.

| Step | Technology | What the step does |
| --- | --- | --- |
| 1  Collect demonstrations | Teleoperation controller | Record the robot doing the task, driven by an operator with the teleoperation controller. |
| 2  Prepare data | Flora, Cosmos Curator | Prepare labelled data: clean and trim the recordings, drop failed ones and annotate each with what the robot does. |
| 3  Augment data | Cosmos Transfer | Multiply the data by changing how the scene looks, such as lighting, surfaces and backgrounds. |
| 4  Simulate the cell | Isaac Sim | Build a digital twin of the cell, to test the policy before running it on the robot or to generate synthetic data. |
| 5  Train the policy | GR00T or Cosmos Policy | Post-train a vision-language-action (VLA) model on the camera images and demonstrations. The main path to a working policy. |
| 6  Refine with RL (optional) | Isaac Lab | Train a policy, or part of one, with reinforcement learning in simulation. |
| 7  Deploy | Robot cell | Run the policy on the robot from start to finish with no human input, ideally with one script that goes from new data to a deployed policy. |

### Good to know

- Teams can ask for new instructions and for a block with a new defect. Results on these show the policy follows the instruction rather than replaying the ones it trained on; demonstrations across many instructions and defect types are the best preparation.
- CAD of the terminal blocks is provided; teams who want a full simulation of the cell model the bins themselves.
- Simulation and reinforcement learning are not required. All the NVIDIA technologies above are available, and teams are encouraged to use the ones relevant to their approach.

## 5  Winners

The jury picks the best team of each challenge from the scoring sheets. These three finalists give a second live demo, and the jury compares it with their scoring sheets to select the overall winner of the hackathon.

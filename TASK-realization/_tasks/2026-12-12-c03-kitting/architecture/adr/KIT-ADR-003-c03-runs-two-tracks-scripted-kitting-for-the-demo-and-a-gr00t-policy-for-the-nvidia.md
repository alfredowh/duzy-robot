# KIT-ADR-003: C03 runs two tracks: scripted kitting for the demo and a GR00T policy for the NVIDIA pipeline

Status: PROPOSED (to be discussed with the team of five; was recorded as ACCEPTED too early); amended 2026-12-12
Deciders: owner, 2026-12-12 ("porpzez skill session anahagera")
Relation: KIT-ADR-002

## Context

Challenge 3 brief (organiser Drive, kitting_description.docx), cell UFactory_850_3 docs (organiser repo ForgisX/Hackathon-NvidiaxForgis-December), owner accepted the proposed split and asked to run it through SKILL-session-manager.

## Decision

Track A (topics 01 cell-grasp BB, 02 perception Kosma): scripted state machine (instruction -> colour choice -> grasp -> inspect pose -> kit/reject, recovery) on UFactory_850_3 with the WSG 50-110 and cam1 (calibrated with cell.calibrate). Track B (topic 04 alfredo, with 03 Michal): 50+ teleoperated demonstrations recorded with record_start/stop, data prepared with Flora/Cosmos Curator, augmented with Cosmos Transfer, GR00T post-trained on NVIDIA Brev, deployed as the grasp step inside the track A state machine (hybrid). Topic 03 defects: classifier/anomaly model at the inspect pose, trained on Brev, run on the Jetson (TensorRT). Topic 05: UI, recordings, demo script, pitch. Parts: part 1 = M1 (Sat 18:00), parts 2 and 3 = M2 (Sun 15:00). Switch rule Sun 12:00: the hybrid leads the demo if the GR00T grasp succeeds >= 7/10, else the scripted version leads and GR00T is shown as a second run. Organiser brief: without a learned policy the pipeline score is low.

## Consequences

Written the same turn as the instruction; the code that implements it follows or travels in the same commit.

## Amendment 1 (2026-12-12)

Status back to PROPOSED. The owner wants the plan only as a proposal, to discuss it with the whole team of five before anything is broken down further; parts 2-3 and their tasks stay as a draft and are re-planned after that discussion.

Owner: "zpaosonuj mi apla a nie od ruaz og ropziasuaj , bed hicla  zepsooem 5 os przagdac , zepsol a  5 osob  w sumie"

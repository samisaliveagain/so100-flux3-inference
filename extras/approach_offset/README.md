# Optional SO100 approach-offset relay prototype

This add-on is separate from all existing inference/follower/Modal scripts.
It is **disabled and unconfigured**. The four recordings show a related visible
miss, but do not validate a universal angle offset or a successful grasp fix.
No model, calibration, existing script, running node, or saved scene connection
is changed by preparing these files.

## Proposed use

With a separately reviewed experiment profile, this CPU node can relay decoded
absolute action chunks between the existing GPU node and follower. It applies
one bounded, ramped joint-angle correction to one explicitly selected chunk,
then forwards later policy chunks unchanged. Duplicate delivery of the corrected
chunk is idempotent. Gripper targets and chunk sequence/timestamps/rate/horizon/
blend mode are preserved. No motor or USB interface is opened.

This is deliberately one-shot. FLUX's arm deltas are decoded from issued-command
history. Adding the same bias on every replan can accumulate unwanted drift.
One-shot correction avoids repeatedly adding it; the policy may subsequently
undo it or respond differently. Neither effect nor grasp success is established.

The follower continues to apply its original calibrated range and per-command
limits. This relay does not remove those protections. The profile's bias cap
(currently 5 degrees) and ramp (six targets) are explicit experiment choices,
not manufacturer limits or validated correction values. All supplied offsets
are zero; no live correction profile is recommended yet.

## Check without running anything

From `.codex`, with the existing local environment:

```bash
../.venv/bin/python addons/so100_approach_offset/offset_addon.py \
  --profile addons/so100_approach_offset/profile.disabled.json
```

This only validates the local profile. It does not authenticate, create a node,
allocate a GPU, connect to hardware, or transmit commands. `--execute` with the
supplied disabled profile fails before any connection. The presence of an
execution flag is not authorization for a robot experiment.

## Opt-in topology, not activated

```text
GPU action_chunk -> add-on raw_action_chunk
add-on action_chunk -> follower action_chunk
follower cameras/state/issued_actions -> GPU, as before
```

Enabling this requires separate scene wiring. The direct GPU-to-follower action
connection must be replaced for the experiment so both sources do not compete.
The add-on does not make those connection changes automatically. Normal commands
continue to use the normal path unless an operator explicitly rewires it.
Restoring that direct action connection removes the relay from the path.

The relay adds a P2P hop and logging latency. Source timestamps are preserved;
existing stale-plan gates still apply. Stopping the relay prevents new chunks
from being forwarded; it does not release torque or promise a physical stop.
Its log is limited to 64 chunk/error events per process. Follower recordings
remain necessary to inspect actual clipping, acknowledgement and movement.

## What remains before a live test

The paired audit is under
`exports/approach-offset-audit-2026-12-17/`. It shows open-without-subsequent-close
behavior, joint-limit saturation, and differing approach postures. First-pair
camera framing also differs. Native recordings contain issued goals rather than
raw pre-limit model chunks, so lost clipping information cannot be reconstructed.
Joint differences at a single shoulder progress level are not a validated pose
match or a motor correction.

Select/validate a small correction and its approach trigger using aligned visual
phases and input/command traces, evaluate on the other placement, then prepare
one bounded supervised experiment with explicit settings, cost/duration and stop
conditions under `BFL_EXECUTION_LESSONS.md`. Do not fill the profile with a whole
demonstration trajectory or a gripper-closure override and call that an offset
fix. No live relay integration or physical correction was tested while preparing
this prototype.

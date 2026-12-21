# Temporary diagnostic recording for three SO100 FLUX runs

These additions are off unless explicitly enabled. They do not change the model,
prompt, calibration, clipping, playback horizon, rate, or movement limits. Copying
GPU tensors and serializing diagnostic events adds overhead. Snapshot-call timing
includes GPU waits and does not isolate incremental overhead; real GPU/robot
timing has not yet been validated.

The scripts below are prepared launchers, not background tasks. No GPU or robot
run was started while implementing or testing them. The 20-minute Modal timeout
matches the supplied command; it includes loading and idle time and is not a
currency budget. Twelve is the logging limit, not a motion stop condition.

## Start the diagnostic follower once

With inference stopped and the arm/held object supported, stop the existing local
follower. Its current process does not reload edited source. Do not start a second
process on the same USB port. Then, from the worktree:

```bash
cd ~/repoch-cookbook/.codex/worktrees/feat-flux3-inference
bash scripts/so101/run_so100_diagnostic_follower.sh
```

This launcher preserves the observed running follower's port, calibration ID,
camera device paths/settings, 30 Hz, arrival playback, five-second maximum chunk
age, 15-degree step limit (gripper points), and torque-disconnect setting. It adds
only a diagnostic directory and explicitly imports this worktree's source.
Its source is short and reviewable. If hardware paths or desired settings have
changed, edit the launcher to match before using it.

One follower can cover all three short trials. It logs only after the first
received chunk, plus a connection/configuration record. Its event budget is
50,000 records / 64 MiB with a bounded queue. After the budget, logging drops are
reported and motion behavior continues unchanged. Keep it running through the
three short trials so it can observe each; stop it afterward with the arm
supported, as usual.

## Run one GPU trial at a time

Continue recording both videos and joint streams in Repoch as before. In a second
terminal, with the same block/cup/camera setup and supervised arm:

```bash
cd ~/repoch-cookbook/.codex/worktrees/feat-flux3-inference
bash scripts/modal/run_so100_diagnostic.sh run-1
```

This uses exactly the supplied artefact IDs, `step-010000`, task, eight inference
steps, guidance 4/1, seed 42, camera source size, and 20-minute timeout. It adds
`--diagnostic-run run-1 --diagnostic-chunks 12 --diagnostic-mib 512`.
The model's existing prediction/publication horizons are read from configuration
and logged; this change does not force a 32-target playback horizon.

Stop if the motion is wrong, the arm approaches an unwanted contact/limit, or
feedback fails. There is no reason to complete twelve chunks of a clearly bad
trajectory. Otherwise, stop this sample with Ctrl+C once the desired early/stall
behavior has been captured. A console message announces when twelve predictions
have been queued and array capture has stopped; inference otherwise continues.
The writer separately prints `Saved diagnostic prediction 12/12` after the last
snapshot pair has been written; the earlier `Queued` message is not proof of a
completed write. Check that the files were saved before spending on the next trial.

For subsequent trials, restore the same physical starting setup and use `run-2`
and `run-3` in the same GPU command, separately. No script automatically launches
three jobs, resets the arm, or changes settings. Retain the three corresponding
Repoch session IDs for pairing videos/outcomes with the trace. Distinguish an
operator reset from a policy action in the session notes.

## What is saved

GPU (first twelve predictions, maximum 512 MiB of array snapshots):

- Exact preprocessor input, including selected camera tensors and eight-tick
  state/command history, before in-place processing can change it.
- Actual selected source timestamps, nominal tick times, and explicit missing
  command timestamps where measured-position fallback was used.
- Preprocessed tensors, paired output anchor, actual loaded history processor
  configs/quantiles, normalized model output, and full decoded action chunk.
- Publication records carrying sequence, source timestamp, and actual horizon.
- Resolved adapter version, requested base/encoder artefacts, policy/config,
  package versions, and small checkpoint file hashes. Large weight contents are
  not rehashed; this is not independent verification of every base/encoder file.
- Stage/copy timings and explicit dropped-data, storage-budget, or write failures.

Follower:

- Incoming chunks, sequence/source timestamp, receipt time and refusal reason.
- Chunk-clock position, overlap/fade selection, holds and source loss.
- Target before limits, range-only result, final step-limited result, driver
  acknowledgement, encoder readings and the goal in force at each reading.
- Send/read errors and competing per-step action callbacks.
- Loaded driver calibration/bounds. This adds no EEPROM reads or writes.

Snapshots are copied before mutation, written on a bounded background queue, and
saved as pickle-free NPZ plus JSON. Each completed NPZ has a SHA-256 in its JSON.
`summary.json` reports counts/drops/write errors after normal close. Missing
summary, missing NPZ/JSON partner, or an array-budget marker means incomplete
evidence; do not treat it as a clean diagnostic run. A queue/storage cap can lose
logs, but does not expand movement limits or stop the controller.

These files are private diagnostic sidecars. They are not automatically attached
to Repoch videos or added as extra joint streams. Pair chunk records between GPU
and follower by `(seq, t0_us)`, not sequence alone across restarts. Wall clocks
on the laptop and cloud are not assumed physically synchronized.

## Storage and retrieval

The GPU writes under the existing `repoch-model-cache` Modal volume at
`diagnostics/run-1-<unique suffix>/inference-<unique suffix>/`. It attempts a
commit every five seconds and at normal exit. A hard timeout/cancel can still
leave the final file incomplete. At exit the local wrapper attempts to download
the run to:

`training/inference-diagnostics/run-1-<unique suffix>/gpu/`

The follower writes directly under:

`training/inference-diagnostics/follower/follower-<unique suffix>/`

Downloaded diagnostics are excluded from the Modal image source upload, so a
later trial does not rebuild its image with earlier trace payloads embedded.

The actual directories are printed at launch. Downloaded NPZ files are checked
against their JSON SHA-256 values, with incomplete snapshots reported.
Interrupted/failed downloads print
an exact `modal volume get ...` recovery command; it only retrieves files and
does not launch inference. To retry manually, use the actual printed run ID:

```bash
uv run modal volume get repoch-model-cache diagnostics/RUN-ID training/inference-diagnostics/recovered-RUN-ID
```

Do not delete the volume copy until its downloaded NPZ hashes have been checked.

## Disable afterward

Return to the original GPU/follower commands without the diagnostic options.
The additions are inert when no diagnostic directory/run label is supplied.
Pre-existing follower edits were preserved. Exact pre-change copies of the five
edited existing files are in `.codex/exports/native-diagnostics-2026-12-16/before/`
in the main workspace; do not overwrite newer user changes to restore these.

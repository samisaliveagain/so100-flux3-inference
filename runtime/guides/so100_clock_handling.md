# SO100 native follower clock handling

The recorded 16 December run replayed part of chunks 12 and 19 when WSL wall
time stepped backward by about 1.45 seconds. This is separate from the model's
predicted joint values. The saved investigation and recovery data are in the
main workspace at `.codex/exports/clock-fix-2026-12-16/`.

## Code change

`src/repoch_cookbook/robots/chunk_player.py` now uses a local monotonic clock for
playback progress, active-chunk expiry, fades, and interpolation. At receipt,
an observation-relative start is mapped once from source epoch time to local
monotonic time. Arrival-mode playback starts at the monotonic receipt time.
Later corrections to UTC cannot rewind, replay, or prematurely expire an
already accepted chunk.

Source `t0_us`, source ordering, and stale/future-observation checks continue
to use epoch time. Clock alignment remains necessary for those checks and for
joint/camera history. The caller's `target(now_us)` epoch value is retained for
diagnostics, not to advance playback. New diagnostic fields identify the
monotonic clock separately; `(seq, t0_us)` remains the cross-node join key.

`src/repoch_cookbook/robots/so101/follower.py` supplies the follower's monotonic
timer. On Linux this uses `CLOCK_MONOTONIC_RAW` to avoid frequency slewing as well
as backward UTC steps; other platforms fall back to a monotonic timer. Both the
normal Makefile command and diagnostic launcher use this code.
An existing follower process must be restarted to load edited source; no robot
process was automatically started or restarted while implementing the fix.

The policy, saved angle conversion, calibration, targets, calibrated bounds,
maximum step, task, camera mapping, and CLI settings are not changed by this
timing fix. No Modal/GPU or physical trial was performed for validation.

## Clock recovery

Initial measurements found an adjusted WSL clock running about 4.8% fast
against Windows Stopwatch, while WSL's raw monotonic clock tracked Windows
closely. Kernel tick values were around 10481–10487 microseconds versus the
expected 10000 on this system. Ubuntu's enabled time-sync client reported an
offset near -1.49 seconds and polled every 32 seconds.

A first nominal-tick restoration and RTC resync succeeded, but the fast rate
and backward steps returned while the Linux time-sync service remained active.
A second recovery temporarily stopped `systemd-timesyncd`, restored the nominal
tick, and read the virtual RTC. Before/after traces and service state are saved
alongside the recovery scripts; do not infer durable success from the command
exit code alone. Consult the final verification report for the measured outcome
and whether the service choice was persisted.

Final verification on 17 December: the settled 70-second comparison recorded
zero wall-clock discontinuities and a last observed Windows/WSL difference of
about 1.4 ms including readout/IPC delay. Kernel tick remained 10000. The inactive
`systemd-timesyncd` unit was then disabled persistently so it does not restart at
boot or through its removed D-Bus alias. Previous enabled/active state and a
rollback command are recorded in `persistent-service-choice.json`. Windows
configuration was not changed by the agent; the operator performed Windows sync.

Ubuntu documents that current WSL supplies Windows time through Hyper-V, and
that Ubuntu 24.04 and earlier may need their separate `systemd-timesyncd` unit
disabled to avoid conflicting time sources:
https://ubuntu.com/wsl/docs/stable/explanation/time-sync/

Windows itself was synchronized by the operator. Its Windows Time service
query returned 'service not started' during inspection; that result does not
prove the operator's manual synchronization failed. Windows/WSL comparisons use
actual clock readings and a Windows monotonic reference.

Do not run clock-adjustment tools during robot execution. The recovery script
checks for known robot/inference processes before changing time. It records
previous parameters, leaves NTP frequency/status alone, restores only the
nominal kernel tick, and reads the virtual RTC; it does not write the RTC.
It is restricted to this inspected WSL system/ABI and is an investigation tool,
not a general startup command or a recurring job.

## Validation and limits

CPU tests cover backward/forward wall-clock steps, observed 42-target playback,
monotonic expiry, fades, observation-time mapping, source freshness limits and
follower wiring, together with the existing inference/controller tests.
Final result: 111 passed, four FLUX3-specific tests skipped because the local
LeRobot environment lacks that policy. The complete GPU pipeline and real
robot behavior were not retested.

`replay_recorded_clock.py` feeds the recorded chunk-12 timeline into the prior
and corrected pure player implementations. The old player emits 81 target
ticks with one backward traversal. The corrected player emits 41 target ticks
with zero backward traversals. This replay computes targets only and never
imports a motor driver or sends a command.

Clock stability checks do not prove task success or validate new physical robot
behavior. Any later motion/GPU trial needs its own concrete bounded plan and
agreement under `BFL_EXECUTION_LESSONS.md`. Normal inference/follower command
lines remain valid; no diagnostic option is required for the timing fix.

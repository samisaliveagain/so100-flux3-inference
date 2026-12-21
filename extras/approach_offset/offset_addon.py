"""Optional one-shot approach correction, separate from normal inference code.

Default invocation checks a profile without connecting to Repoch. --execute
creates an opt-in CPU relay, but only with an explicitly enabled nonzero profile.
No correction values or grasp-success claim are supplied by this prototype.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import signal
from threading import Event, Lock

import numpy as np
from repoch_client.lib.p2p.action_chunk import ActionChunk

NAMES = ['shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos',
         'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos']
ARM_NAMES = NAMES[:5]
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Profile:
    enabled: bool
    apply_seq: int | None
    bias_deg: dict[str, float]
    max_abs_bias_deg: float
    ramp_steps: int

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data):
        if type(data.get('enabled')) is not bool:
            raise ValueError('enabled must be true or false')
        seq = data.get('apply_seq')
        if seq is not None and (type(seq) is not int or seq < 1):
            raise ValueError('apply_seq must be a positive chunk sequence or null')
        bias = data.get('bias_deg', {})
        if set(bias) - set(ARM_NAMES):
            raise ValueError('Only the five named arm joints may be corrected; gripper is unchanged')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bias.values()):
            raise ValueError('Joint biases must be numeric degrees')
        values = {name: float(bias.get(name, 0)) for name in ARM_NAMES}
        cap = float(data['max_abs_bias_deg'])
        if not np.isfinite(cap) or cap <= 0 or not np.isfinite(list(values.values())).all():
            raise ValueError('Bias and cap must be finite; cap must be positive')
        if max(abs(x) for x in values.values()) > cap:
            raise ValueError('Bias exceeds the explicitly configured experiment cap')
        ramp = data['ramp_steps']
        if type(ramp) is not int or not 2 <= ramp <= 128:
            raise ValueError('ramp_steps must be an integer from 2 to 128')
        return cls(data['enabled'], seq, values, cap, ramp)

    def require_live_configuration(self):
        if not self.enabled or self.apply_seq is None or not any(self.bias_deg.values()):
            raise ValueError('No live correction configured: template is disabled, zero, or has no selected chunk')


class OneShotOffset:
    """Apply one bounded ramp in one explicitly selected action chunk.

    Repeatedly adding a bias on every FLUX replan can accumulate because decoded
    deltas anchor on previously issued goals. This prototype instead applies it
    once, then forwards later policy chunks unchanged. The policy may undo the
    correction; effectiveness requires a controlled physical test.
    """

    def __init__(self, profile):
        self.profile = profile
        self._lock = Lock()
        self.used = False
        self._corrected_key = None
        self._corrected_input = None
        self._corrected_result = None

    def process(self, chunk):
        if set(chunk.series) != set(NAMES):
            raise ValueError('Expected exactly the six SO100 joint series')
        arrays = {name: np.asarray(chunk.series[name], dtype=float) for name in NAMES}
        if any(a.ndim != 1 or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Invalid or non-finite target series')
        lengths = {len(a) for a in arrays.values()}
        if len(lengths) != 1 or not 2 <= next(iter(lengths)) <= 128:
            raise ValueError('Expected 2..128 equally sized targets')
        matrix = np.stack([arrays[name] for name in NAMES], axis=1)
        key = (chunk.seq, chunk.t0_us)
        with self._lock:
            if key == self._corrected_key:
                if not np.array_equal(matrix, self._corrected_input):
                    raise ValueError('Conflicting data for an already corrected chunk identity')
                corrected = self._corrected_result.copy()
                applied, duplicate = True, True
            else:
                corrected = matrix.copy()
                applied = (self.profile.enabled and not self.used and
                           chunk.seq == self.profile.apply_seq and any(self.profile.bias_deg.values()))
                duplicate = False
                if applied:
                    if len(matrix) < self.profile.ramp_steps:
                        raise ValueError('Selected chunk is shorter than the configured correction ramp')
                    ramp = np.ones(len(matrix))
                    ramp[:self.profile.ramp_steps] = np.linspace(0, 1, self.profile.ramp_steps)
                    corrected[:, :5] += ramp[:, None]*np.array([self.profile.bias_deg[n] for n in ARM_NAMES])[None]
                    self.used = True
                    self._corrected_key, self._corrected_input = key, matrix.copy()
                    self._corrected_result = corrected.copy()
        result = ActionChunk(chunk.seq, chunk.t0_us, chunk.dt_us, chunk.combine,
                             {name: corrected[:, i].copy() for i, name in enumerate(NAMES)})
        return result, dict(seq=chunk.seq, t0_us=chunk.t0_us, corrected_once=bool(applied),
                            duplicate=duplicate, maximum_change_by_joint=abs(corrected-matrix).max(axis=0).tolist())


class Relay:
    """Mesh-only relay; no motor/USB imports, calibration writes, or auto-wiring."""

    def __init__(self, client, profile, *, name, log_path, max_log_chunks=64):
        profile.require_live_configuration()
        self.transform = OneShotOffset(profile)
        self._logged, self._max_log = 0, max_log_chunks
        self._forward_lock = Lock()
        self.log = Path(log_path).open('x')
        try:
            self.node = client.device(name)
            self.output = self.node.output.action_chunk('action_chunk', series=NAMES)
            self.input = self.node.input.action_chunk('raw_action_chunk', series=NAMES, on_data=self.on_data)
            self.log.write(json.dumps(dict(event='profile', profile=asdict(profile)))+'\n')
            self.log.flush()
        except BaseException:
            self.log.close()
            raise

    def on_data(self, ctx):
        with self._forward_lock:
            try:
                result, record = self.transform.process(ctx.data)
                self.output.send(result, timestamp_us=result.t0_us)
                record['incoming'] = {n: np.asarray(v).tolist() for n,v in ctx.data.series.items()}
                record['outgoing'] = {n: v.tolist() for n,v in result.series.items()}
            except Exception as error:
                logger.exception('Approach relay did not forward a chunk')
                record = dict(error_type=type(error).__name__, reason=str(error))
            if self._logged < self._max_log:
                self.log.write(json.dumps(record)+'\n')
                self.log.flush()
                self._logged += 1

    def close(self):
        self.node.close()
        self.log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', help='Start opt-in relay; requires a reviewed enabled profile and separate scene wiring')
    parser.add_argument('--name', default='so100_approach_offset')
    parser.add_argument('--log', type=Path, default=Path('approach-offset-events.jsonl'))
    args = parser.parse_args(argv)
    profile = Profile.load(args.profile)
    if not args.execute:
        print(json.dumps(dict(profile_checked=True, enabled=profile.enabled,
                              connects_to_repoch=False, robot_commands_sent=False), indent=2))
        return
    profile.require_live_configuration()  # before authentication or creating a node
    from repoch_client import Repoch
    stop = Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    logging.basicConfig(level=logging.INFO)
    relay = Relay(Repoch(), profile, name=args.name, log_path=args.log)
    try:
        logger.warning('Experimental one-shot approach relay active; separate scene wiring is required')
        stop.wait()
    finally:
        relay.close()


if __name__ == '__main__':
    main()

"""Pure CPU transform/relay tests; Repoch is always mocked and no motors imported."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from repoch_client.lib.p2p.action_chunk import ActionChunk, Combine

sys.path.insert(0, str(Path(__file__).resolve().parent))
from offset_addon import ARM_NAMES, NAMES, OneShotOffset, Profile, Relay, main


def profile(**changes):
    data=dict(enabled=True, apply_seq=3, bias_deg={'shoulder_pan.pos':2.,'wrist_flex.pos':-1.},
              max_abs_bias_deg=5., ramp_steps=6)
    data.update(changes)
    return Profile.from_dict(data)


def chunk(seq=3, t0=1_000_000, steps=42, base=0.):
    return ActionChunk(seq,t0,33_333,Combine.latest(200),
                       {n: np.linspace(base,base+1,steps) for n in NAMES})


def test_disabled_and_wrong_sequence_are_noops():
    raw=chunk()
    for model in [profile(enabled=False), profile(apply_seq=9)]:
        addon=OneShotOffset(model);result,record=addon.process(raw)
        assert not addon.used and not record['corrected_once']
        for n in NAMES:np.testing.assert_array_equal(result.series[n],raw.series[n])


def test_one_ramp_preserves_gripper_timing_and_input_arrays():
    raw=chunk();before={n:v.copy() for n,v in raw.series.items()}
    addon=OneShotOffset(profile());result,record=addon.process(raw)
    assert addon.used and record['corrected_once']
    assert (result.seq,result.t0_us,result.dt_us,result.combine)==(raw.seq,raw.t0_us,raw.dt_us,raw.combine)
    delta=result.series['shoulder_pan.pos']-raw.series['shoulder_pan.pos']
    np.testing.assert_allclose(delta[:6],np.linspace(0,2,6))
    np.testing.assert_allclose(delta[6:],2)
    assert result.series['wrist_flex.pos'][-1]-raw.series['wrist_flex.pos'][-1]==-1
    np.testing.assert_array_equal(result.series['gripper.pos'],raw.series['gripper.pos'])
    for n in NAMES:np.testing.assert_array_equal(raw.series[n],before[n])


def test_next_replan_does_not_add_the_same_bias_again():
    addon=OneShotOffset(profile());first,_=addon.process(chunk())
    # A delta-zero policy's next decoded targets already anchor on issued goals.
    later=chunk(seq=4,t0=2_000_000)
    for n in NAMES:later.series[n][:]=first.series[n][-1]
    result,record=addon.process(later)
    assert not record['corrected_once']
    for n in NAMES:np.testing.assert_array_equal(result.series[n],later.series[n])


def test_duplicate_is_idempotent_and_cannot_change_payload_identity():
    addon=OneShotOffset(profile());raw=chunk()
    first,_=addon.process(raw);again,record=addon.process(raw)
    assert record['duplicate']
    for n in NAMES:np.testing.assert_array_equal(first.series[n],again.series[n])
    raw.series['elbow_flex.pos'][0]+=1
    with pytest.raises(ValueError,match='Conflicting'):addon.process(raw)


@pytest.mark.parametrize('changes',[
    {'bias_deg':{'gripper.pos':1}}, {'bias_deg':{'unknown.pos':1}},
    {'bias_deg':{'shoulder_pan.pos':6}}, {'bias_deg':{'shoulder_pan.pos':float('nan')}},
    {'bias_deg':{'shoulder_pan.pos':True}}, {'apply_seq':0}, {'ramp_steps':1},
    {'enabled':'yes'}, {'max_abs_bias_deg':float('inf')},
])
def test_invalid_profiles_are_rejected(changes):
    with pytest.raises((ValueError,TypeError)):profile(**changes)


def test_bad_chunk_does_not_consume_the_one_shot():
    addon=OneShotOffset(profile());raw=chunk(steps=3)
    with pytest.raises(ValueError,match='shorter'):addon.process(raw)
    assert not addon.used
    raw=chunk();raw.series['wrist_roll.pos'][0]=float('nan')
    with pytest.raises(ValueError,match='non-finite'):addon.process(raw)
    assert not addon.used


class FakeDevice:
    def __init__(self):
        self.input=self.output=self
        self.sent=[];self.closed=False;self.channels=[]
    def action_chunk(self,name,series,on_data=None):
        self.channels.append((name,series,on_data))
        return self
    def send(self,value,timestamp_us=None):self.sent.append((value,timestamp_us))
    def close(self):self.closed=True


def test_relay_uses_separate_mesh_channels_and_keeps_source_timestamp(tmp_path):
    device=FakeDevice();client=SimpleNamespace(device=lambda name:device)
    relay=Relay(client,profile(),name='test',log_path=tmp_path/'events.jsonl')
    raw=chunk();relay.on_data(SimpleNamespace(data=raw));relay.close()
    assert [r[0] for r in device.channels]==['action_chunk','raw_action_chunk']
    assert device.sent[0][1]==raw.t0_us and device.closed
    rows=[json.loads(line) for line in (tmp_path/'events.jsonl').open()]
    assert rows[1]['corrected_once'] and rows[1]['incoming']!=rows[1]['outgoing']


def test_check_mode_and_disabled_execute_never_authenticate(tmp_path,capsys):
    path=tmp_path/'profile.json'
    path.write_text(json.dumps(dict(enabled=False,apply_seq=None,bias_deg={},max_abs_bias_deg=5,ramp_steps=6)))
    with patch('repoch_client.Repoch',side_effect=AssertionError('unexpected network client')):
        main(['--profile',str(path)])
        assert json.loads(capsys.readouterr().out)['connects_to_repoch'] is False
        with pytest.raises(ValueError,match='No live correction'):main(['--profile',str(path),'--execute'])

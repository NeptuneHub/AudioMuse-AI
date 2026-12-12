# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Beat-matched smart fade transition planned from two real audio files.

Main Features:
* Click tracks at 120 and 122 BPM lock at 120/122. The blend ends at the
  fade point with a mid-mix swap. A late first beat shortens the overlap
  by whole steps down to MIN_BEAT_MIX_SECONDS (else NoRoom).
* Lengths count felt beats (MIX_BEATS, FADE_BEATS), fewer for a dense pair;
  FAST_ONSETS_PER_BEAT doubles a half-speed tempo
* The next song enters on a section start within PHRASE_REACH_BEATS; RISE_DB
  louder, it rises in
* Tempos too far apart (120 and 150 BPM) or a grid 150 ms off fade unstretched,
  swap_at mid-mix; tempos_match (60 cents, half or double time) takes numbers
  and arrays; the onset check takes clicks on the beat, not 100 ms off
* A tempo between the tracker's frames is measured finely; no beat raises
  ValueError; over MAX_LOCK_CENTS apart (70 cents) crossfades even when the
  beats lock; a double-time song within it (244 BPM) still mixes
* smart_fade_click_events (conftest) stands in for the beat model: a lock
  starts and enters on downbeats even when the order's points sit on other
  beats; no downbeats or three beats a bar is 'meter_unknown', downbeats
  every two beats 'bar_phase', an unsteady beat 'beat_tracking'; entry_bar is
  the next song's own bar
* A default crossfade into a quiet intro starts on an earlier beat dipping
  FLOOR_GAIN_DB less, within the last EDGE_SECONDS
* A full-scale 997 Hz tone measures -3.01 LUFS; a fade into a quieter next
  song is 'low' ('medium' steady, 'high' locked); an AAC .m4a plans like a WAV
* Bit for bit: one-pass K-weighting is two lfilter calls (both dtypes, any
  rows, empty, numba off), carried blocks lfilter with zi; _mono is
  librosa.to_mono
* The windows and both energy curves are read at once; _hpss equals
  librosa.effects.hpss, its joined-line medians scipy's 2-D filter (short
  lines too); _load reads librosa.load's numbers, any channel count
* A natural fade ends the mix where it starts; a lock tries the bars around
  its entry, takes a fuller start (FLOOR_GAIN_DB) and pairs pickups on beat 3
  or 4 with the same beat; even clicks carry no cue
* Without a full lock, drum-led parts in time carry one 'percussion_mix'
  alternative of up to PERCUSSION_SECONDS; a tone gets none, clicks over a
  sub-bass do; a locked drum-led pair is a 'percussion_mix' too
* A song libsndfile cannot open is decoded once a file and rate (read-only,
  shared by threads at once) until release; a failure is retried
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import soundfile

from tasks import smart_fade_cache
from tasks import smart_fade_mix as mix
from test.unit.conftest import same_as_lfilter, smart_fade_click_events

_REAL_PERCUSSIVE = mix._percussive
_LENGTHS = []


@pytest.fixture(autouse=True)
def _not_drum_led(monkeypatch):
    monkeypatch.setattr(mix, '_percussive', lambda *args, **kwargs: False)


@pytest.fixture(autouse=True)
def _clicks_are_the_beats(monkeypatch):
    smart_fade_cache.clear()
    monkeypatch.setattr(mix, '_events', smart_fade_click_events)
    yield
    smart_fade_cache.clear()


@pytest.fixture(autouse=True)
def _pair_lengths(monkeypatch):
    real = mix.lengths
    _LENGTHS.clear()

    def spy(beat, weight):
        _LENGTHS.append(real(beat, weight))
        return _LENGTHS[-1]

    monkeypatch.setattr(mix, 'lengths', spy)


def _click_audio(bpm, seconds, first=0.0, level=0.8, accent=None, bar=4):
    rate = mix.RATE
    audio = np.zeros(int(seconds * rate), dtype=np.float32)
    burst = (np.sin(2 * np.pi * 1000 * np.arange(int(0.03 * rate)) / rate)).astype(np.float32)
    beat, count = first, 0
    while beat + 0.03 < seconds:
        start = int(beat * rate)
        loud = accent is None or (count - accent) % bar == 0
        audio[start:start + burst.size] += (level if loud else 0.6 * level) * burst
        beat += 60.0 / bpm
        count += 1
    return audio


def test_stored_beats_fit_the_local_grid_without_model_inference(monkeypatch):
    def fail(audio):
        pytest.fail('A current profile must bypass model inference')

    monkeypatch.setattr(mix, '_events', fail)
    beats = np.arange(0.125, 90, 0.5)
    analysis = {'seconds': 90.0, 'beats': beats.tolist(), 'downbeats': beats[::4].tolist()}
    result = mix._rhythm('unused', np.zeros(26 * mix.RATE), 36.0, 26.0, (1, 25), analysis=analysis)
    assert result['tempo'] == pytest.approx(120.0)
    assert result['steady']
    assert result['grid'][0] == pytest.approx(0.125)
    assert result['phase'] == 0


def _accented(bpm, seconds, first, accent, bar=4):
    beat = 60.0 / bpm
    return np.array([first + k * beat for k in range(int((seconds - first) / beat) + 1) if (k - accent) % bar == 0])


def _clicks(path, bpm, seconds, first=0.0, level=0.8, accent=None, bar=4):
    audio = _click_audio(bpm, seconds, first, level, accent, bar)
    soundfile.write(path, np.stack([audio, audio], axis=1), mix.RATE)
    return str(path)


def _assert_mix_length(plan, checked=None):
    beats = round(plan['mix_seconds'] / plan['beat_seconds'])
    target = _LENGTHS[-1][0]
    assert beats % mix.BAR_BEATS == 0
    if checked is not None and checked < target:
        assert plan['mix_seconds'] == pytest.approx(checked, abs=0.002)
    else:
        assert abs(plan['mix_seconds'] - target) <= mix.BAR_BEATS * plan['beat_seconds'] / 2 + 0.01
    assert plan['fade_seconds'] == pytest.approx(_LENGTHS[-1][1], abs=1e-4)
    assert plan['swap_at'] == pytest.approx(plan['mix_at'] + beats // 2 * plan['beat_seconds'], abs=0.002)


def _checked_spans(monkeypatch):
    spans = []
    aligned = mix._aligned_entry

    def spy(song_out, at, song_in, entry, seconds, *args, **kwargs):
        spans.append((at, seconds))
        return aligned(song_out, at, song_in, entry, seconds, *args, **kwargs)

    monkeypatch.setattr(mix, '_aligned_entry', spy)
    return spans


def test_two_click_tracks_mix_on_the_beat_at_the_first_tempo(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', 122, 40.0, first=0.2)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert sorted(plan) == [
        'beat_seconds', 'beat_source', 'confidence', 'cues_in', 'cues_out', 'ending', 'entry_bar', 'fade_seconds', 'in_at', 'mix_at', 'mix_seconds',
        'resume_at', 'stretch', 'style', 'swap_at', 'tempo_from', 'tempo_to',
    ]
    assert plan['beat_source'] == ['legacy_peaks', 'legacy_peaks']
    assert plan['confidence'] == 'high'
    assert plan['style'] == 'blend'
    assert plan['beat_seconds'] == pytest.approx(0.5, abs=0.01)
    _assert_mix_length(plan)
    assert plan['tempo_from'] == pytest.approx(120, abs=2)
    assert plan['tempo_to'] == pytest.approx(122, abs=2)
    assert plan['stretch'] == pytest.approx(120 / 122, abs=0.01)
    assert abs(plan['mix_at'] * 2 - round(plan['mix_at'] * 2)) <= 0.08
    assert plan['mix_at'] + plan['mix_seconds'] == pytest.approx(30.0, abs=0.3)
    beats_in = (plan['in_at'] - 0.2) * 122 / 60
    assert abs(plan['in_at'] - 5.0) <= mix.PHRASE_REACH_BEATS * 60 / 122 + 0.01 and abs(beats_in - round(beats_in)) <= 0.08
    assert plan['resume_at'] - plan['in_at'] == pytest.approx(plan['mix_seconds'] * plan['stretch'], abs=0.002)


def test_both_regions_are_tracked_in_parallel(tmp_path, monkeypatch):
    paths = [_clicks(tmp_path / name, bpm, 40.0) for name, bpm in (('a.wav', 120), ('b.wav', 122))]
    ready = threading.Barrier(2)
    track = mix._track_region

    def together(*args):
        ready.wait(timeout=3)
        return track(*args)

    monkeypatch.setattr(mix, '_track_region', together)
    assert mix.plan_transition(paths[0], 30.0, paths[1], 5.0)['style'] == 'blend'


def test_both_energy_curves_are_read_with_the_two_windows(tmp_path, monkeypatch):
    paths = [_clicks(tmp_path / name, bpm, 40.0) for name, bpm in (('a.wav', 120), ('b.wav', 150))]
    ready = threading.Barrier(4)
    track, levels = mix._track_region, mix._levels

    def tracked(*args):
        ready.wait(timeout=3)
        return track(*args)

    def measured(path):
        ready.wait(timeout=3)
        return levels(path)

    monkeypatch.setattr(mix, '_track_region', tracked)
    monkeypatch.setattr(mix, '_levels', measured)
    plan = mix.plan_transition(paths[0], 30.0, paths[1], 5.0)
    assert plan['style'] == 'fade' and plan['beat_rejection'] == 'tempo_gap'


def test_the_harmonic_percussive_split_gives_librosas_numbers():
    import librosa

    size = int(4.3 * mix.RATE)
    tone = 0.1 * np.sin(2 * np.pi * 220.0 * np.arange(size) / mix.RATE)
    audio = (_click_audio(123, 4.3) + tone + 0.01 * np.random.default_rng(7).standard_normal(size)).astype(np.float32)
    for mine, theirs in zip(mix._hpss(audio), librosa.effects.hpss(audio)):
        assert mine.dtype == theirs.dtype and np.array_equal(mine, theirs)


def test_the_lock_is_checked_over_whole_beat_steps_and_the_mix_plays_its_last_bars(tmp_path, monkeypatch):
    spans = _checked_spans(monkeypatch)
    monkeypatch.setattr(mix, 'lengths', lambda beat, weight: (7.4, mix.MIN_MIX_SECONDS))
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', 120, 40.0, first=0.1)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    at, seconds = spans[0]
    assert seconds == pytest.approx(32 * plan['beat_seconds'], abs=0.002) and seconds >= mix.LOCK_SECONDS
    assert plan['mix_seconds'] == pytest.approx(16 * plan['beat_seconds'], abs=0.002)
    assert plan['mix_at'] + plan['mix_seconds'] == pytest.approx(30.0 - mix.LOOK_SECONDS + at + seconds, abs=0.002)
    assert plan['mix_at'] + plan['mix_seconds'] == pytest.approx(30.0, abs=0.2)
    assert plan['resume_at'] - plan['in_at'] == pytest.approx(plan['mix_seconds'] * plan['stretch'], abs=0.002)


def test_a_late_first_beat_shortens_the_checked_span_by_whole_steps_down_to_the_minimum(tmp_path, monkeypatch):
    spans = _checked_spans(monkeypatch)
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', 120, 45.0, first=14.0)
    plan = mix.plan_transition(song_out, 30.0, song_in, 0.0)
    checked = round(spans[0][1] / plan['beat_seconds'])
    assert plan['in_at'] == pytest.approx(14.0, abs=0.05)
    assert checked % mix.BEAT_STEP == 0 and mix.MIN_BEAT_MIX_SECONDS <= spans[0][1] < mix.LOCK_SECONDS
    _assert_mix_length(plan, spans[0][1])
    assert plan['resume_at'] <= mix.LOOK_SECONDS + 2.0
    late = _clicks(tmp_path / 'c.wav', 120, 45.0, first=19.0)
    with pytest.raises(mix.NoRoom) as caught:
        mix.plan_transition(song_out, 30.0, late, 0.0)
    assert caught.value.fade_seconds == pytest.approx(_LENGTHS[-1][1], abs=1e-4)


def test_the_next_song_enters_on_a_nearby_section_start(tmp_path):
    rate = mix.RATE
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    clicks = soundfile.read(_clicks(tmp_path / 'b.wav', 120, 45.0))[0][:, 0]
    t = np.arange(clicks.size) / rate
    chord = sum(0.12 * np.sin(2 * np.pi * f * t) for f in (220.0, 277.18, 329.63, 440.0))
    audio = (clicks + np.where(t >= 7.5, chord, 0.0)).astype(np.float32)
    soundfile.write(tmp_path / 'c.wav', np.stack([audio, audio], axis=1), rate)
    plan = mix.plan_transition(song_out, 30.0, str(tmp_path / 'c.wav'), 5.0)
    assert plan['in_at'] == pytest.approx(7.5, abs=0.5 + 0.01)
    _assert_mix_length(plan)
    plain = mix.plan_transition(song_out, 30.0, _clicks(tmp_path / 'd.wav', 120, 45.0), 5.0)
    assert abs(plain['in_at'] - 5.0) <= mix.PHRASE_REACH_BEATS * 0.5 + 0.01


def test_a_clearly_louder_next_song_rises_in(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0, level=0.1)
    song_in = _clicks(tmp_path / 'b.wav', 122, 40.0, first=0.2)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['style'] == 'rise'
    assert plan['stretch'] == pytest.approx(120 / 122, abs=0.01)
    _assert_mix_length(plan)


def _assert_short_fade(plan):
    beats = round(plan['mix_seconds'] / plan['beat_seconds'])
    assert plan['style'] == 'fade' and plan['stretch'] == 1.0
    assert plan['fade_seconds'] == pytest.approx(_LENGTHS[-1][1], abs=1e-4)
    assert beats == np.ceil(plan['fade_seconds'] / plan['beat_seconds'] - 1e-3)
    assert plan['swap_at'] == pytest.approx(plan['mix_at'] + beats // 2 * plan['beat_seconds'], abs=0.002)
    assert plan['resume_at'] - plan['in_at'] == pytest.approx(plan['mix_seconds'], abs=0.002)
    assert plan['mix_at'] + plan['mix_seconds'] == pytest.approx(30.0, abs=0.3)


def test_tempos_too_far_apart_fade_unstretched_over_the_short_mix(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0, level=0.1)
    song_in = _clicks(tmp_path / 'b.wav', 150, 40.0)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['beat_seconds'] == pytest.approx(0.5, abs=0.01)
    _assert_short_fade(plan)
    beats_in = plan['in_at'] * 150 / 60
    assert abs(plan['in_at'] - 5.0) <= mix.PHRASE_REACH_BEATS * 0.4 + 0.01 and abs(beats_in - round(beats_in)) <= 0.08


def test_a_beat_grid_that_misses_the_beats_fades_instead_of_matching(tmp_path, monkeypatch):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', 120, 40.0, first=0.1)

    def off_grid(audio):
        found = smart_fade_click_events(audio)
        incoming = np.flatnonzero(np.abs(audio) > 0.01)[0] > 0.05 * mix.RATE
        shift = 0.15 if incoming else 0.0
        return dict(found, beats=found['beats'] + shift, downbeats=found['downbeats'] + shift)

    monkeypatch.setattr(mix, '_phrase_entry', lambda audio, grid, target: None)
    assert mix.plan_transition(song_out, 30.0, song_in, 5.0)['style'] == 'blend'
    smart_fade_cache.clear()
    monkeypatch.setattr(mix, '_events', off_grid)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['tempo_from'] == pytest.approx(plan['tempo_to'], abs=1.0)
    _assert_short_fade(plan)


def test_the_onset_check_accepts_beats_on_the_beat_and_refuses_them_100_ms_off():
    song_out = _click_audio(120, 30.0)
    song_in = _click_audio(120, 30.0, first=0.25)
    assert mix._in_step(song_out, 10.0, song_in, 10.25, 8.0, 1.0, 0.5)
    assert not mix._in_step(song_out, 10.0, song_in, 10.15, 8.0, 1.0, 0.5)
    stretched = _click_audio(125, 30.0)
    assert mix._in_step(song_out, 10.0, stretched, 9.6, 8.0, 0.96, 0.5)


def test_small_consistent_onset_offset_is_repaired_but_drift_is_rejected():
    a = _click_audio(120, 16)
    b = _click_audio(120, 16, first=0.07)
    cue = mix._aligned_entry(a, 2, b, 2, 8, 1, 0.5)
    assert cue == pytest.approx(2.07, abs=0.015)
    drifting = np.r_[b[:6 * mix.RATE], _click_audio(120, 10, first=0.145)]
    assert mix._aligned_entry(a, 2, drifting, 2, 8, 1, 0.5) is None
    steady = _click_audio(120, 16)
    late = np.r_[steady[:6 * mix.RATE], _click_audio(120, 10, first=0.12)]
    assert mix._in_step(a, 2, steady, 2, 8, 1, 0.5, halves=True)
    assert not mix._in_step(a, 2, late, 2, 8, 1, 0.5, halves=True)


def test_tempos_match_allows_60_cents_and_half_or_double_time():
    assert mix.tempos_match(120.0, 122.0) and mix.tempos_match(120.0, 118.0)
    assert mix.tempos_match(120.0, 124.0) and mix.tempos_match(124.0, 120.0)
    assert not mix.tempos_match(120.0, 125.0) and not mix.tempos_match(120.0, 150.0)
    assert mix.tempos_match(120.0, 60.5) and mix.tempos_match(120.0, 243.0)
    assert mix.tempos_match(np.array([[120.0], [150.0]]), np.array([[122.0, 150.0]])).tolist() == [[True, False], [False, True]]


def test_the_percussion_mix_accepts_tempos_up_to_its_own_wider_limit():
    assert mix.tempos_match(120.0, 125.0, mix.PERCUSSION_LOCK_CENTS)
    assert mix.tempos_match(120.0, 62.5, mix.PERCUSSION_LOCK_CENTS)
    assert not mix.tempos_match(120.0, 127.0, mix.PERCUSSION_LOCK_CENTS)


def test_lengths_count_felt_beats_fewer_for_a_dense_pair_within_their_limits():
    pop, rock, fast, slow = 60.0 / 104, 60.0 / 115, 60.0 / 170, 60.0 / 70
    assert mix.lengths(pop, 0.0) == pytest.approx((32 * pop, mix.MAX_FADE_SECONDS))
    assert mix.lengths(rock, 1.0) == pytest.approx((24 * rock, 13 * rock))
    assert mix.lengths(fast, 0.0) == pytest.approx((32 * fast, 18 * fast))
    assert mix.lengths(fast, 1.0) == pytest.approx((mix.MIN_BEAT_MIX_SECONDS, mix.MIN_MIX_SECONDS))
    assert mix.lengths(slow, 0.0) == pytest.approx((mix.MAX_BEAT_MIX_SECONDS, mix.MAX_FADE_SECONDS))
    middle = mix.lengths(rock, 0.5)
    assert mix.lengths(rock, 1.0)[0] < middle[0] < mix.lengths(rock, 0.0)[0]


def test_density_needs_both_parts_dense_and_counts_a_drumless_part_as_sparse():
    assert mix.density((0.2, 0.25)) == 1.0 and mix.density((mix.DENSE_SHARE, mix.DENSE_SHARE)) == 1.0
    assert mix.density((0.8, 0.25)) == 0.0 and mix.density((mix.SPARSE_SHARE, 0.2)) == 0.0
    assert mix.density((0.05, 0.25)) == 0.0 and mix.density((None, 0.25)) == 0.0
    assert mix.density((0.425, 0.2)) == pytest.approx(0.5)


def test_a_song_read_at_half_speed_is_felt_at_its_real_pace():
    filled = _click_audio(360, 12.0)
    assert mix._felt(filled, 80.0) == pytest.approx(60.0 / 160)
    assert mix._felt(_click_audio(160, 12.0), 80.0) == pytest.approx(60.0 / 80)
    assert mix._felt(filled, mix.FOLD_BPM) == pytest.approx(60.0 / mix.FOLD_BPM)
    assert mix._feel(filled, 80.0, 11.5, 5.0) == (60.0 / 80, None)


def test_a_dense_pair_crossfades_in_fewer_seconds_than_clicks_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(mix, '_felt', lambda audio, tempo: 0.5)
    t = np.arange(int(40.0 * mix.RATE)) / mix.RATE
    tone_out = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    tone_in = (0.3 * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32)
    shares = [mix.drum_share(_click_audio(bpm, 20.0, level=0.48) + tone[:20 * mix.RATE], 0.0, 15.0)
              for bpm, tone in ((120, tone_out), (150, tone_in))]
    assert all(mix.DRUMLESS_SHARE < share <= mix.DENSE_SHARE for share in shares)
    dense = mix.plan_transition(_write(tmp_path / 'a.wav', _click_audio(120, 40.0, level=0.48) + tone_out), 30.0,
                                _write(tmp_path / 'b.wav', _click_audio(150, 40.0, level=0.48) + tone_in), 5.0)
    _assert_short_fade(dense)
    sparse = mix.plan_transition(_clicks(tmp_path / 'c.wav', 120, 40.0), 30.0, _clicks(tmp_path / 'd.wav', 150, 40.0), 5.0)
    _assert_short_fade(sparse)
    assert dense['fade_seconds'] == pytest.approx(mix.FADE_BEATS[1] * 0.5)
    assert sparse['fade_seconds'] == pytest.approx(mix.FADE_BEATS[0] * 0.5)
    assert dense['mix_seconds'] < sparse['mix_seconds']


def test_a_tempo_between_the_tracker_frames_is_measured_finely(tmp_path):
    bpm = 60.0 / (42.33 * 512 / mix.RATE)
    song_out = _clicks(tmp_path / 'a.wav', bpm, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', bpm, 40.0, first=0.2)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['tempo_from'] == pytest.approx(bpm, abs=0.3)
    assert plan['tempo_to'] == pytest.approx(bpm, abs=0.3)


def test_songs_without_a_beat_raise_value_error(tmp_path):
    silent = tmp_path / 'silent.wav'
    soundfile.write(silent, np.zeros((mix.RATE * 40, 2), dtype=np.float32), mix.RATE)
    with pytest.raises(ValueError):
        mix.plan_transition(str(silent), 30.0, str(silent), 5.0)


def _on(times, at, slack=0.006):
    return bool(np.min(np.abs(np.asarray(times) - at)) <= slack)


def test_a_lock_starts_on_a_downbeat_and_enters_on_the_next_songs_own_downbeat(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0, accent=1)
    song_in = _clicks(tmp_path / 'b.wav', 122, 40.0, first=0.2, accent=2)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    beats = round(plan['mix_seconds'] / plan['beat_seconds'])
    assert plan['style'] == 'blend' and beats % mix.BAR_BEATS == 0
    assert not _on(_accented(120, 40.0, 0.0, 1), 30.0 - beats * 0.5)
    assert _on(_accented(120, 40.0, 0.0, 1), plan['mix_at'])
    assert _on(_accented(122, 40.0, 0.2, 2), plan['in_at'])
    assert plan['entry_bar'] == pytest.approx(mix.BAR_BEATS * 60.0 / 122, abs=0.01)


@pytest.mark.parametrize('accent', [0, 1, 2, 3])
def test_every_bar_shift_of_the_next_song_still_meets_downbeat_on_downbeat(tmp_path, accent):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0, accent=0)
    song_in = _clicks(tmp_path / 'b.wav', 120, 40.0, first=0.1, accent=accent)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['style'] == 'blend'
    assert _on(_accented(120, 40.0, 0.0, 0), plan['mix_at'])
    assert _on(_accented(120, 40.0, 0.1, accent), plan['in_at'])


def test_an_unknown_bar_position_on_either_song_plays_the_crossfade(tmp_path, monkeypatch):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', 122, 40.0, first=0.2)
    assert mix.plan_transition(song_out, 30.0, song_in, 5.0)['style'] == 'blend'
    smart_fade_cache.clear()
    monkeypatch.setattr(mix, '_events', lambda audio: dict(smart_fade_click_events(audio), downbeats=np.zeros(0)))
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    _assert_short_fade(plan)
    assert plan['beat_rejection'] == 'meter_unknown' and plan['confidence'] != 'high' and 'alternatives' not in plan
    smart_fade_cache.clear()

    def half_bars(audio):
        found = smart_fade_click_events(audio)
        return dict(found, downbeats=found['beats'][::2])

    monkeypatch.setattr(mix, '_events', half_bars)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['style'] == 'fade' and plan['beat_rejection'] == 'bar_phase'


def test_three_beats_a_bar_never_lock_with_four(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0, accent=0)
    waltz = _clicks(tmp_path / 'b.wav', 122, 40.0, first=0.2, accent=0, bar=3)
    plan = mix.plan_transition(song_out, 30.0, waltz, 5.0)
    assert plan['style'] == 'fade' and plan['beat_rejection'] == 'meter_unknown'


def test_an_unsteady_beat_does_not_lock(tmp_path, monkeypatch):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    near = _clicks(tmp_path / 'c.wav', 122, 40.0, first=0.2)
    jitter = np.random.default_rng(5).uniform(-0.09, 0.09, 200)

    def unsteady(audio):
        found = smart_fade_click_events(audio)
        return dict(found, beats=found['beats'] + jitter[:found['beats'].size])

    monkeypatch.setattr(mix, '_events', unsteady)
    plan = mix.plan_transition(song_out, 30.0, near, 5.0)
    _assert_short_fade(plan)
    assert plan['beat_rejection'] == 'beat_tracking' and plan['confidence'] != 'high'


def test_a_half_time_next_song_counts_its_own_longer_bar(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    half = _clicks(tmp_path / 'b.wav', 60.5, 40.0, first=0.2)
    plan = mix.plan_transition(song_out, 30.0, half, 5.0)
    assert plan['style'] == 'blend' and plan['entry_bar'] == pytest.approx(mix.BAR_BEATS * 60.0 / 60.5, abs=0.02)


def test_tempos_more_than_60_cents_apart_crossfade_even_when_their_beats_lock(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    apart = _clicks(tmp_path / 'b.wav', 125, 40.0, first=0.2)
    assert not mix.tempos_match(120.0, 125.0) and 1200 * np.log2(125 / 120) > mix.MAX_LOCK_CENTS
    plan = mix.plan_transition(song_out, 30.0, apart, 5.0)
    _assert_short_fade(plan)
    assert plan['confidence'] != 'high'
    double = mix.plan_transition(song_out, 30.0, _clicks(tmp_path / 'c.wav', 244, 40.0, first=0.2), 5.0)
    assert double['style'] == 'blend' and double['stretch'] == pytest.approx(240 / 244, abs=0.01)


def test_a_locked_pair_of_drum_led_parts_is_mixed_as_a_percussion_mix(tmp_path, monkeypatch):
    monkeypatch.setattr(mix, '_percussive', _REAL_PERCUSSIVE)
    drums_out = tmp_path / 'a.wav'
    drums_in = tmp_path / 'b.wav'
    soundfile.write(drums_out, np.stack([_click_audio(120, 40.0)] * 2, axis=1), mix.RATE)
    soundfile.write(drums_in, np.stack([_click_audio(122, 40.0, first=0.2)] * 2, axis=1), mix.RATE)
    plan = mix.plan_transition(str(drums_out), 30.0, str(drums_in), 5.0)
    assert plan['style'] == 'percussion_mix' and plan['confidence'] == 'high' and 'beat_rejection' not in plan
    assert plan['stretch'] == pytest.approx(120 / 122, abs=0.01)
    _assert_mix_length(plan)
    t = np.arange(int(40.0 * mix.RATE)) / mix.RATE
    chords = _click_audio(122, 40.0, first=0.2) + 0.3 * np.sin(2 * np.pi * 220.0 * t) * np.minimum(1.0, t)
    soundfile.write(tmp_path / 'c.wav', np.stack([chords] * 2, axis=1).astype(np.float32), mix.RATE)
    assert mix.plan_transition(str(drums_out), 30.0, str(tmp_path / 'c.wav'), 5.0)['style'] in ('blend', 'fade')


def test_drum_led_parts_whose_beats_line_up_get_a_percussion_mix_when_the_long_mix_fails(tmp_path, monkeypatch):
    outgoing = _clicks(tmp_path / 'a.wav', 120, 40.0)
    incoming = _clicks(tmp_path / 'b.wav', 126, 40.0, first=0.2)
    monkeypatch.setattr(mix, '_in_step', lambda a, start, b, entry, seconds, rate, beat, **kwargs: seconds < mix.PERCUSSION_SECONDS[1] + 0.1)
    monkeypatch.setattr(mix, '_percussive', lambda *args: True)

    plan = mix.plan_transition(outgoing, 30, incoming, 5)

    assert plan['style'] == 'fade' and plan['beat_rejection'] == 'tempo_gap'
    option, = plan['alternatives']
    assert option['style'] == 'percussion_mix' and option['beat_seconds'] == pytest.approx(0.5, abs=0.01)
    assert option['mix_seconds'] == pytest.approx(mix.PERCUSSION_SECONDS[1], abs=0.06)
    assert option['stretch'] == pytest.approx(120 / 126, abs=0.01)
    assert option['mix_at'] + option['mix_seconds'] <= 30.0 + 0.01


def test_the_percussion_mix_needs_its_drums_in_time_in_both_halves(tmp_path, monkeypatch):
    outgoing = _clicks(tmp_path / 'a.wav', 120, 40.0)
    incoming = _clicks(tmp_path / 'b.wav', 126, 40.0, first=0.2)
    monkeypatch.setattr(mix, '_percussive', lambda *args: True)
    asked = []
    real = mix._aligned_entry

    def recorded(*args, halves=False):
        asked.append(halves)
        return real(*args, halves=halves)

    monkeypatch.setattr(mix, '_aligned_entry', recorded)
    plan = mix.plan_transition(outgoing, 30, incoming, 5)
    assert asked and all(asked) and plan['alternatives'][0]['style'] == 'percussion_mix'


def test_parts_that_are_not_drum_led_get_no_percussion_mix(tmp_path, monkeypatch):
    rate = mix.RATE
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(10 * rate) / rate)).astype(np.float32)
    assert _REAL_PERCUSSIVE(_click_audio(120, 10.0), 0.0, 8.0) and not _REAL_PERCUSSIVE(tone, 0.0, 8.0)
    t = np.arange(10 * rate) / rate
    sub_bass = (0.5 * np.sin(2 * np.pi * 55.0 * t)).astype(np.float32)
    assert _REAL_PERCUSSIVE(_click_audio(120, 10.0) + sub_bass, 0.0, 8.0)
    assert not _REAL_PERCUSSIVE(_click_audio(120, 10.0) + tone, 0.0, 8.0)
    outgoing = _clicks(tmp_path / 'a.wav', 120, 40.0)
    incoming = _clicks(tmp_path / 'b.wav', 126, 40.0, first=0.2)
    monkeypatch.setattr(mix, '_in_step', lambda a, start, b, entry, seconds, rate, beat, **kwargs: seconds < mix.PERCUSSION_SECONDS[1] + 0.1)
    monkeypatch.setattr(mix, '_percussive', lambda *args: False)
    assert 'alternatives' not in mix.plan_transition(outgoing, 30, incoming, 5)


def test_one_pass_k_weighting_gives_the_numbers_of_two_lfilter_calls(monkeypatch):
    from scipy.signal import lfilter

    from tasks import smart_fade_dsp

    rng = np.random.default_rng(3)
    for rate in (48000, 44100, 22050, 16000):
        (shelf_b, shelf_a), (pass_b, pass_a) = mix.k_filters(rate)
        for shape in ((2, 30001), (7001,), (3, 5), (1, 0)):
            audio = (0.3 * rng.standard_normal(shape)).astype(np.float32)
            single = lfilter(pass_b, pass_a, lfilter(shelf_b, shelf_a, audio))
            weighted = mix._k_weighted(audio, rate)
            assert weighted.dtype == single.dtype == np.float32 and same_as_lfilter(weighted, single)
            wide = audio.astype(np.float64)
            double = smart_fade_dsp.k_weighted(wide, mix.k_filters(rate))
            assert double.dtype == np.float64
            assert same_as_lfilter(double, lfilter(pass_b, pass_a, lfilter(shelf_b, shelf_a, wide)))
    listed = ([1.0002, -1.9, 0.91], [1.0, -1.89, 0.9]), ([1.0, -2.0, 1.0], [1.0, -1.99, 0.99])
    signal = (0.3 * rng.standard_normal(9001)).astype(np.float32)
    expected = lfilter(*listed[1], lfilter(*listed[0], signal))
    assert same_as_lfilter(smart_fade_dsp.k_weighted(signal, listed), expected)
    monkeypatch.setattr(smart_fade_dsp.jit_config, 'DISABLE_JIT', 1)
    assert np.array_equal(smart_fade_dsp.k_weighted(signal, listed), expected)


@pytest.mark.parametrize('jit_off', [False, True])
def test_carried_k_weighting_gives_the_numbers_of_lfilter_with_zi_block_after_block(monkeypatch, jit_off):
    from scipy.signal import lfilter

    from tasks import smart_fade_dsp

    if jit_off:
        monkeypatch.setattr(smart_fade_dsp.jit_config, 'DISABLE_JIT', 1)
    rng = np.random.default_rng(5)
    for rate, channels in ((44100, 2), (48000, 1), (22050, 6)):
        filters = mix.k_filters(rate)
        wanted_state = [np.zeros((channels, 2)) for _ in filters]
        state = np.zeros((2, channels, 2))
        for size in (4096, 1, 3, 777, 4096):
            lanes = (0.4 * rng.standard_normal((channels, size))).astype(np.float32)
            lanes[:, :2] = -0.0
            wanted = lanes
            for n, (b, a) in enumerate(filters):
                wanted, wanted_state[n] = lfilter(b, a, wanted, axis=1, zi=wanted_state[n])
            got = smart_fade_dsp.k_weighted_carried(lanes, filters, state)
            assert got.dtype == np.float64 and same_as_lfilter(got, wanted, bitwise=True)
            assert all(same_as_lfilter(carried, kept) for kept, carried in zip(wanted_state, state))


def test_a_full_scale_997_hz_tone_measures_minus_3_lufs(tmp_path):
    rate = 48000
    tone = np.sin(2 * np.pi * 997 * np.arange(20 * rate) / rate)
    assert float(mix._lufs(np.mean(mix._k_weighted(tone, rate)[rate:] ** 2))) == pytest.approx(-3.01, abs=0.05)
    path = tmp_path / 'tone.wav'
    soundfile.write(path, (0.5 * tone).astype(np.float32), rate, subtype='FLOAT')
    levels = mix._levels(str(path))
    assert levels['loudness'] == pytest.approx(-3.01 - 6.02, abs=0.3)


SILENT = -120.0


def _curve(*pieces):
    return np.concatenate([np.linspace(a, b, int(round(seconds / mix.STEP_SECONDS)), endpoint=False) for seconds, a, b in pieces])


def _db_levels(curve):
    energy = 10.0 ** ((curve + 0.691) / 10.0)
    return {'energy': energy, 'loudness': mix._integrated(energy), 'seconds': curve.size * mix.STEP_SECONDS + mix.BLOCK_SECONDS - mix.STEP_SECONDS}


def test_a_default_crossfade_starts_where_the_mix_dips_least_within_the_last_30_seconds():
    ending = _db_levels(_curve((180.0, -14.0, -14.0), (12.0, -14.0, -40.0), (8.0, -40.0, -40.0)))
    quiet_intro = _db_levels(_curve((8.0, -32.0, -32.0), (100.0, -14.0, -14.0)))
    beats = np.arange(165.0, 190.0, 0.5)
    chosen = mix._fuller_start(ending, 0.0, beats, 185.0, quiet_intro, 0.0, 10.0)
    assert chosen < 185.0 and chosen + 10.0 >= ending['seconds'] - mix.EDGE_SECONDS
    gain = mix._mix_floor(ending, chosen, quiet_intro, 0.0, 10.0) - mix._mix_floor(ending, 185.0, quiet_intro, 0.0, 10.0)
    assert gain >= mix.FLOOR_GAIN_DB
    early = mix._fuller_start(ending, 0.0, np.arange(100.0, 190.0, 0.5), 185.0, quiet_intro, 0.0, 10.0)
    assert early + 10.0 >= ending['seconds'] - mix.EDGE_SECONDS
    steady = _db_levels(_curve((200.0, -14.0, -14.0)))
    assert mix._fuller_start(steady, 0.0, beats, 185.0, steady, 0.0, 10.0) == 185.0


def test_an_unlocked_fade_from_full_level_into_a_quieter_start_has_low_confidence():
    ending = _db_levels(_curve((150.0, -16.0, -16.0), (50.0, -12.0, -12.0), (6.0, -12.0, -60.0), (2.0, SILENT, SILENT)))
    quiet = _db_levels(_curve((1.0, SILENT, SILENT), (30.0, -20.0, -20.0), (120.0, -12.0, -12.0)))
    strong = _db_levels(_curve((40.0, -10.0, -10.0), (110.0, -14.0, -14.0)))
    assert mix._confidence(ending, 180.0, quiet, 10.0, 10.0, 10.0, False) == 'low'
    assert mix._confidence(ending, 180.0, strong, 10.0, 10.0, 10.0, False) == 'medium'
    assert mix._confidence(ending, 100.0, quiet, 10.0, 10.0, 10.0, False) == 'medium'
    assert mix._confidence(ending, 180.0, quiet, 10.0, 10.0, 10.0, True) == 'high'


def _bedded(bpm, seconds, quiet_seconds, quiet_db):
    rate = mix.RATE
    audio = _click_audio(bpm, seconds) + 0.2 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate).astype(np.float32)
    audio[:int(quiet_seconds * rate)] *= 10.0 ** (quiet_db / 20.0)
    return audio


def _write(path, audio):
    soundfile.write(path, np.stack([audio, audio], axis=1), mix.RATE)
    return str(path)


def test_a_planned_fade_into_a_quieter_next_song_has_low_confidence(tmp_path):
    song_out = _write(tmp_path / 'a.wav', _bedded(120, 40.0, 20.0, -3.0))
    quiet = _write(tmp_path / 'b.wav', _bedded(150, 40.0, 20.0, -4.0))
    steady = _write(tmp_path / 'c.wav', _bedded(150, 40.0, 0.0, 0.0))
    plan = mix.plan_transition(song_out, 30.0, quiet, 5.0)
    assert plan['style'] == 'fade' and plan['confidence'] == 'low'
    assert mix.plan_transition(song_out, 30.0, steady, 5.0)['confidence'] == 'medium'


def _m4a(path, audio):
    av = pytest.importorskip('av')
    with av.open(str(path), 'w', format='mp4') as out:
        stream = out.add_stream('aac', rate=mix.RATE)
        stream.layout = 'mono'
        for start in range(0, audio.size, 1024):
            frame = av.AudioFrame.from_ndarray(audio[None, start:start + 1024].astype(np.float32), format='fltp', layout='mono')
            frame.sample_rate = mix.RATE
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return str(path)


def test_an_aac_m4a_song_that_libsndfile_cannot_open_plans_through_the_analysis_loader(tmp_path):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _m4a(tmp_path / 'b.m4a', _click_audio(120, 40.0, first=0.2))
    with pytest.raises(soundfile.SoundFileRuntimeError):
        soundfile.info(song_in)
    assert mix._region(song_in, 5.0, 10.0).size == pytest.approx(10.0 * mix.RATE, abs=2)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['style'] == 'blend' and plan['confidence'] == 'high'
    assert plan['tempo_to'] == pytest.approx(120, abs=2)


def _toned(path, bpm, seconds, first=0.0, fade_from=None):
    audio = _click_audio(bpm, seconds, first) + (0.1 * np.sin(2 * np.pi * 220.0 * np.arange(int(seconds * mix.RATE)) / mix.RATE)).astype(np.float32)
    if fade_from is not None:
        t = np.arange(audio.size) / mix.RATE
        audio = (audio * 10 ** (-2.0 * np.clip(t - fade_from, 0.0, None) / 20)).astype(np.float32)
    soundfile.write(path, np.stack([audio, audio], axis=1), mix.RATE)
    return str(path)


def test_a_natural_fade_on_the_ending_song_ends_the_mix_where_it_starts(tmp_path):
    song_in = _toned(tmp_path / 'b.wav', 122, 40.0, first=0.2)
    steady = mix.plan_transition(_toned(tmp_path / 'a.wav', 120, 40.0), 30.0, song_in, 5.0)
    assert steady['ending'] == 'steady' and 'ending_at' not in steady
    smart_fade_cache.clear()
    plan = mix.plan_transition(_toned(tmp_path / 'f.wav', 120, 40.0, fade_from=22.0), 30.0, song_in, 5.0)
    assert plan['ending'] == 'fade' and 22.0 <= plan['ending_at'] <= 23.5
    assert abs(plan['mix_at'] + plan['mix_seconds'] - plan['ending_at']) <= plan['beat_seconds'] + 0.01
    assert steady['mix_at'] + steady['mix_seconds'] > plan['ending_at'] + 4.0


def test_a_lock_tries_the_bars_around_the_entry_when_the_first_ones_do_not_line_up(tmp_path, monkeypatch):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', 120, 40.0, first=0.1)
    first = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    smart_fade_cache.clear()
    real = mix._aligned_entry
    b_start = 5.0 - mix.PHRASE_LEAD_SECONDS

    def picky(song_out, at, song_in, entry, seconds, rate, beat, halves=False):
        return None if b_start + entry <= first['in_at'] + 0.01 else real(song_out, at, song_in, entry, seconds, rate, beat, halves=halves)

    monkeypatch.setattr(mix, '_aligned_entry', picky)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['style'] == 'blend'
    bar = mix.BAR_BEATS * plan['beat_seconds']
    shift = (plan['in_at'] - first['in_at']) / bar
    assert shift > 0.5 and abs(shift - round(shift)) * bar < 0.02


def test_a_lock_takes_a_fuller_start_when_its_mix_dips_much_less(tmp_path, monkeypatch):
    song_out = _clicks(tmp_path / 'a.wav', 120, 40.0)
    song_in = _clicks(tmp_path / 'b.wav', 120, 40.0, first=0.1)
    first = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    smart_fade_cache.clear()
    monkeypatch.setattr(mix, '_mix_floor', lambda ending, a_at, starting, b_at, seconds: 10.0 if b_at > first['in_at'] + 0.5 else 0.0)
    plan = mix.plan_transition(song_out, 30.0, song_in, 5.0)
    assert plan['style'] == 'blend' and plan['in_at'] > first['in_at'] + 0.5


def test_line_by_line_medians_match_scipy_for_any_kernel():
    from scipy.ndimage import median_filter

    magnitude = np.random.default_rng(11).random((70, 90)).astype(np.float32)
    magnitude[:, 20:30] = 0.0
    magnitude[40:44] = magnitude[40, :1]
    for values in (magnitude, magnitude[:, :6]):
        for kernel in (12, 13, mix.HPSS_KERNEL):
            rows = mix._line_medians(values, kernel)
            columns = mix._line_medians(np.ascontiguousarray(values.T), kernel).T
            assert np.array_equal(rows, median_filter(values, size=(1, kernel), mode='reflect'))
            assert np.array_equal(columns, median_filter(values, size=(kernel, 1), mode='reflect'))


@pytest.mark.parametrize('channels', [1, 2, 3])
def test_a_window_reads_the_numbers_librosa_load_reads(tmp_path, channels):
    import librosa

    audio = (0.3 * np.random.default_rng(channels).standard_normal((int(6.0 * 48000), channels))).astype(np.float32)
    audio[:200] = -0.0
    path = str(tmp_path / 'song.flac')
    soundfile.write(path, audio, 48000)
    for rate, start, seconds in ((48000, 0.0, None), (mix.RATE, 2.5, 3.0), (16000, -1.0, 4.0), (mix.LEVEL_RATE, 1.0, None)):
        wanted, _rate = librosa.load(path, sr=rate, mono=True, offset=max(0.0, start), duration=seconds)
        read = mix._load(path, rate, start, seconds)
        assert read.dtype == np.float32 and np.array_equal(read, wanted)


@pytest.mark.parametrize('channels', [1, 2, 3, 6])
def test_mono_is_librosa_to_mono_bit_for_bit(channels):
    import librosa

    frames = (0.5 * np.random.default_rng(channels).standard_normal((4096, channels))).astype(np.float32)
    frames[:64] = -0.0
    frames[64:128] = np.float32(1e-45)
    frames = frames[:, 0].copy() if channels == 1 else frames
    wanted = librosa.to_mono(np.ascontiguousarray(frames.T))
    assert np.array_equal(mix._mono(frames).view(np.uint32), wanted.view(np.uint32))
    broken = frames.copy()
    broken.flat[5] = np.nan
    with pytest.raises(librosa.util.exceptions.ParameterError):
        mix._mono(broken)


def test_mono_follows_a_to_mono_that_keeps_negative_zero(monkeypatch):
    import librosa

    def older(y):
        librosa.util.valid_audio(y)
        if y.ndim == 1:
            return y
        total = y[0].copy()
        for row in y[1:]:
            total += row
        return np.true_divide(total, np.intp(y.shape[0]), out=total, casting='unsafe')

    frames = (0.5 * np.random.default_rng(9).standard_normal((4096, 2))).astype(np.float32)
    frames[:64] = -0.0
    monkeypatch.setattr(librosa, 'to_mono', older)
    mix._mono_adds_zero.cache_clear()
    try:
        assert np.array_equal(mix._mono(frames).view(np.uint32), older(np.ascontiguousarray(frames.T)).view(np.uint32))
        assert np.signbit(mix._mono(frames)[:64]).all()
    finally:
        mix._mono_adds_zero.cache_clear()


def test_threaded_medians_match_scipy_for_any_kernel():
    from scipy.ndimage import median_filter

    magnitude = np.random.default_rng(7).random((70, 90)).astype(np.float32)
    for kernel in (13, mix.HPSS_KERNEL):
        for threads in (None, 1, 10):
            harmonic, percussive = mix._medians(magnitude, kernel, threads)
            assert np.array_equal(harmonic, median_filter(magnitude, size=(1, kernel), mode='reflect'))
            assert np.array_equal(percussive, median_filter(magnitude, size=(kernel, 1), mode='reflect'))


def _key_choice(monkeypatch, keys_out, analysis=({'tones': []}, {'tones': []})):
    from tasks import smart_fade_analysis

    combos = [(0.0, 16, None, at, 8.0, 0) for at in sorted(keys_out)]
    monkeypatch.setattr(mix, '_aligned_entry', lambda *args: 1.0)
    monkeypatch.setattr(smart_fade_analysis, 'region_key',
                        lambda profile, start, end: keys_out[start] if profile is analysis[0] else ['C', 'major'])
    chosen, _aligned = mix._locked_choice(combos, None, None, 1.0, 0.5, None, 8.0, 0.0, 0.0, analysis=analysis)
    return chosen[3]


def test_a_stored_key_only_drops_a_lock_that_clearly_clashes_and_keeps_the_planner_order(monkeypatch):
    assert _key_choice(monkeypatch, {0.0: ['F#', 'major'], 10.0: ['G', 'major'], 20.0: ['C', 'major']}) == 10.0
    assert _key_choice(monkeypatch, {0.0: ['A', 'minor'], 10.0: ['C', 'major']}) == 0.0
    assert _key_choice(monkeypatch, {0.0: None, 10.0: ['C', 'major']}) == 0.0
    assert _key_choice(monkeypatch, {0.0: ['F#', 'major'], 10.0: ['E', 'major']}) == 0.0
    assert _key_choice(monkeypatch, {0.0: ['F#', 'major'], 10.0: ['C', 'major']}, analysis=None) == 0.0


def test_pickup_cues_enter_on_beat_3_or_4_against_the_same_beat_of_the_ending_song():
    grid = np.arange(0.0, 30.0, 0.5)
    found = {'grid': grid, 'phase': 0}
    entries = mix._lock_entries(found, 4.0, None, [(5.0, 0.9), (5.5, 0.8), (4.5, 0.7), (6.0, 0.6)])
    assert (5.0, 2) in entries and (5.5, 3) in entries and (6.0, 0) in entries
    assert all(abs(entry - 4.5) > 1e-6 for entry, _position in entries)
    assert [entry for entry, position in entries if position == 0][:1] == [4.0]
    assert {2.0, 6.0, 8.0} <= {entry for entry, position in entries if position == 0}
    song = np.zeros(40 * mix.RATE, dtype=np.float32)
    combos = mix._lock_combos(dict(found, grid=np.arange(0.0, 40.0, 0.5)), 0.5, song, [30.0], [(5.0, 2)], song, 1.0)
    assert combos and all(abs((combo[3] - 1.0) % 2.0) < 1e-6 for combo in combos)


def test_an_even_click_track_carries_no_cue_into_the_plan(tmp_path):
    plan = mix.plan_transition(_clicks(tmp_path / 'a.wav', 120, 40.0), 30.0, _clicks(tmp_path / 'b.wav', 122, 40.0, first=0.2), 5.0)
    assert plan['cues_out'] == [] and plan['cues_in'] == []


def _unreadable(monkeypatch, tmp_path, decode):
    import librosa

    from tasks.analysis import song

    def refuse(*args, **kwargs):
        raise soundfile.SoundFileRuntimeError('Format not recognised.')

    monkeypatch.setattr(librosa, 'load', refuse)
    monkeypatch.setattr(song, 'robust_load_audio_with_fallback', decode)
    path = tmp_path / 'song.m4a'
    path.write_bytes(b'aac')
    return str(path)


def test_a_song_libsndfile_cannot_open_is_decoded_once_a_rate_until_it_is_released(tmp_path, monkeypatch):
    decoded = []

    def decode(path, target_sr):
        decoded.append(target_sr)
        return np.arange(10 * target_sr, dtype=np.float32), target_sr

    path = _unreadable(monkeypatch, tmp_path, decode)
    try:
        window = mix._load(path, 1000, 2.0, 3.0)
        whole = mix._load(path, 1000)
        assert np.array_equal(window, np.arange(2000, 5000)) and whole.size == 10000 and decoded == [1000]
        mix._load(path, 500, 1.0, 1.0)
        assert decoded == [1000, 500]
        with pytest.raises(ValueError):
            whole[0] = 1.0
        mix.release([path])
        mix._load(path, 1000)
        assert decoded == [1000, 500, 1000]
    finally:
        mix.release([path])


def test_threads_reading_one_unreadable_song_at_once_share_its_decode_and_a_failure_is_retried(tmp_path, monkeypatch):
    ready = threading.Barrier(2)
    decoded = []

    def decode(path, target_sr):
        decoded.append(target_sr)
        time.sleep(0.2)
        return (None, None) if len(decoded) == 1 else (np.ones(target_sr, dtype=np.float32), target_sr)

    path = _unreadable(monkeypatch, tmp_path, decode)

    def read():
        ready.wait(timeout=3)
        return mix._load(path, 100)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(read) for _ in range(2)]
            for future in futures:
                with pytest.raises(RuntimeError, match='could not be decoded'):
                    future.result(timeout=5)
        assert decoded == [100]
        assert mix._load(path, 100).size == 100 and decoded == [100, 100]
    finally:
        mix.release([path])


def test_stored_beat_times_are_cut_to_the_reach_around_both_cues():
    assert mix._beat_times({'beats': [1.0, 5.0, 9.0, 12.5]}, 2.0, 12.0).tolist() == [5.0, 9.0]
    assert mix._beat_times({'beats': None}, 0.0, 10.0).size == 0
    assert mix._beat_times({}, 0.0, 10.0).size == 0

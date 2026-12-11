# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Balanced smart fades retain overlap while preferring audible, nearby cues.

Main Features:
* Energy and vocal competition guide a joint, bounded cue search.
* Continuous vocals keep a real crossfade with moderate incoming trimming.
* Musical grids survive cue changes; missing detectors impose no veto.
* Local recovery keeps up to four more source seconds without shortening fades,
  moving a beat mix only by whole bars (the next song by its own entry_bar);
  final cues off that grid are caught.
* Ending-only recovery restores early cues while preserving the approved vocal taper.
* MusiCNN covers short regions and edge patches; Silero complements it, both
  hearing one read at once; MusiCNN runs PREDICT_PATCHES patches a call, in order.
* Silero runs on smart fade's own VAD_THREADS-thread session without spinning,
  passed to analyze_audio, never the shared lyrics session.
* A percussion mix alternative wins only where no voices overlap; a locked
  percussion mix with competing voices is a beat mix (it gets the vocal EQ).
* A beat mix whose moved cues lose the beat keeps its verified cues when no voices
  clash there, else it is the default 10-second crossfade.
* Cues: an unlocked entry moves onto a strong cue and stays there through the
  recovery; an end on a cue or at a natural fade is not moved later; no entry
  in the middle of a sung phrase.
* The warm-up also runs the drum share and the onset picking once and
  compiles the K-weighting for float32 and float64.
* Voice activity of any point shape equals the span-by-span test; a read's
  80th-percentile loudness is computed once an array, at most
  REFERENCE_MEMORY arrays kept.
* A quiet outro under the song level stays out of the lead-in; an applause
  opening keeps the entry after the music starts; the ranking hands nearby
  distinct runner-up ends to the planner; one reader slices sub-windows.
* Outside a sung ending, the energy and clash cost's own pick joins the
  placements as energy_cue when it lands elsewhere; settled without the
  quiet-tail cost it is always there as classic_cue.
* A shorter alternative (energy_placement) is placed like a sung ending; one
  marked classic is settled like classic_cue; placements=False builds none.
"""

from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest
import soundfile

from tasks import smart_fade_dsp
from tasks import smart_fade_voice as voice

PLAN = {
    'mix_at': 100.0, 'mix_seconds': 16.0, 'in_at': 8.0, 'resume_at': 24.0, 'stretch': 1.0,
    'tempo_from': 120.0, 'tempo_to': 120.0, 'style': 'blend', 'swap_at': 108.0, 'beat_seconds': 0.5,
    'confidence': 'high',
}


def _inspection(start, seconds, spans, loudness=None):
    count = max(1, int(round(seconds / voice.mix.STEP_SECONDS)))
    return {'at': start, 'seconds': seconds, 'spans': spans, 'bounds': (0.0, seconds),
            'loudness': np.zeros(count) if loudness is None else loudness}


def _inspect_pair(monkeypatch, out_spans=None, in_spans=None, fade_at=None, duration=140.0, failed=False):
    def heard(path, start, seconds):
        if path == 'out':
            length = duration - start
            spans = [(0.0, length)] if out_spans is None else [(a - start, b - start) for a, b in out_spans]
            grid = start + np.arange(max(1, int(round(length / voice.mix.STEP_SECONDS)))) * voice.mix.STEP_SECONDS
            loudness = -np.maximum(0.0, grid - fade_at) if fade_at is not None else np.zeros(grid.size)
            return _inspection(start, length, None if failed else spans, loudness)
        return _inspection(0.0, seconds, None if failed else ([(0.0, seconds)] if in_spans is None else in_spans))
    monkeypatch.setattr(voice, '_heard', heard)


def test_continuous_vocals_keep_a_multisecond_overlap_and_a_moderate_incoming_cut(monkeypatch):
    _inspect_pair(monkeypatch)
    moved = voice.clear_voice('out', 'in', PLAN)
    assert 10.0 <= moved['mix_seconds'] <= 14.0
    assert moved['mix_at'] + moved['mix_seconds'] == 118.0
    assert moved['in_at'] == 6.0 and 'in_delay' not in moved
    assert moved['voice']['recovered_seconds'] == 4.0
    assert moved['resume_at'] == moved['in_at'] + moved['mix_seconds']
    assert moved['style'] == 'blend' and moved['beat_seconds'] == 0.5
    assert moved['voice']['clash'] is True
    assert PLAN['mix_seconds'] == 16.0


def test_vocal_pause_keeps_the_outgoing_cue_and_waits_for_a_clear_incoming_gap():
    ending = _inspection(90.0, 40.0, [])
    starting = _inspection(0.0, 35.0, [(5.0, 8.6), (9.0, 9.7)])
    plan = dict(PLAN, style='fade', voice={'recovered_in': 1.0, 'recovered_seconds': 2.0})
    pause = voice._entry_at_pause(ending, starting, plan)
    assert pause['cue_adjustment'] == 'vocal_pause'
    assert pause['in_at'] == 9.8 and pause['resume_at'] == 25.8
    assert pause['mix_at'] == plan['mix_at'] and pause['mix_seconds'] == plan['mix_seconds']
    assert pause['phrase_cuts'] == 0 and pause['voice']['recovered_seconds'] == 1.0
    assert voice._entry_at_pause(ending, starting, dict(plan, latest_entry=9.0)) is None
    assert voice._entry_at_pause(ending, dict(starting, spans=[]), plan) is None


def test_vocal_pause_for_a_locked_mix_checks_onsets_at_the_next_whole_bar(monkeypatch):
    ending = dict(_inspection(90.0, 40.0, []), samples=np.zeros(1))
    starting = dict(_inspection(0.0, 35.0, [(7.0, 8.6)]), samples=np.zeros(1))
    plan = dict(PLAN, voice={})
    monkeypatch.setattr(voice.mix, '_in_step', lambda *args: False)
    assert voice._entry_at_pause(ending, starting, plan) is None
    monkeypatch.setattr(voice.mix, '_in_step', lambda *args: True)
    pause = voice._entry_at_pause(ending, starting, plan)
    assert pause['in_at'] == 10.0 and pause['resume_at'] == 26.0
    assert voice._whole_bars(plan, pause)


def test_voice_analysis_reuses_only_identical_windows_and_retries_a_failed_detector(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_LEVEL_CACHE_SIZE', 128)
    calls = {'sung': 0, 'spoken': 0}

    def sung(audio):
        calls['sung'] += 1
        return [(0.0, 0.5)]

    def spoken(audio):
        calls['spoken'] += 1
        if calls['spoken'] == 1:
            raise RuntimeError('detector failure')
        return [(0.6, 0.8)]

    monkeypatch.setattr(voice, 'sung_spans', sung)
    monkeypatch.setattr(voice, 'spoken_spans', spoken)
    audio = np.zeros(16000, dtype=np.float32)
    assert voice.voiced_spans(audio) == [(0.0, 0.5)]
    assert voice.voiced_spans(audio.copy()) == [(0.0, 0.5), (0.6, 0.8)]
    assert calls == {'sung': 1, 'spoken': 2}
    voice.voiced_spans(audio[1:])
    assert calls == {'sung': 2, 'spoken': 3}


def test_a_terminal_cue_leaves_a_small_audible_tail_without_discarding_ten_seconds(monkeypatch):
    _inspect_pair(monkeypatch)
    late = dict(PLAN, mix_at=130.0, mix_seconds=10.0, swap_at=135.0)
    moved = voice.clear_voice('out', 'in', late)
    assert moved['mix_at'] + moved['mix_seconds'] == 138.0
    assert moved['voice']['end_margin'] == 2.0
    assert moved['mix_seconds'] == 10.0


def test_a_terminal_crowd_tail_caps_the_fade_and_both_recovery_passes(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    heard = voice._heard

    def with_audio(path, start, seconds):
        return dict(heard(path, start, seconds), samples=np.zeros(1))

    monkeypatch.setattr(voice, '_heard', with_audio)
    monkeypatch.setattr(voice.smart_fade_cues, 'crowd_tail', lambda audio, rate: 33.0)
    plan = dict(PLAN, mix_at=120.0, mix_seconds=10.0, swap_at=125.0, resume_at=18.0,
                style='fade', requested_end=140.0)
    moved = voice.clear_voice('out', 'in', plan, assess=True)
    assert moved['crowd_tail_at'] == 121.0
    assert moved['mix_at'] + moved['mix_seconds'] == 121.0
    assert moved['voice']['end_margin'] == 19.0


def test_an_applause_opening_keeps_the_entry_and_its_recovery_after_the_music_starts(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    heard = voice._heard

    def with_audio(path, start, seconds):
        return dict(heard(path, start, seconds), samples=np.zeros(1))

    monkeypatch.setattr(voice, '_heard', with_audio)
    monkeypatch.setattr(voice.smart_fade_cues, 'crowd_tail', lambda audio, rate: None)
    monkeypatch.setattr(voice.smart_fade_cues, 'crowd_head', lambda audio, rate: 9.5)
    plan = dict(PLAN, mix_at=120.0, mix_seconds=10.0, swap_at=125.0, in_at=4.0, resume_at=14.0, style='fade')
    moved = voice.clear_voice('out', 'in', plan)
    assert moved['crowd_head_at'] == 9.5
    assert 9.5 <= moved['in_at'] <= 12.0
    assert moved['resume_at'] == moved['in_at'] + moved['mix_seconds']


def test_a_quiet_outro_under_the_song_level_is_left_out_of_the_lead_in(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    heard = voice._heard
    grid = np.arange(1400) * voice.mix.STEP_SECONDS + voice.mix.BLOCK_SECONDS / 2
    song = {'energy': np.where(grid < 118.0, 1.0, 10.0 ** -1.4), 'loudness': float(voice.mix._lufs(1.0))}
    plan = dict(PLAN, mix_at=120.0, mix_seconds=10.0, swap_at=125.0, resume_at=18.0, style='fade')
    assert voice.clear_voice('out', 'in', plan)['mix_at'] >= 119.0
    monkeypatch.setattr(voice, '_heard', lambda path, start, seconds: dict(heard(path, start, seconds), song=song))
    moved = voice.clear_voice('out', 'in', plan)
    assert moved['mix_at'] <= 114.0
    assert moved['mix_seconds'] == 10.0


def test_outside_a_sung_ending_the_energy_and_clash_pick_joins_the_placements(monkeypatch):
    grid = np.arange(1400) * voice.mix.STEP_SECONDS + voice.mix.BLOCK_SECONDS / 2
    song = {'energy': np.where(grid < 118.0, 1.0, 10.0 ** -1.4), 'loudness': float(voice.mix._lufs(1.0))}
    plan = dict(PLAN, mix_at=120.0, mix_seconds=10.0, swap_at=125.0, resume_at=18.0, style='fade')

    def energy_cues(moved, name='energy_cue'):
        return [option for option in moved['placements'] if option.get('cue_adjustment') == name]

    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    plain = voice.clear_voice('out', 'in', plan, assess=True)
    assert energy_cues(plain) == []
    classic, = energy_cues(plain, 'classic_cue')
    assert (classic['mix_at'], classic['in_at'], classic['mix_seconds']) == (plain['mix_at'], plain['in_at'], plain['mix_seconds'])
    heard = voice._heard
    monkeypatch.setattr(voice, '_heard', lambda path, start, seconds: dict(heard(path, start, seconds), song=song))
    moved = voice.clear_voice('out', 'in', plan, assess=True)
    cues = energy_cues(moved)
    assert moved['mix_at'] <= 114.0
    assert len(cues) == 1 and cues[0]['mix_at'] + cues[0]['mix_seconds'] >= 129.0
    assert cues[0]['placements'] == [] and cues[0]['alternatives'] == [] and 'phrase_cuts' in cues[0]
    classic, = energy_cues(moved, 'classic_cue')
    assert classic['mix_at'] + classic['mix_seconds'] >= 129.0
    assert classic['placements'] == [] and classic['alternatives'] == [] and 'phrase_cuts' in classic
    _inspect_pair(monkeypatch, in_spans=[])
    heard = voice._heard
    monkeypatch.setattr(voice, '_heard', lambda path, start, seconds: dict(heard(path, start, seconds), song=song))
    assert energy_cues(voice.clear_voice('out', 'in', plan, assess=True)) == []


def test_a_classic_plan_is_settled_like_the_classic_cue_and_builds_no_placements(monkeypatch):
    beats = (np.arange(0.0, 200.0, 0.5), np.arange(0.25, 60.0, 0.5))
    plan = dict(PLAN, mix_at=120.0, mix_seconds=10.0, swap_at=125.0, resume_at=18.0, style='fade', beat_times=beats)
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    classic, = [option for option in voice.clear_voice('out', 'in', plan, assess=True)['placements']
                if option['cue_adjustment'] == 'classic_cue']
    marked = voice.clear_voice('out', 'in', dict(plan, classic=True, energy_placement=True), assess=True,
                               placements=False)
    plain = voice.clear_voice('out', 'in', dict(plan, energy_placement=True), assess=True, placements=False)
    assert marked['placements'] == plain['placements'] == []
    assert ((marked['mix_at'], marked['in_at'], marked['mix_seconds'])
            == (classic['mix_at'], classic['in_at'], classic['mix_seconds']))
    assert plain['in_at'] != marked['in_at']


def test_the_ranking_hands_the_planner_distinct_nearby_runner_up_ends(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    plan = dict(PLAN, mix_at=120.0, mix_seconds=10.0, swap_at=125.0, resume_at=18.0, style='fade')
    ends = voice.clear_voice('out', 'in', plan)['runner_ups']
    assert len(ends) == voice.RUNNER_UPS and 130.0 not in ends
    assert all(abs(end - 130.0) <= voice.RUNNER_UP_COST / voice.CUE_DISPLACEMENT_COST for end in ends)
    assert min(abs(a - b) for a in ends + [130.0] for b in ends + [130.0] if a != b) >= voice.RUNNER_UP_SPACING_SECONDS


def test_one_reader_serves_sub_windows_and_hears_only_a_wider_windows_edge(monkeypatch):
    calls = []
    sung = [(90.0, 102.0), (115.0, 125.0), (158.0, 170.0)]
    song_end = {'out': 400.0, 'in': 400.0, 'short': 162.0}

    def heard(path, start, seconds):
        calls.append((path, start, seconds))
        stop = min(start + seconds, song_end[path])
        samples = (0.1 + (start + np.arange(int(round((stop - start) * voice.VAD_RATE))) / voice.VAD_RATE) / 4000.0)
        spans = voice._clipped([(begin - start, end - start) for begin, end in sung], 0.0, stop - start)
        return dict(voice._measured(samples.astype(np.float32)), spans=spans, at=start, song=None)

    monkeypatch.setattr(voice, '_heard', heard)
    hear = voice.reader()
    whole = hear('out', 100.0, 60.0)
    part = hear('out', 110.0, 40.0)
    assert (part['at'], part['seconds'], part['spans']) == (110.0, 40.0, [(5.0, 15.0)])
    assert part['loudness'].size < whole['loudness'].size
    earlier = hear('out', 95.0, 30.0)
    assert (earlier['at'], earlier['seconds'], earlier['spans']) == (95.0, 30.0, [(0.0, 7.0), (20.0, 30.0)])
    hear('out', 100.0, 60.0)
    later = hear('out', 95.0, 71.0)
    assert later['spans'] == [(0.0, 7.0), (20.0, 30.0), (63.0, 71.0)]
    times = 95.0 + np.arange(later['samples'].size) / voice.VAD_RATE
    assert np.allclose(later['samples'], 0.1 + times / 4000.0, atol=1e-6)
    assert hear('in', 0.0, 20.0)['at'] == 0.0
    hear('short', 100.0, 70.0)
    assert hear('short', 100.0, 80.0)['seconds'] == pytest.approx(62.0)
    assert calls == [('out', 100.0, 60.0), ('out', 95.0, 5.0 + voice.WIDEN_OVERLAP_SECONDS),
                     ('out', 160.0 - voice.WIDEN_OVERLAP_SECONDS, 6.0 + voice.WIDEN_OVERLAP_SECONDS), ('in', 0.0, 20.0),
                     ('short', 100.0, 70.0)]


def test_a_natural_fade_out_is_penalized_before_the_audible_ending(monkeypatch):
    _inspect_pair(monkeypatch, fade_at=110.0)
    moved = voice.clear_voice('out', 'in', dict(PLAN, mix_at=108.0))
    assert moved['mix_at'] < 108.0
    assert moved['mix_at'] + moved['mix_seconds'] < 126.0


def test_a_nearby_vocal_gap_reduces_competition_without_waiting_for_the_last_word(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[(0.0, 92.0), (112.0, 140.0)])
    moved = voice.clear_voice('out', 'in', PLAN)
    assert moved['voice']['overlap'] < 0.5
    assert 92.0 <= moved['mix_at'] <= 104.0
    assert moved['mix_at'] + moved['mix_seconds'] <= 116.0


def test_an_instrumental_intro_recovers_audio_and_keeps_the_beat_lock(monkeypatch):
    _inspect_pair(monkeypatch, in_spans=[(28.0, 45.0)])
    moved = voice.clear_voice('out', 'in', PLAN)
    assert moved['style'] == 'blend' and moved['beat_seconds'] == 0.5
    assert moved['in_at'] == 6.0 and moved['mix_at'] == 102.0
    assert moved['mix_seconds'] == 16.0 and moved['resume_at'] == 22.0
    assert moved['voice']['clash'] is False


def test_rounded_beat_period_keeps_the_already_verified_beat_lock(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    duration = round(32 * 0.474032, 4)
    plan = dict(PLAN, mix_seconds=duration, beat_seconds=0.4740, resume_at=8 + duration)

    moved = voice.clear_voice('out', 'in', plan)

    assert moved['style'] == 'blend'
    assert moved['mix_seconds'] == duration
    assert moved['confidence'] == 'high'


def test_excessive_intro_trimming_is_bounded_without_forcing_a_zero_cue(monkeypatch):
    _inspect_pair(monkeypatch)
    plan = dict(PLAN, in_at=22.0, resume_at=38.0)
    moved = voice.clear_voice('out', 'in', plan)
    assert 0.0 < moved['in_at'] <= voice.config.SMART_FADE_ENTRY_LIMIT_SECONDS
    assert moved['in_at'] == 10.0


def test_failed_detectors_preserve_the_normal_cues_and_overlap(monkeypatch):
    _inspect_pair(monkeypatch, failed=True)
    moved = voice.clear_voice('out', 'in', PLAN)
    assert moved['mix_seconds'] == 16.0 and moved['mix_at'] == 100.0
    assert moved['in_at'] == 8.0 and 'in_delay' not in moved
    assert moved['voice']['clash'] is False


def test_short_clips_still_have_a_positive_transition(monkeypatch):
    _inspect_pair(monkeypatch, duration=12.0)
    plan = dict(PLAN, mix_at=4.0, mix_seconds=8.0, in_at=0.0, resume_at=8.0, style='fade')
    moved = voice.clear_voice('out', 'in', plan)
    assert 0.0 < moved['mix_seconds'] <= 12.0
    assert moved['mix_at'] >= 0.0
    assert moved['mix_at'] + moved['mix_seconds'] <= 12.0


def test_silent_audio_is_rejected_instead_of_returning_a_fake_transition(monkeypatch):
    monkeypatch.setattr(voice, '_heard', lambda path, start, seconds: dict(_inspection(start, 30.0, []), bounds=None))
    with pytest.raises(ValueError, match='audible crossfade'):
        voice.clear_voice('out', 'in', PLAN)


def test_leading_silence_does_not_count_toward_the_incoming_trim_limit(monkeypatch):
    def heard(path, start, seconds):
        result = _inspection(start, 140.0 - start if path == 'out' else 42.0, [])
        if path == 'in':
            result['bounds'] = (20.0, 42.0)
        return result

    monkeypatch.setattr(voice, '_heard', heard)
    moved = voice.clear_voice('out', 'in', PLAN)
    assert moved['in_at'] == 20.0
    assert moved['resume_at'] <= 42.0


def test_a_beat_mix_whose_moved_cues_lose_the_beat_becomes_the_default_crossfade(monkeypatch):
    _inspect_pair(monkeypatch)
    heard = voice._heard
    monkeypatch.setattr(voice, '_heard', lambda path, start, seconds: dict(heard(path, start, seconds), samples=np.zeros(16000)))
    monkeypatch.setattr(voice.mix, '_in_step', lambda *args: False)
    moved = voice.clear_voice('out', 'in', PLAN)
    assert moved['style'] == 'fade' and moved['beat_rejection'] == 'audible_cue' and moved['beat_seconds'] is None
    assert moved['mix_seconds'] == voice.mix.MIN_MIX_SECONDS and moved['mix_at'] + moved['mix_seconds'] == 118.0
    assert moved['resume_at'] == moved['in_at'] + voice.mix.MIN_MIX_SECONDS


def test_a_verified_beat_mix_stays_when_moved_cues_lose_the_beat_and_no_voices_clash(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[], fade_at=110.0)
    heard = voice._heard
    monkeypatch.setattr(voice, '_heard', lambda path, start, seconds: dict(heard(path, start, seconds), samples=np.zeros(16000)))
    monkeypatch.setattr(voice.mix, '_in_step', lambda *args: False)
    plan = dict(PLAN, mix_at=108.0, swap_at=116.0)
    kept = voice.clear_voice('out', 'in', plan)
    assert kept['style'] == 'blend' and kept['beat_seconds'] == 0.5 and 'beat_rejection' not in kept
    assert (kept['mix_at'], kept['in_at'], kept['mix_seconds'], kept['resume_at']) == (108.0, 8.0, 16.0, 24.0)
    assert kept['voice']['clash'] is False and kept['voice']['end_margin'] == 16.0


def test_a_locked_percussion_mix_with_competing_voices_becomes_a_beat_mix(monkeypatch):
    _inspect_pair(monkeypatch)
    assert voice.clear_voice('out', 'in', dict(PLAN, style='percussion_mix'))['style'] == 'blend'
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    assert voice.clear_voice('out', 'in', dict(PLAN, style='percussion_mix'))['style'] == 'percussion_mix'


def test_the_ending_song_is_read_only_a_minute_past_the_planned_end(monkeypatch):
    _inspect_pair(monkeypatch, duration=3600.0)
    heard = voice._heard
    asked = []

    def recorded(path, start, seconds):
        asked.append((path, start, seconds))
        return heard(path, start, seconds)

    monkeypatch.setattr(voice, '_heard', recorded)
    voice.clear_voice('out', 'in', PLAN)
    (_path, start, seconds), = [call for call in asked if call[0] == 'out']
    assert seconds is not None and start + seconds == PLAN['mix_at'] + PLAN['mix_seconds'] + voice.TAIL_READ_SECONDS


def test_a_short_incoming_track_cannot_overrun_when_a_tempo_lock_is_dropped(monkeypatch):
    def heard(path, start, seconds):
        return _inspection(start, 140.0 - start if path == 'out' else 10.0, [])

    monkeypatch.setattr(voice, '_heard', heard)
    moved = voice.clear_voice('out', 'in', dict(PLAN, resume_at=26.0))
    assert moved['style'] == 'fade' and moved['beat_seconds'] is None
    assert moved['in_at'] + moved['mix_seconds'] <= 10.0001
    assert moved['resume_at'] <= 10.0001


def test_a_percussion_mix_alternative_is_taken_only_where_no_voices_overlap(monkeypatch):
    drums = voice.mix._handoff('percussion_mix', 104.0, 6.0, 10.0, 0.98, 0.5)
    plan = dict(PLAN, style='fade', beat_seconds=None, mix_seconds=10.0, resume_at=18.0, swap_at=105.0,
                confidence='medium', beat_rejection='beat_tracking', alternatives=[drums])
    _inspect_pair(monkeypatch, out_spans=[(60.0, 100.0)], in_spans=[(20.0, 40.0)])
    chosen = voice.clear_voice('out', 'in', plan)
    assert chosen['style'] == 'percussion_mix' and chosen['selection_reason'] == 'percussion_mix'
    assert chosen['confidence'] == 'high' and chosen['mix_seconds'] == 10.0 and chosen['beat_seconds'] == 0.5
    _inspect_pair(monkeypatch, out_spans=[(60.0, 120.0)], in_spans=[(0.0, 40.0)])
    assert voice.clear_voice('out', 'in', plan)['style'] == 'fade'


def test_recovery_keeps_the_fade_and_recovers_four_seconds_on_both_beat_grids(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, voice={'clash': True, 'overlap': 1.0, 'end_margin': 24.0})
    ending = _inspection(0.0, 140.0, [(0.0, 140.0)])
    starting = _inspection(0.0, 40.0, [(0.0, 40.0)])
    moved = voice._recover(ending, starting, plan)
    assert moved['mix_at'] == 102.0 and moved['in_at'] == 6.0
    assert moved['resume_at'] == 22.0 and moved['swap_at'] == 110.0
    assert moved['voice']['recovered_seconds'] == 4.0
    for key in ('mix_seconds', 'beat_seconds', 'style', 'stretch', 'confidence'):
        assert moved[key] == plan[key]
    assert plan['mix_at'] == 100.0 and plan['in_at'] == 8.0


def test_placements_enter_later_only_within_the_recovered_seconds_and_keep_the_length(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', 4.0, raising=False)
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, style='fade', beat_seconds=None, voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    ending = _inspection(0.0, 140.0, [])
    starting = _inspection(0.0, 40.0, [])
    moved = voice._recover(ending, starting, plan)
    back = moved['voice']['recovered_in']
    assert back > 0.0
    options = voice._placements(ending, starting, dict(moved, requested_end=moved['mix_at'] + moved['mix_seconds']))
    assert options and all(option['mix_seconds'] == moved['mix_seconds'] for option in options)
    for option in options:
        later = option['in_at'] - moved['in_at']
        assert 0.0 < later <= back + 1e-6
        assert option['resume_at'] - option['in_at'] == pytest.approx(moved['resume_at'] - moved['in_at'])
        assert option['mix_at'] == moved['mix_at']
        assert option['voice']['recovered_in'] == pytest.approx(back - later)
        assert 'phrase_cuts' in option and option['placements'] == [] and option['cue_adjustment'] == 'placement'
    roomy = voice._placements(ending, starting, dict(moved, requested_end=moved['mix_at'] + moved['mix_seconds'] + 5.0))
    joint = [option for option in roomy if option['mix_at'] > moved['mix_at']]
    assert joint and joint[0]['mix_at'] - moved['mix_at'] == joint[0]['in_at'] - moved['in_at']
    assert voice._placements(ending, starting, dict(moved, voice=dict(moved['voice'], recovered_in=0.0))) == []
    bounded = dict(moved, requested_end=moved['mix_at'] + moved['mix_seconds'] + 5.0,
                   voice=dict(moved['voice'], recovered_in=4.0, recovered_seconds=4.0, ending_recovered_seconds=4.0))
    options = voice._placements(ending, starting, bounded)
    assert [option['in_at'] - moved['in_at'] for option in options] == [1.0, 2.0, 4.0]
    assert all(option['mix_at'] == moved['mix_at'] for option in options)


def test_recovery_preserves_each_source_grid_at_different_tempos(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, resume_at=23.2, stretch=0.95,
                voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    ending = _inspection(0.0, 140.0, [])
    starting = _inspection(0.0, 40.0, [])
    moved = voice._recover(ending, starting, plan)
    a, b = moved['mix_at'] - plan['mix_at'], plan['in_at'] - moved['in_at']
    assert a / 2.0 == pytest.approx(round(a / 2.0))
    assert b / 1.9 == pytest.approx(round(b / 1.9), abs=1e-4)
    assert 3.0 <= a + b <= 4.0001
    assert moved['resume_at'] - moved['in_at'] == pytest.approx(15.2)


def test_recovery_and_later_ending_move_a_beat_mix_only_by_whole_bars(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', 3.0, raising=False)
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', 3.0, raising=False)
    plan = dict(PLAN, requested_end=125.0, voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    ending = _inspection(0.0, 140.0, [])
    starting = _inspection(0.0, 40.0, [])
    moved = voice._recover(ending, starting, plan)
    for delta in (moved['mix_at'] - plan['mix_at'], plan['in_at'] - moved['in_at']):
        assert delta % 2.0 == pytest.approx(0.0, abs=1e-6)
    later = voice._later_ending(ending, starting, plan)
    assert (later['mix_at'] - plan['mix_at']) % 2.0 == pytest.approx(0.0, abs=1e-6)
    assert later['mix_at'] == 102.0


def test_a_half_time_next_song_moves_its_cue_by_its_own_bar():
    plan = dict(PLAN, entry_bar=4.0)
    assert voice._steps(plan) == (2.0, 4.0)
    assert voice._steps(dict(PLAN, entry_bar=2.0)) == (2.0, 2.0)
    assert voice._steps(dict(PLAN, entry_bar=1.0)) == (2.0, 2.0)


def test_final_cues_off_the_whole_bar_grid_are_caught():
    plan = dict(PLAN, entry_bar=2.0)
    assert voice._whole_bars(plan, dict(plan, mix_at=104.0, in_at=6.0))
    assert not voice._whole_bars(plan, dict(plan, mix_at=101.0))
    assert not voice._whole_bars(plan, dict(plan, in_at=7.0))
    assert voice._whole_bars(plan, dict(plan, mix_at=101.0, style='fade'))


def test_recovery_stops_at_leading_silence_and_the_outgoing_tail_margin(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, voice={'clash': False, 'overlap': 0.0, 'end_margin': 2.0})
    ending = _inspection(0.0, 118.0, [])
    starting = dict(_inspection(0.0, 40.0, []), bounds=(6.0, 40.0))
    moved = voice._recover(ending, starting, plan)
    assert moved['mix_at'] == plan['mix_at']
    assert moved['in_at'] == 6.0 and moved['voice']['recovered_seconds'] == 2.0
    assert moved['voice']['end_margin'] == 2.0


def test_recovery_rejects_later_fading_audio_instead_of_forcing_four_seconds(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, style='fade', beat_seconds=None,
                voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    grid = np.arange(1400) * voice.mix.STEP_SECONDS
    ending = _inspection(0.0, 140.0, [], -6 * np.maximum(0.0, grid - 100.0))
    starting = dict(_inspection(0.0, 40.0, []), bounds=(8.0, 40.0))
    moved = voice._recover(ending, starting, plan)
    assert moved['mix_at'] == 100.0 and moved['in_at'] == 8.0


def test_recovery_limits_new_vocal_competition(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, voice={'clash': False, 'overlap': 0.0, 'end_margin': 2.0})
    ending = _inspection(0.0, 118.0, [(0.0, 118.0)])
    starting = _inspection(0.0, 40.0, [(0.0, 8.0)])
    moved = voice._recover(ending, starting, plan)
    assert moved['voice']['overlap'] <= 0.05
    assert moved['voice']['recovered_seconds'] < 4.0
    assert moved['voice']['clash'] is False


@pytest.mark.parametrize('budget,spans', [(0.0, []), (4.0, None)])
def test_recovery_can_be_disabled_and_missing_detectors_do_not_move_cues(monkeypatch, budget, spans):
    monkeypatch.setattr(voice.config, 'SMART_FADE_RECOVER_SECONDS', budget, raising=False)
    plan = dict(PLAN, voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    ending = _inspection(0.0, 140.0, spans)
    starting = _inspection(0.0, 40.0, [])
    assert voice._recover(ending, starting, plan) is plan


def test_later_ending_recovers_reserved_tail_without_changing_the_approved_blend(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', 4.0, raising=False)
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_MARGIN_SECONDS', 10.0)
    plan = dict(PLAN, requested_end=125.0, voice={'clash': True, 'overlap': 1.0, 'end_margin': 10.0})
    ending = _inspection(0.0, 126.0, [(0.0, 126.0)])
    starting = _inspection(0.0, 40.0, [(0.0, 40.0)])
    moved = voice._later_ending(ending, starting, plan)
    assert moved['mix_at'] == 104.0 and moved['swap_at'] == 112.0
    assert moved['voice']['end_margin'] == 6.0
    assert moved['voice']['ending_recovered_seconds'] == 4.0
    for key in ('in_at', 'resume_at', 'mix_seconds', 'style', 'stretch', 'beat_seconds'):
        assert moved[key] == plan[key]
    assert moved['voice']['clash'] is True and moved['voice']['overlap'] == 1.0
    assert plan['mix_at'] == 100.0


def test_later_ending_stops_at_the_original_requested_endpoint_on_the_beat_grid(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, requested_end=117.3, voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    moved = voice._later_ending(_inspection(0.0, 140.0, []), _inspection(0.0, 40.0, []), plan)
    assert moved['mix_at'] == 100.0
    assert moved['mix_at'] + moved['mix_seconds'] <= plan['requested_end']
    moved = voice._later_ending(_inspection(0.0, 140.0, []), _inspection(0.0, 40.0, []), dict(plan, requested_end=118.3))
    assert moved['mix_at'] == 102.0


def test_later_ending_preserves_a_small_audible_tail_even_with_a_large_budget(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', 4.0, raising=False)
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_MARGIN_SECONDS', 2.0)
    plan = dict(PLAN, requested_end=118.0, voice={'clash': False, 'overlap': 0.0, 'end_margin': 2.0})
    moved = voice._later_ending(_inspection(0.0, 118.0, []), _inspection(0.0, 40.0, []), plan)
    assert moved['mix_at'] == 100.0 and moved['voice']['end_margin'] == 2.0


def test_later_ending_rejects_a_fading_window(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, requested_end=125.0, voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    grid = np.arange(1400) * voice.mix.STEP_SECONDS
    ending = _inspection(0.0, 140.0, [], -12.0 * np.maximum(0.0, grid - 100.0))
    moved = voice._later_ending(ending, _inspection(0.0, 40.0, []), plan)
    assert moved['mix_at'] == 100.0


def test_later_ending_cannot_trade_early_vocals_for_a_lingering_late_singer(monkeypatch):
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', 4.0, raising=False)
    plan = dict(PLAN, requested_end=125.0, voice={'clash': True, 'overlap': 0.5, 'end_margin': 24.0})
    ending = _inspection(0.0, 140.0, [(100.0, 108.0), (116.0, 140.0)])
    moved = voice._later_ending(ending, _inspection(0.0, 40.0, [(0.0, 40.0)]), plan)
    assert 0.0 <= moved['mix_at'] - plan['mix_at'] <= 2.0
    assert moved['voice']['overlap'] == plan['voice']['overlap']


@pytest.mark.parametrize('budget,spans,target', [(0.0, [], 125.0), (4.0, None, 125.0), (4.0, [], 115.0)])
def test_later_ending_does_not_force_movement_without_a_valid_reason(monkeypatch, budget, spans, target):
    monkeypatch.setattr(voice.config, 'SMART_FADE_END_RECOVER_SECONDS', budget, raising=False)
    plan = dict(PLAN, requested_end=target, voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    assert voice._later_ending(_inspection(0.0, 140.0, spans), _inspection(0.0, 40.0, []), plan) is plan


def test_requested_ending_is_used_without_another_detector_pass(monkeypatch):
    _inspect_pair(monkeypatch)
    original = voice._heard
    calls = []

    def heard(path, start, seconds):
        calls.append(path)
        return original(path, start, seconds)

    monkeypatch.setattr(voice, '_heard', heard)
    moved = voice.clear_voice('out', 'in', dict(PLAN, requested_end=130.0))
    assert moved['mix_at'] + moved['mix_seconds'] == 122.0
    assert moved['in_at'] == 6.0 and moved['mix_seconds'] == 14.0
    assert moved['voice']['ending_recovered_seconds'] == 4.0
    assert sorted(calls) == ['in', 'out']


def test_sung_patches_and_silero_form_a_union_and_one_failed_detector_is_tolerated(monkeypatch):
    starts = np.arange(10) * 0.5
    scores = np.array([0.05, 0.2, 0.05, 0.2, 0.3, 0.25, 0.05, 0.05, 0.2, 0.2])
    expected = [(1.5, 2.5 + voice.PATCH_SECONDS), (4.0, 4.5 + voice.PATCH_SECONDS)]
    assert voice._patch_spans(starts, scores) == expected
    monkeypatch.setattr(voice, 'sung_spans', lambda audio: expected)
    monkeypatch.setattr(voice, 'spoken_spans', lambda audio: [(0.2, 0.9)])
    assert voice.voiced_spans(np.zeros(1))[0] == (0.2, 0.9)

    def broken(audio):
        raise RuntimeError('model missing')

    monkeypatch.setattr(voice, 'sung_spans', broken)
    assert voice.voiced_spans(np.zeros(1)) == [(0.2, 0.9)]
    monkeypatch.setattr(voice, 'spoken_spans', broken)
    with pytest.raises(RuntimeError):
        voice.voiced_spans(np.zeros(1))


def test_musicnn_and_silero_hear_one_read_at_once(monkeypatch):
    ready = threading.Barrier(2)

    def detector(spans):
        def heard(audio):
            ready.wait(timeout=3)
            return spans
        return heard

    monkeypatch.setattr(voice, 'sung_spans', detector([(1.0, 2.0)]))
    monkeypatch.setattr(voice, 'spoken_spans', detector([(0.5, 0.8)]))
    assert voice.voiced_spans(np.zeros(voice.VAD_RATE, dtype=np.float32)) == [(0.5, 0.8), (1.0, 2.0)]


def test_musicnn_runs_a_few_patches_a_call_and_keeps_their_order(monkeypatch):
    sizes = []

    def embed(names, feed):
        batch = next(iter(feed.values()))
        sizes.append(len(batch))
        return [batch[:, 0, :1]]

    prediction = SimpleNamespace(run=lambda names, feed: [next(iter(feed.values()))])
    monkeypatch.setattr(voice, '_musicnn', lambda: (SimpleNamespace(run=embed), prediction, [0]))
    patches = np.arange(7, dtype=np.float32)[:, None, None] * np.ones((1, voice.PATCH_FRAMES, 96), dtype=np.float32)
    scores = voice._predict(patches)
    assert max(sizes) <= voice.PREDICT_PATCHES and sum(sizes) == 7
    assert scores == pytest.approx(1.0 / (1.0 + np.exp(-np.arange(7.0))))


def test_adaptive_patch_skipping_preserves_the_full_resolution_mask():
    rng = np.random.default_rng(42)
    for count in (1, 2, 5, 7, 19, 60, 121):
        starts = np.arange(count) * voice.PATCH_HOP_FRAMES * voice.MEL_HOP / voice.VAD_RATE
        if count > 1:
            starts[-1] -= 0.1
        edges = np.r_[starts, starts + voice.PATCH_SECONDS]
        points = np.unique(np.r_[edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)])
        for _ in range(40):
            positive = rng.random(count) < rng.random()
            accepted = positive & (np.r_[False, positive[:-1]] | np.r_[positive[1:], False])
            accepted[0], accepted[-1] = positive[0], positive[-1]
            expected = np.zeros(points.size, dtype=bool)
            for start in starts[accepted]:
                expected |= (points >= start) & (points < start + voice.PATCH_SECONDS)
            evaluated = []

            def predict(indices, evaluated=evaluated, positive=positive):
                evaluated.extend(indices)
                return np.where(positive[indices], 0.3, 0.05)

            spans = voice._sung_patches(starts, predict)
            actual = voice._activity({'at': 0.0, 'spans': spans}, points)
            assert np.array_equal(actual, expected)
            assert len(evaluated) == len(set(evaluated)) <= count


@pytest.mark.parametrize('score', [0.05, 0.3])
def test_adaptive_patches_skip_only_proven_covered_windows(score):
    starts = np.arange(120) * voice.PATCH_HOP_FRAMES * voice.MEL_HOP / voice.VAD_RATE
    evaluated = []

    def predict(indices):
        evaluated.extend(indices)
        return np.full(len(indices), score)

    spans = voice._sung_patches(starts, predict)
    if score < voice.VOCAL_SCORE:
        assert len(evaluated) == len(starts) and spans == []
    else:
        assert len(evaluated) < len(starts) / 2
        assert voice._activity({'at': 0.0, 'spans': spans}, np.linspace(0, starts[-1] + voice.PATCH_SECONDS - 1e-6, 1000)).all()


def test_warmup_initializes_detectors_and_the_beat_tracker_without_library_audio(monkeypatch):
    calls = []
    monkeypatch.setattr(voice, 'voiced_spans', lambda audio: calls.append(('voice', len(audio))))
    monkeypatch.setattr(voice.mix, '_events', lambda audio: calls.append(('beats', len(audio))))
    monkeypatch.setattr(voice, 'pin_blas_single_thread', lambda: calls.append(('blas', 1)))
    monkeypatch.setattr(voice.mix, '_phrase_entry', lambda audio, grid, at: calls.append(('phrase', at)))
    monkeypatch.setattr(voice.mix, 'drum_share', lambda audio, start, seconds: calls.append(('drums', seconds)))
    monkeypatch.setattr(voice.mix, '_felt', lambda audio, tempo: calls.append(('felt', len(audio))))
    monkeypatch.setattr(smart_fade_dsp, 'k_weighted', lambda audio, filters: calls.append(('k', audio.dtype.name)))
    monkeypatch.setattr(smart_fade_dsp, 'k_weighted_carried',
                        lambda lanes, filters, state: calls.append(('carried', lanes.dtype.name)))
    voice.warmup()
    assert calls == [('k', 'float32'), ('k', 'float64'), ('carried', 'float32'),
                     ('voice', (voice.PATCH_FRAMES - 1) * voice.MEL_HOP + voice.FFT_SIZE), ('beats', 12 * voice.mix.RATE),
                     ('blas', 1), ('phrase', 4.0), ('drums', 12.0), ('felt', 12 * voice.mix.RATE)]


def test_model_initialization_is_shared_and_keeps_the_existing_cpu_budget(monkeypatch):
    from tasks import onnx_utils

    ready = threading.Barrier(2)
    created = []
    monkeypatch.setattr(voice, '_sessions', None)
    monkeypatch.setattr(onnx_utils, 'usable_cpu_count', lambda: 2)
    monkeypatch.setattr(onnx_utils, 'resolve_providers', lambda **kw: [('CPUExecutionProvider', {})])

    def create(path, providers, label, sess_options):
        assert sess_options.intra_op_num_threads == 2
        assert sess_options.get_session_config_entry('session.intra_op.allow_spinning') == '0'
        assert sess_options.get_session_config_entry('session.inter_op.allow_spinning') == '0'
        created.append(path)
        return object()

    def initialize():
        ready.wait(timeout=3)
        return voice._musicnn()

    monkeypatch.setattr(onnx_utils, 'create_onnx_session', create)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sessions = [future.result() for future in [pool.submit(initialize), pool.submit(initialize)]]
    assert len(created) == 2 and sessions[0] is sessions[1]


@pytest.mark.parametrize('seconds', [1.0, 4.3])
def test_musicnn_covers_short_regions_and_the_final_patch(monkeypatch, seconds):
    embedding = SimpleNamespace(run=lambda names, feed: [np.zeros((len(next(iter(feed.values()))), 1), dtype=np.float32)])
    prediction = SimpleNamespace(run=lambda names, feed: [np.ones((len(next(iter(feed.values()))), 1), dtype=np.float32)])
    monkeypatch.setattr(voice, '_musicnn', lambda: (embedding, prediction, [0]))
    audio = np.zeros(int(seconds * voice.VAD_RATE), dtype=np.float32)
    starts, scores = voice.vocal_scores(audio)
    assert starts[0] == 0.0 and len(starts) == len(scores)
    assert starts[-1] + voice.PATCH_SECONDS >= seconds - voice.MEL_HOP / voice.VAD_RATE
    assert voice.sung_spans(audio)


def test_real_audio_inspection_measures_energy_and_clips_detector_padding(tmp_path, monkeypatch):
    path = str(tmp_path / 'tone.wav')
    t = np.arange(3 * voice.VAD_RATE) / voice.VAD_RATE
    soundfile.write(path, 0.2 * np.sin(2 * np.pi * 440.0 * t), voice.VAD_RATE)
    monkeypatch.setattr(voice, 'voiced_spans', lambda audio, path=None: [(-0.2, 5.0)])
    heard = voice._heard(path, 1.0, None)
    assert heard['spans'] == [(0.0, 2.0)] and heard['at'] == 1.0
    assert np.isfinite(heard['loudness']).all() and len(heard['loudness']) > 10


FADE_PLAN = dict(PLAN, style='fade', beat_seconds=None, stretch=1.0, confidence='medium', fade_seconds=10.0)


def test_an_unlocked_entry_moves_onto_a_strong_cue_and_the_recovery_keeps_it(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[])
    plain = voice.clear_voice('out', 'in', FADE_PLAN)
    cued = voice.clear_voice('out', 'in', dict(FADE_PLAN, cues_in=[[9.7, 1.0]]))
    assert plain['in_at'] != 9.7
    assert cued['in_at'] == 9.7 and cued['resume_at'] == 9.7 + cued['mix_seconds']


def test_a_mix_end_on_a_cue_is_not_moved_later():
    plan = dict(PLAN, requested_end=125.0, voice={'clash': False, 'overlap': 0.0, 'end_margin': 24.0})
    moved = voice._later_ending(_inspection(0.0, 140.0, []), _inspection(0.0, 40.0, []), plan)
    assert moved['mix_at'] > plan['mix_at']
    kept = voice._later_ending(_inspection(0.0, 140.0, []), _inspection(0.0, 40.0, []), dict(plan, cues_out=[[116.0, 0.8]]))
    assert kept['mix_at'] == plan['mix_at']
    faded = voice._later_ending(_inspection(0.0, 140.0, []), _inspection(0.0, 40.0, []), dict(plan, ending_at=117.0))
    assert faded['mix_at'] + faded['mix_seconds'] <= 117.0


def test_the_next_song_does_not_enter_in_the_middle_of_a_sung_phrase(monkeypatch):
    _inspect_pair(monkeypatch, out_spans=[], in_spans=[(5.0, 9.2)])
    moved = voice.clear_voice('out', 'in', FADE_PLAN)
    assert not (5.0 + voice.PHRASE_GAP_SECONDS <= moved['in_at'] < 9.2)
    assert voice._phrase_cut(_inspection(0.0, 40.0, [(5.0, 9.2)]), 8.0, -voice.PHRASE_GAP_SECONDS) == 1.0
    assert voice._phrase_cut(_inspection(0.0, 40.0, [(5.0, 9.2)]), 5.1, -voice.PHRASE_GAP_SECONDS) == 0.0
    assert voice._phrase_cut(_inspection(0.0, 40.0, None), 8.0, -voice.PHRASE_GAP_SECONDS) == 0.0


def test_a_cue_bonus_fades_with_the_distance_and_keeps_its_strength():
    assert voice._cue_bonus([[10.0, 0.8]], 10.0) == pytest.approx(0.8)
    assert voice._cue_bonus([[10.0, 0.8]], 10.0 + voice.CUE_REACH_SECONDS / 2) == pytest.approx(0.4)
    assert voice._cue_bonus([[10.0, 0.8]], 11.0) == 0.0 and voice._cue_bonus([], 10.0) == 0.0


def test_voice_activity_matches_the_span_by_span_test_for_any_point_shape():
    rng = np.random.default_rng(5)
    spans = [(1.0, 2.5), (2.0, 4.0), (7.25, 7.5), (9.0, 12.0)]
    heard = {'at': 30.1, 'spans': spans}
    for points in (np.float64(31.0), 30.1 + rng.uniform(-1.0, 14.0, 37), 30.1 + rng.uniform(-1.0, 14.0, (5, 81)),
                   np.array([31.1, 32.6, 34.1, 37.35, 37.6, 39.1, 42.1])):
        expected = np.zeros(np.shape(points), dtype=bool)
        for begin, end in spans:
            expected |= (points >= heard['at'] + begin) & (points < heard['at'] + end)
        found = voice._activity(heard, points)
        assert found.shape == expected.shape and np.array_equal(found, expected)
    for empty in (None, []):
        assert not voice._activity({'at': 0.0, 'spans': empty}, np.arange(4.0)).any()


def test_a_reads_loudness_reference_is_computed_once_an_array_and_the_memory_is_bounded(monkeypatch):
    calls = []
    real = np.percentile
    monkeypatch.setattr(voice, '_references', voice.OrderedDict())
    monkeypatch.setattr(voice.np, 'percentile', lambda values, q: (calls.append(q), real(values, q))[1])
    loudness = np.linspace(-30.0, -5.0, 101)
    heard = {'at': 0.0, 'loudness': loudness}
    points = np.linspace(0.0, 5.0, 11)
    first = voice._energy_cost(heard, points, np.ones(points.size))
    assert voice._energy_cost(heard, points, np.ones(points.size)) == first and calls == [80]
    grid = np.arange(101) * voice.mix.STEP_SECONDS + voice.mix.BLOCK_SECONDS / 2
    assert np.allclose(voice._relative_levels(heard, points), np.interp(points, grid, loudness) - real(loudness, 80))
    assert calls == [80]
    assert voice._reference(loudness.copy()) == voice._reference(loudness) and calls == [80, 80]
    for _ in range(voice.REFERENCE_MEMORY + 5):
        voice._reference(np.arange(3.0))
    assert len(voice._references) == voice.REFERENCE_MEMORY


def test_the_speech_detector_runs_on_its_own_single_thread_session_without_spinning(monkeypatch):
    from lyrics import silero_onnx

    opened, used = [], []
    monkeypatch.setattr(voice, '_vad', None)
    monkeypatch.setattr(silero_onnx, 'open_session', lambda **options: opened.append(options) or 'own session')

    def analyze(audio, **options):
        used.append(options['session'])
        return {'segments': [{'start': 1600, 'end': 3200}]}

    monkeypatch.setattr(silero_onnx, 'analyze_audio', analyze)
    assert voice.spoken_spans(np.zeros(voice.VAD_RATE, dtype=np.float32)) == [(0.1, 0.2)]
    voice.spoken_spans(np.zeros(voice.VAD_RATE, dtype=np.float32))
    assert opened == [{'threads': voice.VAD_THREADS, 'spinning': False}]
    assert used == ['own session', 'own session']


def test_silero_hears_through_a_given_session_and_leaves_the_shared_one_alone(monkeypatch):
    from lyrics import silero_onnx

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=name) for name in ('input', 'state', 'sr')]

        def run(self, names, feed):
            return [np.array([[0.9]], dtype=np.float32), feed['state']]

    monkeypatch.setattr(silero_onnx, '_load_session', lambda model_path=None: pytest.fail('the shared session was loaded'))
    result = silero_onnx.analyze_audio(np.zeros(16000, dtype=np.float32), session=Session())
    assert result['n_windows'] == 31 and result['segments']


def test_a_separate_silero_session_takes_its_thread_count_and_no_spinning(tmp_path, monkeypatch):
    from lyrics import silero_onnx
    from tasks import onnx_utils

    model = tmp_path / 'silero_vad.onnx'
    model.write_bytes(b'model')
    seen = []
    monkeypatch.setenv('SILERO_VAD_ONNX_PATH', str(model))
    monkeypatch.setattr(onnx_utils, 'resolve_providers', lambda **kw: [('CPUExecutionProvider', {})])
    monkeypatch.setattr(onnx_utils, 'create_onnx_session',
                        lambda path, provider_options, sess_options, label: seen.append((path, sess_options)) or 'session')
    assert silero_onnx.open_session(threads=1, spinning=False) == 'session'
    path, options = seen[0]
    assert path == str(model) and options.intra_op_num_threads == 1
    assert options.get_session_config_entry('session.intra_op.allow_spinning') == '0'


def test_a_local_beat_period_needs_a_steady_pulse_in_the_dance_range():
    assert voice._local_period(np.arange(0.0, 20.0, 0.5), 10.0) == pytest.approx(0.5)
    assert voice._local_period(np.array([9.0, 9.5, 10.2, 10.5, 11.3, 11.5]), 10.2) is None
    assert voice._local_period(np.arange(0.0, 40.0, 2.0), 20.0) is None
    assert voice._local_period(np.array([10.0, 10.5]), 10.0) is None


def _aligned_fade(**changes):
    moved = {'style': 'fade', 'mix_at': 100.0, 'mix_seconds': 10.0, 'in_at': 8.2, 'resume_at': 18.2,
             'beat_times': (np.arange(80.0, 112.0, 0.5), np.arange(0.0, 40.0, 0.5))}
    return dict(moved, **changes)


def test_an_unlocked_fade_entry_snaps_onto_the_next_song_beat_grid():
    moved = voice._beat_aligned(_aligned_fade(), _inspection(0.0, 140.0, []), _inspection(0.0, 40.0, []))
    assert moved['in_at'] == 8.0 and moved['resume_at'] == 18.0
    assert moved['mix_at'] == 100.0 and moved['mix_seconds'] == 10.0


def test_beat_alignment_leaves_locked_mixes_and_unsteady_or_missing_grids_alone():
    ending, starting = _inspection(0.0, 140.0, []), _inspection(0.0, 40.0, [])
    for plan in (_aligned_fade(style='blend'), _aligned_fade(beat_times=None),
                 _aligned_fade(beat_times=(np.array([103.0, 104.1, 104.6, 105.9, 106.2, 107.5]), np.arange(0.0, 40.0, 0.5))),
                 _aligned_fade(beat_times=(np.arange(80.0, 112.0, 0.5), np.arange(0.0, 40.0, 2.0))),
                 _aligned_fade(beat_times=(np.arange(80.0, 112.0, 0.5), np.arange(0.0, 40.0, 0.56)))):
        assert voice._beat_aligned(plan, ending, starting) is plan


def test_beat_alignment_never_moves_the_entry_into_a_sung_phrase_or_past_the_song_start():
    ending = _inspection(0.0, 140.0, [])
    plan = _aligned_fade()
    assert voice._beat_aligned(plan, ending, _inspection(0.0, 40.0, [(7.0, 8.1)])) is plan
    late = _aligned_fade(in_at=0.2, resume_at=10.2)
    assert voice._beat_aligned(late, ending, dict(_inspection(0.0, 40.0, []), bounds=(0.1, 40.0))) is late


def test_a_sung_ending_does_not_pull_the_entry_into_a_quiet_intro_to_dodge_the_singer(monkeypatch):
    def heard(path, start, seconds):
        if path == 'out':
            return _inspection(start, 140.0 - start, [(0.0, 140.0 - start)])
        grid = np.arange(int(round(seconds / voice.mix.STEP_SECONDS))) * voice.mix.STEP_SECONDS
        return _inspection(0.0, seconds, [(9.0, seconds)], np.where(grid < 8.0, -12.0, 0.0))

    monkeypatch.setattr(voice, '_heard', heard)
    plan = dict(FADE_PLAN, mix_at=120.0, mix_seconds=10.0, swap_at=125.0, in_at=6.0, resume_at=16.0)
    assert voice.clear_voice('out', 'in', plan)['in_at'] == 6.0
    monkeypatch.setattr(voice, 'SUNG_END_SHARE', 1.1)
    assert voice.clear_voice('out', 'in', plan)['in_at'] < 4.0
    assert voice.clear_voice('out', 'in', dict(plan, energy_placement=True))['in_at'] == 6.0

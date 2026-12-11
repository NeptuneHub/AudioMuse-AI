# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""What a player executes for a smart fade transition, one value per point.

Curves come from a tasks.smart_fade_mix plan; the player schedules them at
regular intervals.

Main Features:
* song_level streams BS.1770 loudness and sample peak in one pass; gain
  targets TARGET_LUFS within PEAK_CEILING. prepare_song: whole-song scans
  overlapping cue and vocal analysis.
* time_maps: mix time to source time; a fade keeps native speed, a beat
  mix glides the tempo over the parts' mean.
* mix_shapes, a DJ's 3-band EQ mix of S-curves: the next song's highs
  (HIGH_HZ) and mids (MID_HZ) come in, the bass lines swap in one
  equal-power move over two beats (BASS_HZ), the first song's mids and
  highs go out; faders fade the ends over EDGE_BEATS. A rise sweeps a
  high-pass RISE_FROM_HZ to RISE_TO_HZ (unlocked: held at BASS_HZ until the
  swap); a percussion mix swaps one kick (DRUM_BASS_CUT_DB) and one side's
  hats (DRUM_HIGH_CUT_DB) at a time; a crossfade keeps equal-power faders.
* unlocked_style skips kinds switched off (mix.enabled); a filter rise
  needs tempos within RISE_RELATED_CENTS of a RISE_RATIOS relation.
* swap_point: the 4-beat bar (downbeat_offset) nearest the middle where the
  next song's bass plays (SWAP_PRESENT) in SWAP_RANGE.
* transition simulates gain, speed, filters and faders at RATE;
  band_shifts follows each song's spectral balance (BAND_LIMIT_DB),
  fader_scale smooths K-weighted energy between the ANCHOR_SECONDS around
  the mix (SHAPE_LIMIT_DB). An unlocked crossfade stays within
  CONTINUITY_FLOOR_DB of the louder song while its fader carries the mix;
  peak trimming lowers both faders, PEAK_CEILING at most.
* fitted_faders picks by an artifact cost on 0.1 s block sums (holes,
  jumps, clashes, cut phrases) among the plan's faders, loudness-linear
  handovers (FIT_RATIOS) and level-following gains, keeping FIT_HEARD_KEEP
  of the audible overlap with no new phrase cut, then refines a shared
  gain. Each is costed after the peak trim (FIT_PEAK_BLOCK peaks; locked:
  each fader segment's joint sample peak from FIT_PEAK_ANGLES ratios). The
  real trim re-costs the fitted and the plan's faders and keeps the cheaper;
  artifact_cost and its parts go to the planner and the AI.
* crossfade_plan: the plain crossfade at the fade points (the planner's
  length or PLAIN_FADE_SECONDS).
* vocal_shapes: equal-power fades, a gradual mid exchange and a late
  outgoing voice taper; assessed renders estimate how long vocals compete.
"""

import contextlib
import functools
import hashlib
import itertools
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar, copy_context

import numpy as np

import config
from tasks import smart_fade_cache
from tasks import smart_fade_mix as mix

TARGET_LUFS = -14.0
PEAK_CEILING = 0.891
GUESSED_PEAK_MARGIN = math.sqrt(2.0)
PEAK_ATTACK_DB_PER_SECOND = 18.0
PEAK_RELEASE_DB_PER_SECOND = 5.0
BASS_HZ = 180.0
BASS_CUT_DB = -40.0
MID_HZ = 1000.0
MID_Q = 0.5
MID_CUT_DB = -27.0
HIGH_HZ = 4000.0
HIGH_CUT_DB = -40.0
EDGE_BEATS = 2
MID_BAND_HZ = (300.0, 3000.0)
BANDS = {'bass': BASS_CUT_DB, 'mid': MID_CUT_DB, 'high': HIGH_CUT_DB}
BAND_LIMIT_DB = 6.0
RISE_FROM_HZ = 800.0
RISE_TO_HZ = 10.0
DRUM_BASS_CUT_DB = (-22.0, -19.0)
DRUM_HIGH_CUT_DB = (-6.0, -5.0)
HIGH_HANDOVER = (0.3, 0.5, 0.7)
CONTINUITY_FLOOR_DB = -4.0
DRUMLESS_SHARE = mix.DRUMLESS_SHARE
UNLOCKED_RISE_DB = 0.0
RISE_RELATED_CENTS = 200.0
RISE_RATIOS = (1.0, 0.5, 2.0, 1.5, 2.0 / 3.0, 4.0 / 3.0, 0.75)
BLEND_CUT_DB = -12.0
BASS_PRESENT_DB = -12.0
BASS_LINE_HZ = 120.0
VOCAL_HANDOFF_OVERLAP = 0.3
UNLOCKED_BEAT_SECONDS = 0.5
UNLOCKED = {'fade', 'eq_blend', 'filter_rise', 'vocal_handoff'}
SHAPE_OF = {'vocal_handoff': 'fade'}
PASS_Q = math.sqrt(0.5)
ANCHOR_SECONDS = 3.0
SHAPE_LIMIT_DB = 6.0
SHAPE_SMOOTH_SECONDS = 1.0
SHAPE_EDGE = 0.1
SILENT_DB = -60.0
WARM_SECONDS = 0.5
FILTER_BLOCK = 512
READ_BLOCK = 65536
AHEAD_BLOCKS = 16
PAIRWISE_CHANNELS = 8
PEAK_FLOOR = 1e-6
TYPES = {'blend': 'beat_mix', 'rise': 'beat_rise', 'percussion_mix': 'percussion_mix', 'eq_blend': 'eq_blend',
         'filter_rise': 'filter_rise', 'vocal_handoff': 'vocal_handoff', 'fade': 'crossfade'}
SWAP_RANGE = (0.3, 0.7)
SWAP_PRESENT = 0.25
FADER_MAX = 2.0
FIT_HOP = 0.1
FIT_RATIOS = (0.03, 0.1, 0.178, 0.316, 0.562, 1.0, 1.78, 3.16, 5.62, 10.0, 30.0)
FIT_MEASURED_POWERS = (0.5, 1.0)
FIT_MEASURED_LIMIT = 30.0
FIT_MEASURED_SHARE = 0.3
FIT_FOLLOW_SMOOTH_SECONDS = (1.0, 2.0)
FIT_FOLLOW_SLOPES_DB = (0.5, 1.0, 2.0)
FIT_FOLLOW_STRENGTHS = (0.5, 1.0)
FIT_FOLLOW_MAX_DB = 6.0
FIT_REFINE_KNOTS = 11
FIT_REFINE_STEPS_DB = (3.0, 1.5, 0.75)
FIT_REFINE_SWEEPS = 2
FIT_HEARD_KEEP = 0.97
FIT_PEAK_BLOCK = 256
FIT_PEAK_ANGLES = 9
FIT_MOMENT_SECONDS = 0.4
FIT_SHORT_SECONDS = 3.0
FIT_JUMP_SECONDS = 0.5
FIT_CLASH_SECONDS = 4.0
FIT_CLASH_STEP_SECONDS = 0.5
FIT_RHYTHM_PERIODS = (0.25, 1.2)
FIT_RHYTHM_CORRELATION = 0.3
FIT_BEAT_CLASH_COST = 0.5
FIT_AUDIBLE_DB = 20.0
FIT_PROMINENT_DB = 10.0
FIT_FLOOR_DB = -70.0
FIT_QUIET_DB = 6.0
FIT_DEAD_AIR_DB = 25.0
FIT_IDLE_FADER = 0.3
FIT_IDLE_DB = 25.0
FIT_BASS_BAND_HZ = (30.0, 150.0)
FIT_BASS_CLASH_DB = 6.0
FIT_BASS_PRESENT_DB = 25.0
FIT_VOICE_SHARE = 0.8
FIT_VOICE_SECONDS = 0.5
FIT_WEIGHTS = {'hole': 1.0, 'surge': 1.0, 'abrupt': 1.0, 'quiet': 1.0, 'dead_air': 3.0, 'idle': 0.5, 'bass': 0.3,
               'cuts': 3.0}
FIT_OVERLAP_COST = {'locked': 0.08, 'unlocked': 0.28}


_shared_decks = ContextVar('smart_fade_shared_decks', default=None)
_heard_ahead = ContextVar('smart_fade_heard_ahead', default=None)


@contextlib.contextmanager
def hearing_ahead(prepare):
    token = _heard_ahead.set(prepare)
    try:
        yield
    finally:
        _heard_ahead.reset(token)


def sharing_decks(function):
    @functools.wraps(function)
    def shared(*args, **kwargs):
        context = copy_context()
        context.run(_shared_decks.set, ({}, threading.Lock()))
        return context.run(function, *args, **kwargs)

    return shared


def _per_deck(name, audio, compute, *params):
    shared = _shared_decks.get()
    if shared is None:
        return compute(audio)
    memo, lock = shared
    audio = np.ascontiguousarray(audio)
    key = (name, audio.shape, audio.dtype.str, params, hashlib.blake2b(audio.data, digest_size=16).digest())
    with lock:
        known = memo.get(key)
        mine = known is None
        if mine:
            known = memo[key] = Future()
    if mine:
        try:
            value = compute(audio)
            for array in value if isinstance(value, list) else [value]:
                if isinstance(array, np.ndarray):
                    array.setflags(write=False)
            known.set_result(value)
        except BaseException as exc:
            with lock:
                memo.pop(key, None)
            known.set_exception(exc)
            raise
    return known.result()


def _source(path):
    import soundfile

    try:
        soundfile.info(path)
        return {'path': path, 'mono': None}
    except soundfile.SoundFileRuntimeError:
        return {'path': path, 'mono': mix._load(path, mix.RATE)}


def _read_ahead(blocks):
    def joined():
        parts = list(itertools.islice(blocks, AHEAD_BLOCKS))
        return np.concatenate(parts) if parts else None

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='smart-fade-read') as reader:
        upcoming = reader.submit(joined)
        while (block := upcoming.result()) is not None:
            upcoming = reader.submit(joined)
            yield block


def _channel_energy(squares):
    if len(squares) >= PAIRWISE_CHANNELS:
        return np.ascontiguousarray(squares.T).sum(axis=1)
    total = squares[0].copy()
    for row in squares[1:]:
        total += row
    return total


def song_level(source):
    import soundfile

    from .smart_fade_dsp import k_weighted_carried

    if source['mono'] is not None:
        handle, rate, guessed, mono = None, mix.RATE, True, source['mono']
        blocks = (np.stack([mono[i:i + READ_BLOCK]] * 2, axis=1) for i in range(0, mono.size, READ_BLOCK))
    else:
        handle = soundfile.SoundFile(source['path'])
        rate, guessed = handle.samplerate, False
        blocks = _read_ahead(handle.blocks(blocksize=READ_BLOCK, dtype='float32', always_2d=True))
    filters = mix.k_filters(rate)
    hop = int(round(mix.STEP_SECONDS * rate))
    hops, carry, peak, states, frames = [], np.zeros(0), 0.0, None, 0
    try:
        for block in blocks:
            frames += block.shape[0]
            peak = max(peak, float(np.abs(block).max(initial=0.0)))
            lanes = np.ascontiguousarray(block.T)
            if states is None:
                states = np.zeros((len(filters), lanes.shape[0], 2))
            lanes = k_weighted_carried(lanes, filters, states)
            energy = np.concatenate([carry, _channel_energy(np.square(lanes, dtype=np.float64))])
            whole = energy.size // hop
            hops.append(energy[:whole * hop].reshape(whole, hop).sum(axis=1) / hop)
            carry = energy[whole * hop:]
    finally:
        blocks.close()
        if handle is not None:
            handle.close()
    power = np.concatenate(hops) if hops else np.zeros(0)
    blocks4 = (power[:-3] + power[1:-2] + power[2:-1] + power[3:]) / 4.0 if power.size >= 4 else power
    loudness = mix._integrated(blocks4) if blocks4.size else mix.ABSOLUTE_GATE_LUFS
    peak *= GUESSED_PEAK_MARGIN if guessed else 1.0
    gain = 1.0
    if loudness > mix.ABSOLUTE_GATE_LUFS:
        gain = min(10.0 ** ((TARGET_LUFS - loudness) / 20.0), PEAK_CEILING / max(peak, PEAK_FLOOR))
    return {'loudness': float(loudness), 'peak': peak, 'gain': float(gain), 'seconds': frames / rate}


def time_maps(plan):
    mix_at, in_at = plan['mix_at'], plan['in_at']
    if plan['style'] == 'fade' or not plan.get('beat_seconds'):
        return (plan['mix_seconds'], plan['swap_at'] - mix_at,
                lambda t: mix_at + np.asarray(t, dtype=np.float64), lambda t: in_at + np.asarray(t, dtype=np.float64), None)
    beats = max(1, int(round(plan['mix_seconds'] / plan['beat_seconds'])))
    first = plan['mix_seconds'] / beats
    second = (plan['resume_at'] - in_at) / beats
    times = np.concatenate([[0.0], np.cumsum(first + (second - first) * (np.arange(beats) + 0.5) / beats)])
    steps = np.arange(beats + 1, dtype=np.float64)

    def along(start, period):
        def at(t):
            t = np.asarray(t, dtype=np.float64)
            inside = start + np.interp(t, times, steps) * period
            return np.where(t < 0.0, start + t, np.where(t > times[-1], start + beats * period + t - times[-1], inside))
        return at

    return float(times[-1]), float(times[beats >> 1]), along(mix_at, first), along(in_at, second), times


def ease(times, start, end):
    x = np.clip((np.asarray(times, dtype=np.float64) - start) / max(end - start, 1e-6), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def _cut_db(wave, floor):
    return np.maximum(floor, 20.0 * np.log10(np.maximum(wave, 1e-6)))


def _bar_level(points, values, start, end):
    inside = values[(points >= start) & (points < end)]
    return float(inside.mean()) if inside.size else 0.0


def swap_point(beat_times, points, low_in, first=0):
    if not 0 <= first < mix.BAR_BEATS:
        raise ValueError('Invalid downbeat offset.')
    seconds = float(beat_times[-1])
    last = len(beat_times) - 1
    bars = range(last - mix.BAR_BEATS + 1)[first::mix.BAR_BEATS]
    if not bars:
        return float(beat_times[last >> 1])
    level = {k: _bar_level(points, low_in, beat_times[k], beat_times[k + mix.BAR_BEATS]) for k in bars}
    middle = [k for k in bars if SWAP_RANGE[0] <= beat_times[k] / seconds <= SWAP_RANGE[1]]
    if not middle:
        return float(beat_times[last >> 1])
    full = max(level.values())
    present = [k for k in middle if level[k] >= SWAP_PRESENT * full]
    if not present:
        return float(beat_times[middle[-1]])
    return float(beat_times[min(present, key=lambda k: (abs(2 * k - last), -k))])


def _unlocked_shapes(style, seconds, swap, beat, times, bass_swap):
    share = np.clip(times / seconds, 0.0, 1.0)
    bass = ease(times, swap - beat, swap + beat)
    rest = seconds - swap
    blend = style == 'eq_blend'
    swapped = bass_swap or not blend
    flat = np.zeros(times.size)
    return {
        'from_volume': np.cos(np.pi / 2 * share),
        'to_volume': np.sin(np.pi / 2 * share),
        'eq': {
            'from_high_db': BLEND_CUT_DB * ease(times, swap + rest / 2.0, seconds) if blend else flat,
            'from_mid_db': BLEND_CUT_DB * ease(times, swap, seconds) if blend else flat.copy(),
            'from_bass_db': _cut_db(np.cos(np.pi / 2 * bass), BASS_CUT_DB) if swapped else None,
            'to_high_db': BLEND_CUT_DB * (1.0 - ease(times, 0.0, swap / 2.0)) if blend else flat.copy(),
            'to_mid_db': BLEND_CUT_DB * (1.0 - ease(times, 0.0, swap)) if blend else flat.copy(),
            'to_bass_db': _cut_db(np.sin(np.pi / 2 * bass), BASS_CUT_DB) if blend and swapped else None,
            'to_highpass_hz': None if blend else RISE_FROM_HZ * (BASS_HZ / RISE_FROM_HZ) ** ease(times, 0.0, swap - beat) * (RISE_TO_HZ / BASS_HZ) ** bass,
        },
    }


def _percussion_shapes(seconds, swap, beat, times):
    share = np.interp(times, (0.0, swap, seconds), (0.0, 0.5, 1.0))
    width = max(beat, min(0.8, 0.13 * seconds))
    kicks = ease(times, swap - width, swap + width)
    hats_in = ease(times, swap - 2.3 * width, swap)
    hats_out = ease(times, swap, swap + 2.3 * width)
    flat = np.zeros(times.size)
    return {
        'from_volume': np.cos(np.pi / 2 * share),
        'to_volume': np.sin(np.pi / 2 * share),
        'eq': {
            'from_high_db': DRUM_HIGH_CUT_DB[0] * hats_out,
            'from_mid_db': flat,
            'from_bass_db': _cut_db(1.0 - kicks, DRUM_BASS_CUT_DB[0]),
            'to_high_db': DRUM_HIGH_CUT_DB[1] * (1.0 - hats_in),
            'to_mid_db': flat.copy(),
            'to_bass_db': _cut_db(kicks, DRUM_BASS_CUT_DB[1]),
            'to_highpass_hz': None,
        },
    }


def mix_shapes(style, seconds, swap, beat, times, bass_swap=True):
    times = np.asarray(times, dtype=np.float64)
    if style == 'fade':
        share = np.clip(times / seconds, 0.0, 1.0)
        return {'from_volume': np.cos(np.pi / 2 * share), 'to_volume': np.sin(np.pi / 2 * share), 'eq': None}
    if style in ('eq_blend', 'filter_rise'):
        return _unlocked_shapes(style, seconds, swap, beat, times, bass_swap)
    if style == 'percussion_mix':
        return _percussion_shapes(seconds, swap, beat, times)
    rise = style == 'rise'
    lead_in = swap / 3.0
    rest = seconds - swap - beat
    edge = min(EDGE_BEATS * beat, lead_in)
    swapping = ease(times, swap - beat, swap + beat)
    return {
        'from_volume': 1.0 - ease(times, seconds - edge, seconds),
        'to_volume': ease(times, 0.0, edge),
        'eq': {
            'from_high_db': _cut_db(1.0 - ease(times, swap + beat + rest / 3.0, seconds), HIGH_CUT_DB),
            'from_mid_db': MID_CUT_DB * ease(times, swap + beat, swap + beat + 2.0 * rest / 3.0),
            'from_bass_db': _cut_db(np.cos(np.pi / 2 * swapping), BASS_CUT_DB),
            'to_high_db': _cut_db(ease(times, 0.0, lead_in), HIGH_CUT_DB),
            'to_mid_db': MID_CUT_DB * (1.0 - ease(times, lead_in, swap - beat)),
            'to_bass_db': None if rise else _cut_db(np.sin(np.pi / 2 * swapping), BASS_CUT_DB),
            'to_highpass_hz': RISE_FROM_HZ * (RISE_TO_HZ / RISE_FROM_HZ) ** ease(times, lead_in, swap + beat) if rise else None,
        },
    }


def vocal_shapes(plan, seconds, points, shapes):
    if plan.get('style') not in ('blend', 'rise', None, *UNLOCKED) or not (plan.get('voice') or {}).get('clash'):
        return shapes
    share = np.clip(np.asarray(points, dtype=np.float64) / seconds, 0.0, 1.0)
    shapes['from_volume'] = np.cos(np.pi / 2 * share)
    shapes['to_volume'] = np.sin(np.pi / 2 * share)
    if shapes['eq'] is None:
        shapes['eq'] = {f'{side}_{band}_db': np.zeros(points.size) for side in ('from', 'to') for band in BANDS}
        shapes['eq']['to_highpass_hz'] = None
    first, middle, last = HIGH_HANDOVER
    exchange = ease(points, first * seconds, last * seconds)
    arrive, leave = ease(points, first * seconds, middle * seconds), ease(points, middle * seconds, last * seconds)
    competition = min(1.0, 2.0 * plan['voice']['overlap'])
    cut = np.clip(config.SMART_FADE_VOCAL_DUCK_DB * max(1.0, seconds / mix.MIN_BEAT_MIX_SECONDS) * competition, 0.0, 9.0)
    tail = np.clip(config.SMART_FADE_VOCAL_TAIL_DB, 0.0, 6.0) * competition * ease(points, 0.4 * seconds, 0.85 * seconds)
    for band, amount in (('mid', cut), ('high', cut / 2.0)):
        old = -amount * (exchange if band == 'mid' else leave) - (tail if band == 'mid' else tail / 2.0)
        new = -amount * (1.0 - (exchange if band == 'mid' else arrive))
        shapes['eq'][f'from_{band}_db'] = old if band == 'mid' else np.minimum(shapes['eq']['from_high_db'], old)
        shapes['eq'][f'to_{band}_db'] = new if band == 'mid' else np.minimum(shapes['eq']['to_high_db'], new)
    shapes['from_volume'] *= 10.0 ** (-tail / 40.0)
    return shapes


def _drum_share(audio):
    return mix.drum_share(audio, 0.0, audio.size / mix.RATE)


def unlocked_style(plan, part_a, part_b, energy_a, energy_b):
    if mix.enabled('eq_blend'):
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-drums') as pool:
            shares = [future.result() for future in [pool.submit(copy_context().run, _per_deck, 'drums', part, _drum_share)
                                                       for part in (part_a, part_b)]]
        if min(share if share is not None else 0.0 for share in shares) <= DRUMLESS_SHARE:
            return 'eq_blend'
    tempo_from, tempo_to = plan.get('tempo_from'), plan.get('tempo_to')
    related = bool(tempo_from and tempo_to and mix.tempos_match(tempo_from, tempo_to, RISE_RELATED_CENTS, RISE_RATIOS))
    if mix.enabled('filter_rise') and related and energy_b > 10 ** (UNLOCKED_RISE_DB / 10) * max(energy_a, 1e-10):
        return 'filter_rise'
    if mix.enabled('vocal_handoff') and (plan.get('voice') or {}).get('overlap', 0.0) >= VOCAL_HANDOFF_OVERLAP:
        return 'vocal_handoff'
    return 'fade'


def _shelf(rate, hz, db, side):
    gain = 10.0 ** (np.asarray(db, dtype=np.float64) / 40.0)
    angle = 2.0 * math.pi * hz / rate
    root = np.sqrt(2.0 * gain) * math.sin(angle)
    cos = side * math.cos(angle)
    first = (gain + 1) + (gain - 1) * cos + root
    b = np.stack([gain * ((gain + 1) - (gain - 1) * cos + root), 2 * side * gain * ((gain - 1) - (gain + 1) * cos),
                  gain * ((gain + 1) - (gain - 1) * cos - root)], axis=-1)
    a = np.stack([first, -2 * side * ((gain - 1) + (gain + 1) * cos), (gain + 1) + (gain - 1) * cos - root], axis=-1)
    return b / first[..., None], a / first[..., None]


def _low_shelf(rate, db):
    return _shelf(rate, BASS_HZ, db, 1.0)


def _high_shelf(rate, db):
    return _shelf(rate, HIGH_HZ, db, -1.0)


def _mid_peak(rate, db):
    gain = 10.0 ** (np.asarray(db, dtype=np.float64) / 40.0)
    angle = 2.0 * math.pi * MID_HZ / rate
    alpha = math.sin(angle) / (2.0 * MID_Q)
    first = 1 + alpha / gain
    middle = np.full(gain.shape, -2 * math.cos(angle))
    b = np.stack([1 + alpha * gain, middle, 1 - alpha * gain], axis=-1)
    a = np.stack([first, middle, 1 - alpha / gain], axis=-1)
    return b / first[..., None], a / first[..., None]


def _high_pass(rate, hz):
    angle = 2.0 * math.pi * np.asarray(hz, dtype=np.float64) / rate
    alpha = np.sin(angle) / (2.0 * PASS_Q)
    cos = np.cos(angle)
    first = 1 + alpha
    b = np.stack([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2], axis=-1)
    a = np.stack([first, -2 * cos, 1 - alpha], axis=-1)
    return b / first[..., None], a / first[..., None]


def _filtered(signal, t, filters):
    from numba import config as jit_config
    from scipy.signal import lfilter

    from .smart_fade_dsp import biquad_blocks

    starts = np.arange(0, signal.shape[1], FILTER_BLOCK)
    ends = np.append(starts[1:], signal.shape[1])
    out = np.asarray(signal, dtype=np.float64)
    for b, a in filters(t[starts]):
        coefficients = np.concatenate([b, a], axis=1)
        firsts = np.flatnonzero(np.r_[True, np.any(coefficients[1:] != coefficients[:-1], axis=1)])
        if firsts.size > 1 and not jit_config.DISABLE_JIT:
            out = biquad_blocks(out, b, a, FILTER_BLOCK)
            continue
        lasts = np.append(firsts[1:], starts.size) - 1
        done = np.empty(signal.shape)
        state = np.zeros((signal.shape[0], 2))
        for first, last in zip(firsts, lasts):
            span = slice(starts[first], ends[last])
            done[:, span], state = lfilter(b[first], a[first], out[:, span], axis=1, zi=state)
        out = done
    return out.astype(signal.dtype)


def _window(source, start, seconds):
    import librosa

    begin = max(0.0, start)
    length = max(0.0, start + seconds - begin)
    if source['mono'] is None:
        audio, _sr = librosa.load(source['path'], sr=mix.RATE, mono=False, offset=begin, duration=length)
        return begin, np.atleast_2d(np.asarray(audio, dtype=np.float32))
    first = int(round(begin * mix.RATE))
    mono = source['mono'][first:first + int(round(length * mix.RATE))]
    return begin, np.stack([mono, mono])


def _lanes(audio, lanes):
    return audio[np.minimum(np.arange(lanes), audio.shape[0] - 1)]


def _along(audio, begin, positions):
    grid = np.arange(audio.shape[1], dtype=np.float64)
    index = (positions - begin) * mix.RATE
    return np.stack([np.interp(index, grid, channel, left=0.0, right=0.0).astype(np.float32) for channel in audio])


def _block_energy(signal, zero, centers):
    return _block_power(mix._k_weighted(signal, mix.RATE), zero, centers)


def _low_energy(signal, zero, centers, hz=BASS_HZ, order=2):
    from scipy.signal import sosfilt

    from .smart_fade_dsp import butter_sections

    return _block_power(sosfilt(butter_sections(order, hz, 'lowpass', mix.RATE), signal, axis=1), zero, centers)


def _block_power(filtered, zero, centers):
    power = np.concatenate([[0.0], np.cumsum(np.square(filtered, dtype=np.float64).sum(axis=0))])
    half = int(round(mix.BLOCK_SECONDS / 2 * mix.RATE))
    middle = zero + np.round(np.asarray(centers) * mix.RATE).astype(np.int64)
    low = np.clip(middle - half, 0, power.size - 1)
    high = np.clip(middle + half, 0, power.size - 1)
    return (power[high] - power[low]) / np.maximum(high - low, 1)


def _span_energy(audio, begin, start, seconds):
    warm = int(round(WARM_SECONDS * mix.RATE))
    low = max(0, int(round((start - begin) * mix.RATE)))
    high = min(audio.shape[1], int(round((start + seconds - begin) * mix.RATE)))
    if high - low < int(mix.BLOCK_SECONDS * mix.RATE):
        return 0.0
    head = max(0, low - warm)
    weighted = mix._k_weighted(audio[:, head:high], mix.RATE)[:, low - head:]
    return float(np.square(weighted, dtype=np.float64).sum(axis=0).mean())


def _segment_max(values, edges):
    edges = np.clip(edges, 0, values.size - 1)
    out = np.maximum.reduceat(values, edges)
    return np.where(np.diff(np.append(edges, values.size)) > 0, out, 0.0)


def _peak_trim(peaks, step):
    attenuation = np.minimum(0.0, 20.0 * np.log10(PEAK_CEILING / np.maximum(peaks, 1e-9)))
    ramp = np.arange(attenuation.shape[-1]) * step
    attack, release = PEAK_ATTACK_DB_PER_SECOND * ramp, PEAK_RELEASE_DB_PER_SECOND * ramp
    attenuation = np.flip(np.minimum.accumulate(np.flip(attenuation + attack, -1), axis=-1), -1) - attack
    attenuation = np.minimum.accumulate(attenuation - release, axis=-1) + release
    return 10.0 ** (attenuation / 20.0)


def toward_db(mixed, target_db, step, limit):
    mixed = np.asarray(mixed, dtype=np.float64)
    share = np.linspace(0.0, 1.0, mixed.size) if mixed.size > 1 else np.zeros(1)
    wanted = np.clip(np.asarray(target_db, dtype=np.float64) - 10.0 * np.log10(np.maximum(mixed, 1e-12)), -limit, limit)
    reach = max(1, int(round(SHAPE_SMOOTH_SECONDS / 2 / step)))
    smooth = np.array([wanted[max(0, j - reach):j + reach + 1].mean() for j in range(wanted.size)])
    return np.minimum(1.0, np.minimum(share, 1.0 - share) / SHAPE_EDGE) * smooth


def fader_scale(mixed, before, after, step):
    size = np.asarray(mixed).size
    if min(before, after) <= 10.0 ** (SILENT_DB / 10.0):
        return np.ones(size)
    share = np.linspace(0.0, 1.0, size) if size > 1 else np.zeros(1)
    line = 10.0 * math.log10(before) + 10.0 * math.log10(after / before) * share
    return 10.0 ** (toward_db(mixed, line, step, SHAPE_LIMIT_DB) / 20.0)


def band_shifts(heard, own_from, own_to, step):
    shifts = []
    for band, level, first, last in zip(BANDS, heard, own_from, own_to):
        first, last = np.asarray(first, dtype=np.float64), np.asarray(last, dtype=np.float64)
        share = np.linspace(0.0, 1.0, first.size) if first.size > 1 else np.zeros(1)
        floor = 10.0 ** (SILENT_DB / 10.0)
        if max(first.mean(), last.mean()) <= floor:
            shifts.append(np.zeros(first.size))
            continue
        if band == 'bass':
            target = (1.0 - share) * 10.0 * np.log10(np.maximum(first, floor)) + share * 10.0 * np.log10(np.maximum(last, floor))
        else:
            target = 10.0 * np.log10(np.maximum((1.0 - share) * first + share * last, floor))
        shifts.append(toward_db(level, target, step, BAND_LIMIT_DB))
    return shifts


def _band_filters():
    from .smart_fade_dsp import butter_sections

    return [butter_sections(2, BASS_HZ, 'lowpass', mix.RATE), butter_sections(2, MID_BAND_HZ, 'bandpass', mix.RATE),
            butter_sections(2, HIGH_HZ, 'highpass', mix.RATE)]


def _band_powers(signal, zero, centers):
    from scipy.signal import sosfilt

    return [_block_power(sosfilt(sos, signal, axis=1), zero, centers) for sos in _band_filters()]


def _through(eq, sa, sb, t, points):
    rate = mix.RATE

    def value(key, at):
        return np.zeros(at.size) if eq[key] is None else np.interp(at, points, eq[key])

    def from_filters(at):
        return [_low_shelf(rate, value('from_bass_db', at)), _mid_peak(rate, value('from_mid_db', at)), _high_shelf(rate, value('from_high_db', at))]

    def to_filters(at):
        if eq['to_highpass_hz'] is not None:
            low = _high_pass(rate, value('to_highpass_hz', at))
        else:
            low = _low_shelf(rate, value('to_bass_db', at))
        return [low, _mid_peak(rate, value('to_mid_db', at)), _high_shelf(rate, value('to_high_db', at))]

    return _filtered(sa, t, from_filters), _filtered(sb, t, to_filters)


def _rounded(values, digits):
    return None if values is None else (np.round(np.asarray(values, dtype=np.float64), digits) + 0.0).tolist()


def clear_level_cache():
    smart_fade_cache.clear()


def _remembered(path, source):
    profile = ('loudness', source['mono'] is not None, TARGET_LUFS, PEAK_CEILING, GUESSED_PEAK_MARGIN, mix.RATE)
    return smart_fade_cache.remember(path, profile, lambda: song_level(source))


def prepare_song(path):
    import soundfile

    source = _source(path)
    try:
        return source, _remembered(path, source)
    except soundfile.SoundFileRuntimeError:
        if source['mono'] is not None:
            raise
        source = {'path': path, 'mono': mix._load(path, mix.RATE)}
        return source, _remembered(path, source)


def _vocal_mix(windows, points, reference, outgoing, incoming, zero):
    """Estimate vocal competition from rendered deck levels within each detected overlap."""
    if not windows:
        return 0.0, []
    a, b = [10.0 * np.log10(np.maximum(1e-12, _block_energy(deck, zero, points)))
            for deck in (outgoing, incoming)]
    competing = (np.abs(a - b) <= 8.0) & (np.minimum(a, b) >= reference - 12.0)
    edges = np.r_[0.0, (points[:-1] + points[1:]) / 2.0, points[-1]]
    spans = []
    for start, end in windows:
        audible = np.flatnonzero(competing & (edges[:-1] < end) & (edges[1:] > start))
        for run in np.split(audible, np.flatnonzero(np.diff(audible) > 1) + 1):
            if run.size:
                spans.append((max(start, edges[run[0]]), min(end, edges[run[-1] + 1])))
    longest = sorted(spans, key=lambda span: span[0] - span[1])[:4]
    return round(float(sum(end - start for start, end in spans)), 3), [
        _rounded(span, 2) for span in sorted(longest)
    ]


def _fit_path(ratio, share):
    if abs(ratio - 1.0) < 1e-3:
        level = 1.0 - share
    else:
        level = (ratio ** (1.0 - share) - 1.0) / (ratio - 1.0)
    return np.arccos(np.sqrt(np.clip(level, 0.0, 1.0)))


def _fit_ratio(blocks):
    grid, seconds, counts = blocks['grid'], blocks['seconds'], blocks['counts']
    first, second, _cross = blocks['energy']
    head = (grid >= 0.0) & (grid <= FIT_MEASURED_SHARE * seconds)
    tail = (grid >= (1.0 - FIT_MEASURED_SHARE) * seconds) & (grid <= seconds)
    level_a = first[head].sum() / max(1.0, counts[head].sum())
    level_b = second[tail].sum() / max(1.0, counts[tail].sum())
    return float(np.clip(level_a / max(level_b, 1e-12), 1.0 / FIT_MEASURED_LIMIT, FIT_MEASURED_LIMIT))


def fit_paths(fade_from, fade_to, share, blocks):
    ratios = (*FIT_RATIOS, *(_fit_ratio(blocks) ** power for power in FIT_MEASURED_POWERS))
    turns = np.array([_fit_path(ratio, share) for ratio in ratios])
    return np.concatenate([fade_from[None, :], np.cos(turns)]), np.concatenate([fade_to[None, :], np.sin(turns)])


def _fit_limited(values, step):
    out = values.copy()
    for index in range(1, out.shape[1]):
        out[:, index] = np.clip(out[:, index], out[:, index - 1] - step[:, 0], out[:, index - 1] + step[:, 0])
    for index in range(out.shape[1] - 2, -1, -1):
        out[:, index] = np.clip(out[:, index], out[:, index + 1] - step[:, 0], out[:, index + 1] + step[:, 0])
    return out


def fit_follow(fade_from, fade_to, points, blocks):
    from scipy.ndimage import uniform_filter1d

    grid, seconds = blocks['grid'], blocks['seconds']
    first, second, cross = blocks['energy']
    fall = _fit_faders(fade_from[None, :], points, grid, 1.0, 0.0)[0]
    rise = _fit_faders(fade_to[None, :], points, grid, 0.0, 1.0)[0]
    short = _fit_db(fall * fall * first + rise * rise * second + 2.0 * fall * rise * cross, blocks['counts'], FIT_SHORT_SECONDS)
    before = float(np.interp(-FIT_SHORT_SECONDS / 2.0, grid, short))
    after = float(np.interp(seconds + FIT_SHORT_SECONDS / 2.0, grid, short))
    inside = (grid >= 0.0) & (grid <= seconds)
    want = np.where(inside, before + (after - before) * np.clip(grid / max(seconds, 1e-6), 0.0, 1.0) - short, 0.0)
    settings = list(itertools.product(FIT_FOLLOW_SMOOTH_SECONDS, FIT_FOLLOW_SLOPES_DB, FIT_FOLLOW_STRENGTHS))
    gains = []
    for smooth, _slope, strength in settings:
        gain = uniform_filter1d(np.clip(want * strength, -FIT_FOLLOW_MAX_DB, FIT_FOLLOW_MAX_DB),
                                max(1, int(round(smooth / FIT_HOP))), mode='nearest')
        gains.append(np.where(inside, gain, 0.0))
    slopes = np.array([[slope * FIT_HOP / FIT_JUMP_SECONDS] for _smooth, slope, _strength in settings])
    gains = _fit_limited(np.array(gains), slopes)
    at = 10.0 ** (np.array([np.interp(points, grid, gain) for gain in gains]) / 20.0)
    at[:, 0] = at[:, -1] = 1.0
    return np.minimum(fade_from[None, :] * at, FADER_MAX), np.minimum(fade_to[None, :] * at, FADER_MAX)


def _fit_sums(first, second, edges):
    stop = int(edges[-1])
    product = np.zeros(stop + 1)
    np.multiply(first[:stop], second[:stop], out=product[:stop])
    return np.where(edges[1:] > edges[:-1], np.add.reduceat(product, edges[:-1]), 0.0)


def _plain_energy(audio, edges):
    level = mix._k_weighted(audio, mix.RATE)
    return _fit_sums(level, level, edges)


def _fit_db(energy, counts, seconds, weighted=True):
    half = int(round(seconds / 2.0 / FIT_HOP))
    total = np.concatenate([np.zeros(np.shape(energy)[:-1] + (1,)), np.cumsum(energy, axis=-1)], axis=-1)
    count = np.concatenate([[0.0], np.cumsum(counts)])
    index = np.arange(np.shape(energy)[-1])
    low, high = np.clip(index - half, 0, index.size), np.clip(index + half, 0, index.size)
    mean = (total[..., high] - total[..., low]) / np.maximum(1.0, count[high] - count[low])
    return (-0.691 if weighted else 0.0) + 10.0 * np.log10(mean + 1e-12)


def _fit_grid(seconds):
    return np.arange(int(round((seconds + 2.0 * ANCHOR_SECONDS) / FIT_HOP))) * FIT_HOP - ANCHOR_SECONDS


def _song_db(song):
    loudness = song.get('loudness')
    if loudness is None or not math.isfinite(loudness) or loudness < FIT_FLOOR_DB:
        return TARGET_LUFS
    return loudness + 20.0 * math.log10(song['gain'])


def _rhythmic_envelope(onsets, hop):
    centered = onsets - onsets.mean()
    norm = float(np.linalg.norm(centered))
    if norm <= 1e-6:
        return None
    centered /= norm
    corr = np.correlate(centered, centered, mode='full')[centered.size - 1:]
    first, last = (round(period / hop) for period in FIT_RHYTHM_PERIODS)
    if float(corr[first:last + 1].max(initial=0.0)) < FIT_RHYTHM_CORRELATION:
        return None
    return centered


def _beat_conflicts(dry, start, seconds, windows, rate):
    """Flag rhythmic passages whose main transients land apart."""
    hop = mix.ONSET_HOP / rate
    if seconds < FIT_CLASH_SECONDS / 2.0:
        return np.zeros(windows.size, dtype=bool)
    stop = start + round(seconds * rate)
    onsets = [_per_deck('onsets', deck[start:stop], mix._onsets) for deck in dry]
    reach = round(min(seconds, FIT_CLASH_SECONDS) / (2.0 * hop))
    maximum_lag = round(FIT_RHYTHM_PERIODS[0] / hop)
    near = round(mix.MATCH_MS / (1000.0 * hop))
    conflicts = []
    for midpoint in windows:
        center = round(midpoint / hop)
        region = slice(max(0, center - reach), center + reach)
        first, second = (_rhythmic_envelope(deck[region], hop) for deck in onsets)
        if first is None or second is None:
            conflicts.append(False)
            continue
        samples = first.size
        corr = np.correlate(first, second, mode='full')
        origin = samples - 1
        aligned = float(corr[origin - near:origin + near + 1].max())
        best = float(corr[origin - maximum_lag:origin + maximum_lag + 1].max())
        conflicts.append(aligned < FIT_RHYTHM_CORRELATION / 2.0 or aligned < mix.MATCH_SHARE * best)
    return np.array(conflicts, dtype=bool)


def fit_blocks(heard, dry, start, seconds, songs, voices=None, locked=False):
    from scipy.signal import sosfilt

    from .smart_fade_dsp import butter_sections

    rate = mix.RATE
    grid = _fit_grid(seconds)
    edges = np.clip(start + np.round(np.append(grid, grid[-1] + FIT_HOP) * rate).astype(np.int64), 0, heard[0].size)
    counts = np.diff(edges).astype(np.float64)
    weighted = [mix._k_weighted(signal, rate) for signal in heard]
    band = butter_sections(2, FIT_BASS_BAND_HZ, 'bandpass', rate)
    bass = [sosfilt(band, signal) for signal in heard]
    energy = (_fit_sums(weighted[0], weighted[0], edges), _fit_sums(weighted[1], weighted[1], edges),
              _fit_sums(weighted[0], weighted[1], edges))
    plain = []
    for side in (0, 1):
        plain.append(energy[side] if dry[side] is heard[side] else
                     _per_deck('plain', dry[side], lambda audio: _plain_energy(audio, edges), edges.tobytes()))
    windows = (np.arange(0.0, max(seconds - FIT_CLASH_SECONDS, 0.0) + 1e-9, FIT_CLASH_STEP_SECONDS)
               + min(FIT_CLASH_SECONDS, seconds) / 2.0)
    centers = np.searchsorted(grid, windows - FIT_HOP / 2.0)
    reach = int(round(FIT_CLASH_SECONDS / 2.0 / FIT_HOP))
    return {
        'grid': grid, 'seconds': seconds, 'counts': counts, 'songs': songs, 'voices': voices,
        'overlap_cost': FIT_OVERLAP_COST['locked' if locked else 'unlocked'],
        'beat_clash': (np.zeros(windows.size, dtype=bool) if locked else _beat_conflicts(dry, start, seconds, windows, rate)),
        'energy': energy,
        'bass': (_fit_sums(bass[0], bass[0], edges), _fit_sums(bass[1], bass[1], edges), _fit_sums(bass[0], bass[1], edges)),
        'dry_moment': [_fit_db(energy, counts, FIT_MOMENT_SECONDS) for energy in plain],
        'dry_short': [_fit_db(energy, counts, FIT_SHORT_SECONDS) for energy in plain],
        'windows': (np.clip(centers - reach, 0, grid.size), np.clip(centers + reach + 1, 0, grid.size)),
    }


def _fit_faders(rows, points, grid, before, after):
    centers = grid + FIT_HOP / 2.0
    at = np.clip(centers, points[0], points[-1])
    index = np.clip(np.searchsorted(points, at) - 1, 0, points.size - 2)
    weight = (at - points[index]) / (points[index + 1] - points[index])
    out = rows[:, index] * (1.0 - weight) + rows[:, index + 1] * weight
    out[:, centers < points[0]] = before
    out[:, centers > points[-1]] = after
    return out


def _fit_cuts(voices, audible, inside):
    size = inside.size
    reach = int(round(FIT_VOICE_SECONDS / FIT_HOP))
    ending = inside & audible[0]
    last = size - 1 - np.argmax(ending[:, ::-1], axis=1)
    sung = np.concatenate([[0], np.cumsum(voices[0])])
    stop = np.minimum(last + reach + 1, size)
    cuts = ending.any(axis=1) & voices[0][last] & ((sung[stop] - sung[last]) / (stop - last) >= FIT_VOICE_SHARE)
    entry = inside & audible[1]
    first = np.argmax(entry, axis=1)
    sung = np.concatenate([[0], np.cumsum(voices[1])])
    begin = np.maximum(0, first - reach)
    cuts = cuts.astype(np.float64)
    cuts += entry.any(axis=1) & voices[1][first] & ((sung[first + 1] - sung[begin]) / (first + 1 - begin) >= FIT_VOICE_SHARE)
    return cuts


def _fit_at(rows, grid, at):
    index = int(np.clip(np.searchsorted(grid, at) - 1, 0, grid.size - 2))
    weight = float(np.clip((at - grid[index]) / (grid[index + 1] - grid[index]), 0.0, 1.0))
    return rows[:, index] * (1.0 - weight) + rows[:, index + 1] * weight


def _fit_score(blocks, fall, rise, parts=None):
    grid, seconds, counts, songs = blocks['grid'], blocks['seconds'], blocks['counts'], blocks['songs']
    inside, around = (grid >= 0.0) & (grid <= seconds), (grid >= -1.0) & (grid <= seconds + 1.0)
    first, second, cross = blocks['energy']
    mixed = fall * fall * first + rise * rise * second + 2.0 * fall * rise * cross
    short, moment = _fit_db(mixed, counts, FIT_SHORT_SECONDS), _fit_db(mixed, counts, FIT_MOMENT_SECONDS)
    wet = (_fit_db(fall * fall * first, counts, FIT_MOMENT_SECONDS), _fit_db(rise * rise * second, counts, FIT_MOMENT_SECONDS))
    dry_moment, dry_short = blocks['dry_moment'], blocks['dry_short']
    before, after = (_fit_at(short, grid, at)[:, None] for at in (-FIT_SHORT_SECONDS / 2.0, seconds + FIT_SHORT_SECONDS / 2.0))
    share = np.clip(grid / max(seconds, 1e-6), 0.0, 1.0)
    expected = before + (after - before) * share
    line = songs[0] + (songs[1] - songs[0]) * share
    alone = np.maximum(np.maximum(dry_short[0], dry_short[1]), expected)
    hole = np.maximum(0.0, np.where(inside, expected - short, -np.inf).max(axis=1))
    surge = np.maximum(0.0, np.where(inside, short - alone, -np.inf).max(axis=1))
    quiet = np.where(inside, np.maximum(0.0, line - short - FIT_QUIET_DB), 0.0).sum(axis=1) / max(1, int(inside.sum()))
    dead_air = (around & (moment < min(songs) - FIT_DEAD_AIR_DB)).sum(axis=1) * FIT_HOP
    audible = [(level >= moment - FIT_AUDIBLE_DB) & (level > FIT_FLOOR_DB) for level in wet]
    both = audible[0] & audible[1]
    lag = int(round(FIT_JUMP_SECONDS / FIT_HOP))

    def jumps(level):
        level = np.maximum(level, FIT_FLOOR_DB)
        return np.abs(level[..., lag:] - level[..., :-lag])

    natural = np.zeros_like(moment[:, lag:])
    for level, heard in zip(dry_moment, audible):
        natural = np.maximum(natural, np.where(heard[:, lag:] | heard[:, :-lag], jumps(level)[None, :], 0.0))
    near = inside[lag:] | inside[:-lag]
    abrupt = np.maximum(0.0, np.where(near, jumps(moment) - natural, -np.inf).max(axis=1))
    idle = sum((inside & (fader >= FIT_IDLE_FADER) & (level < song - FIT_IDLE_DB)[None, :]).sum(axis=1) * FIT_HOP
               for fader, level, song in zip((fall, rise), dry_moment, songs))
    low_first, low_second, low_cross = blocks['bass']
    low = (_fit_db(fall * fall * low_first, counts, FIT_MOMENT_SECONDS, False),
           _fit_db(rise * rise * low_second, counts, FIT_MOMENT_SECONDS, False))
    low_mix = _fit_db(fall * fall * low_first + rise * rise * low_second + 2.0 * fall * rise * low_cross, counts,
                      FIT_MOMENT_SECONDS, False)
    bass = (inside & both & (np.abs(low[0] - low[1]) <= FIT_BASS_CLASH_DB) & (np.minimum(low[0], low[1]) >= low_mix - FIT_BASS_CLASH_DB)
            & (low_mix >= moment - FIT_BASS_PRESENT_DB)).sum(axis=1) * FIT_HOP
    prominent = (both & (np.abs(wet[0] - wet[1]) <= FIT_PROMINENT_DB) & inside).astype(np.float64)
    total = np.concatenate([np.zeros((prominent.shape[0], 1)), np.cumsum(prominent, axis=1)], axis=1)
    counted = np.concatenate([[0], np.cumsum(inside)])
    low_edge, high_edge = blocks['windows']
    covered = counted[high_edge] - counted[low_edge]
    prominence = ((total[:, high_edge] - total[:, low_edge]) / np.maximum(1, covered) >= 0.5) & (covered > 0)
    overlap = prominence.sum(axis=1)
    beat_clash = (prominence & blocks['beat_clash']).sum(axis=1) * FIT_CLASH_STEP_SECONDS
    cost = (FIT_WEIGHTS['hole'] * hole + FIT_WEIGHTS['surge'] * surge + FIT_WEIGHTS['abrupt'] * abrupt
            + FIT_WEIGHTS['quiet'] * quiet + FIT_WEIGHTS['dead_air'] * dead_air + FIT_WEIGHTS['idle'] * idle
            + FIT_WEIGHTS['bass'] * bass + blocks['overlap_cost'] * overlap * FIT_CLASH_STEP_SECONDS
            + FIT_BEAT_CLASH_COST * beat_clash)
    cuts = None if blocks['voices'] is None else _fit_cuts(blocks['voices'], audible, inside)
    if cuts is not None:
        cost = cost + FIT_WEIGHTS['cuts'] * cuts
    if parts is not None:
        parts.update(hole_db=hole, jump_db=np.maximum(surge, abrupt), thin_db=quiet, silent_s=dead_air,
                     bass_overlap_s=bass, beat_clash_s=beat_clash, both_prominent_s=overlap * FIT_CLASH_STEP_SECONDS)
        if cuts is not None:
            parts['voice_cuts'] = cuts
    return cost, (both & inside).sum(axis=1) / max(1, int(inside.sum()))


def fit_costs(blocks, fall, rise):
    return _fit_score(blocks, fall, rise)[0]


def _fit_weights(points, times):
    index = np.clip(np.searchsorted(points, times, side='right') - 1, 0, points.size - 2)
    return index, np.clip((times - points[index]) / (points[index + 1] - points[index]), 0.0, 1.0)


def fit_peaks(first, second, points, rate, locked=False):
    size = min(first.shape[-1], second.shape[-1])
    count = max(1, -(-size // FIT_PEAK_BLOCK))

    def blocked(audio):
        audio = np.atleast_2d(audio)[:, :size]
        whole = size // FIT_PEAK_BLOCK * FIT_PEAK_BLOCK
        level = np.zeros(count)
        if whole:
            parts = audio[:, :whole].reshape(audio.shape[0], -1, FIT_PEAK_BLOCK)
            level[:whole // FIT_PEAK_BLOCK] = np.maximum(parts.max(axis=2), -parts.min(axis=2)).max(axis=0)
        if whole < size:
            level[-1] = np.abs(audio[:, whole:]).max()
        return level

    sides = (blocked(first), blocked(second))
    step = float(points[1] - points[0])
    if locked:
        edges = np.clip(np.round(points[:-1] * rate).astype(np.int64), 0, max(size - 1, 0))
        last = np.maximum(np.append(edges[1:], size) - 1, edges) // FIT_PEAK_BLOCK
        return {'locked': True, 'decks': (np.atleast_2d(first), np.atleast_2d(second)), 'size': size, 'edges': edges,
                'step': step, 'coarse': tuple(np.maximum(np.maximum.reduceat(side, edges // FIT_PEAK_BLOCK), side[last])
                                              for side in sides)}
    starts = np.arange(count) * FIT_PEAK_BLOCK / rate
    ends = np.minimum(starts + FIT_PEAK_BLOCK / rate, points[-1])
    start, end = _fit_weights(points, starts), _fit_weights(points, ends)
    segments = np.minimum(np.searchsorted(start[0], np.arange(points.size - 1)), count - 1)
    return {'sides': sides, 'segments': segments, 'step': step,
            'start': start, 'end': end, 'kink': end[0], 'bent': end[0] > start[0],
            'coarse': tuple(np.maximum.reduceat(side, segments) for side in sides)}


def _joint_fill(peaks, angle, segments):
    size, edges, joint = peaks['size'], peaks['edges'], peaks['joint']
    if 'magnitude' not in peaks:
        peaks['magnitude'] = tuple(np.abs(deck[:, :size]) for deck in peaks['decks'])
    first, second = peaks['magnitude']
    turn = peaks['angles'][angle]
    for run in np.split(segments, np.flatnonzero(np.diff(segments) > 1) + 1):
        low = edges[run[0]]
        high = max(low + 1, edges[run[-1] + 1] if run[-1] + 1 < edges.size else size)
        if angle == 0:
            level = first[:, low:high]
        elif angle == joint.shape[0] - 1:
            level = second[:, low:high]
        else:
            level = first[:, low:high] + math.tan(turn) * second[:, low:high]
        peak = np.maximum.reduceat(level, edges[run] - low, axis=1).max(axis=0)
        joint[angle, run] = peak * math.cos(turn) if 0 < angle < joint.shape[0] - 1 else peak
    peaks['known'][angle, segments] = True


def _joint_peak(fall, rise, peaks):
    if 'joint' not in peaks:
        angles = np.linspace(0.0, math.pi / 2.0, FIT_PEAK_ANGLES)
        shape = (angles.size, peaks['edges'].size)
        peaks.update(angles=angles, slopes=np.tan(angles[1:-1]), joint=np.zeros(shape), known=np.zeros(shape, dtype=bool))
    loud = fall * peaks['coarse'][0] + rise * peaks['coarse'][1]
    rows, columns = np.nonzero(loud > PEAK_CEILING)
    fall, rise = fall[rows, columns], rise[rows, columns]
    index = np.zeros(fall.size, dtype=np.intp)
    for slope in peaks['slopes']:
        index += rise > fall * slope
    wanted = np.zeros(peaks['known'].shape, dtype=bool)
    wanted[index, columns] = True
    wanted[index + 1, columns] = True
    missing = wanted & ~peaks['known']
    for angle in np.flatnonzero(missing.any(axis=1)):
        _joint_fill(peaks, angle, np.flatnonzero(missing[angle]))
    angles, joint = peaks['angles'], peaks['joint']
    low, high = angles[index], angles[index + 1]
    loud[rows, columns] = ((fall * np.sin(high) - rise * np.cos(high)) * joint[index, columns]
                           + (rise * np.cos(low) - fall * np.sin(low)) * joint[index + 1, columns]) / math.sin(angles[1])
    return loud


def _segment_trim(falls, rises, peaks):
    fall_top, rise_top = np.maximum(falls[:, :-1], falls[:, 1:]), np.maximum(rises[:, :-1], rises[:, 1:])
    over = np.any(fall_top * peaks['coarse'][0] + rise_top * peaks['coarse'][1] > PEAK_CEILING, axis=1)
    if not over.any():
        return falls, rises
    falls, rises = falls.copy(), rises.copy()
    trim = _peak_trim(_joint_peak(fall_top[over], rise_top[over], peaks), peaks['step'])
    inner = np.minimum(trim[:, :-1], trim[:, 1:])
    falls[over, 1:-1] *= inner
    rises[over, 1:-1] *= inner
    return falls, rises


def _fit_trim(falls, rises, peaks):
    if peaks.get('locked'):
        return _segment_trim(falls, rises, peaks)

    def at(rows, where):
        index, weight = where
        return rows[:, index] * (1.0 - weight) + rows[:, index + 1] * weight

    def highest(rows):
        first = at(rows, peaks['start'])
        return np.maximum(np.maximum(first, at(rows, peaks['end'])), np.where(peaks['bent'], rows[:, peaks['kink']], first))

    def reach(rows):
        ahead = np.concatenate([rows[:, 2:], rows[:, -1:]], axis=1)
        return np.maximum(np.maximum(rows[:, :-1], rows[:, 1:]), ahead)

    over = np.any(reach(falls) * peaks['coarse'][0] + reach(rises) * peaks['coarse'][1] > PEAK_CEILING, axis=1)
    if not over.any():
        return falls, rises
    falls, rises = falls.copy(), rises.copy()
    loud = highest(falls[over]) * peaks['sides'][0] + highest(rises[over]) * peaks['sides'][1]
    trim = _peak_trim(np.maximum.reduceat(loud, peaks['segments'], axis=1), peaks['step'])
    inner = np.minimum(trim[:, :-1], trim[:, 1:])
    falls[over, 1:-1] *= inner
    rises[over, 1:-1] *= inner
    return falls, rises


def _fit_refine(fall, rise, share, evaluate, best):
    knots = np.linspace(0.0, 1.0, FIT_REFINE_KNOTS)
    levels = np.zeros(FIT_REFINE_KNOTS)
    inner = np.arange(1, FIT_REFINE_KNOTS - 1)
    for step in FIT_REFINE_STEPS_DB:
        for _sweep in range(FIT_REFINE_SWEEPS):
            trials = np.repeat(levels[None, :], 2 * inner.size, axis=0)
            trials[np.arange(inner.size), inner] -= step
            trials[inner.size + np.arange(inner.size), inner] += step
            gains = 10.0 ** (np.array([np.interp(share, knots, row) for row in trials]) / 20.0)
            cost = evaluate(fall[None, :] * gains, rise[None, :] * gains)
            index = int(np.argmin(cost))
            if cost[index] < best - 1e-6:
                best, levels = float(cost[index]), trials[index]
    gain = 10.0 ** (np.interp(share, knots, levels) / 20.0)
    return fall * gain, rise * gain, best


def fitted_faders(fade_from, fade_to, points, blocks, peaks):
    fade_from, fade_to = np.asarray(fade_from, dtype=np.float64), np.asarray(fade_to, dtype=np.float64)
    share = (points - points[0]) / max(float(points[-1] - points[0]), 1e-9)
    grid = blocks['grid']

    def bounded(falls, rises):
        falls, rises = np.minimum(falls, FADER_MAX), np.minimum(rises, FADER_MAX)
        falls[:, 0] = np.maximum(falls[:, 0], 1.0)
        rises[:, -1] = np.maximum(rises[:, -1], 1.0)
        return _fit_trim(falls, rises, peaks)

    def score(falls, rises):
        parts = {}
        cost, heard = _fit_score(blocks, _fit_faders(falls, points, grid, 1.0, 0.0),
                                 _fit_faders(rises, points, grid, 0.0, 1.0), parts)
        return cost, heard, parts.get('voice_cuts', np.zeros(cost.size))

    base_cost, base_heard, base_cuts = (float(values[0]) for values in score(*bounded(fade_from[None, :], fade_to[None, :])))

    def evaluate(falls, rises):
        falls, rises = bounded(falls, rises)
        cost, heard, cuts = score(falls, rises)
        return np.where((heard >= FIT_HEARD_KEEP * base_heard) & (cuts <= base_cuts), cost, np.inf)

    paths = fit_paths(fade_from, fade_to, share, blocks)
    follow = fit_follow(fade_from, fade_to, points, blocks)
    falls, rises = np.concatenate([paths[0], follow[0]]), np.concatenate([paths[1], follow[1]])
    cost = evaluate(falls.copy(), rises.copy())
    cost[0] = base_cost
    start = int(np.argmin(cost))
    fall, rise, best = _fit_refine(falls[start], rises[start], share, lambda a, b: evaluate(a, b), float(cost[start]))
    fall, rise = bounded(fall[None, :], rise[None, :])
    return fall[0], rise[0], best


def _voice_blocks(spans, at, grid):
    if spans is None:
        return None
    times = at(grid + FIT_HOP / 2.0)
    active = np.zeros(times.size, dtype=bool)
    for begin, end in spans:
        active |= (times >= begin) & (times < end)
    return active


def transition(path_out, path_in, plan, prepared=None, assess=False):
    rate = mix.RATE
    style = plan['style']
    sources, songs = zip(*(prepared if prepared is not None else [prepare_song(path_out), prepare_song(path_in)]))
    gain_a, gain_b = songs[0]['gain'], songs[1]['gain']
    seconds, swap, lead, follow, beat_times = time_maps(plan)
    count = max(1, int(round(seconds / mix.STEP_SECONDS)))
    step = seconds / count
    points = np.arange(count + 1) * step
    timing = {'start': round(plan['mix_at'], 4), 'duration': round(seconds, 4), 'step': round(step, 6),
              'from': {'gain': round(gain_a, 4), 'speed': _rounded(np.gradient(lead(points), step), 5)},
              'to': {'gain': round(gain_b, 4), 'start': round(float(follow(0.0)), 4),
                     'speed': _rounded(np.gradient(follow(points), step), 5),
                     'continue_from': round(float(follow(seconds)), 4)}}
    ahead = _heard_ahead.get()
    if ahead is not None:
        ahead(dict(timing, **{side: dict(timing[side], speed=list(timing[side]['speed'])) for side in ('from', 'to')}))
    zero = int(round(WARM_SECONDS * rate))
    reach = int(round((ANCHOR_SECONDS + WARM_SECONDS) * rate))
    t = np.arange(-zero, int(round(seconds * rate))) / rate
    a_from = float(lead(-reach / rate))
    a_begin, a_audio = _window(sources[0], a_from, float(lead(seconds)) + ANCHOR_SECONDS + WARM_SECONDS - a_from)
    b_from = float(follow(-reach / rate))
    b_begin, b_audio = _window(sources[1], b_from, float(follow(seconds)) + ANCHOR_SECONDS + 0.5 - b_from)
    lanes = max(a_audio.shape[0], b_audio.shape[0])
    a_audio, b_audio = _lanes(a_audio, lanes), _lanes(b_audio, lanes)
    raw_a, raw_b = _along(a_audio, a_begin, lead(t)), _along(b_audio, b_begin, follow(t))
    sa, sb = raw_a * gain_a, raw_b * gain_b
    body = points[(points >= 0.2 * seconds) & (points <= 0.8 * seconds)]
    energy_a, energy_b = (np.mean(_block_energy(signal, zero, body)) for signal in (sa, sb))
    if style in ('blend', 'rise'):
        louder = energy_b >= 10 ** (mix.RISE_DB / 10) * max(energy_a, 1e-10)
        style = 'rise' if mix.enabled('rise') and (louder or not mix.enabled('blend')) else 'blend'
    elif style == 'fade':
        style = unlocked_style(plan, sa[:, zero:].mean(axis=0), sb[:, zero:].mean(axis=0), energy_a, energy_b)
    beat = plan.get('beat_seconds') or UNLOCKED_BEAT_SECONDS
    if beat_times is not None and style not in UNLOCKED:
        swap = swap_point(beat_times, points, _low_energy(raw_b, zero, points), int(plan.get('downbeat_offset') or 0))
        beat = float(np.median(np.diff(beat_times)))
    lows = [float(np.mean(_low_energy(signal, zero, body, BASS_LINE_HZ, 4))) for signal in (sa, sb)] if style == 'eq_blend' else [1.0, 1.0]
    bass_swap = min(lows) >= 10 ** (BASS_PRESENT_DB / 10) * max(lows)
    shapes = mix_shapes(SHAPE_OF.get(style, style), seconds, swap, beat, points, bass_swap)
    if style != 'fade' or mix.enabled('vocal_handoff'):
        shapes = vocal_shapes(dict(plan, style=style), seconds, points, shapes)
    eq = shapes['eq']
    fall, rise = shapes['from_volume'], shapes['to_volume']
    if eq is not None:
        heard = _through(eq, sa, sb, t, points)
        bands = _band_powers(heard[0] * np.interp(t, points, fall) + heard[1] * np.interp(t, points, rise), zero, points)
        own = [_per_deck('bands', signal, lambda audio: _band_powers(audio, zero, points), zero, points.tobytes()) for signal in (sa, sb)]
        shifts = band_shifts(bands, *own, step)
        for (name, floor), shift in zip(BANDS.items(), shifts):
            for side in ('from', 'to'):
                key = f'{side}_{name}_db'
                if eq[key] is not None:
                    eq[key] = np.clip(eq[key] + shift, floor, BAND_LIMIT_DB)
        sa, sb = _through(eq, sa, sb, t, points)
    mixed = _block_energy(sa * np.interp(t, points, fall) + sb * np.interp(t, points, rise), zero, points)
    before = _span_energy(a_audio, a_begin, plan['mix_at'] - ANCHOR_SECONDS, ANCHOR_SECONDS)
    after = _span_energy(b_audio, b_begin, float(follow(seconds)), ANCHOR_SECONDS)
    scale = fader_scale(mixed, before * gain_a ** 2, after * gain_b ** 2, step)
    if style in UNLOCKED and plan.get('beat_rejection'):
        strongest = np.maximum(_block_energy(raw_a, zero, points) * gain_a ** 2 * np.minimum(1.0, 2.0 * fall ** 2),
                               _block_energy(raw_b, zero, points) * gain_b ** 2 * np.minimum(1.0, 2.0 * rise ** 2))
        floor_db = 10.0 * np.log10(np.maximum(strongest, 1e-12)) + CONTINUITY_FLOOR_DB
        scale = np.maximum(scale, 10.0 ** (toward_db(mixed, floor_db, step, SHAPE_LIMIT_DB) / 20.0))
    edges = np.round(points[:-1] * rate).astype(np.int64)
    ahead = np.arange(-reach, -zero) / rate
    behind = np.arange(t.size - zero, t.size - zero + reach) / rate
    lead_in = _along(a_audio, a_begin, lead(ahead)).mean(axis=0) * gain_a
    tail = _along(b_audio, b_begin, follow(behind)).mean(axis=0) * gain_b
    quiet_a, quiet_b = np.zeros(behind.size, dtype=np.float32), np.zeros(ahead.size, dtype=np.float32)
    spans = plan.get('voice_spans') or (None, None)
    voices = (_voice_blocks(spans[0], lead, _fit_grid(seconds)), _voice_blocks(spans[1], follow, _fit_grid(seconds)))
    heard = (np.concatenate([lead_in, sa.mean(axis=0), quiet_a]), np.concatenate([quiet_b, sb.mean(axis=0), tail]))
    dry = (np.concatenate([lead_in, raw_a.mean(axis=0) * gain_a, _along(a_audio, a_begin, lead(behind)).mean(axis=0) * gain_a]),
           np.concatenate([_along(b_audio, b_begin, follow(ahead)).mean(axis=0) * gain_b, raw_b.mean(axis=0) * gain_b, tail]))
    blocks = fit_blocks(heard, dry, reach, seconds, tuple(_song_db(song) for song in songs),
                        None if any(v is None for v in voices) else voices, style not in UNLOCKED)
    plain_from, plain_to = fall * scale, rise * scale
    fade_from, fade_to, _ = fitted_faders(plain_from, plain_to, points, blocks,
                                          fit_peaks(sa[:, zero:], sb[:, zero:], points, rate, style not in UNLOCKED))
    magnitude, clock = (np.abs(sa[:, zero:]), np.abs(sb[:, zero:])), t[zero:]

    def limited(fade_from, fade_to):
        peaks = _segment_max((magnitude[0] * np.interp(clock, points, fade_from)
                              + magnitude[1] * np.interp(clock, points, fade_to)).max(axis=0), edges)
        trim = _peak_trim(peaks, step)
        inner = np.minimum(trim[:-1], trim[1:])
        fade_from, fade_to = fade_from.copy(), fade_to.copy()
        fade_from[1:-1] *= inner
        fade_to[1:-1] *= inner
        return fade_from, fade_to

    fitted = not (np.array_equal(fade_from, plain_from) and np.array_equal(fade_to, plain_to))
    fade_from, fade_to = limited(fade_from, fade_to)
    scored = other = None
    if fitted:
        plain_from, plain_to = limited(plain_from, plain_to)
        parts = {}
        costs, _ = _fit_score(blocks, _fit_faders(np.stack([fade_from, plain_from]), points, blocks['grid'], 1.0, 0.0),
                              _fit_faders(np.stack([fade_to, plain_to]), points, blocks['grid'], 0.0, 1.0), parts)
        pick = int(costs[1] < costs[0])
        other = (fade_from, fade_to)
        if pick:
            fade_from, fade_to = plain_from, plain_to
        else:
            other = (plain_from, plain_to)
        scored = costs[pick:pick + 1], {name: value[pick:pick + 1] for name, value in parts.items()}
    flat = [0.0] * points.size

    def curve(key):
        return flat if eq is None or eq[key] is None else _rounded(eq[key], 2)

    answer = {
        'type': TYPES[style],
        'start': timing['start'],
        'duration': timing['duration'],
        'middle': round(swap, 4),
        'step': timing['step'],
        'filters': {'high_hz': HIGH_HZ, 'mid_hz': MID_HZ, 'mid_q': MID_Q, 'bass_hz': BASS_HZ},
        'from': {
            'gain': timing['from']['gain'],
            'speed': timing['from']['speed'],
            'volume': _rounded(fade_from, 4),
            'high_db': curve('from_high_db'),
            'mid_db': curve('from_mid_db'),
            'bass_db': curve('from_bass_db'),
        },
        'to': {
            'gain': timing['to']['gain'],
            'start': timing['to']['start'],
            'speed': timing['to']['speed'],
            'volume': _rounded(fade_to, 4),
            'high_db': curve('to_high_db'),
            'mid_db': curve('to_mid_db'),
            'bass_db': curve('to_bass_db'),
            'highpass_hz': None if eq is None or eq['to_highpass_hz'] is None else _rounded(eq['to_highpass_hz'], 2),
            'continue_from': timing['to']['continue_from'],
        },
        'info': {
            'tempo_from': plan['tempo_from'],
            'tempo_to': plan['tempo_to'],
            'confidence': plan['confidence'],
            'loudness_from': round(songs[0]['loudness'], 2),
            'loudness_to': round(songs[1]['loudness'], 2),
        },
    }
    if 'voice' in plan:
        answer['info']['vocal_overlap'] = plan['voice']['overlap']
        answer['info']['end_margin_seconds'] = plan['voice']['end_margin']
        answer['info']['recovered_seconds'] = plan['voice'].get('recovered_seconds', 0.0)
        answer['info']['ending_recovered_seconds'] = plan['voice'].get('ending_recovered_seconds', 0.0)
    for key in ('beat_rejection', 'selection_reason'):
        if key in plan:
            answer['info'][key] = plan[key]
    if 'beat_source' in plan:
        answer['info']['beat_source'] = plan['beat_source']
    if other is not None:
        answer['info']['other_volume'] = {'from': _rounded(other[0], 4), 'to': _rounded(other[1], 4)}
    if assess:
        ap = sa * np.interp(t, points, fade_from)
        bp = sb * np.interp(t, points, fade_to)
        rendered = (ap + bp)[:, zero:]
        floor = 10 ** (SILENT_DB / 10)
        level = 10 * np.log10(np.maximum(floor, _block_energy(ap + bp, zero, points)))
        anchors = np.maximum(floor, [before * gain_a ** 2, after * gain_b ** 2])
        reference = np.interp(points, (0.0, seconds), 10 * np.log10(anchors))
        error = reference - level
        deepest = int(np.argmax(error))
        dip_db = round(float(max(0.0, error[deepest])), 3)
        if scored is None:
            parts = {}
            cost, _ = _fit_score(blocks, _fit_faders(fade_from[None, :], points, blocks['grid'], 1.0, 0.0),
                                 _fit_faders(fade_to[None, :], points, blocks['grid'], 0.0, 1.0), parts)
        else:
            cost, parts = scored
        answer['info']['mix_quality'] = {
            'level_error_db': round(float(np.mean(np.abs(error))), 3),
            'level_dip_db': dip_db,
            'artifact_cost': round(float(cost[0]), 3),
            'peak': round(float(np.max(np.abs(rendered), initial=0.0)), 4),
            'phrase_cuts': plan['phrase_cuts'],
            'vocal_overlap': round(plan['vocal_overlap'], 4),
        }
        if 'voice_cuts' in parts:
            answer['info']['mix_quality']['rendered_voice_cuts'] = int(parts['voice_cuts'][0])
        advice = {'deepest_dip_at_s': round(float(points[deepest]), 2) if dip_db > 0 else None,
                  'penalties': {name: round(float(value[0]), 2) for name, value in parts.items()}}
        if plan.get('vocal_overlap_windows') is not None:
            times = beat_times if beat_times is not None else (0.0, seconds)
            progress = np.linspace(0.0, 1.0, len(times))
            windows = [np.interp(span, progress, times) for span in plan['vocal_overlap_windows']]
            overlap, competing = _vocal_mix(windows, points, reference, ap, bp, zero)
            answer['info']['mix_quality']['competing_vocals_s'] = overlap
            longest = sorted(windows, key=lambda span: span[0] - span[1])[:4]
            advice['vocal_overlap_windows_s'] = [_rounded(span, 2) for span in sorted(longest, key=lambda span: span[0])]
            advice['competing_vocal_windows_s'] = competing
        answer['info']['advice'] = advice
    return answer


def crossfade_plan(path_out, out_seconds, path_in, in_seconds, seconds=None):
    ending, starting = mix._levels_pair(path_out, path_in)
    out_seconds = min(out_seconds, ending['seconds'])
    overlap = min(seconds or mix.PLAIN_FADE_SECONDS, out_seconds, starting['seconds'] - in_seconds)
    if overlap <= mix.BLOCK_SECONDS:
        raise ValueError('No room for a crossfade at the fade points.')
    mix_at = out_seconds - overlap
    return {
        'mix_at': round(mix_at, 4),
        'mix_seconds': round(overlap, 4),
        'in_at': round(in_seconds, 4),
        'resume_at': round(in_seconds + overlap, 4),
        'stretch': 1.0,
        'tempo_from': None,
        'tempo_to': None,
        'style': 'fade',
        'swap_at': round(mix_at + overlap / 2, 4),
        'beat_seconds': None,
        'fade_seconds': round(overlap, 4),
        'confidence': mix._confidence(ending, mix_at, starting, in_seconds, overlap, overlap, False),
    }

# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""What a player executes for a smart fade transition, one value per point.

tasks.smart_fade_mix plans where two songs mix; transition turns that plan
into the transition endpoint's answer, numbers only, every STEP_SECONDS of
the mix, for any frontend to schedule (fields: app_recording_search).

Main Features:
* song_level: BS.1770 loudness and sample peak in one streaming pass; the
  gain brings it to TARGET_LUFS, its peak to PEAK_CEILING at most. A thread
  decodes the next AHEAD_BLOCKS READ_BLOCK blocks, joined, while the last are
  filtered, a channel per row, summed one by one under PAIRWISE_CHANNELS
  (numpy's own order there): the same numbers with few GIL hand-backs.
* prepare_song: whole-song scans that overlap the cue and vocal analysis.
* time_maps: the second of each song at each point; speed is its slope,
  the playback rate a player sets (the pitch moves with the tempo like a
  DJ deck without key lock). A fade plays both as they are; a beat-matched
  mix glides the tempo beat by beat over the mean of the two parts.
* mix_shapes, a DJ's 3-band EQ mix of S-curves (ease): the next song's
  highs (HIGH_HZ) come in first, its mids (MID_HZ) next, the bass lines
  swap in one equal-power move over two beats (BASS_HZ), then the first
  song's mids and highs go out; the faders fade the ends over EDGE_BEATS.
  A rise sweeps a high-pass RISE_FROM_HZ to RISE_TO_HZ for the next bass
  (unlocked: held at BASS_HZ until the swap). A percussion mix swaps one
  kick (DRUM_BASS_CUT_DB) and one side's hats (DRUM_HIGH_CUT_DB) at a time. A
  crossfade keeps equal-power faders.
* unlocked_style skips kinds switched off (mix.enabled), measuring both
  parts' drum share at once; a filter rise needs tempos within
  RISE_RELATED_CENTS of a RISE_RATIOS relation.
* swap_point: the 4-beat bar (from the plan's downbeat_offset) nearest the
  middle where the next song's bass plays (SWAP_PRESENT) in SWAP_RANGE.
* transition simulates gain, speed, filters and faders at RATE.
  band_shifts follows each song's spectral balance (BAND_LIMIT_DB);
  fader_scale smooths K-weighted energy between the ANCHOR_SECONDS before
  and after the mix (SHAPE_LIMIT_DB). An unlocked crossfade never sinks
  CONTINUITY_FLOOR_DB under the louder song while its fader carries the
  mix; peak trimming lowers both faders, PEAK_CEILING at most.
* crossfade_plan: the crossfade at the two fade points without a beat mix,
  the planner's length or PLAIN_FADE_SECONDS.
* vocal_shapes: competing voices keep a sustained equal-power crossfade with
  a gradual mid exchange, the highs one side at a time (HIGH_HANDOVER), and a
  late taper of the old singer (not on the crossfade when the vocal handoff
  is switched off).
"""

import itertools
import math
from concurrent.futures import ThreadPoolExecutor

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
    from scipy.signal import lfilter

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
                states = [np.zeros((lanes.shape[0], 2)) for _ in filters]
            for n, (b, a) in enumerate(filters):
                lanes, states[n] = lfilter(b, a, lanes, axis=1, zi=states[n])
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


def unlocked_style(plan, part_a, part_b, energy_a, energy_b):
    if mix.enabled('eq_blend'):
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-drums') as pool:
            shares = list(pool.map(lambda part: mix.drum_share(part, 0.0, part.size / mix.RATE), (part_a, part_b)))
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
    gain = 10.0 ** (db / 40.0)
    angle = 2.0 * math.pi * hz / rate
    root = math.sqrt(2.0 * gain) * math.sin(angle)
    cos = side * math.cos(angle)
    b = [gain * ((gain + 1) - (gain - 1) * cos + root), 2 * side * gain * ((gain - 1) - (gain + 1) * cos), gain * ((gain + 1) - (gain - 1) * cos - root)]
    a = [(gain + 1) + (gain - 1) * cos + root, -2 * side * ((gain - 1) + (gain + 1) * cos), (gain + 1) + (gain - 1) * cos - root]
    return np.array(b) / a[0], np.array(a) / a[0]


def _low_shelf(rate, db):
    return _shelf(rate, BASS_HZ, db, 1.0)


def _high_shelf(rate, db):
    return _shelf(rate, HIGH_HZ, db, -1.0)


def _mid_peak(rate, db):
    gain = 10.0 ** (db / 40.0)
    angle = 2.0 * math.pi * MID_HZ / rate
    alpha = math.sin(angle) / (2.0 * MID_Q)
    a = [1 + alpha / gain, -2 * math.cos(angle), 1 - alpha / gain]
    return np.array([1 + alpha * gain, -2 * math.cos(angle), 1 - alpha * gain]) / a[0], np.array(a) / a[0]


def _high_pass(rate, hz):
    angle = 2.0 * math.pi * hz / rate
    alpha = math.sin(angle) / (2.0 * PASS_Q)
    cos = math.cos(angle)
    a = [1 + alpha, -2 * cos, 1 - alpha]
    return np.array([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]) / a[0], np.array(a) / a[0]


def _filtered(signal, t, filters):
    from scipy.signal import lfilter

    out = np.empty_like(signal)
    states = None
    for start in range(0, signal.shape[1], FILTER_BLOCK):
        stop = min(signal.shape[1], start + FILTER_BLOCK)
        chunk = signal[:, start:stop]
        coefficients = filters(float(t[start]))
        if states is None:
            states = [np.zeros((signal.shape[0], 2)) for _ in coefficients]
        for n, (b, a) in enumerate(coefficients):
            chunk, states[n] = lfilter(b, a, chunk, axis=1, zi=states[n])
        out[:, start:stop] = chunk
    return out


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
    from scipy.signal import butter, sosfilt

    return _block_power(sosfilt(butter(order, hz, btype='lowpass', fs=mix.RATE, output='sos'), signal, axis=1), zero, centers)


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
    for i in range(attenuation.size - 2, -1, -1):
        attenuation[i] = min(attenuation[i], attenuation[i + 1] + PEAK_ATTACK_DB_PER_SECOND * step)
    for i in range(1, attenuation.size):
        attenuation[i] = min(attenuation[i], attenuation[i - 1] + PEAK_RELEASE_DB_PER_SECOND * step)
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
    from scipy.signal import butter

    return [butter(2, BASS_HZ, btype='lowpass', fs=mix.RATE, output='sos'),
            butter(2, MID_BAND_HZ, btype='bandpass', fs=mix.RATE, output='sos'),
            butter(2, HIGH_HZ, btype='highpass', fs=mix.RATE, output='sos')]


def _band_powers(signal, zero, centers):
    from scipy.signal import sosfilt

    return [_block_power(sosfilt(sos, signal, axis=1), zero, centers) for sos in _band_filters()]


def _through(eq, sa, sb, t, points):
    rate = mix.RATE

    def value(key, at):
        return 0.0 if eq[key] is None else float(np.interp(at, points, eq[key]))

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
    if not windows:
        return 0.0, []
    # Estimate competition from the two rendered track levels during detected vocals.
    a, b = [10.0 * np.log10(np.maximum(1e-12, _block_energy(deck, zero, points)))
            for deck in (outgoing, incoming)]
    competing = (np.abs(a - b) <= 8.0) & (np.minimum(a, b) >= reference - 12.0)
    # Each measured level represents the interval half way to its neighbours.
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


def transition(path_out, path_in, plan, prepared=None, assess=False):
    rate = mix.RATE
    style = plan['style']
    sources, songs = zip(*(prepared if prepared is not None else [prepare_song(path_out), prepare_song(path_in)]))
    gain_a, gain_b = songs[0]['gain'], songs[1]['gain']
    seconds, swap, lead, follow, beat_times = time_maps(plan)
    count = max(1, int(round(seconds / mix.STEP_SECONDS)))
    step = seconds / count
    points = np.arange(count + 1) * step
    zero = int(round(WARM_SECONDS * rate))
    t = np.arange(-zero, int(round(seconds * rate))) / rate
    a_begin, a_audio = _window(sources[0], plan['mix_at'] - ANCHOR_SECONDS - WARM_SECONDS,
                               ANCHOR_SECONDS + WARM_SECONDS + float(lead(seconds)) - plan['mix_at'] + 0.5)
    b_from = float(follow(-WARM_SECONDS))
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
        shifts = band_shifts(bands, _band_powers(sa, zero, points), _band_powers(sb, zero, points), step)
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
    fade_from, fade_to = fall * scale, rise * scale
    edges = np.round(points[:-1] * rate).astype(np.int64)
    out_peak = np.abs(sa[:, zero:] * np.interp(t[zero:], points, fade_from))
    in_peak = np.abs(sb[:, zero:] * np.interp(t[zero:], points, fade_to))
    peaks = _segment_max((out_peak + in_peak).max(axis=0), edges)
    trim = _peak_trim(peaks, step)
    inner = np.minimum(trim[:-1], trim[1:])
    fade_from[1:-1] *= inner
    fade_to[1:-1] *= inner
    flat = [0.0] * points.size

    def curve(key):
        return flat if eq is None or eq[key] is None else _rounded(eq[key], 2)

    answer = {
        'type': TYPES[style],
        'start': round(plan['mix_at'], 4),
        'duration': round(seconds, 4),
        'middle': round(swap, 4),
        'step': round(step, 6),
        'filters': {'high_hz': HIGH_HZ, 'mid_hz': MID_HZ, 'mid_q': MID_Q, 'bass_hz': BASS_HZ},
        'from': {
            'gain': round(gain_a, 4),
            'speed': _rounded(np.gradient(lead(points), step), 5),
            'volume': _rounded(fade_from, 4),
            'high_db': curve('from_high_db'),
            'mid_db': curve('from_mid_db'),
            'bass_db': curve('from_bass_db'),
        },
        'to': {
            'gain': round(gain_b, 4),
            'start': round(float(follow(0.0)), 4),
            'speed': _rounded(np.gradient(follow(points), step), 5),
            'volume': _rounded(fade_to, 4),
            'high_db': curve('to_high_db'),
            'mid_db': curve('to_mid_db'),
            'bass_db': curve('to_bass_db'),
            'highpass_hz': None if eq is None or eq['to_highpass_hz'] is None else _rounded(eq['to_highpass_hz'], 2),
            'continue_from': round(float(follow(seconds)), 4),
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
        answer['info']['mix_quality'] = {
            'level_error_db': round(float(np.mean(np.abs(error))), 3),
            'level_dip_db': dip_db,
            'peak': round(float(np.max(np.abs(rendered), initial=0.0)), 4),
            'phrase_cuts': plan['phrase_cuts'],
            'vocal_overlap': round(plan['vocal_overlap'], 4),
        }
        advice = {'deepest_dip_at_s': round(float(points[deepest]), 2) if dip_db > 0 else None}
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

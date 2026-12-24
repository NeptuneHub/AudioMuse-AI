# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Hear a finished smart fade answer the way the page plays it, and measure it.

The planner renders several candidate answers; this module plays each one as
static/song_player.js does and measures what a listener hears, so the planner
keeps the one that sounds best (judged()). test/live/transition_quality uses
the same measures to grade the API's answers.

Main Features:
* render: the ending deck from start along its speed list, the next one from
  to.start, each through the page's chain (low shelf or the high-pass, mid
  peak, high shelf, fader, song gain) with RBJ biquads (Web Audio shelf slope)
  updated every BLOCK samples, PRE_SECONDS of the ending song before and
  POST_SECONDS of the next one after; each deck also plays dry (speed and gain
  only) to tell what it contains
* measures, lower is better: hole_db and surge_db (3 s loudness under or over
  the line between the levels around the mix), abrupt_db (a 0.5 s loudness
  jump neither song has), quiet_db (the mix far under the songs' own
  loudness), dead_air_s, idle_fade_s (a fader open on a silent song),
  vocal_clash_s and vocal_cuts (Silero voice on the dry decks, prominence from
  the played ones), bass_clash_s (two bass lines), beat_clash_s (two rhythms
  whose onsets do not line up, on or off the beat), key_clash_s (opposed
  chroma), clip_db and pitch_cents
* badness: the measures weighted into one number for paired comparisons
* Hearing: one request's judge; the planner hands it each render as soon as
  it is done (with the other fader pair the render did not keep, info
  other_volume), so THREADS threads hear the candidates while the rest
  render, and waits for them when the request ends. Each song is decoded in
  pieces on a PIECE_GRID seconds grid (both songs at once), shared by the
  answers inside one;
  answers of one window share the dry decks, their Silero voice and dry
  measures and the EQ chain (each computed once, by the first thread to
  ask; prepare starts pieces, voice, onsets and chroma on AHEAD_THREADS
  from a render's timing); numbers equal judging each alone.
  Without the Silero model it hears no voice measures
* best: the lowest badness of every answer and fader pair wins, a tie the
  earlier answer; one it cannot hear is left out (none heard keeps the
  first); judged gives every answer's badness and measures
* contract_problems: lists of one length, open faders and flat filters at the
  edges, continue_from where the speed list lands
"""

import logging
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
from scipy.signal import lfilter, resample_poly, sosfilt

from . import smart_fade_mix as mix

logger = logging.getLogger(__name__)
THREADS = 3
AHEAD_THREADS = 2
RATE = 22050
VAD_RATE = 16000
BLOCK = 256
PRE_SECONDS = 6.0
POST_SECONDS = 6.0
PIECE_GRID = 10.0
HOP = 0.1
MOMENTARY = 0.4
SHORT_TERM = 3.0
JUMP_SECONDS = 0.5
PROMINENT_DB = 10.0
AUDIBLE_DB = 20.0
DEAD_AIR_DB = 25.0
QUIET_SLACK_DB = 6.0
IDLE_FADER = 0.3
IDLE_DB = 25.0
VOICE_ON = 0.5
VOICE_MEDIAN = 5
VOICE_CONTINUES = 0.5
VOICE_SHARE = 0.8
BASS_BAND = (30.0, 150.0)
VOCAL_BAND = (250.0, 4000.0)
BASS_CLASH_DB = 6.0
BASS_PRESENT_DB = 25.0
ONSET_HOP = 220
WINDOW_SECONDS = 4.0
WINDOW_STEP = 0.5
RHYTHM_LAGS = (0.25, 1.2)
RHYTHM_MIN = 0.3
RHYTHM_STD = 0.3
LAG_SECONDS = 0.35
ALIGN_FRAMES = 3
ALIGN_SHARE = 0.75
ALIGN_FLOOR = 0.15
FLOOR_DB = -70.0
CHROMA_HOP = 1102
TONAL_PEAK = 0.5
EDGE_DB = 0.5
EDGE_FADER = 0.98
VOLUME_MAX = 2.0
POSITION_SLACK = 0.05
HIGHPASS_Q_DB = -10.0 * math.log10(2.0)
SILENCE = 1e-12
_memo_lock = threading.Lock()
WEIGHTS = {
    'hole_db': 1.0, 'surge_db': 1.0, 'abrupt_db': 1.0, 'quiet_db': 1.0, 'dead_air_s': 3.0,
    'idle_fade_s': 0.5, 'vocal_clash_s': 1.0, 'vocal_cuts': 3.0, 'bass_clash_s': 0.3,
    'beat_clash_s': 0.5, 'key_clash_s': 0.3, 'clip_db': 2.0, 'pitch_cents': 0.02,
}
MEASURES = tuple(WEIGHTS)
CURVES = ('speed', 'volume', 'high_db', 'mid_db', 'bass_db')


def travelled(speed, step):
    speed = np.asarray(speed, dtype=np.float64)
    return float(np.sum(speed[1:] + speed[:-1]) / 2.0 * step)


def contract_problems(answer):
    missing = [key for key in ('type', 'start', 'duration', 'middle', 'step', 'filters', 'from', 'to', 'info')
               if key not in answer]
    if missing:
        return [f'missing {", ".join(missing)}']
    sides = (answer['from'], answer['to'])
    lists = [side[name] for side in sides for name in CURVES]
    if answer['to'].get('highpass_hz') is not None:
        lists.append(answer['to']['highpass_hz'])
    lengths = sorted({len(values) for values in lists})
    if len(lengths) != 1 or lengths[0] < 2:
        return [f'curve lengths {lengths}']
    problems = []
    step, duration = answer['step'], answer['duration']
    if abs(step * (lengths[0] - 1) - duration) > step + 1e-3:
        problems.append(f'{lengths[0]} points of {step} s do not span {duration} s')
    if not all(math.isfinite(value) for values in lists for value in values):
        problems.append('a curve value is not finite')
    if answer['from']['volume'][0] < EDGE_FADER or answer['to']['volume'][-1] < EDGE_FADER:
        problems.append('a fader is not open where its song plays alone')
    edges = [answer['from'][name][0] for name in CURVES[2:]] + [answer['to'][name][-1] for name in CURVES[2:]]
    if max(abs(value) for value in edges) > EDGE_DB:
        problems.append('the filters are not flat where a song plays alone')
    if any(value < -1e-6 or value > VOLUME_MAX for side in sides for value in side['volume']):
        problems.append(f'a fader leaves 0..{VOLUME_MAX}')
    if min(answer['from']['speed'] + answer['to']['speed']) <= 0:
        problems.append('a speed is not positive')
    if not (answer['from']['gain'] > 0 and answer['to']['gain'] > 0):
        problems.append('a gain is not positive')
    landed = answer['to']['start'] + travelled(answer['to']['speed'], step)
    if abs(landed - answer['to']['continue_from']) > POSITION_SLACK:
        problems.append(f'continue_from {answer["to"]["continue_from"]} but the speed list lands at {landed:.3f}')
    return problems


def to_rate(samples, rate):
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(int(rate), RATE)
        audio = resample_poly(audio, RATE // divisor, int(rate) // divisor)
    return audio.astype(np.float32)


def _amplitudes(gain_db):
    return np.array([10.0 ** (value / 40.0) for value in gain_db], dtype=np.float64)


def _shelf(kind, freq, gain_db):
    amp = _amplitudes(gain_db)
    w0 = 2.0 * math.pi * freq / RATE
    cos, alpha = math.cos(w0), math.sin(w0) / 2.0 * math.sqrt(2.0)
    root = 2.0 * np.sqrt(amp) * alpha
    sign = 1.0 if kind == 'high' else -1.0
    b = [amp * ((amp + 1) + sign * (amp - 1) * cos + root), -2.0 * sign * amp * ((amp - 1) + sign * (amp + 1) * cos),
         amp * ((amp + 1) + sign * (amp - 1) * cos - root)]
    a = [(amp + 1) - sign * (amp - 1) * cos + root, 2.0 * sign * ((amp - 1) - sign * (amp + 1) * cos),
         (amp + 1) - sign * (amp - 1) * cos - root]
    return b, a


def _peaking(freq, q, gain_db):
    amp = _amplitudes(gain_db)
    w0 = 2.0 * math.pi * freq / RATE
    cos, alpha = math.cos(w0), math.sin(w0) / (2.0 * q)
    return [1 + alpha * amp, -2 * cos, 1 - alpha * amp], [1 + alpha / amp, -2 * cos, 1 - alpha / amp]


def _highpass(freq):
    w0 = [2.0 * math.pi * min(max(value, 1.0), 0.45 * RATE) / RATE for value in freq]
    cos = np.array([math.cos(value) for value in w0])
    alpha = np.array([math.sin(value) for value in w0]) / (2.0 * 10.0 ** (HIGHPASS_Q_DB / 20.0))
    return [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2], [1 + alpha, -2 * cos, 1 - alpha]


def _normalized_rows(numerator, denominator, count):
    return np.stack([np.broadcast_to(np.asarray(value / denominator[0], dtype=np.float64), (count,)) for value in numerator],
                    axis=-1)


def _curve(values, duration, times):
    values = np.asarray(values, dtype=np.float64)
    return np.interp(times, np.linspace(0.0, duration, values.size), values)


def _chain(signal, side, filters, duration):
    from numba import config as jit_config

    from .smart_fade_dsp import biquad_cascade

    flat = all(not any(side[name]) for name in CURVES[2:]) and side.get('highpass_hz') is None
    if flat:
        return signal
    centers = (np.arange(0, signal.size, BLOCK) + BLOCK / 2.0) / RATE
    bass = _curve(side['bass_db'], duration, centers)
    mid = _curve(side['mid_db'], duration, centers)
    high = _curve(side['high_db'], duration, centers)
    corner = None if side.get('highpass_hz') is None else _curve(side['highpass_hz'], duration, centers)
    tone = _highpass(corner) if corner is not None else _shelf('low', filters['bass_hz'], bass)
    stages = (tone, _peaking(filters['mid_hz'], filters['mid_q'], mid), _shelf('high', filters['high_hz'], high))
    b = np.stack([_normalized_rows(numerator, denominator, centers.size) for numerator, denominator in stages])
    a = np.stack([_normalized_rows(denominator, denominator, centers.size) for _, denominator in stages])
    if not jit_config.DISABLE_JIT:
        return biquad_cascade(np.ascontiguousarray(signal, dtype=np.float64), b, a, BLOCK)
    states = [np.zeros(2) for _ in range(3)]
    out = np.empty_like(signal)
    for block, at in enumerate(range(0, signal.size, BLOCK)):
        part = signal[at:at + BLOCK]
        for n in range(3):
            part, states[n] = lfilter(b[n, block], a[n, block], part, zi=states[n])
        out[at:at + BLOCK] = part
    return out


def _warped_seconds(speed, duration, count):
    values = _curve(speed, duration, np.arange(count) / RATE)
    return np.concatenate([[0.0], np.cumsum((values[1:] + values[:-1]) / 2.0)]) / RATE


def _sample(piece, seconds):
    audio, begin = piece
    return np.interp((seconds - begin) * RATE, np.arange(audio.size), audio, left=0.0, right=0.0)


def _dry_key(answer, piece_from, piece_to):
    side_from, side_to = answer['from'], answer['to']
    return (id(piece_from[0]), piece_from[1], id(piece_to[0]), piece_to[1], answer['start'], answer['duration'],
            answer['step'], tuple(side_from['speed']), side_from['gain'], side_to['start'], tuple(side_to['speed']),
            side_to['continue_from'], side_to['gain'])


def _kept(memo, key, compute):
    if memo is None:
        return compute()
    with _memo_lock:
        held = memo.get(key)
        owner = held is None
        if owner:
            held = memo[key] = Future()
    if owner:
        try:
            held.set_result(compute())
        except BaseException as exc:
            held.set_exception(exc)
            raise
    return held.result()


def _dry(answer, piece_from, piece_to):
    duration, start, side_from, side_to = answer['duration'], answer['start'], answer['from'], answer['to']
    pre, inside, post = int(round(PRE_SECONDS * RATE)), int(round(duration * RATE)), int(round(POST_SECONDS * RATE))
    before, after = np.arange(-pre, 0) / RATE, np.arange(1, post + 1) / RATE
    warp_from = _warped_seconds(side_from['speed'], duration, inside)
    warp_to = _warped_seconds(side_to['speed'], duration, inside)
    ending = start + travelled(side_from['speed'], answer['step'])
    position_from = np.concatenate([start + before, start + warp_from, ending + after])
    position_to = np.concatenate([side_to['start'] + before, side_to['start'] + warp_to, side_to['continue_from'] + after])
    dry_from = _sample(piece_from, position_from) * side_from['gain']
    dry_to = _sample(piece_to, np.where(position_to < 0.0, -1e9, position_to)) * side_to['gain']
    return (dry_from, dry_to), (position_from, position_to)


def _eq_key(side, filters):
    highpass = side.get('highpass_hz')
    return (tuple(side['bass_db']), tuple(side['mid_db']), tuple(side['high_db']),
            None if highpass is None else tuple(highpass), tuple(sorted(filters.items())))


def render(answer, piece_from, piece_to, memo=None):
    duration, side_from, side_to = answer['duration'], answer['from'], answer['to']
    pre, inside = int(round(PRE_SECONDS * RATE)), int(round(duration * RATE))
    key = _dry_key(answer, piece_from, piece_to)
    (dry_from, dry_to), positions = _kept(memo, ('dry', key), lambda: _dry(answer, piece_from, piece_to))
    mixing = slice(pre, pre + inside)
    clock = np.arange(inside) / RATE
    chained = [_kept(memo, ('chain', key, n, _eq_key(side, answer['filters'])),
                     lambda deck=deck, side=side: _chain(deck[mixing], side, answer['filters'], duration))
               for n, (deck, side) in enumerate(((dry_from, side_from), (dry_to, side_to)))]
    wet_from = dry_from.copy()
    wet_from[mixing] = chained[0] * _curve(side_from['volume'], duration, clock)
    wet_from[pre + inside:] = 0.0
    wet_to = dry_to.copy()
    wet_to[:pre] = 0.0
    wet_to[mixing] = chained[1] * _curve(side_to['volume'], duration, clock)
    return {'pre': PRE_SECONDS, 'duration': duration, 'dry': (dry_from, dry_to), 'wet': (wet_from, wet_to),
            'mix': wet_from + wet_to, 'speeds': (side_from['speed'], side_to['speed']),
            'volumes': (side_from['volume'], side_to['volume']),
            'positions': positions,
            'songs': tuple(_song_level(answer['info'].get(key), side['gain'])
                           for key, side in (('loudness_from', side_from), ('loudness_to', side_to))),
            'memo': memo, 'dry_key': key}


def _song_level(loudness, gain):
    if loudness is None or not math.isfinite(loudness) or loudness < -70.0:
        return -14.0
    return loudness + 20.0 * math.log10(gain)


def _k_weighted(signal):
    from .smart_fade_dsp import k_weighted

    k = math.tan(math.pi * 1681.9744509555319 / RATE)
    q, vh = 0.7071752369554193, 10.0 ** (3.99984385397 / 20.0)
    vb, norm = vh ** 0.499666774155, 1.0 + k / q + k * k
    shelf = ([(vh + vb * k / q + k * k) / norm, 2.0 * (k * k - vh) / norm, (vh - vb * k / q + k * k) / norm],
             [1.0, 2.0 * (k * k - 1.0) / norm, (1.0 - k / q + k * k) / norm])
    k = math.tan(math.pi * 38.13547087613982 / RATE)
    q = 0.5003270373253953
    norm = 1.0 + k / q + k * k
    high = ([1.0, -2.0, 1.0], [1.0, 2.0 * (k * k - 1.0) / norm, (1.0 - k / q + k * k) / norm])
    return k_weighted(signal, (shelf, high))


def _levels(signal, window, grid, pre, weighted=True):
    return _level_pair(signal, (window,), grid, pre, weighted)[0]


def _level_pair(signal, windows, grid, pre, weighted=True):
    data = _k_weighted(signal) if weighted else signal
    power = np.concatenate([[0.0], np.cumsum(np.square(data, dtype=np.float64))])
    centers = np.round((grid + pre) * RATE).astype(np.int64)
    found = []
    for window in windows:
        half = int(round(window / 2.0 * RATE))
        low, high = np.clip(centers - half, 0, data.size), np.clip(centers + half, 0, data.size)
        mean = (power[high] - power[low]) / np.maximum(1, high - low)
        found.append((-0.691 if weighted else 0.0) + 10.0 * np.log10(mean + SILENCE))
    return found


def _band(signal, band):
    from .smart_fade_dsp import butter_sections

    return sosfilt(butter_sections(2, band, 'bandpass', RATE), signal)


def voice_probability(signal, session):
    return voice_probabilities([signal], session)[0]


def voice_probabilities(signals, session):
    audios = []
    for signal in signals:
        audio = resample_poly(np.asarray(signal, dtype=np.float64), 320, 441).astype(np.float32)
        peak = float(np.max(np.abs(audio), initial=0.0))
        if peak > 1.0:
            audio /= peak
        audios.append(audio)
    frames = [max(0, (audio.size - 512) // 512 + 1) for audio in audios]
    count = max(frames, default=0)
    if not count:
        return [np.zeros(0) for _ in audios]
    padded = np.zeros((len(audios), 64 + count * 512), dtype=np.float32)
    for row, audio in enumerate(audios):
        padded[row, 64:64 + frames[row] * 512] = audio[:frames[row] * 512]
    windows = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(padded, 576, axis=1)[:, ::512].transpose(1, 0, 2))
    feed = {'state': np.zeros((2, len(audios), 128), dtype=np.float32), 'sr': np.array(VAD_RATE, dtype=np.int64)}
    outputs = []
    for window in windows:
        feed['input'] = window
        output, feed['state'] = session.run(None, feed)[:2]
        outputs.append(np.asarray(output).reshape(len(audios), -1)[:, 0])
    found = np.stack(outputs, axis=1).astype(np.float64)
    return [found[row, :frames[row]] for row in range(len(audios))]


def _voiced(probability, grid, pre):
    from scipy.ndimage import median_filter

    if not probability.size:
        return np.zeros(grid.size, dtype=bool)
    smooth = median_filter(probability, size=VOICE_MEDIAN, mode='nearest')
    frames = np.clip(((grid + pre) * VAD_RATE / 512).astype(np.int64), 0, smooth.size - 1)
    return smooth[frames] >= VOICE_ON


def _onsets(signal):
    import librosa

    return librosa.onset.onset_strength(y=np.asarray(signal, dtype=np.float32), sr=RATE, hop_length=ONSET_HOP)


def _normalized(values):
    values = values - values.mean()
    scale = np.sqrt(np.dot(values, values))
    return values / scale if scale > 0 else values


def _rhythmic(envelope, rate):
    values = _normalized(envelope)
    if not values.any() or float(envelope.std()) < RHYTHM_STD:
        return False
    full = np.correlate(values, values, mode='full')[values.size - 1:]
    low, high = int(RHYTHM_LAGS[0] * rate), min(full.size, int(RHYTHM_LAGS[1] * rate) + 1)
    return high > low and float(full[low:high].max()) >= RHYTHM_MIN


def _aligned(first, second, rate):
    a, b = _normalized(first), _normalized(second)
    lags = int(LAG_SECONDS * rate)
    if not a.any() or not b.any() or a.size <= 2 * lags:
        return True
    scores = np.array([np.dot(a[max(0, lag):a.size + min(0, lag)], b[max(0, -lag):b.size - max(0, lag)])
                       for lag in range(-lags, lags + 1)])
    zero = float(scores[lags - ALIGN_FRAMES:lags + ALIGN_FRAMES + 1].max())
    return zero >= ALIGN_FLOOR and zero >= ALIGN_SHARE * float(scores.max())


def _chroma(signal):
    import librosa

    return librosa.feature.chroma_stft(y=np.asarray(signal, dtype=np.float32), sr=RATE, hop_length=CHROMA_HOP,
                                       n_fft=4096, tuning=0.0)


def _windows(duration):
    return np.arange(0.0, max(duration - WINDOW_SECONDS, 0.0) + 1e-9, WINDOW_STEP) + min(WINDOW_SECONDS, duration) / 2.0


def _dry_part(played, name, compute):
    return _kept(played.get('memo'), (name, played.get('dry_key')), compute)


def _beat_clash(played, prominent_at, pre):
    rate = RATE / ONSET_HOP
    clash, envelopes = 0.0, None
    for center in _windows(played['duration']):
        if not prominent_at(center):
            continue
        if envelopes is None:
            envelopes = _dry_part(played, 'onsets', lambda: [_onsets(deck) for deck in played['dry']])
        frames = slice(int((center - WINDOW_SECONDS / 2 + pre) * rate), int((center + WINDOW_SECONDS / 2 + pre) * rate))
        parts = [envelope[frames] for envelope in envelopes]
        if all(_rhythmic(part, rate) for part in parts) and not _aligned(parts[0], parts[1], rate):
            clash += WINDOW_STEP
    return clash


def _key_clash(played, prominent_at, pre):
    rate = RATE / CHROMA_HOP
    clash, chromas = 0.0, None
    for center in _windows(played['duration']):
        if not prominent_at(center):
            continue
        if chromas is None:
            chromas = _dry_part(played, 'chroma', lambda: [_chroma(deck) for deck in played['dry']])
        frames = slice(int((center - WINDOW_SECONDS / 2 + pre) * rate), int((center + WINDOW_SECONDS / 2 + pre) * rate))
        profiles = [chroma[:, frames].mean(axis=1) for chroma in chromas]
        if not all(profile.size and profile.mean() > 0 for profile in profiles):
            continue
        tonal = all((profile.max() - profile.mean()) / profile.mean() >= TONAL_PEAK for profile in profiles)
        if tonal and float(np.corrcoef(*profiles)[0, 1]) < 0.0:
            clash += WINDOW_STEP
    return clash


def _abrupt(moment, dry_moment, audible, inside):
    shift = int(round(JUMP_SECONDS / HOP))

    def jumps(levels):
        levels = np.maximum(levels, FLOOR_DB)
        return np.abs(levels[shift:] - levels[:-shift])

    natural = np.zeros(moment.size - shift)
    for level, heard in zip(dry_moment, audible):
        natural = np.maximum(natural, np.where(heard[shift:] | heard[:-shift], jumps(level), 0.0))
    excess = (jumps(moment) - natural)[inside[shift:] | inside[:-shift]]
    return max(0.0, float(excess.max(initial=0.0)))


def _vocal_cut_indices(voices, audible, inside):
    shift = int(round(VOICE_CONTINUES / HOP))
    cuts = [None, None]
    ending = np.flatnonzero(inside & audible[0])
    if ending.size:
        last = int(ending[-1])
        if voices[0][last] and voices[0][last:last + shift + 1].mean() >= VOICE_SHARE:
            cuts[0] = last
    entry = np.flatnonzero(inside & audible[1])
    if entry.size:
        first = int(entry[0])
        if voices[1][first] and voices[1][max(0, first - shift):first + 1].mean() >= VOICE_SHARE:
            cuts[1] = first
    return cuts


def measure(played, vad_session=None, *, diagnostics=None):
    pre, duration = played['pre'], played['duration']
    grid = np.round(np.arange(-pre + HOP, duration + POST_SECONDS - HOP / 2, HOP), 6)
    inside = (grid >= 0.0) & (grid <= duration)
    around = (grid >= -1.0) & (grid <= duration + 1.0)
    mix, dry, wet = played['mix'], played['dry'], played['wet']
    short, moment = _level_pair(mix, (SHORT_TERM, MOMENTARY), grid, pre)
    dry_short, dry_moment = _dry_part(played, 'levels', lambda: list(zip(*[
        _level_pair(deck, (SHORT_TERM, MOMENTARY), grid, pre) for deck in dry])))
    wet_moment = [_levels(deck, MOMENTARY, grid, pre) for deck in wet]
    before = float(np.interp(-SHORT_TERM / 2.0, grid, short))
    after = float(np.interp(duration + SHORT_TERM / 2.0, grid, short))
    share = np.clip(grid / max(duration, 1e-6), 0.0, 1.0)
    expected = before + (after - before) * share
    songs = played['songs']
    song_line = songs[0] + (songs[1] - songs[0]) * share
    alone = np.maximum(np.maximum(dry_short[0], dry_short[1]), expected)
    clock = np.clip(grid, 0.0, duration)
    faders = [_curve(volume, duration, clock) for volume in played['volumes']]
    idle = sum(float(np.count_nonzero(inside & (fader >= IDLE_FADER) & (level < song - IDLE_DB))) * HOP
               for fader, level, song in zip(faders, dry_moment, songs))
    audible = [(level >= moment - AUDIBLE_DB) & (level > FLOOR_DB) for level in wet_moment]
    both = audible[0] & audible[1]
    prominent = both & (np.abs(wet_moment[0] - wet_moment[1]) <= PROMINENT_DB)
    vocal = [_levels(_band(deck, VOCAL_BAND), MOMENTARY, grid, pre, weighted=False) for deck in wet]
    bass = [_levels(_band(deck, BASS_BAND), MOMENTARY, grid, pre, weighted=False) for deck in wet]
    bass_mix = _levels(_band(mix, BASS_BAND), MOMENTARY, grid, pre, weighted=False)
    bass_clash = float(np.count_nonzero(inside & both & (np.abs(bass[0] - bass[1]) <= BASS_CLASH_DB)
                                        & (np.minimum(bass[0], bass[1]) >= bass_mix - BASS_CLASH_DB)
                                        & (bass_mix >= moment - BASS_PRESENT_DB))) * HOP

    def prominent_at(center):
        window = inside & (np.abs(grid - center) <= WINDOW_SECONDS / 2.0)
        return bool(window.any() and prominent[window].mean() >= 0.5)

    beat_clash = _beat_clash(played, prominent_at, pre)
    key_clash = _key_clash(played, prominent_at, pre)
    if vad_session is not None:
        voices = [_voiced(probability, grid, pre) for probability in _dry_part(
            played, ('probability', id(vad_session)), lambda: voice_probabilities(dry, vad_session))]
        vocal_clash = float(np.count_nonzero(inside & both & voices[0] & voices[1]
                                             & (np.abs(vocal[0] - vocal[1]) <= PROMINENT_DB))) * HOP
        indices = _vocal_cut_indices(voices, audible, inside)
        cuts = sum(index is not None for index in indices)
        if diagnostics is not None:
            diagnostics['vocal_cuts'] = {
                deck: {'playback_seconds': round(float(grid[index]), 3),
                       'source_seconds': round(float(positions[min(len(positions) - 1, round((grid[index] + pre) * RATE))]), 3)}
                for deck, positions, index in zip(('from', 'to'), played['positions'], indices) if index is not None
            }
    else:
        vocal_clash, cuts = 0.0, 0
    peak = float(np.max(np.abs(mix), initial=0.0))
    cents = max(abs(1200.0 * math.log2(speed)) for speeds in played['speeds'] for speed in speeds)
    return {
        'hole_db': round(max(0.0, float((expected - short)[inside].max(initial=0.0))), 3),
        'surge_db': round(max(0.0, float((short - alone)[inside].max(initial=0.0))), 3),
        'abrupt_db': round(_abrupt(moment, dry_moment, audible, inside), 3),
        'quiet_db': round(float(np.maximum(0.0, song_line - short - QUIET_SLACK_DB)[inside].mean()), 3),
        'dead_air_s': round(float(np.count_nonzero(around & (moment < min(songs) - DEAD_AIR_DB))) * HOP, 3),
        'idle_fade_s': round(idle, 3),
        'vocal_clash_s': round(vocal_clash, 3),
        'vocal_cuts': cuts,
        'bass_clash_s': round(bass_clash, 3),
        'beat_clash_s': round(beat_clash, 3),
        'key_clash_s': round(key_clash, 3),
        'clip_db': round(max(0.0, 20.0 * math.log10(max(peak, SILENCE))), 3),
        'pitch_cents': round(cents, 2),
    }


def badness(measures):
    return round(sum(WEIGHTS[name] * measures[name] for name in MEASURES), 4)


def _piece_of(path, cue, end):
    at = max(0.0, math.floor((cue - PRE_SECONDS - 1.0) / PIECE_GRID) * PIECE_GRID)
    return path, at, math.ceil((end + POST_SECONDS + 1.0) / PIECE_GRID) * PIECE_GRID - at


def _decoded(path, at, seconds):
    return np.asarray(mix._load(path, RATE, start=at, seconds=seconds), dtype=np.float32), at


def _pieces_of(paths, answer):
    starts = (answer['start'], answer['to']['start'])
    ends = (starts[0] + travelled(answer['from']['speed'], answer['step']), answer['to']['continue_from'])
    return tuple(_piece_of(path, cue, end) for path, cue, end in zip(paths, starts, ends))


def _opened_vad():
    from . import smart_fade_voice as voice
    try:
        return voice._vad_session()
    except Exception:
        logger.warning('Smart fade judge could not open the Silero voice model, hearing the candidates without voice',
                       exc_info=True)
        return None


def _prepared(paths, timing, vad_session, memo):
    pieces = [_kept(memo, ('piece', spec), lambda spec=spec: _decoded(*spec)) for spec in _pieces_of(paths, timing)]
    key = _dry_key(timing, *pieces)
    dry = _kept(memo, ('dry', key), lambda: _dry(timing, *pieces))
    session = _kept(memo, 'vad', _opened_vad) if vad_session is None else vad_session
    if session is not None:
        _kept(memo, (('probability', id(session)), key), lambda: voice_probabilities(list(dry[0]), session))
    _kept(memo, ('onsets', key), lambda: [_onsets(deck) for deck in dry[0]])
    _kept(memo, ('chroma', key), lambda: [_chroma(deck) for deck in dry[0]])


def _heard(paths, answer, vad_session, memo):
    specs = _pieces_of(paths, answer)
    side = ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-hear')
    try:
        later = side.submit(_kept, memo, ('piece', specs[1]), lambda: _decoded(*specs[1]))
        pieces = [_kept(memo, ('piece', specs[0]), lambda: _decoded(*specs[0])), later.result()]
        key = _dry_key(answer, *pieces)
        dry = _kept(memo, ('dry', key), lambda: _dry(answer, *pieces))
        session = _kept(memo, 'vad', _opened_vad) if vad_session is None else vad_session
        if session is not None:
            side.submit(_kept, memo, (('probability', id(session)), key), lambda: voice_probabilities(list(dry[0]), session))
        side.submit(_kept, memo, ('onsets', key), lambda: [_onsets(deck) for deck in dry[0]])
        side.submit(_kept, memo, ('chroma', key), lambda: [_chroma(deck) for deck in dry[0]])
        measures = measure(render(answer, *pieces, memo=memo), session)
    finally:
        side.shutdown(wait=False)
    return badness(measures), measures


def _with_volume(answer, volume):
    return dict(answer, info=dict(answer['info']), **{'from': dict(answer['from'], volume=volume['from']),
                                                      'to': dict(answer['to'], volume=volume['to'])})


def _fader_variant(answer):
    other = answer['info'].get('other_volume')
    if other is None:
        return None
    variant = _with_volume(answer, other)
    variant['info'].pop('other_volume', None)
    return None if contract_problems(variant) else variant


class Hearing:
    def __init__(self, paths, vad_session=None, memo=None):
        self.paths, self.session = paths, vad_session
        self.memo = {} if memo is None else memo
        self.found, self.lock = {}, threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=THREADS, thread_name_prefix='smart-fade-judge')
        self.ahead = ThreadPoolExecutor(max_workers=AHEAD_THREADS, thread_name_prefix='smart-fade-ahead')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.ahead.shutdown(wait=False, cancel_futures=True)
        self.pool.shutdown(wait=True, cancel_futures=True)

    def prepare(self, timing):
        self.ahead.submit(_prepared, self.paths, timing, self.session, self.memo)

    def _entry(self, key, answer, origin):
        if key not in self.found:
            self.found[key] = (answer, origin, self.pool.submit(_heard, self.paths, answer, self.session, self.memo))
        return self.found[key][2]

    def hear(self, answer):
        with self.lock:
            if id(answer) in self.found:
                return
            self._entry(id(answer), answer, None)
            variant = _fader_variant(answer)
            if variant is not None:
                self._entry(('fader', id(answer)), variant, answer)

    def heard(self, answer, origin=None):
        with self.lock:
            return self._entry(id(answer) if origin is None else ('fader', id(origin)), answer, origin)

    def best(self, answers):
        return best(self.paths, answers, hearing=self)


def judged(paths, answers, vad_session=None, memo=None):
    with Hearing(paths, vad_session, memo) as hearing:
        futures = [hearing.heard(answer) for answer in answers]
        return [future.result() for future in futures]


def best(paths, answers, vad_session=None, hearing=None):
    variants = [_fader_variant(answer) for answer in answers]
    for answer in answers:
        answer['info'].pop('other_volume', None)
    if len(answers) + sum(variant is not None for variant in variants) < 2:
        return answers[0], None
    if hearing is None:
        with Hearing(paths, vad_session) as own:
            return _picked(own, answers, variants)
    return _picked(hearing, answers, variants)


def _picked(hearing, answers, variants):
    futures = []
    for number, (answer, variant) in enumerate(zip(answers, variants)):
        futures.append((hearing.heard(answer), number, False, answer))
        if variant is not None:
            futures.append((hearing.heard(variant, origin=answer), number, True, variant))
    heard = []
    for future, number, other, answer in futures:
        try:
            heard.append((future.result()[0], number, other, answer))
        except Exception:
            logger.warning('Smart fade could not hear candidate transition %d%s, judging the others', number,
                           ' with its other faders' if other else '', exc_info=True)
    if not heard:
        logger.warning('Smart fade could not hear any candidate transition, keeping the planned one')
        return answers[0], None
    lowest, number, other, answer = min(heard, key=lambda entry: entry[:3])
    planned = next((entry[0] for entry in heard if entry[1:3] == (0, False)), None)
    return answer, {'judged': len(heard), 'pick': number, 'other_volume': other, 'badness': lowest,
                    'planned_badness': planned}

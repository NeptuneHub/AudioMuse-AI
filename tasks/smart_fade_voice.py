# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Choose audible crossfade windows without making vocal clearance a hard rule.

Main Features:
* Hear the union of MusiCNN singing patches and Silero speech spans;
  measure the outgoing energy over a bounded cue search.
* Rank nearby cue pairs by energy, simultaneous voices and distance from
  the cues; penalize deep or long dips and a lead-in QUIET_TAIL_DB under the
  song's loudness; finish before applause, enter after an applause intro.
* Keep a sustained overlap: dense vocals shorten a long mix to a few bars,
  never to a sequential handoff or delayed entrance.
* Keep beat locks when moved cues keep their grids and onsets; a lost lock
  gives back the verified original cues if no voices clash there, else the
  pair's crossfade (fade_seconds) ending on the same second. The vocal
  competition goes to smart_fade_levels for a gradual EQ exchange. The
  planner gets the next RUNNER_UPS distinct ends within RUNNER_UP_COST
  (runner_ups) and placements: entry later within the recovered seconds,
  both later, (no sung ending) the energy and clash cost's own pick, and
  that pick with no quiet-tail cost or beat alignment (classic_cue; a
  classic plan is settled so), only when asked.
* A percussion mix alternative wins when no voice overlaps another there;
  a locked one with clashing voices plays the beat mix, or (beat mix off,
  mix.enabled) the crossfade ending on that second.
* Recover a few skipped seconds locally, keeping fade length, energy, vocal
  balance and each song's whole-bar grid (the next one's entry_bar); final
  cues off the planned downbeats play the crossfade ('bar_phase').
* Restore early endings toward the requested cue (bounded), keeping the
  incoming cue, no fading energy or more late competition, a small tail.
* Detector failures keep the normal crossfade; energy checks stay.
  The ending song is read to TAIL_READ_SECONDS past its end; reader() keeps
  one read a song, slices later windows, hears only a wider one's edge.
* Skip singing patches inside a proven vocal union; refine the rest and
  neighbours at full resolution.
* MusiCNN (PREDICT_PATCHES a call) and Silero (VAD_THREADS) hear a read at
  once, no spinning.
* The plan's cues add CUE_WEIGHT times their strength within CUE_REACH_SECONDS
  (unlocked, they join the candidates); a sung phrase cut at the end or the
  entry costs PHRASE_CUT_COST; the recovery keeps a point on a cue (CUE_KEEP)
  and cuts no phrase; the later ending stops at a natural fade (ending_at).
"""

import functools
import json
import logging
import math
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
from cpu_budget import pin_blas_single_thread
from tasks import smart_fade_cache, smart_fade_cues, smart_fade_store
from tasks import smart_fade_mix as mix

logger = logging.getLogger(__name__)

VAD_RATE = 16000
VOCAL_TAGS = ('female vocalists', 'male vocalists', 'female vocalist')
VOCAL_SCORE = 0.15
VOCAL_RUN = 2
MEL_HOP = 256
FFT_SIZE = 512
PATCH_FRAMES = 187
PATCH_HOP_FRAMES = 31
PATCH_SECONDS = ((PATCH_FRAMES - 1) * MEL_HOP + FFT_SIZE) / VAD_RATE
PREDICT_PATCHES = 8 if sys.platform == 'darwin' else 2
PREDICT_THREADS = 2
SHARED_SPECTRAL_MIN_PATCHES = 12
VOCAL_SCORE_RECHECK = 0.0001
VAD_THREADS = 1
SILERO_THRESHOLD = 0.5
SILERO_NEG_THRESHOLD = 0.35
MIN_VOICE_MS = 300
MIN_GAP_MS = 500
VOICE_PAD_MS = 200
BAR_BEATS = 4
BAR_SLACK_SECONDS = 0.01
FREE_STEP_SECONDS = 0.5
SILENT_DBFS = -50.0
FRAME_SECONDS = 0.1
RECOVERY_ENERGY_TOLERANCE = 0.25
RECOVERY_VOICE_TOLERANCE = 0.05
RECOVERY_TIME_TOLERANCE = 0.25
ENDING_ENERGY_TOLERANCE = 0.5
RECOVERY_MIN_TAIL_SECONDS = 2.0
TAIL_READ_SECONDS = 60.0
WIDEN_OVERLAP_SECONDS = 6.0
CUE_WEIGHT = 0.5
CUE_REACH_SECONDS = 0.5
CUE_KEEP = 0.3
PHRASE_CUT_COST = 1.2
PHRASE_GAP_SECONDS = 0.3
VOICE_CUE_CONTEXT_SECONDS = 4.0
CUE_DISPLACEMENT_COST = 0.18
VOCAL_OVERLAP_COST = 3.0
DENSE_OVERLAP_COST = 8.0
MIX_GAP_COST = 2.5
DEEP_GAP_COST = 0.75
QUIET_TAIL_DB = 10.0
QUIET_LEAD_SECONDS = 6.0
QUIET_TAIL_COST = 2.0
RUNNER_UPS = 3
RUNNER_UP_COST = 1.0
RUNNER_UP_SPACING_SECONDS = 1.0
REFERENCE_MEMORY = 64
ENTRY_BLOCK = 1 << 18
SUNG_END_SECONDS = 12.0
SUNG_END_SHARE = 0.7
STEADY_ENERGY_COST = 3.0
STEADY_CLASH_COST = 3.0
STEADY_DISPLACEMENT_COST = 0.12
STEADY_PHRASE_CUT_COST = 0.3
ALIGN_MAX_SHIFT_SECONDS = 0.4
ALIGN_TEMPO_GAP = 0.03
PLACEMENT_FREE_STEP_SECONDS = 1.0
PLACEMENT_LATER_STEPS = (1, 2)
ALIGN_PERIOD_RANGE = (0.25, 1.5)
ALIGN_STEADY_SHARE = 0.15
EMBEDDING_INPUT = 'model/Placeholder:0'
EMBEDDING_OUTPUT = 'model/dense/BiasAdd:0'
PREDICTION_INPUT = 'serving_default_model_Placeholder:0'
PREDICTION_OUTPUT = 'PartitionedCall:0'

_sessions = None
_vad = None
_sessions_lock = threading.Lock()
_references = OrderedDict()
_references_lock = threading.Lock()


def _vad_session():
    global _vad
    with _sessions_lock:
        if _vad is None:
            from lyrics.silero_onnx import open_session

            _vad = open_session(threads=VAD_THREADS, spinning=False)
        return _vad


def _musicnn():
    global _sessions
    with _sessions_lock:
        if _sessions is None:
            from config import EMBEDDING_MODEL_PATH, MOOD_LABELS, PREDICTION_MODEL_PATH
            from tasks.onnx_utils import _default_sess_options, create_onnx_session, resolve_providers

            providers = resolve_providers(label='smart_fade_voice', cpu_only_default=True)
            options = _default_sess_options()
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
            options.add_session_config_entry('session.inter_op.allow_spinning', '0')
            _sessions = (
                create_onnx_session(EMBEDDING_MODEL_PATH, providers, label='smart_fade_voice', sess_options=options),
                create_onnx_session(PREDICTION_MODEL_PATH, providers, label='smart_fade_voice', sess_options=options),
                [MOOD_LABELS.index(tag) for tag in VOCAL_TAGS],
            )
        return _sessions


def _log_mel(audio):
    import librosa

    samples = (PATCH_FRAMES - 1) * MEL_HOP + FFT_SIZE
    if audio.size < samples:
        audio = np.pad(audio, (0, samples - audio.size))
    mel = librosa.feature.melspectrogram(y=audio, sr=VAD_RATE, n_fft=FFT_SIZE, hop_length=MEL_HOP, n_mels=96, window='hann',
                                         center=False, power=2.0, norm='slaney', htk=False)
    return np.ascontiguousarray(np.log10(1 + 10000 * np.maximum(mel, 0.0)).T, dtype=np.float32)


def _patch_windows(mel):
    last = len(mel) - PATCH_FRAMES
    starts = np.unique(np.append(np.arange(0, last + 1, PATCH_HOP_FRAMES), last))
    return starts, np.lib.stride_tricks.sliding_window_view(mel, PATCH_FRAMES, axis=0).transpose(0, 2, 1)


def _patches(audio):
    if not audio.size:
        return np.zeros(0), np.zeros((0, PATCH_FRAMES, 96), dtype=np.float32)
    starts, windows = _patch_windows(_log_mel(audio))
    return starts * MEL_HOP / VAD_RATE, windows[starts]


@functools.cache
def _shared_spectral():
    if sys.platform != 'linux':
        return None

    from .onnx_utils import _default_sess_options
    from .smart_fade_musicnn import EMBEDDING_SHA256, SharedSpectralEmbedding

    try:
        if smart_fade_cache._digest(config.EMBEDDING_MODEL_PATH).hex() != EMBEDDING_SHA256:
            return None
        embedding, _, _ = _musicnn()
        if embedding.get_providers() != ['CPUExecutionProvider']:
            return None
        options = _default_sess_options()
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        return SharedSpectralEmbedding(config.EMBEDDING_MODEL_PATH, options)
    except Exception:
        logger.warning('Smart Fade could not initialize shared MusiCNN features', exc_info=True)
        return None


def _vocal_logits(prediction, features, tags):
    return prediction.run([PREDICTION_OUTPUT], {PREDICTION_INPUT: features})[0][:, tags]


def _predict(patches):
    if not len(patches):
        return np.zeros(0)
    embedding, prediction, tags = _musicnn()
    logits = []
    for k in range(0, len(patches), PREDICT_PATCHES):
        features = embedding.run([EMBEDDING_OUTPUT], {EMBEDDING_INPUT: patches[k:k + PREDICT_PATCHES]})[0]
        logits.append(_vocal_logits(prediction, features, tags))
    return (1.0 / (1.0 + np.exp(-np.concatenate(logits)))).max(axis=1)


def _predict_shared(shared, spectrum, starts, windows, indices):
    _, prediction, tags = _musicnn()

    def chunk(first):
        frames = starts[indices[first:first + PREDICT_PATCHES]]
        patches = windows[frames]
        logits = _vocal_logits(prediction, shared.embed(spectrum, frames, patches), tags)
        sung = (1.0 / (1.0 + np.exp(-logits))).max(axis=1)
        near = np.abs(sung - VOCAL_SCORE) <= VOCAL_SCORE_RECHECK
        if near.any():
            sung[near] = _predict(patches[near])
        return sung

    firsts = range(0, len(indices), PREDICT_PATCHES)
    if PREDICT_THREADS < 2 or len(firsts) < 2:
        return np.concatenate([chunk(first) for first in firsts])
    with ThreadPoolExecutor(max_workers=PREDICT_THREADS, thread_name_prefix='smart-fade-musicnn') as pool:
        return np.concatenate(list(pool.map(chunk, firsts)))


def vocal_scores(audio):
    """The MusiCNN singing score of each patch and the second each patch starts."""
    starts, patches = _patches(audio)
    return starts, _predict(patches)


def _patch_spans(starts, scores):
    spans, run = [], []
    for k, sung in enumerate(np.append(scores >= VOCAL_SCORE, False)):
        if sung:
            run.append(k)
            continue
        if run and (len(run) >= VOCAL_RUN or run[0] == 0 or run[-1] == len(scores) - 1):
            spans.append((float(starts[run[0]]), float(starts[run[-1]]) + PATCH_SECONDS))
        run = []
    return spans


def _sung_patches(starts, predict):
    """Omit only patches whose classification cannot change the vocal union."""
    count = len(starts)
    if not count:
        return []
    stride = max(VOCAL_RUN, VOCAL_RUN - 1 + int(PATCH_SECONDS * VAD_RATE / (PATCH_HOP_FRAMES * MEL_HOP)))
    anchors = np.arange(0, count, stride)
    probes = np.unique(np.r_[np.minimum(anchors[:, None] + np.arange(VOCAL_RUN), count - 1).ravel(), count - 1])
    scores = np.full(count, np.nan)
    scores[probes] = predict(probes)
    merged = []
    for begin, end in _patch_spans(starts, scores):
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((begin, end))
    covered = np.zeros(count, dtype=bool)
    for begin, end in merged:
        covered |= (starts >= begin) & (starts + PATCH_SECONDS <= end)
    outside = np.flatnonzero(~covered)
    needed = np.unique(np.r_[outside, np.maximum(0, outside - 1), np.minimum(count - 1, outside + 1)])
    needed = needed[np.isnan(scores[needed])]
    if needed.size:
        scores[needed] = predict(needed)
    return _patch_spans(starts, scores)


def sung_spans(audio):
    if not audio.size:
        return []
    mel = _log_mel(audio)
    frames, windows = _patch_windows(mel)
    starts = frames * MEL_HOP / VAD_RATE
    if len(frames) >= SHARED_SPECTRAL_MIN_PATCHES and (shared := _shared_spectral()) is not None:
        try:
            spectrum = shared.spectrum(mel)
            return _sung_patches(starts, lambda indices: _predict_shared(shared, spectrum, frames, windows, indices))
        except Exception:
            logger.warning('Smart Fade could not reuse MusiCNN features for this window', exc_info=True)
    return _sung_patches(starts, lambda indices: _predict(windows[frames[indices]]))


def warmup():
    """Initialize numerical runtimes before the web worker accepts transitions."""
    try:
        from .smart_fade_dsp import biquad_blocks, k_weighted, k_weighted_carried

        biquad_blocks(np.zeros((1, 16)), np.array([[1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), 16)
        for kind in (np.float32, np.float64):
            k_weighted(np.zeros((1, 16), dtype=kind), mix.k_filters(mix.RATE))
        k_weighted_carried(np.zeros((2, 16), dtype=np.float32), mix.k_filters(mix.RATE), np.zeros((2, 2, 2)))
        voiced_spans(np.zeros((PATCH_FRAMES - 1) * MEL_HOP + FFT_SIZE, dtype=np.float32))
        _shared_spectral()
        audio = np.zeros(12 * mix.RATE, dtype=np.float32)
        burst = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(int(0.03 * mix.RATE)) / mix.RATE)
        for at in np.arange(0, audio.size, mix.RATE // 2):
            audio[at:at + burst.size] = burst
        mix._events(audio)
        pin_blas_single_thread()
        mix._phrase_entry(smart_fade_cues.features(audio, mix.RATE), np.arange(0.0, 12.0, 0.5), 4.0)
        mix.drum_share(audio, 0.0, audio.size / mix.RATE)
        mix._felt(audio, 120.0)
        logger.info('Smart fade models and musical analysis warmed up')
    except Exception:
        logger.warning('Smart fade warmup failed; the next transition will retry', exc_info=True)


def spoken_spans(audio):
    from lyrics.silero_onnx import analyze_audio

    result = analyze_audio(audio, sample_rate=VAD_RATE, threshold=SILERO_THRESHOLD, neg_threshold=SILERO_NEG_THRESHOLD,
                           min_speech_duration_ms=MIN_VOICE_MS, min_silence_duration_ms=MIN_GAP_MS,
                           speech_pad_ms=VOICE_PAD_MS, session=_vad_session())
    return [(t['start'] / VAD_RATE, t['end'] / VAD_RATE) for t in result.get('segments') or []]


@functools.cache
def _detector_revision(kind):
    import onnxruntime

    from lyrics.silero_onnx import _model_path
    from tasks.onnx_utils import resolve_providers

    paths = (config.EMBEDDING_MODEL_PATH, config.PREDICTION_MODEL_PATH) if kind == 'singing' else (_model_path(),)
    label = 'smart_fade_voice' if kind == 'singing' else 'silero_vad'
    try:
        models = tuple(smart_fade_cache._digest(path).hex() for path in paths)
    except OSError:
        return None
    providers = resolve_providers(label=label, cpu_only_default=True)
    return (kind, models, onnxruntime.__version__, sys.platform, PREDICT_PATCHES,
            json.dumps(providers, sort_keys=True, default=str))


def voiced_spans(audio, path=None):
    """Every voice in audio, as (start, end) seconds: what MusiCNN or Silero hears."""
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    window = smart_fade_cache.audio_key(audio) if config.SMART_FADE_LEVEL_CACHE_SIZE > 0 else None

    def detect(kind, detector):
        if window is None:
            return detector(audio)
        revision = _detector_revision(kind) if path is not None and smart_fade_store.for_path(path) else None
        measured = smart_fade_cache.remember_voice(window, detector, lambda: {'spans': tuple(detector(audio))},
                                                  path=path, revision=revision)
        return [tuple(span) for span in measured['spans']]

    spans, failures = [], []
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-voices') as pool:
        running = [(detector, pool.submit(detect, kind, detector))
                   for kind, detector in (('singing', sung_spans), ('speech', spoken_spans))]
    for detector, future in running:
        try:
            spans += future.result()
        except Exception as exc:
            failures.append(exc)
            logger.warning("The %s voice detector failed for a smart fade transition: %s", detector.__name__, exc)
    if len(failures) == 2:
        raise failures[0]
    return sorted(spans)


def _sound_bounds(audio):
    frame = int(FRAME_SECONDS * VAD_RATE)
    count = audio.size // frame
    if not count:
        return None
    rms = np.sqrt(np.mean(np.square(audio[:count * frame].reshape(count, frame), dtype=np.float64), axis=1))
    loud = np.flatnonzero(rms > 10.0 ** (SILENT_DBFS / 20.0))
    return (loud[0] * FRAME_SECONDS, (loud[-1] + 1) * FRAME_SECONDS) if loud.size else None


def _steps(plan):
    beat = plan.get('beat_seconds')
    if not beat or plan['style'] == 'fade':
        return FREE_STEP_SECONDS, FREE_STEP_SECONDS
    beats = max(1, int(round(plan['mix_seconds'] / beat)))
    step_in = BAR_BEATS * (plan['resume_at'] - plan['in_at']) / beats
    bar_in = plan.get('entry_bar')
    if bar_in and step_in > 0:
        step_in *= max(1, round(bar_in / step_in))
    return BAR_BEATS * plan['mix_seconds'] / beats, step_in


def _whole_bars(plan, moved):
    if plan['style'] == 'fade' or moved['style'] == 'fade' or not plan.get('beat_seconds'):
        return True
    step_out, step_in = _steps(plan)
    return all(abs(delta / step - round(delta / step)) * step <= BAR_SLACK_SECONDS
               for delta, step in ((moved['mix_at'] - plan['mix_at'], step_out), (moved['in_at'] - plan['in_at'], step_in)))


def _local_period(beats, at):
    index = int(np.searchsorted(beats, at))
    near = beats[max(0, index - 3):index + 3]
    if near.size < 4:
        return None
    gaps = np.diff(near)
    period = float(np.median(gaps))
    low, high = ALIGN_PERIOD_RANGE
    if not low <= period <= high or float(np.max(np.abs(gaps - period))) > ALIGN_STEADY_SHARE * period:
        return None
    return period


def _beat_aligned(moved, ending, starting):
    times = moved.get('beat_times')
    if moved['style'] != 'fade' or times is None:
        return moved
    out_beats, in_beats = times
    seconds = moved['mix_seconds']
    rate = (moved['resume_at'] - moved['in_at']) / seconds if seconds > 0 else 1.0
    middle = moved['mix_at'] + seconds / 2.0
    out_period = _local_period(out_beats, middle)
    if out_period is None:
        return moved
    target = float(out_beats[np.argmin(np.abs(out_beats - middle))]) - moved['mix_at']
    in_period = _local_period(in_beats, moved['in_at'] + target * rate)
    if in_period is None or abs(out_period * rate / in_period - 1.0) > ALIGN_TEMPO_GAP:
        return moved
    options = in_beats - target * rate
    entry = float(options[np.argmin(np.abs(options - moved['in_at']))])
    shift = entry - moved['in_at']
    if abs(shift) < 0.01 or abs(shift) > min(ALIGN_MAX_SHIFT_SECONDS, in_period / 2.0 + 0.01):
        return moved
    lowest = max(starting['at'] + starting['bounds'][0], moved.get('crowd_head_at', 0.0))
    highest = min(moved.get('latest_entry', math.inf), starting['at'] + starting['bounds'][1] - seconds * rate)
    if not lowest <= entry <= highest:
        return moved
    if _phrase_cut(starting, entry, -PHRASE_GAP_SECONDS) > _phrase_cut(starting, moved['in_at'], -PHRASE_GAP_SECONDS):
        return moved
    share = np.linspace(0.0, 1.0, 81)
    outgoing = _activity(ending, moved['mix_at'] + seconds * share)
    weights = np.sin(np.pi * share) ** 2

    def clash(at):
        return float(np.average(outgoing & _activity(starting, at + seconds * rate * share), weights=weights))

    if clash(entry) > clash(moved['in_at']) + 1e-9:
        return moved
    return dict(moved, in_at=round(entry, 4), resume_at=round(moved['resume_at'] + shift, 4))


def _song_spans(ending, starting):
    return tuple(None if heard['spans'] is None else [(heard['at'] + begin, heard['at'] + end) for begin, end in heard['spans']]
                 for heard in (ending, starting))


def _measured(audio):
    size = max(1, int(round(mix.BLOCK_SECONDS * VAD_RATE)))
    hops = np.arange(0, max(1, audio.size - size + 1), int(round(mix.STEP_SECONDS * VAD_RATE)))
    power = np.concatenate([[0.0], np.cumsum(np.square(mix._k_weighted(audio, VAD_RATE), dtype=np.float64))])
    ends = np.minimum(hops + size, audio.size)
    energy = (power[ends] - power[hops]) / np.maximum(1, ends - hops)
    return {'bounds': _sound_bounds(audio), 'seconds': audio.size / VAD_RATE, 'samples': audio,
            'loudness': mix._lufs(energy)}


def _clipped(spans, shift, duration):
    if spans is None:
        return None
    return [(max(0.0, begin - shift), min(duration, end - shift))
            for begin, end in spans if begin - shift < duration and end - shift > 0.0]


def _heard(path, start, seconds):
    audio = mix._load(path, VAD_RATE, start, seconds)
    try:
        spans = voiced_spans(audio, path=path)
    except Exception:
        logger.warning("No voice detector available; retaining the normal crossfade", exc_info=True)
        spans = None

    def measure():
        measured = _measured(audio)
        del measured['samples']
        return measured

    measured = smart_fade_cache.remember(path, ('voice_energy', start, seconds), measure)
    return dict(measured, samples=audio, spans=_clipped(spans, 0.0, measured['seconds']), at=start, song=mix._levels(path))


def _part(heard, start, seconds):
    offset = max(0, int(round((start - heard['at']) * VAD_RATE)))
    measured = _measured(heard['samples'][offset:offset + int(round(seconds * VAD_RATE))])
    return dict(heard, **measured, spans=_clipped(heard['spans'], offset / VAD_RATE, measured['seconds']),
                at=heard['at'] + offset / VAD_RATE)


def _absolute(heard):
    return None if heard['spans'] is None else [(heard['at'] + begin, heard['at'] + end) for begin, end in heard['spans']]


def _seamed(before, after, seam):
    if before is None or after is None:
        return None
    merged = []
    for begin, end in [(begin, min(end, seam)) for begin, end in before if begin < seam] + [
            (max(begin, seam), end) for begin, end in after if end > seam]:
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((begin, end))
    return merged


def _widened(path, known, start, seconds):
    first, length, heard = known
    last = first + length
    samples, spans = heard['samples'], _absolute(heard)
    if start < first:
        edge = _heard(path, start, first - start + WIDEN_OVERLAP_SECONDS)
        samples = np.concatenate([edge['samples'][:int(round((first - start) * VAD_RATE))], samples])
        spans = _seamed(_absolute(edge), spans, first + WIDEN_OVERLAP_SECONDS / 2.0)
    if start + seconds > last and first + heard['seconds'] >= last - FRAME_SECONDS:
        edge = _heard(path, last - WIDEN_OVERLAP_SECONDS, start + seconds - last + WIDEN_OVERLAP_SECONDS)
        samples = np.concatenate([samples, edge['samples'][int(round(WIDEN_OVERLAP_SECONDS * VAD_RATE)):]])
        spans = _seamed(spans, _absolute(edge), last - WIDEN_OVERLAP_SECONDS / 2.0)
    begin = min(start, first)
    measured = _measured(samples)
    return dict(heard, **measured, spans=_clipped(spans, begin, measured['seconds']), at=begin)


def reader():
    reads, lock = {}, threading.Lock()

    def hear(path, start, seconds):
        with lock:
            known = reads.get(path)
        if known is not None and known[:2] == (start, seconds):
            return known[2]
        if known is not None and known[0] <= start and start + seconds <= known[0] + known[1]:
            return _part(known[2], start, seconds)
        begin = start if known is None else min(start, known[0])
        length = (start + seconds if known is None else max(start + seconds, known[0] + known[1])) - begin
        heard = _heard(path, begin, length) if known is None else _widened(path, known, start, seconds)
        with lock:
            reads[path] = (begin, length, heard)
        return heard if (begin, length) == (start, seconds) else _part(heard, start, seconds)

    return hear


def _activity(heard, points):
    """A soft cue preference: uncertain or absent detections impose no veto."""
    points = np.asarray(points)
    if not heard['spans']:
        return np.zeros(points.shape, dtype=bool)
    edges = heard['at'] + np.asarray(heard['spans'], dtype=np.float64)
    return ((points[..., None] >= edges[:, 0]) & (points[..., None] < edges[:, 1])).any(axis=-1)


def _candidates(anchor, lower, upper, step):
    if upper < lower:
        raise ValueError('No audible cue window near the proposed transition.')
    first = math.ceil((lower - anchor) / step - 1e-6)
    last = math.floor((upper - anchor) / step + 1e-6)
    return anchor + np.arange(first, last + 1) * step if last >= first else np.array([lower])


def _cue_bonus(cues, at):
    return max([strength * max(0.0, 1.0 - abs(at - point) / CUE_REACH_SECONDS) for point, strength in cues or ()] or [0.0])


def _phrase_cut(heard, at, after):
    if heard['spans'] is None:
        return 0.0
    points = np.array([at, at + after])
    return float(_activity(heard, points).all())


def _voice_at_cue(heard, at, direction):
    if heard['spans'] is None or not heard['at'] <= at < heard['at'] + heard['seconds']:
        return None
    offsets = np.arange(0.0, VOICE_CUE_CONTEXT_SECONDS + 1e-6, FRAME_SECONDS)
    before = _activity(heard, at - offsets)
    after = _activity(heard, at + offsets)
    before_seconds = np.count_nonzero(np.logical_and.accumulate(before)) - 1
    after_seconds = np.count_nonzero(np.logical_and.accumulate(after)) - 1
    return {
        'crosses_cue': bool(_phrase_cut(heard, at, direction * PHRASE_GAP_SECONDS)),
        'continuous_before_s': round(max(0, before_seconds) * FRAME_SECONDS, 1),
        'continuous_after_s': round(max(0, after_seconds) * FRAME_SECONDS, 1),
    }


def _with_cues(candidates, points, lower, upper):
    extra = [point for point in points if lower - 1e-6 <= point <= upper + 1e-6]
    return np.unique(np.concatenate([candidates, extra])) if extra else candidates


def _reference(loudness):
    with _references_lock:
        held = _references.get(id(loudness))
    if held is not None and held[0] is loudness:
        return held[1]
    value = float(np.percentile(loudness, 80))
    with _references_lock:
        _references[id(loudness)] = (loudness, value)
        while len(_references) > REFERENCE_MEMORY:
            _references.popitem(last=False)
    return value


def _energy_costs(heard, points, weights):
    grid = heard['at'] + np.arange(heard['loudness'].size) * mix.STEP_SECONDS
    level = np.interp(points, grid, heard['loudness'])
    reference = _reference(heard['loudness'])
    weak = np.maximum(0.0, reference - level - config.SMART_FADE_ENERGY_DROP_DB)
    silent = level < max(SILENT_DBFS, reference - 18.0)
    return np.average(weak + 12.0 * silent, axis=-1, weights=weights)


def _energy_cost(heard, points, weights):
    return float(_energy_costs(heard, points, weights))


def _relative_levels(heard, points):
    grid = heard['at'] + np.arange(heard['loudness'].size) * mix.STEP_SECONDS + mix.BLOCK_SECONDS / 2
    return np.interp(points, grid, heard['loudness']) - _reference(heard['loudness'])


def _quiet(heard, points):
    song = heard.get('song')
    if song is None:
        return np.zeros(np.shape(points)[:-1])
    grid = np.arange(song['energy'].size) * mix.STEP_SECONDS + mix.BLOCK_SECONDS / 2
    level = mix._lufs(np.interp(points, grid, song['energy'])) - song['loudness']
    return np.mean(np.maximum(0.0, -level - QUIET_TAIL_DB), axis=-1)


def _quiet_from(heard, at, seconds):
    return _quiet(heard, np.asarray(at, dtype=np.float64)[..., None] + np.linspace(-QUIET_LEAD_SECONDS, seconds / 2.0, 41))


def _runner_ups(choices, seconds, step):
    spacing = max(0.9 * step, RUNNER_UP_SPACING_SECONDS)
    picked = [choices[0][1]]
    for cost, at, _entry in choices[1:]:
        if cost > choices[0][0] + RUNNER_UP_COST or len(picked) > RUNNER_UPS:
            break
        if all(abs(at - other) >= spacing for other in picked):
            picked.append(at)
    return [round(at + seconds, 4) for at in picked[1:]]


def _crowd_start(ending, read_end):
    if 'samples' not in ending or ending['at'] + ending['seconds'] >= read_end - 0.1:
        return None
    onset = smart_fade_cues.crowd_tail(ending['samples'], VAD_RATE)
    if onset is None:
        return None
    return ending['at'] + onset


def _finish_limit(plan, latest):
    return min(latest, plan.get('crowd_tail_at', latest), plan.get('latest_mix_end', latest))


def _recover(ending, starting, plan, quiet_tail=True):
    budget = max(0.0, config.SMART_FADE_RECOVER_SECONDS)
    if not budget or ending['spans'] is None or starting['spans'] is None:
        return plan
    seconds = plan['mix_seconds']
    source_seconds = plan['resume_at'] - plan['in_at']
    step_out, step_in = _steps(plan)
    audible_end = ending['at'] + ending['bounds'][1]
    margin = min(max(0.0, config.SMART_FADE_END_MARGIN_SECONDS), audible_end / 10.0)
    room_out = max(0.0, min(budget, _finish_limit(plan, audible_end - margin) - seconds - plan['mix_at']))
    earliest = min(plan['in_at'], max(starting['at'] + starting['bounds'][0], 1.0, plan.get('crowd_head_at', 0.0)))
    room_in = max(0.0, min(budget, plan['in_at'] - earliest))
    outgoing = np.arange(math.floor(room_out / step_out + 1e-6) + 1) * step_out
    incoming = np.arange(math.floor(room_in / step_in + 1e-6) + 1) * step_in
    if _cue_bonus(plan.get('cues_out'), plan['mix_at'] + seconds) >= CUE_KEEP:
        outgoing = outgoing[:1]
    if _cue_bonus(plan.get('cues_in'), plan['in_at']) >= CUE_KEEP:
        incoming = incoming[:1]
    share = np.linspace(0.0, 1.0, 81)
    out_weights = np.maximum(0.05, np.cos(np.pi / 2 * share) ** 2)
    in_weights = np.maximum(0.05, np.sin(np.pi / 2 * share) ** 2)
    central = np.sin(np.pi * share) ** 2
    tail_cost = QUIET_TAIL_COST if quiet_tail else 0.0
    out_cost = {float(d): _energy_cost(ending, plan['mix_at'] + d + seconds * share, out_weights)
                + tail_cost * _quiet_from(ending, plan['mix_at'] + d, seconds) for d in outgoing}
    in_cost = {float(d): _energy_cost(starting, plan['in_at'] - d + source_seconds * share, in_weights) for d in incoming}

    def clash(a, b):
        active = _activity(ending, plan['mix_at'] + a + seconds * share) & _activity(starting, plan['in_at'] - b + source_seconds * share)
        return float(np.average(active, weights=central))

    original_clash = clash(0.0, 0.0)
    end = plan['mix_at'] + seconds
    cut_out = {float(a): _phrase_cut(ending, end + a, PHRASE_GAP_SECONDS) for a in outgoing}
    cut_in = {float(b): _phrase_cut(starting, plan['in_at'] - b, -PHRASE_GAP_SECONDS) for b in incoming}
    safe = []
    for a in outgoing:
        for b in incoming:
            if (a + b > budget + 1e-6 or out_cost[a] > out_cost[0.0] + RECOVERY_ENERGY_TOLERANCE
                    or in_cost[b] > in_cost[0.0] + RECOVERY_ENERGY_TOLERANCE
                    or cut_out[a] > cut_out[0.0] or cut_in[b] > cut_in[0.0]):
                continue
            competition = clash(a, b)
            if competition > original_clash + RECOVERY_VOICE_TOLERANCE:
                continue
            loss = max(0.0, out_cost[a] - out_cost[0.0]) + max(0.0, in_cost[b] - in_cost[0.0]) + 3.0 * max(0.0, competition - original_clash)
            safe.append((float(a), float(b), competition, loss))
    most = max(a + b for a, b, _competition, _loss in safe)
    near = [row for row in safe if row[0] + row[1] >= most - RECOVERY_TIME_TOLERANCE]
    a, b, competition, _loss = min(near, key=lambda row: (row[3], max(row[0], row[1]), -row[0]))
    return dict(plan, mix_at=round(plan['mix_at'] + a, 4), in_at=round(plan['in_at'] - b, 4),
                resume_at=round(plan['resume_at'] - b, 4), swap_at=round(plan['swap_at'] + a, 4),
                voice=dict(plan['voice'], clash=competition > 0.1, overlap=round(competition, 4),
                           end_margin=round(audible_end - plan['mix_at'] - a - seconds, 4),
                           recovered_seconds=round(a + b, 4), recovered_in=round(b, 4)))


def _later_ending(ending, starting, plan, quiet_tail=True):
    budget = max(0.0, config.SMART_FADE_END_RECOVER_SECONDS)
    requested = plan.get('requested_end')
    if requested is not None and plan.get('ending_at') is not None:
        requested = min(requested, plan['ending_at'])
    seconds = plan['mix_seconds']
    finish = plan['mix_at'] + seconds
    if (not budget or requested is None or requested <= finish or ending['spans'] is None or starting['spans'] is None
            or _cue_bonus(plan.get('cues_out'), finish) >= CUE_KEEP):
        return plan
    audible_end = ending['at'] + ending['bounds'][1]
    margin = min(max(0.0, config.SMART_FADE_END_MARGIN_SECONDS), audible_end / 10.0)
    tail = max(min(margin, RECOVERY_MIN_TAIL_SECONDS), margin - budget)
    room = max(0.0, min(budget, requested - finish, _finish_limit(plan, audible_end - tail) - finish))
    step = _steps(plan)[0]
    share = np.linspace(0.0, 1.0, 81)
    weights = np.maximum(0.05, np.cos(np.pi / 2 * share) ** 2)
    central = np.sin(np.pi * share) ** 2
    late = central * (share >= 0.5)
    tail_cost = QUIET_TAIL_COST if quiet_tail else 0.0
    incoming = _activity(starting, plan['in_at'] + (plan['resume_at'] - plan['in_at']) * share)

    def quality(delta):
        points = plan['mix_at'] + delta + seconds * share
        simultaneous = _activity(ending, points) & incoming
        return (_energy_cost(ending, points, weights) + tail_cost * _quiet_from(ending, plan['mix_at'] + delta, seconds),
                float(np.average(simultaneous, weights=central)),
                float(np.average(simultaneous, weights=late)))

    energy, clash, late_clash = quality(0.0)
    phrase = _phrase_cut(ending, finish, PHRASE_GAP_SECONDS)
    for delta in np.arange(1, math.floor(room / step + 1e-6) + 1)[::-1] * step:
        candidate_energy, candidate_clash, candidate_late = quality(delta)
        if (candidate_energy > energy + ENDING_ENERGY_TOLERANCE or candidate_clash > clash + RECOVERY_VOICE_TOLERANCE
                or _phrase_cut(ending, finish + delta, PHRASE_GAP_SECONDS) > phrase
                or candidate_late > late_clash + RECOVERY_VOICE_TOLERANCE
                or (not plan['voice']['clash'] and candidate_clash > 0.1)):
            continue
        return dict(plan, mix_at=round(plan['mix_at'] + delta, 4), swap_at=round(plan['swap_at'] + delta, 4),
                    voice=dict(plan['voice'], end_margin=round(audible_end - finish - delta, 4),
                               ending_recovered_seconds=round(float(delta), 4)))
    return plan


def _placements(ending, starting, plan):
    back = float((plan.get('voice') or {}).get('recovered_in', 0.0))
    if back <= 0.0 or ending['bounds'] is None or starting['bounds'] is None:
        return []
    step_out, step_in = _steps(plan)
    if plan['style'] == 'fade':
        step_out = step_in = PLACEMENT_FREE_STEP_SECONDS
    finish = plan['mix_at'] + plan['mix_seconds']
    audible_end = ending['at'] + ending['bounds'][1]
    margin = min(max(0.0, config.SMART_FADE_END_MARGIN_SECONDS), audible_end / 10.0)
    latest = _finish_limit(plan, audible_end - margin)
    if plan.get('requested_end') is not None:
        latest = min(latest, max(finish, plan['requested_end']))
    ending_recovered = plan['voice'].get('ending_recovered_seconds', 0.0)
    outgoing_room = max(0.0, config.SMART_FADE_END_RECOVER_SECONDS - ending_recovered)
    incoming_room = min(back, starting['at'] + starting['bounds'][1] - plan['resume_at'],
                        plan.get('latest_entry', math.inf) - plan['in_at'])
    recovered = plan['voice'].get('recovered_seconds', back)
    moves = [(0.0, count * step_in) for count in PLACEMENT_LATER_STEPS]
    last = math.floor((incoming_room + 1e-6) / step_in)
    if last > PLACEMENT_LATER_STEPS[-1]:
        moves.append((0.0, last * step_in))
    moves.append((step_out, step_in))
    options = []
    for later_out, later_in in moves:
        if (later_in > incoming_room + 1e-6 or later_out > outgoing_room + 1e-6
                or finish + later_out > latest + 1e-6):
            continue
        voiced = dict(plan['voice'], recovered_seconds=round(max(0.0, recovered - later_in), 4),
                      recovered_in=round(back - later_in, 4))
        if later_out:
            voiced['ending_recovered_seconds'] = round(ending_recovered + later_out, 4)
        option = dict(plan, mix_at=round(plan['mix_at'] + later_out, 4), swap_at=round(plan['swap_at'] + later_out, 4),
                      in_at=round(plan['in_at'] + later_in, 4), resume_at=round(plan['resume_at'] + later_in, 4),
                      voice=voiced, placements=[], runner_ups=[], alternatives=[], cue_adjustment='placement')
        options.append(_assessed(option, ending, starting))
    return options


def _entry_at_pause(ending, starting, plan):
    """Try the first audible pause after a vocal at the incoming cue."""
    entry, resume = plan['in_at'], plan['resume_at']
    if not starting['spans'] or not _activity(starting, np.array([entry, entry + PHRASE_GAP_SECONDS])).any():
        return None
    locked = plan['style'] != 'fade' and bool(plan.get('beat_seconds'))
    step = _steps(plan)[1] if locked else None
    room = min(config.SMART_FADE_RECOVER_SECONDS, starting['at'] + starting['bounds'][1] - resume,
               plan.get('latest_entry', math.inf) - entry)
    if room < FREE_STEP_SECONDS:
        return None
    for _, end in starting['spans']:
        begin = starting['at'] + end + FRAME_SECONDS
        if begin - entry < FRAME_SECONDS:
            continue
        if locked:
            begin = entry + math.ceil((begin - entry) / step) * step
        shift = begin - entry
        if shift > room:
            break
        if _activity(starting, begin + np.arange(0.0, 0.8, FRAME_SECONDS)).any():
            continue
        retained = plan['voice'].get('recovered_in', 0.0)
        undone = min(shift, retained)
        voiced = dict(plan['voice'], recovered_in=round(retained - undone, 4),
                      recovered_seconds=round(plan['voice'].get('recovered_seconds', 0.0) - undone, 4))
        option = dict(plan, in_at=round(begin, 4), resume_at=round(resume + shift, 4), voice=voiced,
                      placements=[], runner_ups=[], alternatives=[], cue_adjustment='vocal_pause')
        if locked and not mix._in_step(ending['samples'], plan['mix_at'] - ending['at'],
                                       starting['samples'], begin - starting['at'], plan['mix_seconds'],
                                       (resume - entry) / plan['mix_seconds'], plan['beat_seconds'], VAD_RATE):
            continue
        return _assessed(option, ending, starting)
    return None


def _assessed(plan, ending, starting, *, assess=True):
    share = np.linspace(0.0, 1.0, 81)
    finish = plan['mix_at'] + plan['mix_seconds']
    outgoing = _activity(ending, plan['mix_at'] + share * plan['mix_seconds'])
    incoming = _activity(starting, np.linspace(plan['in_at'], plan['resume_at'], len(share)))
    simultaneous = outgoing & incoming
    vocal_overlap = float(np.average(simultaneous, weights=np.sin(np.pi * share) ** 2))
    if 'voice' in plan:
        end_margin = ending['at'] + ending['bounds'][1] - finish
        plan = dict(plan, voice=dict(plan['voice'], clash=vocal_overlap > 0.1, overlap=round(vocal_overlap, 4),
                                     end_margin=round(end_margin, 4)))
    if not assess:
        return plan
    cuts = int(_phrase_cut(ending, finish, PHRASE_GAP_SECONDS))
    cuts += int(_phrase_cut(starting, plan['in_at'], -PHRASE_GAP_SECONDS))
    assessed = dict(plan, vocal_overlap=vocal_overlap, phrase_cuts=cuts, vocal_overlap_windows=None,
                    outgoing_voice_at_cut=_voice_at_cue(ending, finish, 1),
                    incoming_voice_at_entry=_voice_at_cue(starting, plan['in_at'], -1))
    if ending['spans'] is not None and starting['spans'] is not None:
        edges = np.flatnonzero(np.diff(simultaneous, prepend=False, append=False))
        windows = np.clip((edges - 0.5) / (share.size - 1), 0.0, 1.0).reshape(-1, 2)
        assessed['vocal_overlap_windows'] = windows.tolist()
    return assessed


def _moved(path_out, path_in, plan, assess=False, hear=None, placements=True):
    step_out, step_in = _steps(plan)
    look = max(0.0, plan['mix_at'] - config.SMART_FADE_SEARCH_SECONDS)
    incoming_limit = max(0.0, config.SMART_FADE_ENTRY_LIMIT_SECONDS)
    alternatives = plan.get('alternatives', ())
    look = min([look] + [option['mix_at'] for option in alternatives])
    incoming_end = max([plan['resume_at'], incoming_limit + plan['mix_seconds']]
                       + [option['resume_at'] for option in alternatives])
    read = hear if hear is not None else _heard
    read_end = plan['mix_at'] + plan['mix_seconds'] + TAIL_READ_SECONDS
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-voice') as pool:
        ending = pool.submit(read, path_out, look, read_end - look)
        starting = pool.submit(read, path_in, 0.0, incoming_end + 3.0)
        ending, starting = ending.result(), starting.result()
    if ending['bounds'] is None or starting['bounds'] is None:
        raise ValueError('No audible room for a crossfade.')
    if 'crowd_tail_at' not in plan:
        crowd_start = _crowd_start(ending, read_end)
        if crowd_start is not None:
            plan = dict(plan, crowd_tail_at=crowd_start)
    if 'crowd_head_at' not in plan and 'samples' in starting:
        music_at = smart_fade_cues.crowd_head(starting['samples'], VAD_RATE)
        if music_at is not None:
            plan = dict(plan, crowd_head_at=round(starting['at'] + music_at, 4))
    music_at = plan.get('crowd_head_at', 0.0)
    for option in alternatives:
        if (_clear_handoff(ending, starting, option) and option['in_at'] >= music_at
                and option['mix_at'] + option['mix_seconds'] <= _finish_limit(plan, math.inf)):
            chosen = dict(plan, **option, confidence='high' if option['beat_seconds'] else 'medium',
                          selection_reason=option['style'], runner_ups=[], voice_spans=_song_spans(ending, starting))
            return _assessed(chosen, ending, starting) if assess else chosen
    audible_end = look + ending['bounds'][1]
    incoming_end = starting['bounds'][1]
    incoming_limit += starting['bounds'][0]
    locked = plan['style'] != 'fade' and bool(plan.get('beat_seconds'))
    ratio = (plan['resume_at'] - plan['in_at']) / plan['mix_seconds'] if locked else 1.0
    margin = min(max(0.0, config.SMART_FADE_END_MARGIN_SECONDS), audible_end / 10.0)
    finish_limit = _finish_limit(plan, audible_end - margin)
    seconds = min(plan['mix_seconds'], finish_limit - look - ending['bounds'][0],
                  (incoming_end - starting['bounds'][0]) / ratio)
    probe = np.linspace(0.0, seconds, 81)
    dense = np.mean(_activity(ending, plan['mix_at'] + probe) & _activity(starting, plan['in_at'] + probe))
    if dense > 0.5 and seconds > config.SMART_FADE_VOCAL_MIX_SECONDS:
        minimum = mix.MIN_BEAT_MIX_SECONDS if locked else mix.MIN_MIX_SECONDS
        cap = max(minimum, config.SMART_FADE_VOCAL_MIX_SECONDS)
        bars = max(math.ceil(minimum / step_out), math.floor(cap / step_out))
        seconds = min(seconds, bars * step_out if locked else cap)
    if seconds <= mix.BLOCK_SECONDS:
        raise ValueError('No audible room for a crossfade.')
    if locked:
        whole_bars = math.floor((seconds + 1e-6) / step_out)
        if seconds + 0.001 >= plan['mix_seconds']:
            seconds = plan['mix_seconds']
        elif whole_bars >= 2:
            seconds = whole_bars * step_out
        else:
            locked = False
            ratio = 1.0
            step_out = step_in = FREE_STEP_SECONDS
            seconds = min(seconds, incoming_end - starting['bounds'][0])
    latest = max(0.0, finish_limit - seconds)
    original_end = plan['mix_at'] + plan['mix_seconds']
    out_anchor = original_end - seconds
    out_low = max(look + ending['bounds'][0], min(out_anchor, latest) - config.SMART_FADE_SEARCH_SECONDS)
    out_high = min(latest, out_anchor + 4.0)
    out_low = max(out_low, min(out_high, plan.get('earliest_mix_start', out_low)))
    outgoing = _candidates(plan['mix_at'], out_low, out_high, step_out)
    source_seconds = seconds * ratio
    entry_max = min(plan.get('latest_entry', math.inf), max(incoming_limit, music_at), incoming_end - source_seconds,
                    max(plan['in_at'] + 4.0, starting['bounds'][0], music_at))
    entry_min = max(starting['bounds'][0], min(1.0, entry_max), min(music_at, entry_max))
    incoming = _candidates(plan['in_at'], entry_min, entry_max, step_in)
    cues_out, cues_in = plan.get('cues_out') or [], plan.get('cues_in') or []
    if not locked:
        outgoing = _with_cues(outgoing, [point - seconds for point, _strength in cues_out], out_low, out_high)
        incoming = _with_cues(incoming, [point for point, _strength in cues_in], entry_min, entry_max)
    share = np.linspace(0.0, 1.0, 81)
    out_weights = np.maximum(0.05, np.cos(np.pi / 2 * share) ** 2)
    in_weights = np.maximum(0.05, np.sin(np.pi / 2 * share) ** 2)
    central = np.sin(np.pi * share) ** 2
    incoming_points = incoming[:, None] + source_seconds * share
    incoming_activity = _activity(starting, incoming_points)
    incoming_levels = _relative_levels(starting, incoming_points)
    incoming_cost = np.average(np.maximum(0.0, -incoming_levels - config.SMART_FADE_ENERGY_DROP_DB), axis=1, weights=in_weights)
    outgoing_fader = np.cos(np.pi / 2 * share) ** 2
    incoming_power = 10.0 ** (incoming_levels / 10.0) * (1.0 - outgoing_fader)
    incoming_move = np.abs(incoming - min(plan['in_at'], incoming_limit))
    incoming_cue = np.array([_cue_bonus(cues_in, entry) for entry in incoming])
    incoming_cut = np.array([_phrase_cut(starting, entry, -PHRASE_GAP_SECONDS) for entry in incoming])
    outgoing_points = outgoing[:, None] + seconds * share
    outgoing_levels = _relative_levels(ending, outgoing_points)
    outgoing_quiet = QUIET_TAIL_COST * _quiet_from(ending, outgoing, seconds)
    sung = float(np.mean(_activity(ending, np.linspace(original_end - SUNG_END_SECONDS, original_end, 121))))
    steady = sung >= SUNG_END_SHARE or bool(plan.get('energy_placement'))
    if steady or assess:
        incoming_energy = _energy_costs(starting, incoming_points, in_weights)

    def entry_costs(part, energy):
        ats = outgoing[part]
        points = outgoing_points[part]
        displacement = np.abs(ats + seconds - original_end)[:, None] + incoming_move
        trim = np.maximum(0.0, original_end - ats - seconds)[:, None] + incoming
        cue = np.array([_cue_bonus(cues_out, at + seconds) for at in ats])[:, None] + incoming_cue
        cut = np.array([_phrase_cut(ending, at + seconds, PHRASE_GAP_SECONDS) for at in ats])[:, None] + incoming_cut
        clash = np.average(_activity(ending, points)[:, None] & incoming_activity, axis=-1, weights=central)
        if energy:
            return (STEADY_ENERGY_COST * (_energy_costs(ending, points, out_weights)[:, None] + incoming_energy)
                    + STEADY_CLASH_COST * clash + STEADY_DISPLACEMENT_COST * displacement + 0.025 * trim
                    - CUE_WEIGHT * cue + STEADY_PHRASE_CUT_COST * cut)
        levels = outgoing_levels[part]
        out_cost = np.average(np.maximum(0.0, -levels - config.SMART_FADE_ENERGY_DROP_DB), axis=-1, weights=out_weights)
        out_power = 10.0 ** (levels / 10.0) * outgoing_fader
        mixed_level = 10.0 * np.log10(np.maximum(out_power[:, None] + incoming_power, 1e-12))
        deficit = np.maximum(0.0, -mixed_level - config.SMART_FADE_ENERGY_DROP_DB)
        gap = np.mean(deficit, axis=-1)
        deep_gap = np.percentile(deficit * central, 90, axis=-1)
        return (out_cost[:, None] + incoming_cost + MIX_GAP_COST * gap + DEEP_GAP_COST * deep_gap
                + VOCAL_OVERLAP_COST * clash + DENSE_OVERLAP_COST * clash ** 2
                + CUE_DISPLACEMENT_COST * displacement + 0.025 * trim - CUE_WEIGHT * cue + PHRASE_CUT_COST * cut
                + outgoing_quiet[part][:, None])

    def best_entries(energy=steady):
        found = []
        rows = max(1, ENTRY_BLOCK // max(1, incoming.size * share.size))
        for first in range(0, outgoing.size, rows):
            costs = entry_costs(slice(first, first + rows), energy)
            found += [(costs[row, best], float(at), float(incoming[best]))
                      for row, (at, best) in enumerate(zip(outgoing[first:first + rows], costs.argmin(axis=-1)))]
        return found

    def settled(at, entry, runner_ups, classic=False):
        keep_lock, length, source = locked, seconds, source_seconds
        if keep_lock and any(abs(value - anchor - round((value - anchor) / step) * step) > 0.001
                             for value, anchor, step in ((at, plan['mix_at'], step_out), (entry, plan['in_at'], step_in))):
            keep_lock = False
            shorter = min(length, plan.get('fade_seconds', mix.MIN_MIX_SECONDS), incoming_end - entry)
            at, length = at + length - shorter, shorter
            source = length
        simultaneous = _activity(ending, at + length * share) & _activity(starting, entry + source * share)
        clash = float(np.average(simultaneous, weights=central))
        moved = dict(plan, mix_at=round(at, 4), in_at=round(entry, 4), mix_seconds=round(length, 4),
                     resume_at=round(entry + source, 4), swap_at=round(at + length / 2.0, 4),
                     style=plan['style'] if keep_lock else 'fade', beat_seconds=plan.get('beat_seconds') if keep_lock else None,
                     stretch=plan['stretch'] if keep_lock else 1.0, confidence=plan['confidence'] if keep_lock else 'medium',
                     voice={'clash': clash > 0.1, 'overlap': round(clash, 4),
                            'end_margin': round(audible_end - at - length, 4)}, runner_ups=runner_ups)
        moved = _recover(ending, starting, moved, quiet_tail=not classic)
        moved = _later_ending(ending, starting, moved, quiet_tail=not classic)
        if (moved['style'] != 'fade' and 'samples' in ending and 'samples' in starting
                and (abs(moved['mix_at'] - plan['mix_at']) > 0.001 or abs(moved['in_at'] - plan['in_at']) > 0.001)):
            duration = moved['mix_seconds']
            rate = (moved['resume_at'] - moved['in_at']) / duration
            if not mix._in_step(ending['samples'], moved['mix_at'] - ending['at'], starting['samples'],
                                moved['in_at'] - starting['at'], duration, rate, moved['beat_seconds'], VAD_RATE):
                moved = _crossfade_instead(moved, incoming_end)
        if moved['style'] == 'fade' and plan['style'] != 'fade':
            moved = _kept_lock(ending, starting, plan, moved)
        if moved['style'] == 'percussion_mix' and moved['voice']['clash']:
            if mix.enabled('blend'):
                moved['style'] = 'blend'
            else:
                moved = dict(_crossfade_instead(moved, incoming_end), beat_rejection='switched_off')
        if not _whole_bars(plan, moved):
            moved = dict(_crossfade_instead(moved, incoming_end), beat_rejection='bar_phase')
        return dict(moved if classic else _beat_aligned(moved, ending, starting), voice_spans=_song_spans(ending, starting))

    choices = sorted(best_entries(), key=lambda row: row[0])
    _, at, entry = choices[0]
    moved = settled(at, entry, _runner_ups(choices, seconds, step_out), classic=bool(plan.get('classic')))
    if assess and not placements:
        moved['placements'] = []
    elif assess:
        moved['placements'] = _placements(ending, starting, moved)
        if pause := _entry_at_pause(ending, starting, moved):
            moved['placements'].append(pause)
        energy_at, energy_entry = at, entry
        if not steady:
            _, energy_at, energy_entry = min(best_entries(energy=True), key=lambda row: row[0])
            if abs(energy_at - at) > 0.001 or abs(energy_entry - entry) > 0.001:
                energy_cue = dict(settled(energy_at, energy_entry, []), placements=[], alternatives=[],
                                  cue_adjustment='energy_cue')
                moved['placements'].append(_assessed(energy_cue, ending, starting))
        classic = dict(settled(energy_at, energy_entry, [], classic=True), placements=[], alternatives=[],
                       cue_adjustment='classic_cue')
        moved['placements'].append(_assessed(classic, ending, starting))
    moved = _assessed(moved, ending, starting, assess=assess)
    logger.info("Smart crossfade at %.2f s for %.2f s, incoming cue %.2f s, audible tail %.2f s, vocal competition %.2f",
                moved['mix_at'], moved['mix_seconds'], moved['in_at'], moved['voice']['end_margin'], moved['voice']['overlap'])
    return moved


def _crossfade_instead(moved, incoming_end):
    duration = moved['mix_seconds']
    shorter = min(duration, moved.get('fade_seconds', mix.MIN_MIX_SECONDS), incoming_end - moved['in_at'])
    return dict(moved, **mix._handoff('fade', moved['mix_at'] + duration - shorter, moved['in_at'], shorter),
                confidence='medium')


def _kept_lock(ending, starting, plan, moved):
    seconds, source = plan['mix_seconds'], plan['resume_at'] - plan['in_at']
    if (not plan.get('beat_seconds') or plan['mix_at'] < ending['at'] + ending['bounds'][0]
            or plan['mix_at'] + seconds > _finish_limit(plan, ending['at'] + ending['bounds'][1])
            or plan['in_at'] < max(starting['bounds'][0], plan.get('crowd_head_at', 0.0))
            or plan['resume_at'] > starting['bounds'][1]):
        return dict(moved, beat_rejection='audible_cue')
    share = np.linspace(0.0, 1.0, 81)
    both = _activity(ending, plan['mix_at'] + seconds * share) & _activity(starting, plan['in_at'] + source * share)
    clash = float(np.average(both, weights=np.sin(np.pi * share) ** 2))
    if clash > 0.1:
        return dict(moved, beat_rejection='audible_cue')
    return dict(plan, voice={'clash': False, 'overlap': round(clash, 4),
                             'end_margin': round(ending['at'] + ending['bounds'][1] - plan['mix_at'] - seconds, 4)})


def _clear_handoff(ending, starting, option):
    if ending['spans'] is None or starting['spans'] is None:
        return False
    at, entry, seconds = option['mix_at'], option['in_at'], option['mix_seconds']
    end = ending['at'] + ending['bounds'][1]
    if (at < ending['at'] + ending['bounds'][0] or at + seconds > end
            or entry < starting['bounds'][0] or option['resume_at'] > starting['bounds'][1]):
        return False
    outgoing = _activity(ending, at + np.linspace(0, seconds, 21))
    incoming = _activity(starting, np.linspace(entry, option['resume_at'], 21))
    return not (outgoing & incoming).any()


def clear_voice(path_out, path_in, plan, assess=False, hear=None, placements=True):
    try:
        return _moved(path_out, path_in, plan, assess=assess, hear=hear, placements=placements)
    except Exception as exc:
        raise ValueError('The songs could not be checked for an audible crossfade.') from exc

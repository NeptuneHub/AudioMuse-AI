# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Compare finished transition plans using the acoustic checks of Smart Fade.

Inspired by DJustify (arXiv:2610.33434). The current transition is always a
candidate. An optional LLM can advise on the choice among acoustically viable
plans. It receives timings and musical measurements, never audio or lyrics.

Main Features:
* choose_transition renders the original plan and up to two shorter ones (one
  bar shorter on a beat grid), skipping a repeat timing, a lost beat grid, a
  new vocal cut or overlap, and a key clash in the saved profiles. An unlocked
  fade can also try a later cue before a detected crowd tail.
* An alternative stays only if it is no worse than the original on vocal cuts,
  overlap, clipping, beat rejection, level error and level dip (_safe); the
  best is ranked by phrase cuts, then a level and overlap cost.
* If an unlocked fade ends well before its requested cue and still has a deep
  level dip, a later cue can win by improving that dip without hurting vocals.
* Every candidate's voice check reuses the transition's voice.reader, so each
  song is decoded and heard once.
* A mix still dipping RETRY_DIP_DB renders up to RETRY_RENDERS of the voice
  step's runner-up ends (none at its own end); one that cuts the dip by
  RETRY_MIN_GAIN_DB (about the smallest audible level step) with no new cut,
  overlap, lost grid or a level error over RETRY_LEVEL_TOLERANCE_DB worse
  wins (of the smoothest within RETRY_CLOSE_DB, the voice step's favourite).
* With an AI provider, mixes within 0.4 of the best cost may go to the model,
  which has AI_WAIT_SECONDS to answer; busy, timeout or an unknown id keep the
  best. info.planner records what was compared and the AI outcome.
"""

import json
import logging
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextvars import copy_context
from threading import BoundedSemaphore

import config
from . import smart_fade_mix as mix
from .smart_fade_analysis import clashes, region_key, wheel_steps
from .smart_fade_beats import STEADY_SECONDS
from .smart_fade_levels import transition
from . import smart_fade_voice as voice

logger = logging.getLogger(__name__)
AI_WAIT_SECONDS = 0.35
LATE_MIN_TRIM_SECONDS = 18.0
LATE_SEARCH_SECONDS = 2.0
LATE_MIN_DIP_DB = 7.0
LATE_MIN_GAIN_DB = 3.0
LATE_LEVEL_TOLERANCE_DB = 1.5
RETRY_DIP_DB = 4.5
RETRY_MIN_GAIN_DB = 1.0
RETRY_LEVEL_TOLERANCE_DB = 1.0
RETRY_CLOSE_DB = 0.5
RETRY_RENDERS = 2
_ai_slots = BoundedSemaphore(2)
_ai_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-ai')


def _alternatives(plan):
    duration = plan['mix_seconds']
    beat = plan.get('beat_seconds')
    minimum = mix.MIN_BEAT_MIX_SECONDS if beat else mix.MIN_MIX_SECONDS
    step = mix.BAR_BEATS * beat if beat else min(1.5, (duration - minimum) / 2.0)
    if step < 0.5 or duration - step < minimum:
        return []
    ratio = (plan['resume_at'] - plan['in_at']) / duration
    shorter = duration - step
    start = plan['mix_at'] + step
    variants = []
    for advance in (0.0, step * ratio):
        entry = plan['in_at'] + advance
        variant = dict(plan, mix_at=start, in_at=entry, mix_seconds=shorter,
                       resume_at=entry + shorter * ratio, swap_at=start + shorter / 2.0,
                       alternatives=[])
        variants.append(variant)
    if not beat and (crowd_at := plan.get('crowd_tail_at')) is not None:
        finish = min(crowd_at, plan.get('requested_end', crowd_at))
        if finish - start - shorter >= 1.0:
            later = finish - shorter
            variants.append(dict(variants[0], mix_at=later, swap_at=later + shorter / 2.0,
                                 earliest_mix_start=later - 1.0))
    return variants


def _timing(plan):
    return (plan['style'], *(round(plan[key], 2) for key in ('mix_at', 'in_at', 'mix_seconds', 'resume_at')))


def _safe_voice(candidate, baseline):
    return (candidate['phrase_cuts'] <= baseline['phrase_cuts']
            and round(candidate['vocal_overlap'], 4) <= round(baseline['vocal_overlap'], 4) + 0.025)


def _safe(result, baseline, level_tolerance=0.35):
    info, old_info = result['info'], baseline['info']
    quality, old = info['mix_quality'], old_info['mix_quality']
    return (_safe_voice(quality, old)
            and quality['peak'] <= max(1.0, old['peak'])
            and (not info.get('beat_rejection') or bool(old_info.get('beat_rejection')))
            and quality['level_error_db'] <= old['level_error_db'] + level_tolerance
            and quality['level_dip_db'] <= old['level_dip_db'] + 1.0)


def _rank(answer):
    quality = answer['info']['mix_quality']
    cost = quality['level_error_db'] + 0.18 * quality['level_dip_db'] + 5.0 * quality['vocal_overlap']
    return quality['phrase_cuts'], round(cost, 3)


def _late_variant(plan, answer):
    requested = plan.get('requested_end')
    if (requested is None or plan['style'] != 'fade' or plan.get('crowd_tail_at') is not None
            or answer['info']['mix_quality']['level_dip_db'] < LATE_MIN_DIP_DB):
        return None
    finish = min(requested, plan.get('ending_at', requested))
    if finish - plan['mix_at'] - plan['mix_seconds'] < LATE_MIN_TRIM_SECONDS:
        return None
    start = finish - plan['mix_seconds']
    return dict(plan, mix_at=start, swap_at=start + plan['mix_seconds'] / 2.0,
                earliest_mix_start=start - LATE_SEARCH_SECONDS, latest_mix_end=finish,
                selection_reason='later_cue', alternatives=[])


def _runner_variants(plan):
    seconds = plan['mix_seconds']
    finish = plan['mix_at'] + seconds
    return [dict(plan, mix_at=end - seconds, swap_at=end - seconds / 2.0, earliest_mix_start=end - seconds - 0.01,
                 latest_mix_end=end + 0.01, selection_reason='smoother_cue', alternatives=[], runner_ups=[])
            for end in plan.get('runner_ups') or () if abs(end - finish) >= voice.RUNNER_UP_SPACING_SECONDS]


def _key_clash(analysis, candidate):
    return bool(all(analysis) and clashes(
        region_key(analysis[0], candidate['mix_at'], candidate['mix_at'] + candidate['mix_seconds']),
        region_key(analysis[1], candidate['in_at'], candidate['resume_at']),
    ))


def _smoother(paths, plan, answer, prepared, analysis, hear, seen):
    quality = answer['info']['mix_quality']
    candidates = []
    for variant in _runner_variants(plan):
        try:
            candidate = voice.clear_voice(*paths, variant, assess=True, hear=hear)
        except ValueError:
            continue
        timing = _timing(candidate)
        if timing in seen or not _safe_voice(candidate, quality) or _key_clash(analysis, candidate):
            continue
        seen.add(timing)
        candidates.append(candidate)
        if len(candidates) == RETRY_RENDERS:
            break
    if not candidates:
        return None
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-render') as pool:
        futures = [pool.submit(copy_context().run, transition, *paths, candidate, prepared=prepared, assess=True)
                   for candidate in candidates]
    kept = []
    for candidate, future in zip(candidates, futures):
        try:
            result = future.result()
        except ValueError:
            continue
        if (_safe(result, answer, RETRY_LEVEL_TOLERANCE_DB)
                and result['info']['mix_quality']['level_dip_db'] <= quality['level_dip_db'] - RETRY_MIN_GAIN_DB):
            kept.append((candidate, result))
    if not kept:
        return None
    lowest = min(result['info']['mix_quality']['level_dip_db'] for _candidate, result in kept)
    return next(row for row in kept if row[1]['info']['mix_quality']['level_dip_db'] <= lowest + RETRY_CLOSE_DB)


def _on_downbeat(profile, at):
    downbeats = profile.get('downbeats', ()) if profile else ()
    if not len(downbeats) or not 0.0 <= at <= profile['seconds']:
        return None
    index = bisect_left(downbeats, at)
    return any(abs(at - beat) <= STEADY_SECONDS for beat in downbeats[max(0, index - 1):index + 1])


def _cue_context(answer, plan, analysis):
    out_start, in_start = answer['start'], answer['to']['start']
    out_end = plan['mix_at'] + plan['mix_seconds']
    out_profile, in_profile = analysis
    out_key = region_key(out_profile, out_start, out_end) if out_profile else None
    in_key = region_key(in_profile, in_start, answer['to']['continue_from']) if in_profile else None
    return {
        'outgoing_end': round(out_end, 4),
        'beat_lock': (plan['style'] in mix.LOCKED_STYLES and bool(plan.get('beat_seconds'))
                      and not plan.get('beat_rejection')),
        'tempo_from_bpm': plan.get('tempo_from'),
        'tempo_to_bpm': plan.get('tempo_to'),
        'outgoing_on_downbeat': _on_downbeat(out_profile, out_start),
        'incoming_on_downbeat': _on_downbeat(in_profile, in_start),
        'outgoing_end_cue_strength': round(voice._cue_bonus(plan.get('cues_out'), out_end), 3),
        'incoming_cue_strength': round(voice._cue_bonus(plan.get('cues_in'), in_start), 3),
        'outgoing_ending_shape': plan.get('ending'),
        'keys_in_overlap': [' '.join(key) if key else None for key in (out_key, in_key)],
        'key_wheel_distance': wheel_steps(out_key, in_key),
    }


def _ai_prompt(choices):
    from .ai.api import generate_text

    provider = config.AI_MODEL_PROVIDER
    options = {
        'provider': provider,
        'ollama_url': config.OLLAMA_SERVER_URL, 'ollama_model': config.OLLAMA_MODEL_NAME,
        'openai_url': config.OPENAI_SERVER_URL, 'openai_model': config.OPENAI_MODEL_NAME,
        'openai_key': config.OPENAI_API_KEY, 'gemini_key': config.GEMINI_API_KEY,
        'gemini_model': config.GEMINI_MODEL_NAME, 'mistral_key': config.MISTRAL_API_KEY,
        'mistral_model': config.MISTRAL_MODEL_NAME,
    }
    prompt = ('Choose the most natural transition between these two songs. The candidates passed local checks. '
              'Favor complete vocal phrases, steady loudness, and musically effective cues. '
              'Consider when vocals overlap and when the deepest loudness dip occurs, especially near the middle. '
              'Vocal overlap windows and dip times are seconds into the mix. Cue strengths range from 0 to 1 '
              'and account for distance to a detected musical boundary. Favor confirmed beat alignment and '
              'nearby keys on the harmonic wheel. Null indicates no measurement or no dip. '
              'Reply with only the integer id.\n'
              + json.dumps(choices, separators=(',', ':')))
    response = generate_text(prompt, options, skip_delay=True, temperature=0.0, max_tokens=8)
    try:
        return int(response.strip())
    except (AttributeError, ValueError):
        return None


def _start_advice(choices):
    if not _ai_slots.acquire(blocking=False):
        return None
    try:
        future = _ai_pool.submit(_ai_prompt, choices)
    except RuntimeError:
        _ai_slots.release()
        return None
    future.add_done_callback(lambda _: _ai_slots.release())
    return future


def _choose(rendered, use_ai, *, plans=None, analysis=(None, None)):
    winner = min(rendered, key=lambda number: _rank(rendered[number]))
    cuts, cost = _rank(rendered[winner])
    if not use_ai:
        return winner, 'disabled'
    comparable = {}
    for number, answer in rendered.items():
        answer_cuts, answer_cost = _rank(answer)
        if answer_cuts == cuts and answer_cost <= cost + 0.4:
            comparable[number] = dict(id=number, style=answer['type'], out=answer['start'],
                                      duration=answer['duration'], incoming=answer['to']['start'],
                                      **answer['info']['mix_quality'], **answer['info'].get('advice', {}))
    if len(comparable) < 2:
        return winner, 'no_comparable_mix'
    if plans is not None:
        for number, payload in comparable.items():
            payload.update(_cue_context(rendered[number], plans[number], analysis))
    advice = _start_advice(list(comparable.values()))
    if advice is None:
        return winner, 'busy'
    try:
        choice = advice.result(timeout=AI_WAIT_SECONDS)
    except TimeoutError:
        return winner, 'timeout'
    except Exception:
        logger.debug('Smart Fade could not get AI transition advice', exc_info=True)
        return winner, 'unavailable'
    return (choice, 'selected') if choice in comparable else (winner, 'unavailable')


def choose_transition(paths, plan, prepared, analysis, hear=None):
    seen = {_timing(plan)}
    plans = {0: plan}
    pending = {}
    hear = hear or voice.reader()
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-render') as pool:
        original = pool.submit(copy_context().run, transition, *paths, plan, prepared=prepared, assess=True)
        for number, variant in enumerate(_alternatives(plan), 1):
            try:
                candidate = voice.clear_voice(*paths, variant, assess=True, hear=hear)
                timing = _timing(candidate)
                if timing in seen:
                    continue
                seen.add(timing)
                if candidate['mix_at'] + candidate['mix_seconds'] < plan['mix_at'] + plan['mix_seconds'] - 0.5:
                    continue
                if plan.get('beat_seconds') and not candidate.get('beat_seconds'):
                    continue
                if not _safe_voice(candidate, plan) or (candidate.get('beat_rejection') and not plan.get('beat_rejection')):
                    continue
                if _key_clash(analysis, candidate):
                    continue
                pending[number] = pool.submit(copy_context().run, transition, *paths, candidate, prepared=prepared, assess=True)
                plans[number] = candidate
            except ValueError:
                continue
    baseline = original.result()
    rendered = {0: baseline}
    for number, future in pending.items():
        try:
            result = future.result()
        except ValueError:
            continue
        if _safe(result, baseline):
            rendered[number] = result
    winner, ai_status = _choose(rendered, config.AI_MODEL_PROVIDER not in ('', 'NONE'),
                                plans=plans, analysis=analysis)
    answer = rendered[winner]
    late = _late_variant(plans[winner], answer)
    if late is not None:
        try:
            candidate = voice.clear_voice(*paths, late, assess=True, hear=hear)
            timing = _timing(candidate)
            later = candidate['mix_at'] + candidate['mix_seconds']
            earlier = plans[winner]['mix_at'] + plans[winner]['mix_seconds']
            if timing not in seen and later - earlier >= LATE_MIN_TRIM_SECONDS - LATE_SEARCH_SECONDS:
                seen.add(timing)
                result = transition(*paths, candidate, prepared=prepared, assess=True)
                if (_safe(result, answer, LATE_LEVEL_TOLERANCE_DB)
                        and _safe_voice(result['info']['mix_quality'], baseline['info']['mix_quality'])
                        and result['info']['mix_quality']['level_dip_db']
                        <= answer['info']['mix_quality']['level_dip_db'] - LATE_MIN_GAIN_DB):
                    winner = max(plans) + 1
                    plans[winner], rendered[winner] = candidate, result
                    answer = result
        except ValueError:
            pass
    if answer['info']['mix_quality']['level_dip_db'] >= RETRY_DIP_DB:
        smoother = _smoother(paths, plans[winner], answer, prepared, analysis, hear, seen)
        if smoother is not None:
            winner = max(plans) + 1
            plans[winner], rendered[winner] = smoother
            answer = smoother[1]
    answer['info'].pop('advice', None)
    answer['info']['planner'] = {
        'compared': len(seen), 'viable': len(rendered), 'alternative': winner != 0, 'ai': ai_status,
        'original_quality': baseline['info']['mix_quality'],
    }
    return answer

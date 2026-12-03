# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare finished transition plans using the acoustic checks of Smart Fade.

Inspired by DJustify (arXiv:2610.33434). The current transition is always a
candidate. An optional LLM can advise on the choice among acoustically viable
plans. It receives timings and musical measurements, never audio or lyrics.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import BoundedSemaphore

import config
from . import smart_fade_mix as mix
from .smart_fade_analysis import clashes, region_key
from .smart_fade_levels import transition
from .smart_fade_voice import clear_voice

logger = logging.getLogger(__name__)
AI_WAIT_SECONDS = 1.5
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
    return variants


def _timing(plan):
    return (plan['style'], *(round(plan[key], 2) for key in ('mix_at', 'in_at', 'mix_seconds', 'resume_at')))


def _safe(result, baseline):
    info, old_info = result['info'], baseline['info']
    quality, old = info['mix_quality'], old_info['mix_quality']
    return (quality['phrase_cuts'] <= old['phrase_cuts']
            and quality['peak'] <= max(1.0, old['peak'])
            and quality['vocal_overlap'] <= old['vocal_overlap'] + 0.025
            and (not info.get('beat_rejection') or bool(old_info.get('beat_rejection')))
            and quality['level_error_db'] <= old['level_error_db'] + 0.35
            and quality['level_dip_db'] <= old['level_dip_db'] + 1.0)


def _rank(answer):
    quality = answer['info']['mix_quality']
    cost = quality['level_error_db'] + 0.18 * quality['level_dip_db'] + 5.0 * quality['vocal_overlap']
    return quality['phrase_cuts'], round(cost, 3)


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
    prompt = ('Choose the most natural transition between these two songs. Favor complete vocal phrases, '
              'steady loudness, and a musically effective cue. A tracked beat grid is valuable. '
              'The data are measurements from a local render. Reply with only the integer id.\n'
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


def _choose(rendered, use_ai):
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
                                      **answer['info']['mix_quality'])
    if len(comparable) < 2:
        return winner, 'no_comparable_mix'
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


def choose_transition(paths, plan, prepared, analysis):
    baseline = transition(*paths, plan, prepared=prepared, assess=True)
    rendered = {0: baseline}
    seen = {_timing(plan)}
    for number, variant in enumerate(_alternatives(plan), 1):
        try:
            candidate = clear_voice(*paths, variant, assess=True)
            timing = _timing(candidate)
            if timing in seen:
                continue
            seen.add(timing)
            if candidate['mix_at'] + candidate['mix_seconds'] < plan['mix_at'] + plan['mix_seconds'] - 0.5:
                continue
            if plan.get('beat_seconds') and not candidate.get('beat_seconds'):
                continue
            if all(analysis) and clashes(
                region_key(analysis[0], candidate['mix_at'], candidate['mix_at'] + candidate['mix_seconds']),
                region_key(analysis[1], candidate['in_at'], candidate['resume_at']),
            ):
                continue
            result = transition(*paths, candidate, prepared=prepared, assess=True)
        except ValueError:
            continue
        if _safe(result, baseline):
            rendered[number] = result
    winner, ai_status = _choose(rendered, config.AI_MODEL_PROVIDER not in ('', 'NONE'))
    answer = rendered[winner]
    answer['info']['planner'] = {
        'compared': len(seen), 'viable': len(rendered), 'alternative': winner != 0, 'ai': ai_status,
        'original_quality': baseline['info']['mix_quality'],
    }
    return answer

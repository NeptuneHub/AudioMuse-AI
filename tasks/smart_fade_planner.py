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
* choose_transition compares the original with shorter mixes (placed by the
  voice step's energy and clash cost, energy_placement), adjacent vocal
  cues, the voice step's same-length placements and, for an unlocked fade, a
  later cue before a detected crowd tail. It skips repeat timings, lost beat
  grids, new vocal cuts and overlap, and key clashes in the saved profiles.
* An alternative stays only if it is no worse than the original on vocal cuts,
  overlap, clipping and beat rejection (_safe), and on level error and dip
  only when a render has no artifact cost; the best is ranked by phrase
  cuts, then the render's artifact cost plus competing vocals (a level and
  overlap cost when none is given).
* If an unlocked fade ends well before its requested cue and still has a deep
  level dip, a later cue can win by improving that dip without hurting vocals
  or level error.
* Every voice check reuses the transition's voice.reader (one read a song);
  only the plan's own check builds placements.
* The voice step's classic placement (classic_cue, the earlier rules) is
  rendered too, with its two shorter mixes placed by the same rules and
  checked against it (also at a timing refused for the plan), and the pick
  and the classic one also as a crossfade (vocal EQ kept) when an unlocked
  mix chose eq_blend or filter_rise. The audible judge
  (smart_fade_judge.Hearing) hears each render when done, while the rest
  render, also with the fader pair it did not keep; it ranks them all (the
  pick, the safe ones by rank, the unsafe ones): the lowest badness wins, a
  tie keeps the pick.
* A mix still dipping RETRY_DIP_DB renders up to RETRY_RENDERS of the voice
  step's runner-up ends (none at its own end); the best ranked one that
  ranks above the mix and passes the same checks wins.
* Only when the judge hears none, with an AI provider close mixes go to the
  model as a cost-sorted table of named render penalties (hole, jump, both
  prominent, beat and bass overlap, voice cuts) with cue, tempo gap, key and
  crowd evidence, and DJ rules in priority order; a bounded wait, and only an
  eligible candidate may be picked.
"""

import json
import logging
import math
import re
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextvars import copy_context
from threading import BoundedSemaphore

import config
from . import smart_fade_judge as judge
from . import smart_fade_mix as mix
from .smart_fade_analysis import clashes, region_key, wheel_steps
from .smart_fade_beats import STEADY_SECONDS
from .smart_fade_levels import TYPES, hearing_ahead, sharing_decks, transition
from . import smart_fade_voice as voice

logger = logging.getLogger(__name__)
AI_WAIT_SECONDS = 1.5
AI_COST_TOLERANCE = 0.4
AI_DIP_TOLERANCE_DB = 0.5
VOCAL_COMPETITION_TOLERANCE_SECONDS = 0.2
VOCAL_REPAIR_MAX_COMPETITION_SECONDS = 1.5
VOCAL_CUE_HOLE_TOLERANCE_DB = 3.0
RANK_COMPETING_VOCAL_COST = 1.0
VOICE_RETRY_OVERLAP = 0.08
LATE_MIN_TRIM_SECONDS = 18.0
LATE_SEARCH_SECONDS = 2.0
LATE_MIN_DIP_DB = 7.0
LATE_MIN_GAIN_DB = 3.0
LATE_LEVEL_TOLERANCE_DB = 1.5
LATE_EXISTING_COST_TOLERANCE = 0.02
RETRY_DIP_DB = 4.5
RETRY_RENDERS = 2
AI_TEMPO_GAP_PERCENT = 6.0
AI_CONTEXT_KEYS = ('beat_lock', 'key_wheel_distance', 'outgoing_on_downbeat', 'incoming_on_downbeat',
                   'outgoing_end_cue_strength', 'incoming_cue_strength', 'seconds_before_crowd_tail',
                   'seconds_after_crowd_intro', 'outgoing_ending_shape')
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
                       alternatives=[], energy_placement=True)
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


def _past_voice(seconds, step):
    return math.ceil((seconds + voice.FRAME_SECONDS) / step) * step


def _voice_variants(plan):
    """Try an adjacent phrase-preserving cue when shortening alone cannot help."""
    step_out, step_in = voice._steps(plan)
    cut = plan.get('outgoing_voice_at_cut') or {}
    entry = plan.get('incoming_voice_at_entry') or {}
    if cut.get('crosses_cue'):
        end = plan['mix_at'] + plan['mix_seconds']
        end_limit = min(plan.get('requested_end', end + config.SMART_FADE_END_RECOVER_SECONDS),
                        plan.get('crowd_tail_at', math.inf), plan.get('ending_at', math.inf))
        for side, direction in (('continuous_after_s', 1), ('continuous_before_s', -1)):
            shift = _past_voice(cut[side], step_out)
            start = plan['mix_at'] + direction * shift
            finish = start + plan['mix_seconds']
            if shift > config.SMART_FADE_END_RECOVER_SECONDS or start < 0 or (direction > 0 and finish > end_limit):
                continue
            yield dict(plan, mix_at=start, swap_at=plan['swap_at'] + direction * shift, earliest_mix_start=start - 0.01,
                       latest_mix_end=finish + 0.01, alternatives=[],
                       cue_adjustment='vocal_cue')
    if entry.get('crosses_cue') or plan['vocal_overlap'] >= VOICE_RETRY_OVERLAP:
        shift = step_in if plan.get('beat_seconds') else 2.0
        if entry.get('crosses_cue'):
            shift = _past_voice(entry['continuous_before_s'], step_in)
        if shift <= config.SMART_FADE_RECOVER_SECONDS and plan['in_at'] - shift >= plan.get('crowd_head_at', 0.0):
            yield dict(plan, in_at=plan['in_at'] - shift, resume_at=plan['resume_at'] - shift,
                       latest_entry=plan['in_at'] - shift, alternatives=[], cue_adjustment='vocal_cue')


def _safe_voice(candidate, baseline):
    return (candidate['phrase_cuts'] <= baseline['phrase_cuts']
            and round(candidate['vocal_overlap'], 4) <= round(baseline['vocal_overlap'], 4) + 0.025)


def _safe(result, baseline, level_tolerance=0.35, levels=False, *, vocal_repair=False):
    info, old_info = result['info'], baseline['info']
    quality, old = info['mix_quality'], old_info['mix_quality']
    return (_safe_voice(quality, old)
            and quality.get('rendered_voice_cuts', 0) <= old.get('rendered_voice_cuts', math.inf)
            and (_safe_competition(quality, old) or vocal_repair and _repairs_two_cuts(result, baseline))
            and quality['peak'] <= max(1.0, old['peak'])
            and (not info.get('beat_rejection') or bool(old_info.get('beat_rejection')))
            and (not levels and 'artifact_cost' in quality and 'artifact_cost' in old
                 or quality['level_error_db'] <= old['level_error_db'] + level_tolerance
                 and quality['level_dip_db'] <= old['level_dip_db'] + 1.0))


def _safe_competition(candidate, reference):
    a, b = candidate.get('competing_vocals_s'), reference.get('competing_vocals_s')
    return a is None or b is None or a <= b + VOCAL_COMPETITION_TOLERANCE_SECONDS


def _repairs_two_cuts(answer, reference):
    """Allow brief vocal competition when it replaces a cut in a double-cut mix."""
    candidate, old = (value['info']['mix_quality'] for value in (answer, reference))
    return (old.get('rendered_voice_cuts', 0) >= 2
            and candidate.get('rendered_voice_cuts', 2) < old['rendered_voice_cuts']
            and candidate['phrase_cuts'] < old['phrase_cuts']
            and candidate['vocal_overlap'] <= old['vocal_overlap'] / 2.0
            and candidate['competing_vocals_s'] <= VOCAL_REPAIR_MAX_COMPETITION_SECONDS
            and _rank(answer)[1] < _rank(reference)[1])


def _extra_hole_without_saving_a_cut(answer, reference):
    info, old = answer['info'], reference['info']
    if info['mix_quality'].get('rendered_voice_cuts', 0) < old['mix_quality'].get('rendered_voice_cuts', 0):
        return 0.0
    hole = info.get('advice', {}).get('penalties', {}).get('hole_db')
    old_hole = old.get('advice', {}).get('penalties', {}).get('hole_db')
    return None if hole is None or old_hole is None else round(hole - old_hole, 2)


def _rank(answer):
    quality = answer['info']['mix_quality']
    if 'artifact_cost' in quality:
        cost = quality['artifact_cost'] + RANK_COMPETING_VOCAL_COST * quality.get('competing_vocals_s', 0.0)
        return quality['phrase_cuts'], round(cost, 3)
    cost = quality['level_error_db'] + 0.18 * quality['level_dip_db'] + 5.0 * quality['vocal_overlap']
    cost += 0.35 * quality.get('competing_vocals_s', 0.0)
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
                cue_adjustment='later_cue', alternatives=[])


def _rendered_dip_repair(rendered, winner):
    """Reuse a comparable render with a shallower dip before searching later cues."""
    reference = rendered[winner]
    cuts, cost = _rank(reference)
    target_dip = reference['info']['mix_quality']['level_dip_db'] - LATE_MIN_GAIN_DB
    available = []
    for number, answer in rendered.items():
        if number == winner or answer['info']['mix_quality']['level_dip_db'] > target_dip:
            continue
        answer_cuts, answer_cost = _rank(answer)
        if answer_cuts == cuts and answer_cost <= cost + LATE_EXISTING_COST_TOLERANCE and _safe(answer, reference):
            available.append(number)
    return min(available, key=lambda number: _rank(rendered[number]), default=None)


def _runner_variants(plan):
    seconds = plan['mix_seconds']
    finish = plan['mix_at'] + seconds
    earliest = finish - max(0.0, config.SMART_FADE_END_RECOVER_SECONDS)
    return [dict(plan, mix_at=end - seconds, swap_at=end - seconds / 2.0, earliest_mix_start=end - seconds - 0.01,
                 latest_mix_end=end + 0.01, cue_adjustment='smoother_cue', alternatives=[], runner_ups=[])
            for end in plan.get('runner_ups') or ()
            if end >= earliest and abs(end - finish) >= voice.RUNNER_UP_SPACING_SECONDS]


def _classic(paths, plan, analysis, hear):
    placed = next((option for option in plan.get('placements') or () if option.get('cue_adjustment') == 'classic_cue'), None)
    if placed is None:
        return []
    found = [placed]
    end = placed['mix_at'] + placed['mix_seconds']
    for variant in _alternatives(placed):
        try:
            candidate = voice.clear_voice(*paths, dict(variant, classic=True), assess=True, hear=hear, placements=False)
        except ValueError:
            continue
        candidate.pop('classic', None)
        if (candidate['mix_at'] + candidate['mix_seconds'] < end - 0.5
                or (placed.get('beat_seconds') and not candidate.get('beat_seconds'))
                or not _safe_voice(candidate, placed)
                or (candidate.get('beat_rejection') and not placed.get('beat_rejection'))
                or _key_clash(analysis, candidate)):
            continue
        found.append(dict(candidate, cue_adjustment='classic_alternative', placements=[]))
    return found


def _key_clash(analysis, candidate):
    return bool(all(analysis) and clashes(
        region_key(analysis[0], candidate['mix_at'], candidate['mix_at'] + candidate['mix_seconds']),
        region_key(analysis[1], candidate['in_at'], candidate['resume_at']),
    ))


def _smoother(paths, plan, answer, prepared, analysis, hear, seen):
    quality = answer['info']['mix_quality']
    seconds = plan['mix_seconds']
    earliest = plan['mix_at'] + seconds - max(0.0, config.SMART_FADE_END_RECOVER_SECONDS)
    candidates = []
    for variant in _runner_variants(plan):
        try:
            candidate = voice.clear_voice(*paths, variant, assess=True, hear=hear, placements=False)
        except ValueError:
            continue
        timing = _timing(candidate)
        if (timing in seen or abs(candidate['mix_seconds'] - seconds) > 0.001
                or candidate['mix_at'] + seconds < earliest - 0.02 or not _safe_voice(candidate, quality)
                or _key_clash(analysis, candidate)):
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
        if _safe(result, answer) and _rank(result) < _rank(answer):
            kept.append((candidate, result))
    return min(kept, key=lambda row: _rank(row[1]), default=None)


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
    crowd_tail, crowd_head = plan.get('crowd_tail_at'), plan.get('crowd_head_at')
    requested_end = plan.get('requested_end')
    return {
        'outgoing_end': round(out_end, 4),
        'seconds_before_requested_end': None if requested_end is None else round(requested_end - out_end, 2),
        'seconds_before_crowd_tail': None if crowd_tail is None else round(crowd_tail - out_end, 2),
        'seconds_after_crowd_intro': None if crowd_head is None else round(in_start - crowd_head, 2),
        'outgoing_voice_at_cut': plan.get('outgoing_voice_at_cut'),
        'incoming_voice_at_entry': plan.get('incoming_voice_at_entry'),
        'handoff_at_s': answer.get('middle'),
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


def _tempo_gap(plan):
    first, second = plan.get('tempo_from'), plan.get('tempo_to')
    if not first or not second:
        return None
    return round(100.0 * min(abs(first * ratio / second - 1.0) for ratio in (0.5, 1.0, 2.0)), 1)


def _evidence(number, answer, plan, analysis, original):
    quality, advice = answer['info']['mix_quality'], answer['info'].get('advice', {})
    out_end = answer['start'] + answer['duration']
    payload = {
        'id': number, 'kind': answer['type'], 'seconds': round(answer['duration'], 2),
        'out_end_shift_s': round(out_end - original['start'] - original['duration'], 2),
        'in_start_shift_s': round(answer['to']['start'] - original['to']['start'], 2),
        'phrase_cuts': quality['phrase_cuts'], 'competing_vocals_s': quality.get('competing_vocals_s'),
        'voice_cuts': quality.get('rendered_voice_cuts'),
        'level_dip_db': quality['level_dip_db'], **advice.get('penalties', {}),
        'competing_vocal_windows_s': advice.get('competing_vocal_windows_s'),
    }
    if plan is not None:
        context = _cue_context(answer, plan, analysis)
        payload.update({key: context[key] for key in AI_CONTEXT_KEYS}, tempo_gap_percent=_tempo_gap(plan))
    return payload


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
    prompt = ('You are a DJ choosing one rendered transition between two songs. Candidates are sorted by '
              'measured cost, lowest first. Apply these rules in order and stop at the first that clearly separates '
              'them. 1) Fewer voice_cuts and phrase_cuts, then fewer competing_vocals_s. 2) No loudness hole or '
              'jump: lower hole_db, jump_db, thin_db, level_dip_db and silent_s. Favor substantial differences. '
              '3) Without beat_lock, prefer fewer beat_clash_s, which measures competing rhythmic transients. '
              f'With tempo_gap_percent above {AI_TEMPO_GAP_PERCENT:g}, favor fewer both_prominent_s when beat clash is tied. '
              '4) With key_wheel_distance 2 or more, prefer fewer both_prominent_s. 5) Fewer bass_overlap_s. '
              '6) With beat_lock, prefer cuts and entries on downbeats and higher cue strength (0 to 1). '
              '7) Keep music before a crowd tail and after a crowd intro; negative crowd seconds mean crowd audio in '
              'the mix. Shifts are seconds against the original cue. Null means unknown. If no rule clearly '
              'separates them, keep the lowest id. Reply with only the integer id.\n'
              + json.dumps(choices, separators=(',', ':')))
    response = generate_text(prompt, options, skip_delay=True, temperature=0.0, max_tokens=8)
    found = re.fullmatch(r'(?:Candidate\s+)?(?a:(\d+))\.?', response.strip(), re.IGNORECASE) if isinstance(response, str) else None
    return int(found[1]) if found else None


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
    comparable = []
    best_quality = rendered[winner]['info']['mix_quality']
    for number in sorted(rendered, key=lambda number: _rank(rendered[number])):
        answer = rendered[number]
        quality = answer['info']['mix_quality']
        answer_cuts, answer_cost = _rank(answer)
        if (answer_cuts == cuts and answer_cost <= cost + AI_COST_TOLERANCE
                and quality.get('rendered_voice_cuts', 0) <= best_quality.get('rendered_voice_cuts', math.inf)
                and quality['level_dip_db'] <= best_quality['level_dip_db'] + AI_DIP_TOLERANCE_DB
                and _safe_voice(quality, best_quality) and _safe_competition(quality, best_quality)):
            plan = None if plans is None else plans[number]
            comparable.append((number, _evidence(len(comparable), answer, plan, analysis, rendered.get(0, answer))))
    if len(comparable) < 2:
        return winner, 'no_comparable_mix'
    advice = _start_advice([payload for _number, payload in comparable])
    if advice is None:
        return winner, 'busy'
    try:
        choice = advice.result(timeout=AI_WAIT_SECONDS)
    except TimeoutError:
        advice.cancel()
        return winner, 'timeout'
    except Exception:
        logger.debug('Smart Fade could not get AI transition advice', exc_info=True)
        return winner, 'unavailable'
    return (comparable[choice][0], 'selected') if isinstance(choice, int) and 0 <= choice < len(comparable) else (winner, 'unavailable')


def _crossfaded(paths, plan, prepared):
    with mix.switched_on(('vocal_handoff',) if mix.enabled('vocal_handoff') else ()):
        return transition(*paths, plan, prepared=prepared, assess=True)


def _crossfades(paths, plans, rendered, order, prepared, hearing):
    kinds = [number for number in dict.fromkeys([order[0], *(number for number in order
                                                             if plans[number].get('cue_adjustment') == 'classic_cue')])
             if plans[number].get('style') == 'fade'
             and rendered[number]['type'] not in (TYPES['fade'], TYPES['vocal_handoff'])]
    if not kinds:
        return []
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-render') as pool:
        futures = [(number, pool.submit(copy_context().run, _crossfaded, paths, plans[number], prepared)) for number in kinds]
        for _number, future in futures:
            future.add_done_callback(_heard_by(hearing))
    found = []
    for number, future in futures:
        try:
            found.append((number, future.result()))
        except ValueError:
            continue
    return found


def _heard_by(hearing):
    def heard(future):
        if not future.cancelled() and future.exception() is None:
            hearing.hear(future.result())
    return heard


@sharing_decks
def choose_transition(paths, plan, prepared, analysis, hear=None):
    with judge.Hearing(paths) as hearing, hearing_ahead(hearing.prepare):
        return _planned(paths, plan, prepared, analysis, hear, hearing)


def _plan_variant_kept(plan, variant, candidate, analysis):
    lost_tail = plan['mix_at'] + plan['mix_seconds'] - candidate['mix_at'] - candidate['mix_seconds']
    if lost_tail > 0.5 and (variant.get('cue_adjustment') != 'vocal_cue'
                            or lost_tail > config.SMART_FADE_END_RECOVER_SECONDS + 0.01
                            or candidate['phrase_cuts'] >= plan['phrase_cuts']):
        return False
    if plan.get('beat_seconds') and not candidate.get('beat_seconds'):
        return False
    if not _safe_voice(candidate, plan) or (candidate.get('beat_rejection') and not plan.get('beat_rejection')):
        return False
    return not _key_clash(analysis, candidate)


def _planned(paths, plan, prepared, analysis, hear, hearing):
    seen = {_timing(plan)}
    refused = set()
    plans = {0: plan}
    pending = {}
    hear = hear or voice.reader()
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-render') as pool:
        original = pool.submit(copy_context().run, transition, *paths, plan, prepared=prepared, assess=True)
        original.add_done_callback(_heard_by(hearing))
        variants = [*_alternatives(plan), *_voice_variants(plan)]
        for number, variant in enumerate(variants, 1):
            try:
                candidate = voice.clear_voice(*paths, variant, assess=True, hear=hear, placements=False)
                timing = _timing(candidate)
                if timing in seen:
                    continue
                seen.add(timing)
                if not _plan_variant_kept(plan, variant, candidate, analysis):
                    refused.add(timing)
                    continue
                pending[number] = pool.submit(copy_context().run, transition, *paths, candidate, prepared=prepared, assess=True)
                pending[number].add_done_callback(_heard_by(hearing))
                plans[number] = candidate
            except ValueError:
                continue
        placed = [(candidate, True) for candidate in plan.get('placements') or ()
                  if candidate.get('cue_adjustment') != 'classic_cue']
        for candidate, checked in [*placed, *((candidate, False) for candidate in _classic(paths, plan, analysis, hear))]:
            timing = _timing(candidate)
            if ((timing in seen and (checked or timing not in refused))
                    or (checked and (not _safe_voice(candidate, plan) or _key_clash(analysis, candidate)))):
                continue
            seen.add(timing)
            refused.discard(timing)
            number = max([*plans, *pending]) + 1
            plans[number] = candidate
            pending[number] = pool.submit(copy_context().run, transition, *paths, candidate, prepared=prepared, assess=True)
            pending[number].add_done_callback(_heard_by(hearing))
    baseline = original.result()
    rendered, unsafe = {0: baseline}, {}
    for number, future in pending.items():
        try:
            result = future.result()
        except ValueError:
            continue
        vocal_cue = plans[number].get('cue_adjustment') == 'vocal_cue'
        extra_hole = _extra_hole_without_saving_a_cut(result, baseline) if vocal_cue else None
        if (extra_hole is None or extra_hole < VOCAL_CUE_HOLE_TOLERANCE_DB) and _safe(
                result, baseline, vocal_repair=vocal_cue):
            rendered[number] = result
        else:
            unsafe[number] = result
    pauses = [number for number in rendered if plans[number].get('cue_adjustment') == 'vocal_pause']
    if pauses:
        reference = min((value for number, value in rendered.items() if number not in pauses), key=_rank)
        for number in pauses:
            extra_hole = _extra_hole_without_saving_a_cut(rendered[number], reference)
            if extra_hole is None or extra_hole > 0.0:
                unsafe[number] = rendered.pop(number)
    use_ai = config.AI_MODEL_PROVIDER not in ('', 'NONE')
    winner = min(rendered, key=lambda number: _rank(rendered[number]))
    first_winner = winner
    answer = rendered[winner]
    late = _late_variant(plans[winner], answer)
    if late is not None and (repair := _rendered_dip_repair(rendered, winner)) is not None:
        winner, answer, late = repair, rendered[repair], None
    if late is not None:
        try:
            candidate = voice.clear_voice(*paths, late, assess=True, hear=hear, placements=False)
            timing = _timing(candidate)
            later = candidate['mix_at'] + candidate['mix_seconds']
            earlier = plans[winner]['mix_at'] + plans[winner]['mix_seconds']
            if timing not in seen and later - earlier >= LATE_MIN_TRIM_SECONDS - LATE_SEARCH_SECONDS:
                seen.add(timing)
                result = transition(*paths, candidate, prepared=prepared, assess=True)
                if (_safe(result, answer, LATE_LEVEL_TOLERANCE_DB, levels=True)
                        and _safe_voice(result['info']['mix_quality'], baseline['info']['mix_quality'])
                        and ('artifact_cost' not in result['info']['mix_quality'] or _rank(result) <= _rank(answer))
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
    repaired = winner != first_winner
    order = [winner, *sorted((number for number in rendered if number != winner), key=lambda number: _rank(rendered[number])),
             *sorted(unsafe, key=lambda number: _rank(unsafe[number]))]
    heard_from = {**rendered, **unsafe}
    for number, result in _crossfades(paths, plans, heard_from, order, prepared, hearing):
        added = max(plans) + 1
        plans[added], heard_from[added] = plans[number], result
        order.append(added)
    answer, heard = hearing.best([heard_from[number] for number in order])
    if heard is not None:
        winner = order[heard['pick']]
        ai_status = 'judged' if use_ai else 'disabled'
    elif use_ai and not repaired:
        winner, ai_status = _choose(rendered, use_ai, plans=plans, analysis=analysis)
        answer = rendered[winner]
    else:
        ai_status = 'repaired' if use_ai else 'disabled'
    penalties = answer['info'].pop('advice', {}).get('penalties', {})
    for result in heard_from.values():
        result['info'].pop('advice', None)
        result['info']['mix_quality'].pop('artifact_cost', None)
    answer['info']['planner'] = {
        'compared': len(seen), 'viable': len(rendered), 'alternative': winner != 0, 'ai': ai_status,
        'original_quality': baseline['info']['mix_quality'],
    }
    answer['info']['planner'].update({key: penalties[key] for key in ('beat_clash_s', 'hole_db') if key in penalties})
    if heard is not None:
        answer['info']['planner']['judge'] = heard
    selected = plans[winner]
    if spans := selected.get('voice_spans'):
        ranges = ((selected['mix_at'], selected['mix_at'] + selected['mix_seconds']),
                  (selected['in_at'], selected['resume_at']))
        answer['info']['planner']['voice_spans'] = {
            deck: None if found is None else [(round(begin, 4), round(end, 4)) for begin, end in found
                                               if end >= low - 1.0 and begin <= high + 1.0]
            for deck, found, (low, high) in zip(('from', 'to'), spans, ranges)
        }
    if cue_adjustment := selected.get('cue_adjustment'):
        answer['info']['planner']['cue_adjustment'] = cue_adjustment
    return answer

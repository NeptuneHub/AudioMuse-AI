# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the Smart Fade transition planner and its beat source.

Covers tasks.smart_fade_planner and the beat path of tasks.smart_fade_mix
that feeds it, with the beat model and the AI provider stubbed out.

Main Features:
* The CASM decoder turns regular Beat This! logits into evenly spaced beats
  and downbeats
* Saved beat grids are reused without decoding; an unanalyzed track decodes
* The audio gate rejects an alternative with a vocal cut or clipping even
  when its levels are better, and judges levels only without an artifact cost
* The AI may pick only among comparable mixes, and its status is reported;
  it is not asked when the judge ranks the mixes
* Candidate checks share one vocal read of the same window and build no
  placements of their own
* A dipping mix keeps a better ranked runner-up only when it is safe; it
  renders at most two, never one at its own end
* Every shorter alternative asks the voice step for the energy placement
* A shorter mix the plan refused is still rendered as the classic alternative,
  never as a checked placement
* The voice step's classic placement is rendered even where the plan's checks
  would refuse it, its shorter mixes placed by the classic rules and checked
  against it; an unlocked pick that chose eq_blend is also heard as a
  crossfade that keeps the vocal EQ, a vocal handoff is not heard twice
* The audible judge hears every render, the planner's pick first, the safe
  ones by rank, then the unsafe (a clipping one); its pick is the answer (the
  planner's own picks are tested with a judge that keeps the first)
"""

from concurrent.futures import Future
import json

import numpy as np
import pytest

from tasks import smart_fade_beats as beats, smart_fade_mix as mix, smart_fade_planner as planner


class _Hearing:
    def __init__(self, paths, *args, **kwargs):
        self.paths = paths

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def hear(self, answer):
        return None

    def prepare(self, timing):
        return None

    def best(self, answers):
        return planner.judge.best(self.paths, answers)


@pytest.fixture(autouse=True)
def judge_heard(monkeypatch):
    heard = []
    monkeypatch.setattr(planner.judge, 'Hearing', _Hearing)
    monkeypatch.setattr(planner.judge, 'best', lambda paths, answers: (heard.append(list(answers)), (answers[0], None))[1])
    return heard


def test_casm_decodes_existing_beat_this_logits(monkeypatch):
    beat = np.full(601, -6.0)
    beat[::25] = 5.0
    downbeat = np.full_like(beat, -6.0)
    downbeat[::100] = 5.0
    monkeypatch.setattr(beats, 'logits', lambda *args: (beat, downbeat))
    decoded = beats.events(None, beats.RATE)
    assert np.allclose(np.diff(decoded['beats']), 0.5)
    assert np.allclose(np.diff(decoded['downbeats']), 2.0)


def test_casm_reuses_saved_grids_and_decodes_unanalyzed_tracks(monkeypatch):
    beat = np.arange(0.0, 20.0, 0.5)
    profile = {'seconds': 20, 'beats': beat, 'downbeats': beat[::4], 'tones': ['saved key']}
    calls = []

    def decode(*args):
        calls.append(True)
        return {'beats': beat, 'downbeats': beat[::4]}

    monkeypatch.setattr(mix.smart_fade_cache, 'remember', lambda path, profile, measure: measure())
    monkeypatch.setattr(beats, 'legacy_events', decode)
    audio = np.zeros(mix.RATE * 22)
    assert mix._rhythm('song', audio, 0, 20, analysis=profile)['source'] == 'stored_casm'
    assert not calls
    assert mix._rhythm('song', audio, 0, 20)['source'] == 'legacy_peaks'
    assert calls == [True]


def _result(error=1.0, cuts=0, overlap=0.1, peak=0.85):
    return dict(type='beat_mix', start=12, duration=12, to={'start': 0}, info={'mix_quality': {
        'level_error_db': error, 'level_dip_db': 3.0, 'phrase_cuts': cuts,
        'vocal_overlap': overlap, 'peak': peak,
    }})


def test_placement_options_are_rendered_and_the_lowest_artifact_cost_wins(monkeypatch):
    costs = {8.0: 2.0, 9.0: 0.5, 10.0: 0.1, 11.0: 0.2}

    def render(path_out, path_in, plan, *, prepared, assess):
        answer = _result()
        answer.update(type='crossfade', start=plan['mix_at'], duration=plan['mix_seconds'], to={'start': plan['in_at']})
        answer['info']['mix_quality']['artifact_cost'] = costs[plan['in_at']]
        answer['info']['mix_quality']['rendered_voice_cuts'] = int(plan['in_at'] == 11.0)
        return answer

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0)
    later = dict(plan, in_at=9.0, resume_at=19.0, cue_adjustment='placement')
    cutting = dict(plan, in_at=10.0, resume_at=20.0, phrase_cuts=1, cue_adjustment='placement')
    muted = dict(plan, in_at=11.0, resume_at=21.0, cue_adjustment='placement')
    answer = planner.choose_transition(('a', 'b'), dict(plan, placements=[later, cutting, muted]), None, (None, None))
    assert answer['to']['start'] == 9.0
    assert answer['info']['planner']['compared'] == 3
    assert answer['info']['planner']['cue_adjustment'] == 'placement'
    assert 'artifact_cost' not in answer['info']['mix_quality']


def test_the_judge_hears_every_render_the_planned_one_first_and_its_pick_is_the_answer(monkeypatch, judge_heard):
    costs = {8.0: 2.0, 9.0: 0.5, 10.0: 0.1, 11.0: 0.2}

    def render(path_out, path_in, plan, *, prepared, assess):
        answer = _result(peak=1.3 if plan['in_at'] == 10.0 else 0.85)
        answer.update(type='crossfade', start=plan['mix_at'], duration=plan['mix_seconds'], to={'start': plan['in_at']})
        answer['info']['mix_quality']['artifact_cost'] = costs[plan['in_at']]
        return answer

    def heard(paths, answers):
        judge_heard.append(list(answers))
        return answers[1], {'judged': len(answers), 'pick': 1}

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.judge, 'best', heard)
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0)
    placed = [dict(plan, in_at=entry, resume_at=entry + 10.0, cue_adjustment='placement') for entry in (9.0, 10.0, 11.0)]
    answer = planner.choose_transition(('a', 'b'), dict(plan, placements=placed), None, (None, None))
    answers, = judge_heard
    assert [result['to']['start'] for result in answers] == [11.0, 9.0, 8.0, 10.0]
    assert answer is answers[1] and answer['to']['start'] == 9.0
    assert answer['info']['planner']['judge'] == {'judged': 4, 'pick': 1}
    assert answer['info']['planner']['cue_adjustment'] == 'placement' and answer['info']['planner']['alternative']
    assert all('artifact_cost' not in result['info']['mix_quality'] for result in answers)


def test_the_classic_placement_is_rendered_where_the_plan_would_refuse_it_its_shorter_mixes_checked_against_it(
        monkeypatch, judge_heard):
    rendered = []

    def render(path_out, path_in, plan, *, prepared, assess):
        rendered.append((plan['mix_at'], plan['in_at'], plan.get('cue_adjustment')))
        answer = _result()
        answer.update(type='crossfade', start=plan['mix_at'], duration=plan['mix_seconds'], to={'start': plan['in_at']})
        return answer

    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0)
    classic = dict(plan, mix_at=30.0, phrase_cuts=1, cue_adjustment='classic_cue', placements=[])
    asked = []

    def placed(path_out, path_in, variant, *, assess, hear, placements):
        asked.append((variant.get('classic'), placements))
        return dict(variant, phrase_cuts=1 if variant['in_at'] == plan['in_at'] else 2, vocal_overlap=0.0)

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner.voice, 'clear_voice', placed)
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    found = planner._classic(('a', 'b'), dict(plan, placements=[classic]), (None, None), None)
    assert [option['cue_adjustment'] for option in found] == ['classic_cue', 'classic_alternative']
    assert (found[1]['mix_at'], found[1]['mix_seconds'], found[1]['in_at']) == (31.5, 8.5, 8.0)
    assert set(asked) == {(True, False)} and 'classic' not in found[1]
    planner.choose_transition(('a', 'b'), dict(plan, placements=[classic]), None, (None, None))
    assert sorted(rendered) == [(12.0, 8.0, None), (30.0, 8.0, 'classic_cue'), (31.5, 8.0, 'classic_alternative')]
    assert planner._classic(('a', 'b'), plan, (None, None), None) == []


def test_a_shorter_mix_refused_against_the_plan_is_still_rendered_as_the_classic_alternative(monkeypatch, judge_heard):
    rendered = []

    def render(path_out, path_in, plan, *, prepared, assess):
        rendered.append((plan['mix_at'], plan['mix_seconds'], plan.get('cue_adjustment')))
        answer = _result()
        answer.update(type='crossfade', start=plan['mix_at'], duration=plan['mix_seconds'], to={'start': plan['in_at']})
        return answer

    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0)
    classic = dict(plan, mix_at=11.5, cue_adjustment='classic_cue', placements=[])
    same = dict(plan, mix_at=13.0, mix_seconds=8.0, resume_at=16.0, cue_adjustment='placement')
    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda base: [dict(base, mix_at=13.0, mix_seconds=8.0, resume_at=16.0)])
    monkeypatch.setattr(planner.voice, 'clear_voice',
                        lambda path_out, path_in, variant, *, assess, hear, placements: dict(variant))
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    answer = planner.choose_transition(('a', 'b'), dict(plan, placements=[same, classic]), None, (None, None))
    assert sorted(rendered) == [(11.5, 10.0, 'classic_cue'), (12.0, 10.0, None), (13.0, 8.0, 'classic_alternative')]
    assert answer['info']['planner']['compared'] == 3


def test_an_unlocked_pick_that_chose_another_kind_is_also_heard_as_a_crossfade_with_its_vocal_eq(
        monkeypatch, judge_heard):
    handoff = []

    def render(path_out, path_in, plan, *, prepared, assess):
        answer = _result()
        handoff.append(mix.enabled('vocal_handoff'))
        kind = ('eq_blend' if mix.enabled('eq_blend') else
                'vocal_handoff' if mix.enabled('vocal_handoff') and plan['vocal_overlap'] else 'crossfade')
        answer.update(type=kind, start=plan['mix_at'], duration=plan['mix_seconds'], to={'start': plan['in_at']})
        return answer

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    monkeypatch.setattr(planner.config, 'SMART_FADE_EQ_BLEND_ENABLED', True)
    monkeypatch.setattr(planner.config, 'SMART_FADE_VOCAL_HANDOFF_ENABLED', True)
    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0)
    planner.choose_transition(('a', 'b'), plan, None, (None, None))
    answers, = judge_heard
    assert [result['type'] for result in answers] == ['eq_blend', 'crossfade']
    assert answers[1]['start'] == answers[0]['start'] == 12.0 and handoff == [True, True]
    judge_heard.clear()
    planner.choose_transition(('a', 'b'), dict(plan, style='blend', beat_seconds=0.5), None, (None, None))
    assert [result['type'] for result in judge_heard[0]] == ['eq_blend']
    judge_heard.clear()
    monkeypatch.setattr(planner.config, 'SMART_FADE_EQ_BLEND_ENABLED', False)
    planner.choose_transition(('a', 'b'), dict(plan, vocal_overlap=0.6), None, (None, None))
    assert [result['type'] for result in judge_heard[0]] == ['vocal_handoff']


def test_when_the_judge_ranks_the_ai_is_not_asked(monkeypatch, judge_heard):
    def render(path_out, path_in, plan, *, prepared, assess):
        answer = _result()
        answer.update(type='crossfade', start=plan['mix_at'], duration=plan['mix_seconds'], to={'start': plan['in_at']})
        return answer

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.judge, 'best', lambda paths, answers: (answers[1], {'judged': len(answers), 'pick': 1}))
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'OLLAMA')
    monkeypatch.setattr(planner, '_start_advice', lambda choices: pytest.fail('the judge already ranked the mixes'))
    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0)
    later = dict(plan, in_at=9.0, resume_at=19.0, cue_adjustment='placement')
    answer = planner.choose_transition(('a', 'b'), dict(plan, placements=[later]), None, (None, None))
    assert answer['to']['start'] == 9.0 and answer['info']['planner']['ai'] == 'judged'


def test_audio_gate_rejects_vocal_cuts_and_clipping_even_with_better_levels():
    before = _result()
    assert not planner._safe(_result(error=0.2, cuts=1), before)
    assert not planner._safe(_result(error=0.2, peak=1.01), before)
    assert planner._safe(_result(error=0.2), before)
    assert not planner._safe(_result(error=2.0), before)
    costed, before_costed = _result(error=2.0), _result()
    costed['info']['mix_quality']['artifact_cost'] = 1.0
    before_costed['info']['mix_quality']['artifact_cost'] = 2.0
    assert planner._safe(costed, before_costed)


@pytest.mark.parametrize('previous_cuts, expected_entry', [(0, 8.0), (1, 9.0)])
@pytest.mark.parametrize('cue, hole', [('vocal_pause', 0.8), ('vocal_cue', 4.0)])
def test_vocal_repair_cannot_deepen_a_level_hole_without_saving_a_cut(monkeypatch, previous_cuts, expected_entry, cue, hole):
    def render(path_out, path_in, plan, *, prepared, assess):
        pause = plan['in_at'] == 9.0
        answer = _result()
        answer['to']['start'] = plan['in_at']
        answer['info']['mix_quality'].update(artifact_cost=1.0 if pause else 2.0,
                                             rendered_voice_cuts=0 if pause else previous_cuts)
        answer['info']['advice'] = {'penalties': {'hole_db': hole if pause else 0.2}}
        return answer

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0)
    pause = dict(plan, in_at=9.0, resume_at=19.0, cue_adjustment=cue)
    answer = planner.choose_transition(('a', 'b'), dict(plan, placements=[pause]), None, (None, None))
    assert answer['to']['start'] == expected_entry


def test_double_cut_repair_allows_brief_competition_when_both_vocal_measures_improve():
    before = _result(cuts=2, overlap=0.26)
    repaired = _result(cuts=1, overlap=0.04)
    before['info']['mix_quality'].update(artifact_cost=9.0, rendered_voice_cuts=2, competing_vocals_s=0.0)
    repaired['info']['mix_quality'].update(artifact_cost=4.0, rendered_voice_cuts=1, competing_vocals_s=1.3)
    assert not planner._safe(repaired, before)
    assert planner._safe(repaired, before, vocal_repair=True)
    repaired['info']['mix_quality']['competing_vocals_s'] = 1.6
    assert not planner._safe(repaired, before, vocal_repair=True)


def test_deep_dip_uses_an_already_rendered_similar_mix(monkeypatch):
    seen = []

    def render(path_out, path_in, plan, *, prepared, assess):
        seen.append(plan['in_at'])
        alternative = plan['in_at'] == 9.0
        answer = dict(_result(), type='crossfade')
        answer['to']['start'] = plan['in_at']
        answer['info']['mix_quality'].update(artifact_cost=3.005 if alternative else 3.0,
                                             level_dip_db=4.0 if alternative else 8.0)
        return answer

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    plan = dict(mix._handoff('fade', 12.0, 8.0, 10.0), phrase_cuts=0, vocal_overlap=0.0, requested_end=50.0)
    placement = dict(plan, in_at=9.0, resume_at=19.0, cue_adjustment='placement')
    answer = planner.choose_transition(('a', 'b'), dict(plan, placements=[placement]), None, (None, None))
    assert answer['to']['start'] == 9.0
    assert sorted(seen) == [8.0, 9.0]


def test_llm_can_choose_only_among_comparable_results(monkeypatch):
    def reply(index):
        value = Future()
        value.set_result(index)
        return value

    options = {0: _result(error=1.0), 1: _result(error=1.2), 2: _result(error=2.0)}
    monkeypatch.setattr(planner, '_start_advice', lambda choices: reply(1))
    assert planner._choose(options, True) == (1, 'selected')
    monkeypatch.setattr(planner, '_start_advice', lambda choices: reply(2))
    assert planner._choose(options, True) == (0, 'unavailable')
    assert planner._choose(options, False) == (0, 'disabled')


def test_llm_cannot_restore_more_audible_vocal_competition(monkeypatch):
    options = {0: _result(error=1.0), 1: _result(error=1.0)}
    options[0]['info']['mix_quality']['competing_vocals_s'] = 1.0
    options[1]['info']['mix_quality']['competing_vocals_s'] = 1.3
    monkeypatch.setattr(planner, '_start_advice', lambda choices: pytest.fail('Only one eligible mix'))
    assert planner._choose(options, True) == (0, 'no_comparable_mix')


def test_llm_ids_follow_prompt_order(monkeypatch):
    options = {0: _result(error=1.1), 4: _result(error=1.0)}

    def reply(choices):
        assert [row['id'] for row in choices] == [0, 1]
        value = Future()
        value.set_result(1)
        return value

    monkeypatch.setattr(planner, '_start_advice', reply)
    assert planner._choose(options, True) == (0, 'selected')


def test_llm_receives_cue_context_for_each_rendered_candidate(monkeypatch):
    from tasks.ai import api

    def generate(prompt, options, **kwargs):
        instruction, payload = prompt.split('\n', 1)
        assert 'beat_clash_s' in instruction and 'lowest id' in instruction
        captured.extend(json.loads(payload))
        return 'Candidate 2.'

    def render(path_out, path_in, plan, *, prepared, assess):
        answer = _result(error=1.0 if plan['in_at'] == 0.0 else 1.2)
        answer.update(start=plan['mix_at'], duration=plan['mix_seconds'],
                      to={'start': plan['in_at'], 'continue_from': plan['resume_at']})
        answer['info']['advice'] = {'deepest_dip_at_s': 6.5, 'vocal_overlap_windows_s': [[4.5, 5.0]],
                                   'penalties': {'hole_db': 0.4, 'both_prominent_s': 1.5, 'beat_clash_s': 0.5}}
        return answer

    captured = []
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'OLLAMA')
    monkeypatch.setattr(planner, 'AI_WAIT_SECONDS', 2.0)
    monkeypatch.setattr(api, 'generate_text', generate)
    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner.voice, 'clear_voice', lambda *args, **kwargs: args[2])
    plan = dict(mix._handoff('blend', 12.0, 0.0, 14.0, beat=0.5), phrase_cuts=0, vocal_overlap=0.1,
                tempo_from=120, tempo_to=120, cues_in=[[0.0, 0.35], [2.0, 0.86]], cues_out=[[26.0, 0.7]],
                ending='steady', crowd_tail_at=28.0, requested_end=30.0,
                outgoing_voice_at_cut={'crosses_cue': False, 'continuous_before_s': 0.0, 'continuous_after_s': 0.0})
    profiles = tuple(
        {'seconds': 40.0, 'downbeats': list(range(0, 40, 2)), 'tones': [[note, 'major', 0.5]] * 12}
        for note in ('C', 'G')
    )

    answer = planner.choose_transition(('a', 'b'), plan, None, profiles)

    baseline, shorter, later_entry = captured
    assert [choice['id'] for choice in captured] == [0, 1, 2]
    assert [choice['incoming_cue_strength'] for choice in captured] == [0.35, 0.35, 0.86]
    assert later_entry['beat_lock'] and later_entry['incoming_on_downbeat'] and later_entry['outgoing_on_downbeat']
    assert later_entry['key_wheel_distance'] == 1
    assert later_entry['outgoing_end_cue_strength'] == 0.7
    assert later_entry['outgoing_ending_shape'] == 'steady'
    assert later_entry['seconds_before_crowd_tail'] == 2.0
    assert later_entry['tempo_gap_percent'] == 0.0
    assert later_entry['hole_db'] == 0.4 and later_entry['both_prominent_s'] == 1.5
    assert later_entry['beat_clash_s'] == 0.5
    assert 'deepest_dip_at_s' not in later_entry and 'vocal_overlap_windows_s' not in later_entry
    assert baseline['out_end_shift_s'] == shorter['out_end_shift_s'] == 0.0
    assert shorter['seconds'] == baseline['seconds'] - 2.0
    assert later_entry['in_start_shift_s'] == 2.0 and baseline['in_start_shift_s'] == 0.0
    assert answer['to']['start'] == 2.0
    assert answer['info']['planner']['ai'] == 'selected'
    assert 'advice' not in answer['info']


def test_candidate_checks_share_identical_vocal_windows(monkeypatch):
    requested = []

    def heard(path, start, duration):
        requested.append((path, start, duration))

    def clear_voice(path_out, path_in, plan, *, assess, hear, placements):
        assert placements is False
        hear(path_out, 10.0, 40.0)
        return plan

    monkeypatch.setattr(planner.voice, '_heard', heard)
    monkeypatch.setattr(planner.voice, 'clear_voice', clear_voice)
    monkeypatch.setattr(planner, 'transition', lambda *args, **kwargs: _result())
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    plan = dict(mix._handoff('blend', 12.0, 0.0, 14.0, beat=0.5), phrase_cuts=0, vocal_overlap=0.1)

    result = planner.choose_transition(('a', 'b'), plan, None, (None, None))

    assert requested == [('a', 10.0, 40.0)]
    assert result['info']['planner']['compared'] == 3


def test_crowd_tail_adds_a_short_later_option_bounded_by_the_requested_end():
    plan = dict(mix._handoff('fade', 20.0, 1.0, 7.5), crowd_tail_at=32.0, requested_end=31.0)
    _, _, later = planner._alternatives(plan)
    assert later['mix_at'] + later['mix_seconds'] == 31.0
    assert later['earliest_mix_start'] == later['mix_at'] - 1.0
    assert later['in_at'] == plan['in_at']
    assert len(planner._alternatives(dict(plan, crowd_tail_at=28.0))) == 2


def test_every_shorter_alternative_asks_for_the_energy_placement():
    for plan in (dict(mix._handoff('fade', 20.0, 1.0, 7.5), crowd_tail_at=32.0, requested_end=31.0),
                 mix._handoff('blend', 12.0, 0.0, 14.0, beat=0.5)):
        variants = planner._alternatives(plan)
        assert variants and all(variant['energy_placement'] is True for variant in variants)
        assert 'energy_placement' not in plan


def test_voice_retry_tries_to_finish_phrase_and_respects_crowd_boundary():
    plan = dict(mix._handoff('fade', 20.0, 6.0, 8.0), requested_end=32.0, crowd_tail_at=30.0,
                outgoing_voice_at_cut={'crosses_cue': True, 'continuous_after_s': 1.2, 'continuous_before_s': 0.6},
                incoming_voice_at_entry={'crosses_cue': True, 'continuous_before_s': 0.7}, vocal_overlap=0.1)

    finish_phrase, avoid_phrase, restore_entry = planner._voice_variants(plan)
    assert all(variant['cue_adjustment'] == 'vocal_cue' and 'selection_reason' not in variant
               for variant in (finish_phrase, avoid_phrase, restore_entry))
    assert finish_phrase['mix_at'] == 21.5 and finish_phrase['swap_at'] == 25.5
    assert avoid_phrase['mix_at'] == 19.0
    assert restore_entry['latest_entry'] == 5.0
    bounded = list(planner._voice_variants(dict(plan, crowd_tail_at=29.0)))
    assert [variant['mix_at'] for variant in bounded] == [19.0, 20.0]


@pytest.mark.parametrize('late_cuts, late_cost, expected_start',
                         [(0, 2.0, 40.0), (1, 2.0, 12.0), (0, 8.0, 12.0)])
def test_later_cue_keeps_more_music_when_it_reduces_a_deep_dip_without_cutting_a_phrase(
        monkeypatch, late_cuts, late_cost, expected_start):
    def render(path_out, path_in, plan, *, prepared, assess):
        later = plan['mix_at'] == 40.0
        answer = _result(error=2.3 if later else 1.0, cuts=late_cuts if later else 0)
        answer.update(type='crossfade', start=plan['mix_at'], duration=plan['mix_seconds'])
        answer['info']['mix_quality'].update(level_dip_db=4.0 if later else 9.0,
                                             artifact_cost=late_cost if later else 3.0)
        if 'selection_reason' in plan:
            answer['info']['selection_reason'] = plan['selection_reason']
        return answer

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.voice, 'clear_voice', lambda *args, **kwargs: args[2])
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'OLLAMA')
    monkeypatch.setattr(planner, '_start_advice', lambda _: pytest.fail('A repaired mix should keep its better cue'))
    plan = dict(mix._handoff('fade', 12.0, 1.0, 10.0), phrase_cuts=0, vocal_overlap=0.1, requested_end=50.0)
    answer = planner.choose_transition(('a', 'b'), plan, None, (None, None))
    assert answer['start'] == expected_start
    assert 'selection_reason' not in answer['info']
    repaired = expected_start == 40.0
    assert answer['info']['planner']['ai'] == ('repaired' if repaired else 'no_comparable_mix')
    assert answer['info']['planner'].get('cue_adjustment') == ('later_cue' if repaired else None)


@pytest.mark.parametrize('first_dip, runner_cost, expected_start, compared',
                         [(6.0, 3.0, 10.0, 3), (4.6, 3.0, 10.0, 3), (4.0, 3.0, 12.0, 1), (6.0, 6.0, 12.0, 3)])
def test_a_dipping_mix_tries_the_voice_runner_ups_and_keeps_a_better_ranked_safe_one(
        monkeypatch, first_dip, runner_cost, expected_start, compared):
    quality = {12.0: (first_dip, 1.0, 5.0, 0), 12.5: (0.5, 1.0, 1.0, 0), 10.0: (3.4, 2.5, runner_cost, 0),
               9.0: (3.0, 1.9, runner_cost - 1.0, 1), 16.0: (0.5, 1.0, 1.0, 0), 5.0: (0.5, 1.0, 1.0, 0)}

    def render(path_out, path_in, plan, *, prepared, assess):
        dip, error, cost, voice_cuts = quality[plan['mix_at']]
        answer = _result(error=error)
        answer.update(type='crossfade', start=plan['mix_at'], duration=plan['mix_seconds'])
        answer['info']['mix_quality'].update(level_dip_db=dip, artifact_cost=cost, rendered_voice_cuts=voice_cuts)
        return answer

    monkeypatch.setattr(planner, 'transition', render)
    monkeypatch.setattr(planner, '_alternatives', lambda plan: [])
    monkeypatch.setattr(planner.voice, 'clear_voice', lambda *args, **kwargs: args[2])
    monkeypatch.setattr(planner.config, 'AI_MODEL_PROVIDER', 'NONE')
    monkeypatch.setattr(planner.config, 'SMART_FADE_END_RECOVER_SECONDS', 4.0)
    plan = dict(mix._handoff('fade', 12.0, 1.0, 10.0), phrase_cuts=0, vocal_overlap=0.1,
                runner_ups=[22.5, 15.0, 20.0, 19.0, 26.0])
    answer = planner.choose_transition(('a', 'b'), plan, None, (None, None))
    assert answer['start'] == expected_start
    assert answer['info']['planner']['compared'] == compared
    assert answer['info']['planner'].get('cue_adjustment') == ('smoother_cue' if expected_start == 10.0 else None)

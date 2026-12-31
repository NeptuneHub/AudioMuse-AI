# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The form of a chat request: its checks and the plan it becomes.

No AI is asked. A form is written by hand and a small made-up library stands in
for the database, so a broken check or conversion shows up on every push.

Main Features:
* read_form takes broken, wrapped and partial answers; the shape and the examples of the prompt fit each other
* check_form drops what the request does not say, joins, repeats and contradictions
* every box and every role gives the right plan, stated with the facts of test.live.chat_bench
* names: a typo, a missing song, album, artist or journey end, the wrong kind, a library that cannot be read,
  a song called like its album, a title typed beside its artist, a title and an artist given apart,
  a topic filed as a title
* several wishes: a sound and a topic put the songs similar to a name in order and never add songs
* the model's English sentence fills empty boxes only, never one the model filled
* no answer, or no song found: the played music alone, then the words as typed
* the log lines are the ones the chat page looks for, read from templates/chat.html
* the saved answers of real models (test/live/chat_answers.json) that were right still give a right plan
"""

import datetime
import json
import os
import re

import pytest

import config
from tasks import mcp_helper
from tasks.ai import api, calibration, planner, prompts, request_form, rerank, tool_impl, tools
from test.live import chat_bench

SONGS = {
    'Song 1': 'Artist A', 'Song 2': 'Artist B', 'Song One': 'Artist A', 'Tune Two': 'Band B', 'The Zyxw Qrst': 'Artist A',
    'Slow Zyxw Qrst': 'Band B', 'By the Wayside': 'Artist C',
}
ARTISTS = ('Artist A', 'Artist B', 'Artist C', 'Band B')
ALBUM = {'album': 'Album X', 'artist': 'Artist A', 'shared': False}
FEMALE = ['female vocalists', 'female vocalist']


def _written(wanted, names):
    return next((name for name in names if sorted(name.lower()) == sorted((wanted or '').lower())), None)


@pytest.fixture(autouse=True)
def library(monkeypatch):
    def find_artist(_conn, name, logs):
        found = _written(name, ARTISTS)
        if found != name:
            logs.append(f"Artist '{name}' read as '{found}'" if found else f"Artist '{name}' is not in the library")
        return found

    def find_song(_conn, title, artist, logs):
        own = [{'title': song, 'author': name} for song, name in SONGS.items() if name == _written(artist, ARTISTS)]
        found = _written(title, SONGS) or (tool_impl._song_named_in(title, own) or {}).get('title')
        if not found or (artist and _written(artist, ARTISTS) != SONGS[found]):
            logs.append(f"Song '{title}' is not in the library")
            return None
        return {'item_id': found, 'title': found, 'author': SONGS[found]}

    def find_album(_conn, title, artist, logs):
        found = _written(title, [ALBUM['album'], 'The Zyxw Qrst'])
        if not found or (artist and _written(artist, ARTISTS) != ALBUM['artist']):
            logs.append(f"Album '{title}' is not in the library")
            return None
        return {**ALBUM, 'album': found}

    monkeypatch.setattr(mcp_helper, 'get_db_connection', lambda: _Closing())
    monkeypatch.setattr(tool_impl, '_find_artist', find_artist)
    monkeypatch.setattr(tool_impl, '_resolve_song_row', find_song)
    monkeypatch.setattr(tool_impl, '_find_album', find_album)
    monkeypatch.setattr(tool_impl, '_artist_titles', lambda _conn, artist: [s for s, name in SONGS.items() if name == artist])
    monkeypatch.setattr(tool_impl, '_artists_named', lambda _conn, names: [
        (name, _written(name, ARTISTS)) for name in names if _written(name, ARTISTS)])
    monkeypatch.setattr(tool_impl, '_album_songs', lambda *_args: [
        {'title': 'Song 3', 'author': 'Artist A'}, {'title': 'Song 4', 'author': 'Artist A'}])
    monkeypatch.setattr(tool_impl, '_seed_profile', lambda _seeds: {'energy': 0.5, 'tempo': 120.0})
    monkeypatch.setattr(calibration, 'energy_to_norm', lambda raw: raw)
    monkeypatch.setattr('tasks.clap_steering.concept_terms', lambda: ['piano', 'viola'])
    monkeypatch.setattr(config, 'CLAP_ENABLED', True)
    monkeypatch.setattr(config, 'LYRICS_ENABLED', True)


class _Closing:
    def close(self):
        pass


def _name(words, role='similar', kind='artist', title='', artist=None):
    artist = words if artist is None and kind == 'artist' else artist or ''
    return {'words': words, 'kind': kind, 'title': title, 'artist': artist, 'role': role}


def _limit(field, words, value=None, **span):
    return {'field': field, 'words': words, **(span or {'value': value})}


def _journey(start, end):
    return {'start': dict(zip(('title', 'artist'), start)), 'end': dict(zip(('title', 'artist'), end))}


def _checked(request, **boxes):
    return request_form.check_form(request_form.read_form(json.dumps({'english': '', **boxes})), request)


def _drive(steps):
    try:
        while True:
            next(steps)
    except StopIteration as stop:
        return stop.value


def _asked(monkeypatch, request, boxes, logs, answer=None):
    reply = {'answer': json.dumps({'english': '', **boxes})} if answer is None else answer
    monkeypatch.setattr(api, 'fill_form', lambda *_args: reply)
    return planner.read_request(request, {}, logs, {'year_max': 2026, 'has_ratings': True})


def _plan(monkeypatch, request, logs=None, **boxes):
    seen = {}

    def keep(plan, _ai_config, _log_messages, **_options):
        seen['plan'] = plan
        yield
        return {'songs': [{'item_id': 'a'}], 'song_sources': {}, 'tools_used_history': [],
                'tool_execution_summary': [], 'detected_min_rating': None}

    logs = [] if logs is None else logs
    monkeypatch.setattr(planner, '_execute_plan', keep)
    asked = _asked(monkeypatch, request, boxes, logs)
    context = {'has_ratings': True}
    _drive(planner.run_request(asked, {}, logs, library_context=context, target_song_count=30))
    plan = seen['plan']
    facts = chat_bench.facts_of(plan.primaries, plan.refine, plan.filter, asked['wishes'])
    facts.pop(planner.EXACT_TEMPO_KEY, None)
    facts.pop('seeds', None)
    return {fact: value for fact, value in facts.items() if value is not False}, plan, logs


def _facts(monkeypatch, request, **boxes):
    return _plan(monkeypatch, request, **boxes)[0]


def _run(monkeypatch, request, search, boxes, answer=None, count=3):
    monkeypatch.setattr(tools, 'execute_mcp_tool', search)
    monkeypatch.setattr(tool_impl, '_fetch_pool_features', lambda ids: {i: {'mood_vector': ''} for i in ids})
    monkeypatch.setattr(calibration, 'concept_percentiles', lambda ids, terms: {i: {} for i in ids})
    logs = []
    asked = _asked(monkeypatch, request, boxes, logs, answer)
    return _drive(planner.run_request(asked, {}, logs, target_song_count=count)), logs


class TestReadForm:
    def test_missing_boxes_become_empty_and_broken_values_are_dropped(self):
        form = request_form.read_form(json.dumps({
            'styles': ['rock', None, ['x'], ''], 'singer': 'robot', 'famous': 'true', 'years': {'from': '1990'},
            'limits': [{'field': 'bpm', 'from': '120', 'to': 1e999}, {'field': 'volume', 'value': 3}, 'x'],
            'names': [{'artist': 'Artist A'}], 'only_others': None, 'lyrics': 'a' * 500,
        }))
        assert form['styles'] == ['rock'] and form['singer'] == 'any' and form['famous'] is True
        assert form['years'] == {'words': '', 'from': 1990, 'to': 0}
        assert form['limits'] == [{'words': '', 'field': 'bpm', 'from': 120, 'to': 0}]
        assert form['names'] == [{'words': '', 'kind': None, 'title': '', 'artist': 'Artist A', 'role': None}]
        assert form['only_others'] == {'value': False, 'words': ''} and len(form['lyrics']) == 120
        assert form.keys() == request_form.blank_form().keys()

    @pytest.mark.parametrize('answer', [
        'Here it is:\n```json\n{"english": "x"}\n```', '<think>{"a": 1}</think>{"english": "x"}',
        '{"styles": []} then I corrected it: {"english": "x"}', '{broken {"english": "x"} trailing',
    ])
    def test_text_around_the_form_is_ignored_and_the_last_form_counts(self, answer):
        assert request_form.read_form(answer)['english'] == 'x'

    @pytest.mark.parametrize('answer', [
        '', 'I cannot do that', '{"tool_calls": []}', '[]', '{"english": "cut',
        pytest.param('{"names": ' + '[' * 100000, id='brackets without an end'),
    ])
    def test_an_answer_without_a_form_is_no_form(self, answer):
        assert request_form.read_form(answer) is None

    def test_the_examples_of_the_prompt_are_complete_forms(self):
        prompt = prompts.build_request_form_prompt('calm songs', request_form.blank_form())
        examples = [json.loads(line) for line in prompt.splitlines() if line.startswith('{')]
        assert len(examples) == 4
        for example in examples:
            assert request_form.read_form(json.dumps(example)) == example
            assert list(example) == list(request_form.FORM['properties'])

    def test_every_box_and_every_field_of_a_limit_is_explained_in_the_prompt(self):
        prompt = prompts.build_request_form_prompt('calm songs', request_form.blank_form())
        assert all(f'\n{box}: ' in prompt for box in request_form.FORM['properties'])
        fields = [shape['properties']['field']['enum'][0]
                  for shape in request_form.FORM['properties']['limits']['items']['anyOf']]
        assert all(f'\n  {field} = ' in prompt for field in fields)
        assert set(fields) == set(request_form._LIMIT_LINES)
        assert prompt.endswith('Request: "calm songs"\nJSON:')

    def test_the_shape_is_one_every_provider_accepts(self):
        def objects(shape):
            if isinstance(shape, dict):
                if shape.get('type') == 'object':
                    yield shape
                for value in shape.values():
                    yield from objects(value)
            elif isinstance(shape, list):
                for value in shape:
                    yield from objects(value)

        assert 'oneOf' not in json.dumps(request_form.FORM)
        for shape in objects(request_form.FORM):
            assert shape['additionalProperties'] is False and shape['required'] == list(shape['properties'])


class TestCheckForm:
    def test_only_what_the_request_says_stays(self):
        form = _checked(
            'calm songs like Artsit A', names=[_name('Artist A'), _name('Band Q')],
            years={'words': 'from the 90s', 'from': 1990, 'to': 1999}, origin={'words': 'French', 'value': 'France'},
            limits=[_limit('energy', 'calm', 'low'), _limit('songs', '20 songs', 20)], styles=['jazz'], no_styles=['folk'],
        )
        assert [name['artist'] for name in form['names']] == ['Artist A']
        assert not form['years'] and not form['origin'] and not form['styles'] and not form['no_styles']
        assert [limit['field'] for limit in form['limits']] == ['energy']

    def test_a_style_may_be_in_the_english_sentence_only(self):
        assert _checked('musica classica', english='Classical music', styles=['classical'])['styles'] == ['classical']

    def test_a_refused_style_is_not_a_wanted_one(self):
        form = _checked('rock but no metal', styles=['rock', 'Metal'], no_styles=['metal'])
        assert form['styles'] == ['rock'] and form['no_styles'] == ['metal']

    def test_an_entry_without_a_name_uses_its_words(self):
        [name] = _checked('more Artist A', names=[_name('Artist A', artist='')])['names']
        assert (name['kind'], name['artist']) == ('artist', 'Artist A')

    def test_an_entry_without_a_name_is_no_name_when_the_form_says_more(self):
        form = _checked('the albums I added this week', names=[_name('the albums I added', 'play', 'album')],
                        limits=[_limit('added_days', 'added this week', 7)])
        assert form['names'] == [] and [limit['field'] for limit in form['limits']] == ['added_days']

    def test_a_name_counts_by_itself_when_its_quote_was_translated(self):
        form = _checked('canzoni come Artist A', names=[_name('something in the vein of them', artist='Artist A')])
        assert [name['artist'] for name in form['names']] == ['Artist A']
        assert _checked('canzoni allegre', names=[_name('in the vein of them', artist='Artist A')])['names'] == []

    def test_the_words_for_other_artists_are_no_name(self):
        others = {'value': True, 'words': 'but not them'}
        form = _checked('like Artist A but not them', only_others=others,
                        names=[_name('Artist A'), _name('but not them', 'skip', artist='them')])
        assert [name['artist'] for name in form['names']] == ['Artist A'] and form['only_others'] is True

    def test_similar_artists_without_a_name_are_similar_to_the_played_one(self):
        form = _checked('songs by Artist A and similar artists', names=[
            _name('Artist A', 'play'), _name('similar artists', artist='')])
        assert [(name['artist'], name['role']) for name in form['names']] == [('Artist A', 'similar')]

    def test_music_next_to_a_refused_artist_is_similar_not_their_own(self):
        names = [_name('Artist A', 'play'), _name('Band B', 'skip')]
        assert [name['role'] for name in _checked('Artist A stuff, not Band B', names=names)['names']] == ['similar', 'skip']
        album = [_name('Album X', 'play', 'album', 'Album X'), _name('Band B', 'skip')]
        assert [name['role'] for name in _checked('Album X, no Band B', names=album)['names']] == ['play', 'skip']

    @pytest.mark.parametrize('request_text', ['Song 1 by Artist A', 'Artist A - Song 1', 'Song 1 dei Artist A'])
    def test_a_title_next_to_an_artist_is_one_song(self, request_text):
        form = _checked(request_text, names=[_name('Song 1', kind='song', title='Song 1'), _name('Artist A')])
        assert [(n['kind'], n['title'], n['artist']) for n in form['names']] == [('song', 'Song 1', 'Artist A')]

    @pytest.mark.parametrize('word', ['jazz', 'piano', 'female singer', 'women', 'techno'])
    def test_a_style_an_instrument_or_a_voice_is_not_a_name(self, word):
        assert _checked(f'some {word} please', names=[_name(word)])['names'] == []

    def test_the_same_name_counts_once_and_the_fuller_entry_wins(self):
        form = _checked('Song 1 by Artist A, Artist A', names=[
            _name('Artist A'), _name('Artist A', role='play'),
            _name('Song 1 by Artist A', kind='song', title='Song 1', artist='Artist A')])
        assert [request_form.full_label(name) for name in form['names']] == ['Song 1 by Artist A']

    def test_a_liked_name_that_is_also_unlike_is_refused(self):
        form = _checked('nothing like Artist A', names=[_name('Artist A'), _name('like Artist A', 'unlike', artist='Artist A')])
        assert [name['role'] for name in form['names']] == ['unlike']

    def test_a_journey_needs_two_different_ends(self):
        ends = _checked('from Artist A to Artist B', journey=_journey(('', 'Artist A'), ('', 'Artist B')))['journey']
        assert [end['artist'] for end in ends] == ['Artist A', 'Artist B']
        one = _checked('starting from Artist A', journey=_journey(('', 'Artist A'), ('', 'Artist A')))
        assert not one['journey'] and [(n['artist'], n['role']) for n in one['names']] == [('Artist A', 'similar')]

    @pytest.mark.parametrize('ends, start, end', [
        (_journey(('', ''), ('Artist B', 'Artist B')), 'Artist A', 'Artist B'),
        (_journey(('', 'Artist B'), ('', '')), 'Artist B', 'Artist A'),
    ])
    def test_a_missing_end_is_the_only_other_liked_name(self, ends, start, end):
        names = [_name('Artist A', 'play'), _name('Band B', 'skip')]
        form = _checked('first Artist A, later Artist B, no Band B', journey=ends, names=names)
        assert [side['artist'] for side in form['journey']] == [start, end]
        assert [name['artist'] for name in form['names']] == ['Band B']

    def test_a_missing_end_is_not_guessed(self):
        one_side = _journey(('Song 1', 'Artist A'), ('', ''))
        for names in ([_name('Song 1', title='Song 1', kind='song')], [_name('Artist A')],
                      [_name('Artist B'), _name('Band B')], [_name('Artist B', 'blend')]):
            form = _checked('Song 1 by Artist A, Artist B, Band B', journey=one_side, names=names)
            assert not form['journey'] and 'Song 1' in [name['title'] for name in form['names']]

    def test_two_ends_that_are_also_blended_are_a_mix(self):
        form = _checked('between Artist A and Artist B', journey=_journey(('', 'Artist A'), ('', 'Artist B')),
                        names=[_name('Artist A', 'blend'), _name('Artist B', 'blend')])
        assert not form['journey'] and [name['role'] for name in form['names']] == ['blend', 'blend']

    def test_only_others_needs_its_own_words_and_a_liked_name(self):
        liked = [_name('Artist A')]
        wants = {'value': True, 'words': 'but not by them'}
        assert _checked('like Artist A but not by them', names=liked, only_others=wants)['only_others'] is True
        assert _checked('like Artist A', names=liked, only_others=wants)['only_others'] is False
        assert _checked('like Artist A', names=liked, only_others={'value': True, 'words': 'like Artist A'})['only_others'] is False
        close = {'value': True, 'words': 'sounds like them'}
        assert _checked('Sounds like Artist A and Band B combined', names=liked, only_others=close)['only_others'] is False
        zero = [_limit('per_artist', 'none by them', 0)]
        assert _checked('like Artist A, none by them', names=liked, limits=zero)['only_others'] is True

    def test_other_artists_than_a_played_one_are_similar_ones(self):
        form = _checked('Artist A but not by them', names=[_name('Artist A', 'play')],
                        only_others={'value': True, 'words': 'but not by them'})
        assert form['only_others'] is True and [name['role'] for name in form['names']] == ['similar']

    @pytest.mark.parametrize('words, role, is_wanted', [
        ('', 'similar', True), ('', 'play', False), ('', 'blend', False),
        ('altri', 'similar', True), ('come Artist A', 'similar', False), ('altri come Artist A', 'similar', True),
    ])
    def test_how_much_the_words_for_other_artists_must_say(self, words, role, is_wanted):
        form = _checked('altri come Artist A', names=[_name('Artist A', role)], only_others={'value': True, 'words': words})
        assert form['only_others'] is is_wanted

    @pytest.mark.parametrize('words, more, roles', [
        ('by other people', {}, ['similar']),
        ('by other people', {'styles': ['rock']}, ['unlike']),
        ('nothing from Artist A', {}, ['unlike']),
    ])
    def test_a_refused_name_is_what_the_others_must_sound_like(self, words, more, roles):
        form = _checked('nothing from Artist A, some rock by other people', names=[_name('Artist A', 'unlike')],
                        only_others={'value': True, 'words': words}, **more)
        assert [name['role'] for name in form['names']] == roles and form['only_others'] is (roles == ['similar'])

    def test_the_words_of_a_limit_are_not_the_words_for_other_artists(self):
        def others(*limits):
            wants = {'value': True, 'words': 'none of them'}
            return _checked('15 songs like Artist A, none of them slow', names=[_name('Artist A')],
                            only_others=wants, limits=list(limits))['only_others']

        assert others(_limit('pace', 'none of them', 'fast')) is False
        assert others(_limit('songs', 'none of them', 15)) is True

    def test_years(self):
        def years(low, high, words='from the 90s', **more):
            return _checked('songs from the 90s, at 90 bpm', years={'words': words, 'from': low, 'to': high}, **more)['years']

        assert years(1990, 1999) == {'from': 1990, 'to': 1999} == years(1999, 1990)
        assert years(1990, 0) == {'from': 1990} and years(90, 99) == {}
        assert years(1990, 1990, 'at 90 bpm', limits=[_limit('bpm', 'at 90 bpm', **{'from': 90, 'to': 90})]) == {}

    def test_an_origin_that_is_the_topic_of_the_words_is_no_origin(self):
        origin = {'words': 'Paris', 'value': 'France'}
        assert _checked('songs about Paris', origin=origin, lyrics='Paris')['origin'] == ''
        assert _checked('songs from Paris', origin=origin)['origin'] == 'France'

    def test_empty_limits_and_stars_of_famous_songs_are_dropped(self):
        limits = [_limit('songs', 'ten', 0), _limit('minutes', 'ten', **{'from': 0, 'to': 0}), _limit('stars', 'best', 5)]
        assert [l['field'] for l in _checked('the ten best', limits=limits)['limits']] == ['stars']
        assert _checked('the ten best', limits=limits, famous=True)['limits'] == []

    def test_a_quote_may_come_from_the_english_sentence(self):
        form = _checked(
            'musica francese di allora, corta', english='Short French music of the 80s, none over 3 minutes',
            origin={'words': 'French', 'value': 'France'}, years={'words': 'of the 80s', 'from': 1980, 'to': 1989},
            limits=[_limit('minutes', 'none over 3 minutes', **{'from': 0, 'to': 3}), _limit('bpm', 'at 90 BPM', **{'from': 90, 'to': 90})])
        assert form['origin'] == 'France' and form['years'] == {'from': 1980, 'to': 1989}
        assert [limit['field'] for limit in form['limits']] == ['minutes']

    def test_songs_of_an_impossible_length_are_dropped(self):
        def lengths(words, most):
            return _checked('songs of two and a half minutes, or 40 minutes', limits=[
                _limit('minutes', words, **{'from': 0, 'to': most})])['limits']

        assert lengths('two and a half minutes', 150) == []
        assert len(lengths('two and a half minutes', 2.5)) == 1 == len(lengths('40 minutes', 40))

    @pytest.mark.parametrize('words, songs, kept', [
        ('only instrumental', 1, False), ('1 song', 1, True), ('ten songs', 10, True),
    ])
    def test_a_playlist_of_one_song_must_be_written_as_a_number(self, words, songs, kept):
        assert bool(_checked(f'calm, {words}', limits=[_limit('songs', words, songs)])['limits']) is kept

    @pytest.mark.parametrize('low, high, kept', [
        (0, 1, None), (0, 1975, None), (1, 120, (0, 120)), (120, 999, (120, 0)), (120, 130, (120, 130)),
    ])
    def test_a_tempo_no_music_has_is_dropped(self, low, high, kept):
        form = _checked('early songs, before 1976', years={'words': 'before 1976', 'from': 0, 'to': 1975},
                        limits=[_limit('bpm', 'early songs', **{'from': low, 'to': high})])
        assert [(limit['from'], limit['to']) for limit in form['limits']] == ([kept] if kept else [])
        assert form['years'] == {'to': 1975}

    @pytest.mark.parametrize('sound', ['no drums', 'nothing loud', 'without screaming'])
    def test_a_sound_nobody_wants_is_not_searched(self, sound):
        assert _checked(f'music, {sound}', sound=sound)['sound'] == ''

    @pytest.mark.parametrize('sound, kept', [
        ('minor key', False), ('minor', False), ('fast', False), ('170 bpm', False), ('dark, minor key', True),
        ('fast drums', True),
    ])
    def test_a_sound_that_only_repeats_a_limit_is_not_searched(self, sound, kept):
        limits = [_limit('key', 'in minor key', 'minor'), _limit('pace', 'fast', 'fast'),
                  _limit('bpm', 'at 170 bpm', **{'from': 170, 'to': 170})]
        assert bool(_checked('fast, in minor key, at 170 bpm', sound=sound, limits=limits)['sound']) is kept

    @pytest.mark.parametrize('request_text, boxes, kept', [
        ('jazz without anyone singing', {'no_versions': ['live', 'cover']}, []),
        ('Songs, no Remixes and no covers', {'no_versions': ['remix', 'cover', 'demo']}, ['remix', 'cover']),
        ('canciones', {'english': 'Songs, no live versions', 'no_versions': ['live']}, ['live']),
        ('chill acoustic music', {'styles': ['acoustic'], 'no_versions': ['live', 'acoustic']}, []),
        ('chill acoustic music', {'sound': 'acoustic guitar', 'no_versions': ['acoustic']}, []),
    ])
    def test_a_refused_version_must_be_said_and_not_wanted(self, request_text, boxes, kept):
        assert _checked(request_text, **boxes)['no_versions'] == kept

    @pytest.mark.parametrize('topic, boxes, found', [
        ('love', {}, 'love in the snow'), ('love in the snow', {}, 'love in the snow'),
        ('love', {'moods': ['sad']}, 'love in the snow'), ('love', {'styles': ['rock']}, 'love'),
        ('winter', {}, 'winter'), ('songs, trains', {}, 'songs, trains'), ('', {}, ''),
    ])
    def test_the_topic_goes_on_when_nothing_else_is_asked(self, topic, boxes, found):
        english = 'Rock songs, trains, songs about love in the snow, please.'
        assert _checked('songs', english=english, lyrics=topic, **boxes)['lyrics'] == found


JOURNEY = _journey(('Song 1', 'Artist A'), ('Song 2', 'Artist B'))


class TestPlanOfEveryBox:
    @pytest.mark.parametrize('request_text, boxes, facts', [
        ('from Song 1 by Artist A to Song 2 by Artist B, all rock', {'journey': JOURNEY, 'styles': ['rock']},
         {'journey': True, 'start': ['Song 1 - Artist A'], 'end': ['Song 2 - Artist B']}),
        ('from Artist B to Artist A', {'journey': _journey(('', 'Artist B'), ('', 'Artist A'))},
         {'journey': True, 'start': ['Artist B'], 'end': ['Artist A']}),
        ('play Artist A', {'names': [_name('Artist A', 'play')]}, {'artist': ['Artist A']}),
        ('Artist A or Artist B', {'names': [_name('Artist A', 'play'), _name('Artist B', 'play')]},
         {'artist': ['Artist A', 'Artist B']}),
        ('the album Album X', {'names': [_name('Album X', 'play', 'album', 'Album X')]}, {'album': 'Album X'}),
        ('Song 1', {'names': [_name('Song 1', 'play', 'song', 'Song 1')]}, {'like': ['Song 1 - Artist A']}),
        ('like Artist A', {'names': [_name('Artist A')]}, {'like': ['Artist A']}),
        ('like Artist A or Artist B', {'names': [_name('Artist A'), _name('Artist B')]}, {'like': ['Artist A', 'Artist B']}),
        ('like the album Album X', {'names': [_name('Album X', 'similar', 'album', 'Album X')]},
         {'like': ['Song 3 - Artist A', 'Song 4 - Artist A']}),
        ('Artist A meets Artist B', {'names': [_name('Artist A', 'blend'), _name('Artist B', 'blend')]},
         {'like': ['Artist A', 'Artist B'], 'mix': True}),
        ('a bit of Artist A', {'names': [_name('Artist A', 'blend')]}, {'like': ['Artist A']}),
        ('like Artist A, nothing like Artist B', {'names': [_name('Artist A'), _name('like Artist B', 'unlike', artist='Artist B')]},
         {'like': ['Artist A'], 'minus': ['Artist B'], 'exclude_artists': ['Artist B']}),
        ('rock without Artist A', {'styles': ['rock'], 'names': [_name('Artist A', 'skip')]},
         {'genres': ['rock'], 'exclude_artists': ['Artist A']}),
        ('like Artist A but not them', {'names': [_name('Artist A')], 'only_others': {'value': True, 'words': 'but not them'}},
         {'like': ['Artist A'], 'exclude_artists': ['Artist A']}),
        ('rap and dark techno', {'styles': ['rap', 'dark techno']}, {'genres': ['Hip-Hop'], 'sound': ['rap, dark techno']}),
        ('deep house', {'styles': ['deep house']}, {'genres': ['House'], 'sound': ['deep house']}),
        ('pop, no rap', {'styles': ['pop'], 'no_styles': ['rap']}, {'genres': ['pop'], 'exclude_genres': ['Hip-Hop']}),
        ('music from Brazil', {'origin': {'words': 'from Brazil', 'value': 'Brazil'}}, {'knowledge': ['music from Brazil']}),
        ('like Artist A, from Brazil', {'names': [_name('Artist A')], 'origin': {'words': 'from Brazil', 'value': 'Brazil'}},
         {'like': ['Artist A'], 'sound': ['Brazil'], 'refined': ['Brazil']}),
        ('famous pop', {'styles': ['pop'], 'famous': True}, {'knowledge': ['famous pop'], 'genres': ['pop']}),
        ('the hits of Artist A', {'names': [_name('Artist A', 'play')], 'famous': True}, {'artist': ['Artist A']}),
        ('rain on a roof', {'sound': 'rain on a roof'}, {'sound': ['rain on a roof']}),
        ('songs about rain', {'lyrics': 'rain'}, {'lyrics': ['rain']}),
        ('sad piano songs about rain', {'moods': ['sad'], 'sound': 'piano', 'lyrics': 'rain'},
         {'moods': ['sad'], 'sound': ['sad, piano'], 'lyrics': ['rain'], 'instruments': ['piano'],
          'refined': ['sad, piano', 'rain']}),
        ('happy party songs', {'moods': ['happy', 'party']}, {'moods': ['happy', 'party']}),
        ('no live or demo recordings', {'no_versions': ['live', 'demo'], 'styles': []},
         {'knowledge': ['no live or demo recordings'], 'no_versions': ['live', 'demo']}),
        ('music since 1990', {'years': {'words': 'since 1990', 'from': 1990, 'to': 0}}, {'year_min': 1990}),
        ('music until 1990', {'years': {'words': 'until 1990', 'from': 0, 'to': 1990}}, {'year_max': 1990}),
        ('anything', {}, {'knowledge': ['anything']}),
    ])
    def test_the_box_gives_the_plan(self, monkeypatch, request_text, boxes, facts):
        assert _facts(monkeypatch, request_text, **boxes) == facts

    @pytest.mark.parametrize('boxes, query', [
        ({'styles': ['blues'], 'sound': 'deep', 'singer': 'male'}, 'blues, deep, male vocals'),
        ({'styles': ['pop'], 'sound': 'viola', 'singer': 'female', 'moods': ['happy']}, 'pop, viola, female vocals'),
        ({'moods': ['relaxed'], 'sound': 'snow'}, 'relaxed, snow'),
        ({'styles': ['piano'], 'sound': 'piano', 'singer': 'nobody'}, 'piano, instrumental'),
        ({'styles': ['odd wave'], 'singer': 'somebody'}, 'odd wave, vocals'),
        ({'styles': ['jazz'], 'singer': 'female', 'moods': ['sad']}, None),
        ({'moods': ['sad']}, None),
    ])
    def test_the_whole_description_is_searched_by_sound(self, monkeypatch, boxes, query):
        request = ', '.join((*boxes.get('styles', []), 'music'))
        assert _facts(monkeypatch, request, **boxes).get('sound') == (query and [query])

    @pytest.mark.parametrize('singer, facts', [
        ('female', {'voices': FEMALE}), ('male', {'voices': ['male vocalists']}),
        ('nobody', {'instrumental': True}), ('any', {}),
    ])
    def test_singer(self, monkeypatch, singer, facts):
        assert _facts(monkeypatch, 'some rock', styles=['rock'], singer=singer) == {'genres': ['rock'], **facts}

    def test_songs_with_a_singer(self, monkeypatch):
        _found, plan, _logs = _plan(monkeypatch, 'rock with vocals', styles=['rock'], singer='somebody')
        assert plan.filter == {'genres': ['rock'], 'instrumental': False}

    @pytest.mark.parametrize('limit, facts', [
        (_limit('bpm', 'x', **{'from': 120, 'to': 130}), {'tempo_min': 120.0, 'tempo_max': 130.0}),
        (_limit('bpm', 'x', **{'from': 170, 'to': 170}), {'tempo_min': 160.0, 'tempo_max': 180.0}),
        (_limit('bpm', 'x', **{'from': 140, 'to': 0}), {'tempo_min': 140.0}),
        (_limit('pace', 'x', 'slow'), {'tempo_max': 90.0}),
        (_limit('pace', 'x', 'medium'), {'tempo_min': 90.0, 'tempo_max': 120.0}),
        (_limit('pace', 'x', 'fast'), {'tempo_min': 120.0}),
        (_limit('energy', 'x', 'low'), {'energy_max': 0.35}),
        (_limit('energy', 'x', 'medium'), {'energy_min': 0.35, 'energy_max': 0.6}),
        (_limit('energy', 'x', 'high'), {'energy_min': 0.6}),
        (_limit('minutes', 'x', **{'from': 0, 'to': 2.5}), {'duration_max': 150.0}),
        (_limit('minutes', 'x', **{'from': 4, 'to': 4}), {'duration_min': 210.0, 'duration_max': 270.0}),
        (_limit('added_days', 'x', 7), {'added_within_days': 7}),
        (_limit('stars', 'x', 9), {'min_rating': 5}),
        (_limit('songs', 'x', 25), {'songs': 25}),
        (_limit('total_minutes', 'x', 90), {'minutes': 90}),
        (_limit('per_artist', 'x', 2), {'per_artist': 2}),
        (_limit('key', 'x', 'E flat major'), {'key': 'Eb', 'scale': 'major'}),
        (_limit('key', 'x', 'F# minor'), {'key': 'F#', 'scale': 'minor'}),
        (_limit('key', 'x', 'minor'), {'scale': 'minor'}),
        (_limit('key', 'x', 'loud'), {}),
    ])
    def test_every_limit(self, monkeypatch, limit, facts):
        assert _facts(monkeypatch, 'rock x', styles=['rock'], limits=[limit]) == {'genres': ['rock'], **facts}

    def test_a_key_is_also_read_in_the_quoted_words(self, monkeypatch):
        limits = [_limit('key', 'rock in E flat major', 'E flat')]
        assert _facts(monkeypatch, 'rock in E flat major', styles=['rock'], limits=limits) == {
            'genres': ['rock'], 'key': 'Eb', 'scale': 'major'}

    def test_a_number_of_beats_wins_over_the_pace(self, monkeypatch):
        limits = [_limit('bpm', 'x', **{'from': 80, 'to': 100}), _limit('pace', 'x', 'fast')]
        assert _facts(monkeypatch, 'x', limits=limits) == {'tempo_min': 80.0, 'tempo_max': 100.0}

    @pytest.mark.parametrize('role, music', [('similar', {'like': ['Artist A']}), ('play', {'artist': ['Artist A']})])
    @pytest.mark.parametrize('field, value, facts', [
        ('energy', 'lower', {'energy_max': 0.35}), ('energy', 'higher', {'energy_min': 0.65}),
        ('pace', 'slower', {'tempo_max': 110}), ('pace', 'faster', {'tempo_min': 130}),
    ])
    def test_a_change_is_measured_from_the_named_music(self, monkeypatch, role, music, field, value, facts):
        boxes = {'names': [_name('Artist A', role)], 'limits': [_limit(field, 'x', value)]}
        assert _facts(monkeypatch, 'Artist A x', **boxes) == {**music, **facts}

    @pytest.mark.parametrize('field, value, facts', [
        ('energy', 'lower', {'energy_max': 0.35}), ('energy', 'higher', {'energy_min': 0.6}),
        ('pace', 'slower', {'tempo_max': 90.0}), ('pace', 'faster', {'tempo_min': 120.0}),
    ])
    def test_a_change_without_named_music_is_a_level(self, monkeypatch, field, value, facts):
        assert _facts(monkeypatch, 'rock x', styles=['rock'], limits=[_limit(field, 'x', value)]) == {'genres': ['rock'], **facts}

    @pytest.mark.parametrize('field, value, is_exact', [('energy', 'lower', True), ('pace', 'slower', False)])
    def test_only_a_change_of_the_pace_makes_a_stated_tempo_soft(self, monkeypatch, field, value, is_exact):
        english = 'Music like Artist A, only the slow ones'
        _found, plan, _logs = _plan(monkeypatch, 'like Artist A, only the slow ones', english=english,
                                    names=[_name('Artist A')], limits=[_limit(field, 'only the slow ones', value)])
        assert plan.filter['tempo_max'] == (90 if is_exact else 110)
        assert plan.filter.get(planner.EXACT_TEMPO_KEY) is (True if is_exact else None)

    def test_a_journey_gets_the_length_of_the_playlist(self, monkeypatch):
        _found, plan, _logs = _plan(monkeypatch, 'from Song 1 by Artist A to Song 2 by Artist B', journey=JOURNEY)
        assert plan.primaries[0]['arguments']['journey_length'] == 30

    @pytest.mark.parametrize('setting, boxes, left', [
        ('CLAP_ENABLED', {'sound': 'warm'}, {'knowledge': ['warm songs about rain']}),
        ('LYRICS_ENABLED', {'sound': 'warm', 'lyrics': 'rain'}, {'sound': ['warm']}),
    ])
    def test_a_search_that_is_switched_off_is_told(self, monkeypatch, setting, boxes, left):
        monkeypatch.setattr(config, setting, False)
        facts, plan, logs = _plan(monkeypatch, 'warm songs about rain', **boxes)
        assert facts == left
        assert any('switched off' in note for note in plan.notes) and any('switched off' in line for line in logs)


class TestRefusedNames:
    def test_a_refused_song_or_album_is_cut_by_its_title(self, monkeypatch):
        names = [_name('Song 1', 'skip', 'song', 'Song 1'), _name('Album X', 'skip', 'album', 'Album X')]
        wishes = {}
        form = _checked('rock, not Song 1, not Album X', styles=['rock'], names=names)
        plan = planner._plan_from_form(planner._look_up_names(form, wishes, 'rock', []), wishes, 'rock', [])
        songs = [
            {'item_id': '1', 'title': 'Song 1 (live)', 'artist': 'Artist A'},
            {'item_id': '2', 'title': 'Song 1', 'artist': 'Artist B'},
            {'item_id': '3', 'title': 'Song 5', 'artist': 'Artist A', 'album': 'Album X'},
        ]
        out = planner._shape_result({'songs': songs}, wishes, [], plan)
        assert [song['item_id'] for song in out['songs']] == ['2']

    def test_a_refused_style_the_library_does_not_know_may_be_an_artist(self, monkeypatch):
        facts = _facts(monkeypatch, 'pop, no Artist C', styles=['pop'], no_styles=['Artist C'])
        assert facts == {'genres': ['pop'], 'exclude_artists': ['Artist C']}

    def test_a_refused_style_nobody_knows_is_told(self, monkeypatch):
        facts, _plan_made, logs = _plan(monkeypatch, 'dance, no trance', styles=['dance'], no_styles=['trance'])
        assert facts == {'genres': ['dance']}
        assert any("no style 'trance'" in line for line in logs)

    def test_a_broad_style_is_not_refused_with_its_wanted_part(self, monkeypatch):
        facts = _facts(monkeypatch, 'indie rock, not soft rock', styles=['indie rock'], no_styles=['soft rock'])
        assert facts == {'genres': ['indie rock']}


class TestNamesInTheLibrary:
    @pytest.mark.parametrize('request_text, boxes, facts', [
        ('like Artsit A', {'names': [_name('Artsit A')]}, {'like': ['Artist A']}),
        ('like Song 9 by Artist A', {'names': [_name('Song 9 by Artist A', kind='song', title='Song 9', artist='Artist A')]},
         {'like': ['Artist A']}),
        ('like Band Q', {'names': [_name('Band Q')]}, {'knowledge': ['like Band Q']}),
        ('Artist A meets Band Q', {'names': [_name('Artist A', 'blend'), _name('Band Q', 'blend')]}, {'like': ['Artist A']}),
        ('from Artist A to Band Q', {'journey': _journey(('', 'Artist A'), ('', 'Band Q'))}, {'like': ['Artist A']}),
        ('from Band Q to Band R', {'journey': _journey(('', 'Band Q'), ('', 'Band R'))}, {'knowledge': ['from Band Q to Band R']}),
        ('like Song 1', {'names': [_name('Song 1')]}, {'like': ['Song 1 - Artist A']}),
        ('play Album X', {'names': [_name('Album X', 'play')]}, {'album': 'Album X'}),
        ('like Artist A', {'names': [_name('Artist A', kind='song', title='Artist A')]}, {'like': ['Artist A']}),
        ('rock, no Band Q', {'styles': ['rock'], 'names': [_name('Band Q', 'skip')]},
         {'genres': ['rock'], 'exclude_artists': ['Band Q']}),
        ('come Song One di Artist A', {'names': [_name('Song One di Artist A', kind='song', title='Song One di Artist A')]},
         {'like': ['Song One - Artist A']}),
        ('like Song Nine di Artist A', {'names': [_name('Song Nine di Artist A', kind='song', title='Song Nine di Artist A')]},
         {'knowledge': ['like Song Nine di Artist A']}),
        ('Artist A and similar artists', {'names': [_name('Artist A', 'play'), _name('similar artists')]},
         {'like': ['Artist A']}),
        ('like Song 1', {'names': [_name('Song 1', kind='song', title='Song 1', artist='Artist B')]},
         {'like': ['Song 1 - Artist A']}),
        ('like Song 1', {'names': [_name('Song 1', kind='song', title='Song 1', artist='Song 1')]},
         {'like': ['Song 1 - Artist A']}),
        ('like Song 1 by Artist B', {'names': [_name('Song 1', kind='song', title='Song 1', artist='Artist B')]},
         {'like': ['Artist B']}),
        ('from Song 1 to Song 2', {'journey': _journey(('Song 1', 'Artist B'), ('Song 2', 'Artist C'))},
         {'journey': True, 'start': ['Song 1 - Artist A'], 'end': ['Song 2 - Artist B']}),
    ], ids=['typo', 'missing song', 'missing artist', 'one of two', 'missing end', 'both ends missing', 'song typed as artist',
            'album typed as artist', 'artist typed as song', 'missing refused artist', 'title and artist in one',
            'missing title and artist in one', 'their songs and similar ones', 'artist guessed by the model',
            'title repeated as artist', 'artist named in the request', 'guessed artists in a journey'])
    def test_lookup(self, monkeypatch, request_text, boxes, facts):
        assert _facts(monkeypatch, request_text, **boxes) == facts

    @pytest.mark.parametrize('request_text, title, artist, roles, facts', [
        ('like Song 1 and Artist B', 'Song 1', 'Artist B', ('similar', 'similar'), {'like': ['Song 1 - Artist A', 'Artist B']}),
        ('like Artist B, Song 1', 'Song 1', 'Artist B', ('similar', 'similar'), {'like': ['Song 1 - Artist A', 'Artist B']}),
        ('mix Song 1 with Artist B', 'Song 1', 'Artist B', ('blend', 'blend'),
         {'like': ['Song 1 - Artist A', 'Artist B'], 'mix': True}),
        ('like Artist A and Artist B', 'Artist A', 'Artist B', ('similar', 'similar'), {'like': ['Artist A', 'Artist B']}),
        ('like Song 1 and Band Q', 'Song 1', 'Band Q', ('similar', 'similar'), {'like': ['Song 1 - Artist A']}),
        ('like Song 1 not Artist B', 'Song 1', 'Artist B', ('similar', 'skip'),
         {'like': ['Song 1 - Artist A'], 'exclude_artists': ['Artist B']}),
        ('wie Song 1 von Artist A', 'Song 1', 'Artist A', ('similar', 'similar'), {'like': ['Song 1 - Artist A']}),
        ('like Song 9 and Artist A', 'Song 9', 'Artist A', ('similar', 'similar'), {'like': ['Artist A']}),
        ('like Song 1 by Artist B', 'Song 1', 'Artist B', ('similar', 'similar'), {'like': ['Artist B']}),
    ])
    def test_a_title_and_an_artist_are_one_song_when_the_library_has_it(
        self, monkeypatch, request_text, title, artist, roles, facts
    ):
        names = [_name(title, roles[0], 'song', title), _name(artist, roles[1])]
        assert _facts(monkeypatch, request_text, names=names) == facts

    @pytest.mark.parametrize('request_text, roles, facts', [
        ('play Album X by Artist A', ('play', 'play'), {'album': 'Album X'}),
        ('songs similar to Artist A Album X', ('play', 'similar'), {'like': ['Song 3 - Artist A', 'Song 4 - Artist A']}),
    ])
    def test_an_album_and_its_artist_are_one_name(self, monkeypatch, request_text, roles, facts):
        names = [_name('Album X', roles[0], 'album', 'Album X'), _name('Artist A', roles[1])]
        assert _facts(monkeypatch, request_text, english=request_text, names=names) == facts

    def test_a_replaced_or_missing_name_is_told_on_the_page(self, monkeypatch):
        names = [_name('Song 9 by Artist A', kind='song', title='Song 9', artist='Artist A'), _name('Band Q')]
        _found, plan, logs = _plan(monkeypatch, 'like Song 9 by Artist A and Band Q', names=names)
        told = [line.strip() for line in logs if line.strip().startswith('pre-extract: ')]
        assert any("'Song 9'" in line for line in told) and any('Artist A is used instead' in line for line in told)
        assert any("'Band Q'" in line for line in told) and any('only Artist A could be used' in note for note in plan.notes)

    @pytest.mark.parametrize('request_text, title, boxes, facts', [
        ('songs with warm crackle', 'warm crackle songs', {'sound': 'warm crackle'}, {'sound': ['warm crackle']}),
        ('canzoni sulla pioggia', 'canzoni sulla pioggia', {'lyrics': 'rain'}, {'lyrics': ['rain']}),
        ('songs in F sharp minor', 'songs in F sharp minor', {'english': 'Songs in F sharp minor', 'sound': 'dark'},
         {'sound': ['dark'], 'key': 'F#', 'scale': 'minor'}),
        ('dark, in E flat major', 'E flat major', {'sound': 'dark', 'limits': [_limit('key', 'in E flat major', 'E flat major')]},
         {'sound': ['dark'], 'key': 'Eb', 'scale': 'major'}),
    ])
    def test_a_description_filed_as_a_title_is_no_name(self, monkeypatch, request_text, title, boxes, facts):
        found, _plan_made, logs = _plan(monkeypatch, request_text, names=[_name(title, 'play', 'song', title)], **boxes)
        assert found == facts and not any('is not in the library' in line for line in logs)

    def test_a_title_in_the_library_stays_a_name_whatever_the_form_says(self, monkeypatch):
        names = [_name('Song 1', 'similar', 'song', 'Song 1')]
        assert _facts(monkeypatch, 'Song 1', names=names, lyrics='Song 1')['like'] == ['Song 1 - Artist A']

    def test_an_album_shared_by_artists_keeps_its_artist(self, monkeypatch):
        monkeypatch.setitem(ALBUM, 'shared', True)
        facts = _facts(monkeypatch, 'play Album X', names=[_name('Album X', 'play', 'album', 'Album X')])
        assert facts == {'album': 'Album X', 'artist': ['Artist A']}

    def test_names_are_used_as_typed_when_the_library_cannot_be_read(self, monkeypatch):
        def broken():
            raise RuntimeError('no database')

        monkeypatch.setattr(mcp_helper, 'get_db_connection', broken)
        assert _facts(monkeypatch, 'like Band Q', names=[_name('Band Q')]) == {'like': ['Band Q']}


class TestEnglishFillsEmptyBoxes:
    @pytest.mark.parametrize('english, boxes, facts', [
        ('Rock songs from before 1976', {'styles': ['rock']}, {'genres': ['rock'], 'year_max': 1975}),
        ('Pop music since 2010, one per artist', {'styles': ['pop']}, {'genres': ['pop'], 'year_min': 2010, 'per_artist': 1}),
        ('Sad jazz without rap', {}, {'moods': ['sad'], 'genres': ['jazz'], 'exclude_genres': ['Hip-Hop']}),
        ('Songs at 170 bpm, I lost my girl', {}, {'tempo_min': 160.0, 'tempo_max': 180.0}),
        ('20 songs, no remasters', {}, {'songs': 20, 'no_versions': ['remaster']}),
        ('Rock, none longer than 4 minutes', {'styles': ['rock']}, {'genres': ['rock'], 'duration_max': 240.0}),
        ('Rock, no longer than 4 minutes', {'styles': ['rock']}, {'genres': ['rock'], 'duration_max': 240.0}),
        ('Rock, not shorter than 4 minutes', {'styles': ['rock']}, {'genres': ['rock'], 'duration_min': 240.0}),
        ('Rock with no songs over 120 BPM', {'styles': ['rock']}, {'genres': ['rock'], 'tempo_max': 120.0}),
        ('Rock but no remixes, over 120 BPM', {'styles': ['rock']},
         {'genres': ['rock'], 'tempo_min': 120.0, 'no_versions': ['remix']}),
        ('Happy music, no slow songs', {'moods': ['happy']}, {'moods': ['happy']}),
        ('Rock, nothing too energetic, no long songs', {'styles': ['rock']}, {'genres': ['rock']}),
    ])
    def test_a_box_the_model_left_empty(self, monkeypatch, english, boxes, facts):
        found = _facts(monkeypatch, english, english=english, **boxes)
        found.pop('knowledge', None)
        assert found == facts

    @pytest.mark.parametrize('english, boxes, facts', [
        ('Rock from the 90s', {'styles': ['rock'], 'years': {'words': 'from the 90s', 'from': 1994, 'to': 1996}},
         {'genres': ['rock'], 'year_min': 1994, 'year_max': 1996}),
        ('Rock with jazz in it', {'no_styles': ['jazz'], 'styles': ['rock']}, {'genres': ['rock'], 'exclude_genres': ['jazz']}),
        ('Happy songs, 20 songs', {'limits': [_limit('songs', '20 songs', 12)], 'moods': ['sad']}, {'moods': ['sad'], 'songs': 12}),
        ('Rock, 9 songs, two per artist', {'styles': ['rock'], 'limits': [_limit('songs', '9 songs', 9), _limit('per_artist', 'two', 3)]},
         {'genres': ['rock'], 'songs': 9, 'per_artist': 3}),
    ])
    def test_a_filled_box_is_never_changed(self, monkeypatch, english, boxes, facts):
        assert _facts(monkeypatch, english, english=english, **boxes) == facts

    @pytest.mark.parametrize('limits', [
        [_limit('songs', 'two songs per artist', 2)],
        [_limit('songs', 'two songs per artist', 2), _limit('per_artist', 'per_artist', 2)],
    ])
    def test_a_number_of_songs_that_is_the_number_per_artist_is_not_the_length(self, monkeypatch, limits):
        facts = _facts(monkeypatch, 'rock, two songs per artist', english='Rock, two songs per artist', styles=['rock'], limits=limits)
        assert facts == {'genres': ['rock'], 'per_artist': 2}

    def test_words_inside_a_name_say_nothing(self, monkeypatch):
        monkeypatch.setattr(tool_impl, '_find_artist', lambda _conn, name, _logs: name)
        names = [_name('Sad Jazz 1990')]
        assert _facts(monkeypatch, 'like Sad Jazz 1990', english='Music like Sad Jazz 1990', names=names) == {
            'like': ['Sad Jazz 1990']}

    @pytest.mark.parametrize('words, english, facts', [
        ('the quieter side of', 'The quieter side of Artist A', {'like': ['Artist A'], 'energy_max': 0.35}),
        ('15 songs like Artist A', '15 songs like Artist A', {'like': ['Artist A'], 'songs': 15}),
        ('the king of jazz', 'Music like the king of jazz', {'like': ['Artist A']}),
    ])
    def test_a_quote_around_a_name_still_says_something(self, monkeypatch, words, english, facts):
        assert _facts(monkeypatch, english, english=english, names=[_name(words, artist='Artist A')]) == facts

    @pytest.mark.parametrize('english, holiday', [
        ('Christmas songs with piano', True), ('No more Christmas songs, just soul', False), ('Calm piano songs', False),
    ])
    def test_holiday_songs(self, monkeypatch, english, holiday):
        wishes = _asked(monkeypatch, english, {'english': english}, [])['wishes']
        assert bool(wishes['holiday']) is holiday


class TestASongWithTheNameOfItsAlbum:
    SONG = 'The Zyxw Qrst - Artist A'

    @pytest.mark.parametrize('request_text, role, artist, facts', [
        ('like The Zyxw Qrst by Artist A', 'similar', 'Artist A', {'like': [SONG]}),
        ('play the zyxw qrst', 'play', '', {'like': [SONG]}),
        ('play the album The Zyxw Qrst', 'play', '', {'album': 'The Zyxw Qrst'}),
        ('like the The Zyxw Qrst album by Artist A', 'similar', 'Artist A', {'like': ['Song 3 - Artist A', 'Song 4 - Artist A']}),
    ])
    def test_the_song_wins_unless_the_request_says_album(self, monkeypatch, request_text, role, artist, facts):
        names = [_name('The Zyxw Qrst', role, 'album', 'The Zyxw Qrst', artist)]
        assert _facts(monkeypatch, request_text, names=names) == facts

    def test_the_word_album_counts_for_its_own_name_and_in_any_language(self, monkeypatch):
        names = [_name('Album X', 'blend', 'album', 'Album X'), _name('The Zyxw Qrst', 'blend', 'album', 'The Zyxw Qrst')]
        found = _facts(monkeypatch, 'mix the album Album X with The Zyxw Qrst', names=names)
        assert found == {'like': ['Song 4 - Artist A', self.SONG], 'mix': True}
        both = _plan(monkeypatch, 'the albums Album X and The Zyxw Qrst together', names=names)[1]
        assert [seed['title'] for seed in both.primaries[0]['arguments']['seeds']] == ['Song 4', 'Song 4']
        name = [_name('The Zyxw Qrst', 'play', 'album', 'The Zyxw Qrst')]
        assert _facts(monkeypatch, 'il disco The Zyxw Qrst', english='The album The Zyxw Qrst', names=name) == {'album': 'The Zyxw Qrst'}

    def test_only_the_song_is_left_out_and_a_title_typed_as_an_artist_is_the_song(self, monkeypatch):
        wishes = {}
        monkeypatch.setattr(planner, '_filter_of', lambda found, _notes: wishes.update(found) or {})
        _plan(monkeypatch, 'rock without The Zyxw Qrst', names=[_name('The Zyxw Qrst', 'skip', 'album', 'The Zyxw Qrst')], styles=['rock'])
        assert [(name['kind'], name['title']) for name in wishes['refused_titles']] == [('song', 'The Zyxw Qrst')]
        assert _facts(monkeypatch, 'like The Zyxw Qrst', names=[_name('The Zyxw Qrst')]) == {'like': [self.SONG]}

    @pytest.mark.parametrize('english, facts', [
        ('Music like the album Album X by Artist A.', {'like': ['Song 3 - Artist A', 'Song 4 - Artist A']}),
        ("Songs similar to Artist A's 'Album X'.", {'like': ['Song 3 - Artist A', 'Song 4 - Artist A']}),
        ('Play the album Album X by Artist A.', {'album': 'Album X'}),
        ('I would like to hear the album Album X.', {'album': 'Album X'}),
    ])
    def test_music_like_an_album_is_not_the_album(self, monkeypatch, english, facts):
        names = [_name('Album X', 'play', 'album', 'Album X', 'Artist A')]
        assert _facts(monkeypatch, 'musica come Album X di Artist A', english=english, names=names) == facts

    def test_an_album_next_to_a_song_gives_as_many_songs_as_the_song(self, monkeypatch):
        monkeypatch.setattr(tools, '_song_similarity_api_sync', lambda title, _artist, _count: {
            'songs': [{'item_id': f'{title} {place}', 'title': f'{title} {place}'} for place in range(9)]})
        names = [_name('Album X', 'similar', 'album', 'Album X'), _name('Song 2', 'similar', 'song', 'Song 2')]
        plan = _plan(monkeypatch, 'like the album Album X and Song 2', names=names)[1]
        songs = tools.execute_mcp_tool('seed_search', plan.primaries[0]['arguments'], {})['songs']
        assert [song['title'][:6] for song in songs[:6]] == ['Song 3', 'Song 2', 'Song 4', 'Song 2', 'Song 3', 'Song 2']


class TestATitleBesideTheArtist:
    SONG = 'The Zyxw Qrst - Artist A'

    @pytest.mark.parametrize('request_text, boxes, facts', [
        ('song like artist a the zyxw qrst about love', {'names': [_name('artist a')], 'lyrics': 'about love'},
         {'like': [SONG], 'lyrics': ['love'], 'refined': ['love']}),
        ('like artist a song one', {'names': [_name('artist a')], 'lyrics': 'one'},
         {'like': ['Artist A'], 'lyrics': ['one'], 'refined': ['one']}),
        ('i love the zyxw qrst artist a', {'names': [_name('artist a', 'play')]}, {'like': [SONG]}),
        ('like artist a with the zyxw qrst', {'names': [_name('artist a')], 'sound': 'zyxw qrst'},
         {'like': ['Artist A'], 'sound': ['zyxw qrst'], 'refined': ['zyxw qrst']}),
        ('from artist a the zyxw qrst to artist b', {'journey': _journey(('', 'artist a'), ('', 'artist b'))},
         {'journey': True, 'start': [SONG], 'end': ['Artist B']}),
        ('like Artist A and like Artist B', {'names': [_name('Artist A'), _name('Artist B')]}, {'like': ['Artist A', 'Artist B']}),
        ('like band b and slow zyxw qrst', {'names': [_name('band b'), _name('slow zyxw qrst', kind='song', title='slow zyxw qrst')]},
         {'like': ['Band B', 'Slow Zyxw Qrst - Band B']}),
        ('the zyxw qrst artist a, more', {'names': [_name('the zyxw qrst artist a', kind='song', title='the zyxw qrst artist a')]},
         {'like': [SONG]}),
        ('metti artist a the zyxw qrst', {'names': [_name('artist a the zyxw qrst', 'play')]}, {'like': [SONG]}),
        ('like artist c the zyxw qrst', {'names': [_name('artist c the zyxw qrst')]},
         {'knowledge': ['like artist c the zyxw qrst']}),
    ], ids=['title lost by the model', 'half of the title is a topic', 'nothing between', 'words of another box', 'journey', 'no title',
            'artist and song wanted', 'both in one box', 'both in one box, artist first', 'title of another artist'])
    def test_it_is_the_song(self, monkeypatch, request_text, boxes, facts):
        assert _facts(monkeypatch, request_text, **boxes) == facts

    @pytest.mark.parametrize('request_text, boxes, facts', [
        ('songs similar to band b slow zyxw qrst', {'limits': [_limit('pace', 'slow zyxw qrst', 'slow')]}, {}),
        ('songs similar to band b slow zyxw qrst', {'styles': ['zyxw'], 'moods': ['sad'], 'lyrics': 'zyxw qrst'}, {'moods': ['sad']}),
        ('slow songs like band b slow zyxw qrst', {'limits': [_limit('pace', 'slow', 'slow')]}, {'tempo_max': 90.0}),
        ('metti band b slow zyxw qrst', {'sound': 'dice', 'moods': ['sad']}, {}),
        ('metti band b slow zyxw qrst con viola', {'sound': 'warm'}, {'sound': ['warm'], 'refined': ['warm']}),
        ('warm, band b slow zyxw qrst', {'sound': 'warm'}, {'sound': ['warm'], 'refined': ['warm']}),
    ], ids=['a limit', 'other boxes', 'said twice', 'no word left for it', 'a word left for it', 'only that word is left'])
    def test_the_words_of_the_title_say_nothing_else(self, monkeypatch, request_text, boxes, facts):
        found = _facts(monkeypatch, request_text, english=request_text, names=[_name('band b')], **boxes)
        assert found == {'like': ['Slow Zyxw Qrst - Band B'], **facts}

    @pytest.mark.parametrize('typed, limit, facts', [
        ('zyxw qrst', _limit('energy', 'zyxw qrst', 'lower'), {'like': ['Zyxw Qrst - Artist A']}),
        ('high energy', _limit('energy', 'high energy', 'high'), {'like': ['Artist A'], 'energy_min': 0.6}),
    ])
    def test_a_limit_counts_by_what_it_says_not_by_its_quote(self, monkeypatch, typed, limit, facts):
        monkeypatch.setattr(tool_impl, '_artist_titles', lambda *_args: ['Zyxw Qrst', 'High Energy'])
        assert _facts(monkeypatch, f'like artist a {typed}', names=[_name('artist a')], limits=[limit]) == facts

    def test_a_title_that_reads_like_the_sentence_is_found_and_told_once(self, monkeypatch):
        names = [
            _name('Song similar to artist c', 'similar', 'artist', 'The Wayside', 'Artist C'),
            _name('by the wayside', 'play', 'album', 'The Wayside', 'Artist C'),
        ]
        facts, _plan_made, logs = _plan(
            monkeypatch, 'Song similar to artist c by the wayside about love', names=names, lyrics='about love')
        assert facts == {'like': ['By the Wayside - Artist C'], 'lyrics': ['love'], 'refined': ['love']}
        told = [line.strip() for line in logs if line.strip().startswith('pre-extract: ')]
        assert told == [f'pre-extract: {line}' for line in (
            'music similar to By the Wayside by Artist C', 'words about love',
            "'By the Wayside' beside Artist C is one of their songs, so the song is used")]

    @pytest.mark.parametrize('request_text, like', [
        ('like artist c by the wayside', ['By the Wayside - Artist C']),
        ('like artist c by the wayside and the wayside', ['By the Wayside - Artist C', 'The Wayside - Artist B']),
    ])
    def test_a_piece_of_that_title_is_no_other_name(self, monkeypatch, request_text, like):
        monkeypatch.setitem(SONGS, 'The Wayside', 'Artist B')
        names = [_name('artist c'), _name('the wayside', kind='song', title='the wayside')]
        assert _facts(monkeypatch, request_text, names=names) == {'like': like}

    @pytest.mark.parametrize('typed, english, facts', [
        ('about love', 'Songs similar to Artist C, By the Wayside, about love.', {'lyrics': ['love'], 'refined': ['love']}),
        ('the wayside about love', 'Songs similar to Artist C by the wayside about love', {'lyrics': ['love'], 'refined': ['love']}),
        ('about love', 'Songs about love similar to Artist C by the wayside', {'lyrics': ['love'], 'refined': ['love']}),
        ('band q', 'Songs similar to Artist C by the wayside and Band Q, about 2 hours of music', {'minutes': 120}),
    ])
    def test_a_topic_filed_as_a_song_is_still_the_topic(self, monkeypatch, typed, english, facts):
        names = [_name('artist c'), _name(typed, kind='song', title=typed.title())]
        request = f'Song similar to artist c by the wayside {typed}'
        found, plan, logs = _plan(monkeypatch, request, english=english, names=names)
        assert found == {'like': ['By the Wayside - Artist C'], **facts}
        assert any('is not in the library' in line for line in logs) is (typed == 'band q') is bool(plan.notes)

    @pytest.mark.parametrize('request_text, english, topic', [
        ('canzoni simili a artist a the zyxw qrst che parlano di zyw', 'Songs similar to Artist A that talk about zyxw.', ['zyxw']),
        ('canzoni simili a artist a the zyxw qrst', 'Songs similar to Artist A, the zyxw qrst.', None),
        ('songs like artist a the zyxw qrst', 'Songs like Artist A about zyxw.', None),
    ])
    def test_a_topic_in_another_language_may_share_a_word_with_the_title(self, monkeypatch, request_text, english, topic):
        found = _facts(monkeypatch, request_text, english=english, names=[_name('artist a')], lyrics='zyxw')
        assert (found['like'], found.get('lyrics')) == ([self.SONG], topic)

    def test_a_quote_of_the_whole_request_does_not_hide_the_topic(self, monkeypatch):
        request = 'Song similar to artist c by the wayside about love'
        names = [_name(request, kind='song', title='By the Wayside', artist='Artist C'),
                 _name('about love', kind='song', title='About Love')]
        found = _facts(monkeypatch, request, english=request, names=names)
        assert found == {'like': ['By the Wayside - Artist C'], 'lyrics': ['love'], 'refined': ['love']}

    @pytest.mark.parametrize('request_text, name, lyrics, facts', [
        ('songs about love like artist a', _name('songs about love', kind='album', title='songs about love'), 'love',
         {'like': ['Artist A'], 'lyrics': ['love'], 'refined': ['love']}),
        ('some songs about love like artist a', _name('songs about love', 'play', 'song', 'Songs About Love'), 'about love',
         {'like': ['Artist A'], 'lyrics': ['love'], 'refined': ['love']}),
        ('like songs about love and artist a', _name('songs about love', kind='song', title='Songs About Love'), '',
         {'like': ['Songs About Love - Band B', 'Artist A']}),
        ('like songs about love by band b and artist a', _name('x', kind='song', title='Songs About Love', artist='Band B'), 'love',
         {'like': ['Songs About Love - Band B', 'Artist A'], 'lyrics': ['love'], 'refined': ['love']}),
        ('like the album songs about zyxw then artist a', _name('songs about zyxw', kind='album', title='Songs About Zyxw'),
         'zyxw', {'like': ['Song 3 - Artist A', 'Song 4 - Artist A', 'Artist A'], 'lyrics': ['zyxw'], 'refined': ['zyxw']}),
    ])
    def test_a_title_that_only_says_the_topic_is_the_topic(self, monkeypatch, request_text, name, lyrics, facts):
        monkeypatch.setitem(SONGS, 'Songs About Love', 'Band B')
        monkeypatch.setattr(tool_impl, '_find_album', lambda _conn, title, artist, _logs: (
            {**ALBUM, 'album': title} if title == 'Songs About Zyxw' and not artist else None))
        names = [{**name, 'words': request_text if name['words'] == 'x' else name['words']}, _name('artist a')]
        assert _facts(monkeypatch, request_text, names=names, lyrics=lyrics) == facts

    def test_one_word_is_no_title_and_the_page_is_told(self, monkeypatch):
        logs = _plan(monkeypatch, 'like artist a the zyxw qrst', names=[_name('artist a')])[2]
        assert any("'The Zyxw Qrst' beside Artist A is one of their songs" in line for line in logs)
        monkeypatch.setattr(tool_impl, '_artist_titles', lambda *_args: ['Tonight', 'Play', ''])
        assert _facts(monkeypatch, 'play artist a tonight', names=[_name('artist a', 'play')]) == {'artist': ['Artist A']}


class TestSeveralWishesTogether:
    def _songs(self, monkeypatch, boxes, ranks, found='abcd', request='x'):
        asked, compared = [], []

        def search(name, args, _ai_config):
            asked.append((name, args.get('query')))
            items = found if isinstance(found, str) else found[args.get('query')]
            return {'songs': [{'item_id': item, 'title': item, 'artist': 'Artist A'} for item in items]}

        def compare(ids, query, mode):
            compared.append((query, mode))
            return {item: ranks[query][item] for item in ids if item in ranks[query]}

        monkeypatch.setattr(calibration, 'text_ranks', compare)
        result, logs = _run(monkeypatch, request, search, boxes)
        return [song['item_id'] for song in result['songs']], asked, compared, logs

    def test_the_words_put_the_similar_songs_in_order_and_add_none(self, monkeypatch):
        boxes = {'names': [_name('x', artist='Artist A')], 'lyrics': 'love'}
        ranks = {'love': {'a': 0.2, 'b': 0.9, 'c': 0.5}}
        songs, asked, compared, logs = self._songs(monkeypatch, boxes, ranks)
        assert songs == ['b', 'c', 'a', 'd'] and asked == [('seed_search', None)] and compared == [('love', 'lyrics')]
        assert any("refined by words 'love': 3 of 4 candidates compared" in line for line in logs)
        assert sum('AI emitted 2 tool call(s)' in line for line in logs) == 1

    def test_near_songs_count_more_when_a_song_is_named(self, monkeypatch):
        boxes = {'names': [_name('x', kind='song', title='Song 1', artist='Artist A')], 'sound': 'warm'}
        ranks = {'warm': {'a': 0.25, 'b': 0.75, 'c': 0.5, 'd': 1.0}}
        assert self._songs(monkeypatch, boxes, ranks)[0] == ['b', 'a', 'c', 'd']

    def test_a_sound_and_a_topic_must_both_fit(self, monkeypatch):
        ranks = {'warm': {'a': 1.0, 'b': 0.8, 'c': 0.1, 'd': 0.7}, 'rain': {'a': 0.1, 'b': 0.8, 'c': 1.0, 'd': 0.7}}
        songs, asked, compared, _logs = self._songs(
            monkeypatch, {'sound': 'warm', 'lyrics': 'rain'}, ranks, found={'warm': 'ab', 'rain': 'cd'})
        assert songs[:2] == ['b', 'd'] and compared == [('warm', 'audio'), ('rain', 'lyrics')]
        assert asked == [('text_match', 'warm'), ('text_match', 'rain')]

    def test_an_instrument_brings_no_songs_that_are_not_similar(self, monkeypatch):
        boxes = {'names': [_name('x', artist='Artist A')], 'sound': 'viola'}
        songs, asked, _compared, _logs = self._songs(monkeypatch, boxes, {'viola': {'c': 1.0, 'a': 0.5}})
        assert songs == ['c', 'a', 'b', 'd'] and asked == [('seed_search', None)]

    def test_when_nothing_can_be_compared_the_similar_songs_stay(self, monkeypatch):
        def broken(*_args):
            raise RuntimeError('no model')

        boxes = {'names': [_name('x', artist='Artist A')], 'lyrics': 'love'}
        songs, _asked, _compared, logs = self._songs(monkeypatch, boxes, {'love': {}})
        assert songs == list('abcd') and any("could not be compared with 'love'" in line for line in logs)
        monkeypatch.setattr(calibration, 'text_ranks', broken)
        found = {'songs': [{'item_id': item, 'title': item, 'artist': 'Artist A'} for item in 'abcd']}
        assert len(_run(monkeypatch, 'x', lambda *_args: found, boxes)[0]['songs']) == 4

    def test_the_songs_come_from_one_step_so_none_is_a_share_of_a_list(self, monkeypatch):
        boxes = {'names': [_name('x', artist='Artist A')], 'lyrics': 'love', 'styles': ['rock']}
        monkeypatch.setattr(calibration, 'text_ranks', lambda ids, *_args: dict.fromkeys(ids, 0.5))
        found = {'songs': [{'item_id': item, 'title': item, 'artist': 'Artist A'} for item in 'abcd']}
        result, _logs = _run(monkeypatch, 'rock like x about love', lambda *_args: found, boxes)
        steps = result['tools_used_history']
        assert [(step['name'], step['role']) for step in steps] == [
            ('seed_search', 'pool'), ('text_match', 'refine'), ('search_database', 'rerank')]
        assert set(result['song_sources'].values()) == {steps[-1]['call_index']}


    def test_an_artist_brings_more_similar_artists_when_a_text_picks_among_them(self, monkeypatch):
        counts = []
        monkeypatch.setattr(tools, '_artist_similarity_api_sync', lambda _name, count, _songs: counts.append(count) or {})
        for boxes in ({}, {'lyrics': 'love'}):
            plan = _plan(monkeypatch, 'like Artist A', names=[_name('Artist A')], **boxes)[1]
            tools.execute_mcp_tool('seed_search', plan.primaries[0]['arguments'], {})
        assert counts == [15, planner.REFINE_SIMILAR_ARTISTS]


class TestOwnMusicWithOtherWishes:
    REQUEST = 'quiet Artist A songs from the 90s'

    def test_a_sound_wish_only_orders_the_songs_of_the_artist(self, monkeypatch):
        def search(name, args, _ai_config):
            assert (name, args['artist']) == ('search_database', 'Artist A')
            return {'songs': [{'item_id': item, 'title': item, 'artist': 'Artist A'} for item in 'abc']}

        monkeypatch.setattr(calibration, 'text_ranks', lambda ids, _query, _mode: {'a': 0.4, 'b': 0.9, 'c': 0.1})
        result, _logs = _run(monkeypatch, self.REQUEST, search, {'names': [_name('Artist A', 'play')], 'sound': 'warm'})
        assert [song['item_id'] for song in result['songs']] == ['b', 'a', 'c']

    def test_the_artist_alone_comes_before_the_words_of_the_request(self, monkeypatch):
        asked_for = []

        def search(name, args, _ai_config):
            asked_for.append((name, args.get('artist'), args.get('year_min')))
            return {'songs': [] if args.get('year_min') else [{'item_id': 'a', 'title': 'One', 'artist': 'Artist A'}]}

        years = {'words': 'from the 90s', 'from': 1990, 'to': 1999}
        result, logs = _run(monkeypatch, self.REQUEST, search, {'names': [_name('Artist A', 'play')], 'years': years})
        assert [song['item_id'] for song in result['songs']] == ['a']
        assert asked_for[-1] == ('search_database', 'Artist A', None) and all(n == 'search_database' for n, _a, _y in asked_for)
        assert any('all their songs are used' in line for line in logs)


class TestWithoutAnAnswer:
    def _run(self, monkeypatch, request, answer, songs):
        seen = []

        def search(name, args, _ai_config):
            seen.append((name, {key: value for key, value in args.items() if key != 'get_songs'}))
            return {'songs': songs(name), 'message': ''}

        result, logs = _run(monkeypatch, request, search, {}, answer)
        return result, seen, logs

    @pytest.mark.parametrize('answer, reason', [
        ({'error': 'It timed out.'}, 'It timed out.'), ({'answer': 'no idea'}, 'Its answer was not a filled in form.'),
    ])
    def test_the_page_is_told_why_and_the_words_are_searched(self, monkeypatch, answer, reason):
        result, seen, logs = self._run(
            monkeypatch, 'dark electronic from the 90s, 12 songs', answer, lambda _name: [{'item_id': 'a', 'title': 'x'}])
        assert result['songs'] and [line for line in logs if line.startswith('AI reasoning: ')] == [
            f'AI reasoning: The AI could not read your request, so your words are matched directly. {reason}'
        ]
        assert seen[0] == ('text_match', {'query': 'dark electronic from the 90s, 12 songs', 'mode': 'audio'})
        assert result['filter_applied'] and any("'year_min': 1990" in line or '"year_min": 1990' in line or 'year 1990' in line for line in logs)

    def test_the_words_still_give_the_size_of_the_playlist(self, monkeypatch):
        asked = _asked(monkeypatch, '12 songs, one per artist, 170 bpm', {}, [], {'answer': 'no idea'})
        wishes = asked['wishes']
        assert asked['form'] is None and (wishes['song_count'], wishes['max_per_artist']) == (12, 1)
        assert (wishes['tempo_min'], wishes['tempo_max']) == (160.0, 180.0)

    def test_a_plan_without_songs_ends_with_the_words_as_typed(self, monkeypatch):
        _result, seen, _logs = self._run(
            monkeypatch, 'odd music', {'answer': json.dumps({'english': 'Odd music', 'sound': 'odd'})}, lambda _name: [])
        assert [args.get('query') for _name, args in seen] == ['odd', 'odd music']


class TestLinesForThePage:
    def test_the_english_sentence_and_every_filled_box(self, monkeypatch):
        _found, _plan_made, logs = _plan(
            monkeypatch, 'Rock 40 lieder wie Artist A', english='40 rock songs like Artist A', styles=['rock'],
            names=[_name('Artist A')], limits=[_limit('songs', '40 lieder', 40)])
        assert 'AI reasoning: 40 rock songs like Artist A' in logs
        told = [line for line in logs if line.startswith('   pre-extract: ')]
        assert told == ['   pre-extract: music similar to Artist A', '   pre-extract: styles rock', '   pre-extract: 40 songs']
        assert any(line.startswith('   form: {"english"') for line in logs)
        assert sum(line.startswith('AI emitted 2 tool call') for line in logs) == 1

    def test_what_the_sentence_filled_in_is_told_too(self, monkeypatch):
        english = '20 rock songs from the 90s, added recently, slow, one per artist'
        _found, _plan_made, logs = _plan(monkeypatch, 'x', english=english, styles=['rock'])
        told = [line.split(': ', 1)[1] for line in logs if line.startswith('   pre-extract: ')]
        assert told == ['styles rock', 'released 1990 to 1999', '40 to 90 BPM', 'added in the last 30 days', '20 songs',
                        'at most 1 per artist']

    def test_a_name_is_told_as_the_library_writes_it_and_a_description_not_at_all(self, monkeypatch):
        names = [_name('Artsit A'), _name('calm rain songs', 'play', 'album', 'calm rain songs')]
        _found, _plan_made, logs = _plan(
            monkeypatch, 'calm rain songs like Artsit A, no Artist C', names=names, sound='rain', no_styles=['Artist C'])
        told = [line.split(': ', 1)[1] for line in logs if line.startswith('   pre-extract: ')]
        assert told == ['music similar to Artist A', 'never Artist C', 'the sound of rain', "Artist 'Artsit A' read as 'Artist A'"]

    @pytest.mark.parametrize('roles, lines', [
        (('blend', 'play'), ['a mix of Artist A and Band B']), (('similar', 'play'), ['music similar to Artist A and Band B']),
        (('play', 'play'), ['play Artist A and Band B']), (('blend', 'skip'), ['music similar to Artist A', 'never Band B']),
    ])
    def test_names_that_are_used_in_one_way_are_told_in_one_line(self, monkeypatch, roles, lines):
        names = [_name('Artist A', roles[0]), _name('Band B', roles[1])]
        logs = _plan(monkeypatch, 'Artist A, then Band B', names=names)[2]
        assert [line.split(': ', 1)[1] for line in logs if line.startswith('   pre-extract: ')] == lines

    def test_the_words_are_told_when_no_ai_answers(self, monkeypatch):
        answer = {'error': 'timed out'}
        logs = _run(monkeypatch, 'sad jazz, 12 songs', lambda *_args: {'songs': [{'item_id': 'a', 'title': 'x'}]}, {}, answer)[1]
        told = [line.split(': ', 1)[1] for line in logs if line.startswith('   pre-extract: ')]
        assert told == ['styles jazz', 'mood sad', '12 songs']

    @pytest.mark.parametrize('wishes, line', [
        ({'year_max': 1975}, 'released up to 1975'), ({'tempo_min': 160.0, 'tempo_max': 180.0}, '160 to 180 BPM'),
        ({'duration_max': 150.0}, 'songs of up to 2.5 minutes'), ({'genres': ['jazz', 'rock']}, 'styles jazz, rock'),
        ({'exclude_genres': ['metal']}, 'no metal'), ({'moods': ['sad']}, 'mood sad'),
        ({'exclude_versions': ['live']}, 'no live versions'), ({'pace_change': 'slower'}, 'pace slower'),
        ({'energy_change': 'lower'}, 'energy lower'), ({'energy_max': 0.35}, 'energy low'), ({'energy_min': 0.6}, 'energy high'),
        ({'energy_min': 0.35, 'energy_max': 0.6}, 'energy medium'), ({'key': 'D', 'scale': 'minor'}, 'key D minor'),
        ({'scale': 'major'}, 'key major'), ({'total_seconds': 3600.0}, '60 minutes in total'),
        ({'instrumental': True}, 'instrumental'), ({'instrumental': False}, 'with vocals'), ({}, None),
    ])
    def test_every_wish_of_the_words_has_its_line(self, wishes, line):
        assert request_form.wish_lines(wishes) == ([line] if line else [])

    def test_every_box_has_its_words(self):
        spans = {'bpm': (120, 130), 'minutes': (0, 4)}
        limits = [_limit(field, 'x', **dict(zip(('from', 'to'), spans[field]))) if field in spans else _limit(field, 'x', 'v')
                  for field in request_form._LIMIT_LINES]
        form = {**request_form.blank_form(), 'journey': [], 'only_others': True, 'origin': 'Brazil', 'famous': True,
                'years': {'from': 1990}, 'singer': 'female', 'sound': 'warm', 'lyrics': 'rain', 'moods': ['sad'],
                'styles': ['pop'], 'no_styles': ['rap'], 'no_versions': ['live'], 'limits': limits,
                'names': [_name('Artist A', role) for role in ('play', 'similar', 'blend', 'skip', 'unlike')]}
        lines = request_form.form_lines(form)
        assert len(lines) == len(set(lines)) == 16 + len(limits)
        assert request_form.form_lines({**form, 'journey': [_name('Artist A'), _name('Artist B')]})[0] == (
            'a journey from Artist A to Artist B')


class TestThePageReadsTheLog:
    TOOLS = {'seed_search', 'text_match', 'knowledge_lookup', 'search_database'}
    EVERY_FILTER = [
        _limit('bpm', 'x', **{'from': 120, 'to': 130}), _limit('energy', 'x', 'low'), _limit('added_days', 'x', 7),
        _limit('minutes', 'x', **{'from': 2, 'to': 4}), _limit('stars', 'x', 4), _limit('key', 'x', 'D minor'),
    ]

    @pytest.fixture
    def page(self):
        path = os.path.join(os.path.dirname(chat_bench.HERE), '..', 'templates', 'chat.html')
        with open(path, encoding='utf-8') as handle:
            return handle.read()

    def _log_lines(self, monkeypatch, boxes, answer=None):
        songs = [{'item_id': item, 'title': item, 'artist': 'Artist A'} for item in 'ab']
        found = {'songs': songs, 'message': 'found'}
        logs = _run(monkeypatch, 'x rock', lambda *_args: found, boxes, answer)[1]
        return [line.strip() for entry in logs for line in entry.split('\n')]

    @pytest.mark.parametrize('boxes, answer, filters', [
        ({'names': [_name('x', artist='Artist A')], 'limits': EVERY_FILTER, 'styles': ['rock'], 'moods': ['happy'], 'singer': 'female',
          'sound': 'piano', 'years': {'words': 'rock', 'from': 1990, 'to': 1999}}, None,
         {'genres', 'voices', 'moods', 'energy', 'bpm', 'year', 'duration', 'added', 'instrument', 'min_rating', 'scale', 'key'}),
        ({'names': [_name('x', 'play', artist='Artist A')], 'sound': 'viola'}, None, {'artist', 'instrument'}),
        ({'names': [_name('x', 'play', 'album', 'Album X')], 'lyrics': 'rain'}, None, {'album'}),
        ({'singer': 'nobody', 'sound': 'warm', 'limits': [_limit('pace', 'x', 'slow')]}, None, {'bpm'}),
        ({'famous': True, 'limits': EVERY_FILTER}, None, set()), ({'limits': EVERY_FILTER}, None, set()),
        ({}, {'error': 'timed out'}, {'genres'}),
    ])
    def test_only_the_filter_report_looks_like_a_filter(self, monkeypatch, page, boxes, answer, filters):
        filter_line = re.compile(re.search(r't\.match\(/(\^\(genres\|.*?)/\)', page).group(1))
        report, reported = rerank._filter_dimension_report, []

        def keep(*args):
            lines, machine = report(*args)
            reported.extend(line.strip() for line in lines)
            return lines, machine

        monkeypatch.setattr(rerank, '_filter_dimension_report', keep)
        lines = self._log_lines(monkeypatch, boxes, answer)
        read = [line for line in lines if filter_line.match(line)]
        assert read == [line for line in reported if not line.startswith('instrumental=')]
        assert {line.split()[0] for line in read} == filters

    def test_the_page_finds_the_searches_and_the_sentence(self, monkeypatch, page):
        for prefix in ('AI reasoning:', 'PRIMARY:', 'REFINE:', 'TOOL:', 'pre-extract:', 'AI emitted '):
            assert f'match(/^{prefix}' in page or f'match(/{prefix}' in page
        lines = self._log_lines(monkeypatch, {'english': 'Warm rock', 'styles': ['rock'], 'sound': 'warm'})
        lines += self._log_lines(monkeypatch, {'english': 'Warm rock', 'sound': 'warm'})
        named = [line.split(':')[1].strip() for line in lines if line.startswith(('PRIMARY:', 'TOOL:'))]
        assert named == ['text_match', 'text_match'] and set(named) <= self.TOOLS
        assert lines.count('AI reasoning: Warm rock') == 2 == sum(line.startswith('AI emitted ') for line in lines)


def _saved_answers():
    with open(chat_bench.ANSWERS, encoding='utf-8') as handle:
        return json.load(handle)


class TestSavedAnswers:
    NAMES = {
        'artist1': 'Artist A', 'song1': 'Song One', 'artist2': 'Band B', 'song2': 'Tune Two', 'album1': 'Album X',
        'artist3': 'Artist A', 'song3': 'The Zyxw Qrst', 'artist4': 'Artist C', 'song4': 'By the Wayside',
    }

    @pytest.mark.parametrize('model', sorted(_saved_answers()))
    def test_an_answer_that_was_right_still_gives_a_right_plan(self, monkeypatch, model):
        wants = {request['ask']: request['want'] for request in chat_bench.load_requests()}
        checked, wrong = 0, {}
        for ask, saved in _saved_answers()[model].items():
            if saved['right'] < 1 or 'form' not in saved:
                continue
            day = datetime.date.fromisoformat(saved['day'])
            with monkeypatch.context() as patch:
                patch.setattr(datetime, 'date', type('Day', (datetime.date,), {'today': classmethod(lambda _cls, day=day: day)}))
                facts, plan, _logs = _plan(patch, chat_bench.fill(ask, self.NAMES), **chat_bench.fill(saved['form'], self.NAMES))
                facts['seeds'] = chat_bench.facts_of(plan.primaries, [], None, {}).get('seeds')
                missed, _invented = chat_bench.judge(chat_bench.fill(wants[ask], self.NAMES), facts)
            checked += 1
            if missed:
                wrong[ask] = (missed, facts)
        assert checked > 100 and not wrong

    def test_the_saved_answers_hold_placeholders_not_names(self):
        public_words = chat_bench.public_words()
        for answers in _saved_answers().values():
            for ask, saved in answers.items():
                if 'form' in saved:
                    assert chat_bench.without_names(saved['form'], ask, {}, public_words) == saved['form'], ask

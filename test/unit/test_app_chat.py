# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for chat request pre-validation and result shaping.

Covers the input guards and artist-diversity enforcement used by the chat
pipeline.

Main Features:
* Seed-search song-seed validation and search_database filter detection.
* Artist-diversity capping and progressive cap relaxation from the overflow.
* Playlist-length resolution from the request `n`, with no API upper bound.
* Multi-seed search interleaves the seeds rank by rank and drops shared songs.
* The logged AI target never shows a login written in the server URL.
"""

import json

import pytest

import app_chat
import config
from tasks.ai import tools


TRUTHY_SEARCH_FILTERS = {
    'genres': ['rock'],
    'moods': ['sad'],
    'tempo_min': 90,
    'tempo_max': 140,
    'energy_min': 0.2,
    'energy_max': 0.9,
    'key': 'C',
    'scale': 'minor',
    'year_min': 1990,
    'year_max': 1999,
    'min_rating': 4,
    'album': 'Album X',
    'other_features': ['party'],
    'candidate_item_ids': ['abc123'],
    'voices': ['female vocalists'],
    'instrumental': True,
    'exclude_artists': ['Artist B'],
    'exclude_genres': ['Hip-Hop'],
    'duration_min': 360,
    'duration_max': 180,
    'added_within_days': 30,
}


def _song(item_id, artist):
    return {'item_id': item_id, 'artist': artist, 'title': f'{artist} {item_id}'}


def _run_pipeline_with_pool(monkeypatch, songs, payload_extra=None):
    import tasks.ai.planner as planner
    import tasks.mcp_helper as mcp_helper

    def _fake_plan(**kwargs):
        yield from ()
        return {
            'songs': list(songs),
            'song_sources': {s['item_id']: 0 for s in songs},
            'tools_used_history': [],
            'plan_notes': [],
            'executed_query_str': 'stub-query',
            'filter_applied': True,
        }

    monkeypatch.setattr(planner, 'plan_and_execute_once', _fake_plan)
    monkeypatch.setattr(mcp_helper, 'get_library_context', lambda: {'total_songs': 0})
    monkeypatch.setattr(
        app_chat.app_server_context,
        'scope_results',
        lambda rows, _server, **kwargs: list(rows),
    )

    payload = {'userInput': 'build me a playlist', 'ai_provider': 'OLLAMA'}
    payload.update(payload_extra or {})

    log_messages = []
    response, status = app_chat._drain_pipeline(
        app_chat._run_chat_pipeline(payload, log_messages)
    )
    assert status == 200
    return response


class TestSeedSearchSongSeedValidation:
    @pytest.mark.parametrize(
        'title,artist',
        [
            ('', 'Artist'),
            ('Song', ''),
            ('   ', 'Artist'),
            ('Song', '  \t  '),
            ('', ''),
        ],
    )
    def test_song_seed_with_blank_title_or_artist_is_skipped_before_the_similarity_call(
        self, monkeypatch, title, artist
    ):
        calls = []
        monkeypatch.setattr(
            tools,
            '_song_similarity_api_sync',
            lambda *args: calls.append(args) or {'songs': [], 'message': ''},
        )

        result = tools._dispatch_seed_search(
            {'seeds': [{'type': 'song', 'title': title, 'artist': artist}]}, {}
        )

        assert calls == []
        assert result['songs'] == []
        assert 'seed_search: skipping malformed song seed' in result['message']

    def test_complete_song_seed_reaches_the_similarity_call_stripped_of_whitespace(
        self, monkeypatch
    ):
        calls = []

        def _fake_similarity(seed_title, seed_artist, limit):
            calls.append((seed_title, seed_artist, limit))
            return {'songs': [{'item_id': 's1'}], 'message': 'ok'}

        monkeypatch.setattr(tools, '_song_similarity_api_sync', _fake_similarity)

        result = tools._dispatch_seed_search(
            {
                'seeds': [{'type': 'song', 'title': ' Song ', 'artist': ' Artist '}],
                'get_songs': 60,
            },
            {},
        )

        assert calls == [('Song', 'Artist', 60)]
        assert result['songs'] == [{'item_id': 's1'}]


class TestSeedSearchMultiSeedInterleave:
    def test_two_seeds_alternate_rank_by_rank_and_drop_shared_songs(self, monkeypatch):
        per_seed = {
            'Song 1': ['a1', 'a2', 'shared', 'a4'],
            'Song 2': ['b1', 'shared', 'b3'],
        }

        def _fake_similarity(seed_title, seed_artist, limit):
            return {'songs': [{'item_id': i} for i in per_seed[seed_title]], 'message': ''}

        monkeypatch.setattr(tools, '_song_similarity_api_sync', _fake_similarity)

        result = tools._dispatch_seed_search(
            {
                'seeds': [
                    {'type': 'song', 'title': 'Song 1', 'artist': 'Artist A'},
                    {'type': 'song', 'title': 'Song 2', 'artist': 'Artist B'},
                ],
                'get_songs': 60,
            },
            {},
        )

        assert [s['item_id'] for s in result['songs']] == [
            'a1', 'b1', 'a2', 'shared', 'b3', 'a4'
        ]

    def test_the_second_seed_reaches_the_head_of_a_long_first_list(self, monkeypatch):
        def _fake_similarity(seed_title, seed_artist, limit):
            return {
                'songs': [{'item_id': f'{seed_title}-{i}'} for i in range(limit)],
                'message': '',
            }

        monkeypatch.setattr(tools, '_song_similarity_api_sync', _fake_similarity)

        result = tools._dispatch_seed_search(
            {
                'seeds': [
                    {'type': 'song', 'title': 'Song 1', 'artist': 'Artist A'},
                    {'type': 'song', 'title': 'Song 2', 'artist': 'Artist B'},
                ],
                'get_songs': 50,
            },
            {},
        )

        head = [s['item_id'] for s in result['songs'][:10]]
        assert sum(1 for i in head if i.startswith('Song 2-')) == 5


class TestSearchDatabaseFilterDetection:
    def test_other_filter_key_set_is_exactly_the_one_this_module_pins(self):
        assert set(TRUTHY_SEARCH_FILTERS) == set(tools._SEARCH_OTHER_FILTER_KEYS)

    @pytest.mark.parametrize('key', sorted(TRUTHY_SEARCH_FILTERS))
    def test_each_other_filter_key_alone_counts_as_a_filter(self, key):
        assert tools._has_other_search_filters({key: TRUTHY_SEARCH_FILTERS[key]}) is True

    @pytest.mark.parametrize(
        'tool_args',
        [
            {},
            {'artist': 'Artist A'},
            {'get_songs': 200},
            {'genres': [], 'moods': None, 'album': ''},
        ],
    )
    def test_artist_only_and_empty_values_do_not_count_as_a_filter(self, tool_args):
        assert tools._has_other_search_filters(tool_args) is False

    def test_search_database_with_zero_filters_still_runs_the_query_once(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            tools,
            '_database_genre_query_sync',
            lambda *args, **kwargs: calls.append(kwargs.get('fuzzy_match'))
            or {'songs': [], 'message': 'no-op'},
        )

        result = tools._dispatch_search_database({})

        assert calls == [False]
        assert result == {'songs': [], 'message': 'no-op'}

    @pytest.mark.parametrize(
        'extra_filter,expected_fuzzy_calls',
        [
            ({}, ['Artist A']),
            ({'genres': ['rock']}, []),
            ({'voices': ['female vocalists']}, []),
            ({'exclude_genres': ['Hip-Hop']}, []),
        ],
    )
    def test_fuzzy_artist_fallback_runs_only_when_no_other_filter_narrows_the_search(
        self, monkeypatch, extra_filter, expected_fuzzy_calls
    ):
        query_calls = []
        fuzzy_calls = []

        class _FakeConn:
            def close(self):
                pass

        monkeypatch.setattr(
            tools,
            '_database_genre_query_sync',
            lambda *args, **kwargs: query_calls.append(kwargs.get('fuzzy_match'))
            or {'songs': [], 'message': 'empty'},
        )
        monkeypatch.setattr(tools, '_get_db_connection', _FakeConn)
        monkeypatch.setattr(
            tools,
            '_fuzzy_match_author_title',
            lambda conn, name: fuzzy_calls.append(name) or None,
        )

        tool_args = {'artist': 'Artist A'}
        tool_args.update(extra_filter)
        tools._dispatch_search_database(tool_args)

        assert query_calls == [False, True]
        assert fuzzy_calls == expected_fuzzy_calls


class TestArtistDiversityEnforcement:
    @pytest.mark.parametrize('cap', [3, 5])
    def test_final_playlist_holds_at_most_the_configured_songs_per_artist(
        self, monkeypatch, cap
    ):
        monkeypatch.setattr(config, 'MAX_SONGS_PER_ARTIST_PLAYLIST', cap)
        songs = [_song(f'b{i}', 'Band C') for i in range(20)]
        songs += [_song(f'u{i}', f'Solo{i}') for i in range(180)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 100})

        results = response['query_results']
        assert len(results) == 100
        assert [s['item_id'] for s in results if s['artist'] == 'Band C'] == [
            f'b{i}' for i in range(cap)
        ]
        assert f'removed {20 - cap} excess songs from pool (max {cap}/artist)' in response['message']

    def test_overflow_songs_are_dropped_when_the_capped_pool_already_fills_the_target(
        self, monkeypatch
    ):
        monkeypatch.setattr(config, 'MAX_SONGS_PER_ARTIST_PLAYLIST', 5)
        songs = [_song(f'a{a}s{i}', f'Artist{a}') for a in range(20) for i in range(10)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 100})

        results = response['query_results']
        assert [s['item_id'] for s in results] == [
            f'a{a}s{i}' for a in range(20) for i in range(5)
        ]
        assert 'Progressive cap relaxation' not in response['message']

    def test_pool_short_of_target_relaxes_the_cap_until_the_overflow_is_exhausted(
        self, monkeypatch
    ):
        monkeypatch.setattr(config, 'MAX_SONGS_PER_ARTIST_PLAYLIST', 5)
        songs = [_song(f'a{i}', 'ArtistA') for i in range(30)]
        songs += [_song(f'b{i}', 'ArtistB') for i in range(30)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 100})

        results = response['query_results']
        assert len(results) == 60
        assert len([s for s in results if s['artist'] == 'ArtistA']) == 30
        assert len([s for s in results if s['artist'] == 'ArtistB']) == 30
        assert (
            'Progressive cap relaxation: 5 -> 30/artist to reach 60 songs' in response['message']
        )

    def test_cap_relaxation_admits_one_song_per_artist_per_level_so_small_overflows_go_first(
        self, monkeypatch
    ):
        monkeypatch.setattr(config, 'MAX_SONGS_PER_ARTIST_PLAYLIST', 5)
        songs = [_song(f'a{i}', 'ArtistA') for i in range(20)]
        songs += [_song(f'b{i}', 'ArtistB') for i in range(6)]
        songs += [_song(f'u{i}', f'Solo{i}') for i in range(80)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 100})

        results = response['query_results']
        assert len(results) == 100
        assert [s['item_id'] for s in results if s['artist'] == 'ArtistB'] == [
            f'b{i}' for i in range(6)
        ]
        assert [s['item_id'] for s in results if s['artist'] == 'ArtistA'] == [
            f'a{i}' for i in range(14)
        ]
        assert (
            'Progressive cap relaxation: 5 -> 14/artist to reach 100 songs' in response['message']
        )


class TestPlaylistLength:
    def test_request_without_n_falls_back_to_the_configured_default(self, monkeypatch):
        monkeypatch.setattr(config, 'INSTANT_PLAYLIST_DEFAULT_N_RESULTS', 50)
        songs = [_song(f'u{i}', f'Solo{i}') for i in range(300)]

        response = _run_pipeline_with_pool(monkeypatch, songs)

        assert len(response['query_results']) == 50
        assert 'Target: 50 songs' in response['message']

    def test_requested_n_sets_the_playlist_length(self, monkeypatch):
        songs = [_song(f'u{i}', f'Solo{i}') for i in range(300)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 25})

        assert len(response['query_results']) == 25
        assert 'Target: 25 songs' in response['message']

    def test_api_honours_an_n_above_the_frontend_only_maximum(self, monkeypatch):
        monkeypatch.setattr(config, 'INSTANT_PLAYLIST_MAX_N_RESULTS', 200)
        songs = [_song(f'u{i}', f'Solo{i}') for i in range(600)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 500})

        assert len(response['query_results']) == 500

    def test_collected_pool_grows_with_the_target_so_a_long_playlist_can_fill(self, monkeypatch):
        songs = [_song(f'u{i}', f'Solo{i}') for i in range(4000)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 300})

        assert len(response['query_results']) == 300

    @pytest.mark.parametrize('bad_value', ['many', None, '', {'n': 10}])
    def test_unparsable_n_falls_back_to_the_configured_default(self, monkeypatch, bad_value):
        monkeypatch.setattr(config, 'INSTANT_PLAYLIST_DEFAULT_N_RESULTS', 50)
        songs = [_song(f'u{i}', f'Solo{i}') for i in range(300)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': bad_value})

        assert len(response['query_results']) == 50

    def test_a_fractional_n_is_truncated_to_a_whole_number_of_songs(self, monkeypatch):
        songs = [_song(f'u{i}', f'Solo{i}') for i in range(300)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': 12.7})

        assert len(response['query_results']) == 12

    @pytest.mark.parametrize('bad_value', [0, -5])
    def test_n_below_one_is_floored_to_a_single_song(self, monkeypatch, bad_value):
        songs = [_song(f'u{i}', f'Solo{i}') for i in range(300)]

        response = _run_pipeline_with_pool(monkeypatch, songs, {'n': bad_value})

        assert len(response['query_results']) == 1


class TestLoggedAiTarget:
    @pytest.mark.parametrize('provider, field', [
        ('OPENAI', 'openai_server_url'), ('OLLAMA', 'ollama_server_url'),
    ])
    def test_the_url_is_logged_without_its_login(self, monkeypatch, caplog, provider, field):
        password = 'hidden-word'
        monkeypatch.setattr(config, 'OPENAI_API_KEY', 'k')
        monkeypatch.setattr(app_chat, '_openai_key_for_url', lambda url: 'k')
        with caplog.at_level('INFO'):
            _run_pipeline_with_pool(monkeypatch, [], {
                'ai_provider': provider, field: f'http://user:{password}@ai.example/v1/x',
            })
        assert 'url=http://***@ai.example/v1/x' in caplog.text
        assert password not in caplog.text


class TestStreamingErrorEvent:
    @staticmethod
    def _error_event(monkeypatch, failure):
        from flask import Flask

        def _pipeline(data, log_messages):
            raise failure
            yield

        monkeypatch.setattr(app_chat, '_run_chat_pipeline', _pipeline)
        monkeypatch.setattr(
            app_chat.app_server_context, 'resolve_request_server_id', lambda data: None
        )
        app = Flask(__name__)
        app.register_blueprint(app_chat.chat_bp, url_prefix='/chat')
        response = app.test_client().post(
            '/chat/api/chatPlaylistStream', json={'userInput': 'calm piano'}
        )
        events = [
            json.loads(line[len('data: '):])
            for line in response.get_data(as_text=True).splitlines()
            if line.startswith('data: ')
        ]
        return next(event for event in events if event['type'] == 'error')

    def test_a_classified_failure_shows_its_own_message_not_the_generic_one(self, monkeypatch):
        operational_error = type('OperationalError', (Exception,), {'__module__': 'psycopg2'})

        event = self._error_event(monkeypatch, operational_error('server closed'))

        assert event['error_code'] == 4001
        assert event['error'] == event['error_message'], (
            'chat.html renders the error alias through apiErrorText; a fixed generic alias '
            'hid the database outage the event had already classified'
        )
        assert 'server closed' not in json.dumps(event)

    def test_an_unclassified_failure_keeps_the_generic_text(self, monkeypatch):
        event = self._error_event(monkeypatch, KeyError('secret detail'))

        assert event['error_code'] == 9999
        assert event['error'] == 'An internal error has occurred.'
        assert 'secret detail' not in json.dumps(event)

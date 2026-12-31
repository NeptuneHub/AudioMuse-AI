# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The names of a chat request, looked up in a real Postgres library.

Seeds the score table and runs the lookups of tasks.ai.tool_impl and the name
step of tasks.ai.planner: the SQL that a mocked cursor cannot check.

Main Features:
* artist, song and album found as typed, with a typo, without accents or punctuation, or not at all
* a song title alone, a title with a word too much, a title of several artists, a song of another artist with the same title
* an album in track order, and one title shared by two artists
* the planner: the wrong kind, "title di artist" in one box, a missing song that falls back to its artist
* a song with the name of its album comes first; a title typed right beside its artist, with nothing between them
* a title and an artist given apart are one name only when the library has that song or album by that artist
* candidates put in order by a text, from the vectors of both tables; a song without a usable vector is not ranked
* search_database with several artists, and the whole-word match of each of them
"""

import contextlib

import numpy as np
import psycopg2
import pytest

import config
from tasks import clap_text_search, lyrics_manager
from tasks.ai import calibration, planner, tool_impl

SONGS = (
    ('s1', 'Long Zyxw Title', 'Artist A', 'Album X', '/a/x/01'),
    ('s2', 'Second Zyxw Title (Live)', 'Artist A', 'Album X', '/a/x/02'),
    ('s3', 'Third Song', 'Artist A', 'Album X', '/a/x/03'),
    ('s4', 'Fourth Song', 'Artist A', 'Album X (Deluxe)', '/a/xd/04'),
    ('s5', 'Shared Zyxw Title', 'Artist A', 'Album Y', '/a/y/01'),
    ('s6', 'Shared Zyxw Title', 'Qrst & The Bandname', 'Album Z', '/b/z/01'),
    ('s7', 'Only Here Zyxw', 'Qrst & The Bandname', 'Greatest Zyxw', '/b/g/01'),
    ('s8', 'Other Song', 'S\u00e9nor Qwertz', 'Greatest Zyxw', '/c/g/01'),
    ('s9', 'Guest Song', 'Artist A feat. S\u00e9nor Qwertz', 'Album Y', '/a/y/02'),
)


@pytest.fixture
def library(shared_pg_dsn, monkeypatch):
    with contextlib.closing(psycopg2.connect(shared_pg_dsn)) as conn, conn, conn.cursor() as cur:
        cur.execute('DROP TABLE IF EXISTS score CASCADE')
        cur.execute(
            'CREATE TABLE score (item_id TEXT PRIMARY KEY, title TEXT, author TEXT, album TEXT, album_artist TEXT, '
            'tempo REAL, key TEXT, scale TEXT, mood_vector TEXT, energy REAL, other_features TEXT, year INTEGER, '
            'rating INTEGER, file_path TEXT, duration REAL, created_at TIMESTAMP)')
        cur.executemany(
            'INSERT INTO score (item_id, title, author, album, file_path) VALUES (%s, %s, %s, %s, %s)', SONGS)
    monkeypatch.setattr(tool_impl, 'get_db_connection', lambda: psycopg2.connect(shared_pg_dsn))
    with contextlib.closing(psycopg2.connect(shared_pg_dsn)) as conn:
        yield conn


@pytest.mark.integration
class TestNamesInTheLibrary:
    @pytest.mark.parametrize('typed, found', [
        ('artist a', 'Artist A'),
        ('The Artist A', 'Artist A'),
        ('Senor Qwertz', 'S\u00e9nor Qwertz'),
        ('Se\u00f1or Qwetrz', 'S\u00e9nor Qwertz'),
        ('Qrst and the Bandname', 'Qrst & The Bandname'),
        ('Bandname', 'Qrst & The Bandname'),
        ('Somebody Else', None),
    ])
    def test_artist(self, library, typed, found):
        lines = []
        assert tool_impl._find_artist(library, typed, lines) == found
        assert found or lines == [f"Artist '{typed}' is not in the library"]

    @pytest.mark.parametrize('title, artist, item_id', [
        ('long zyxw title', 'ARTIST A', 's1'),
        ('Long Zywx Title', 'Artist A', 's1'),
        ('Long Zyxw Title', 'Aritst A', 's1'),
        ('Second Zyxw Title', 'Artist A', 's2'),
        ('Shared Zyxw Title', 'Qrst & the Bandname', 's6'),
        ('Guest Song', 'Artist A', 's9'),
        ('Only Here Zyxw', 'Artist A', None),
        ('first Long Zyxw Title', 'Artist A', 's1'),
        ('the song Shared Zyxw Title', 'Qrst & the Bandname', 's6'),
        ('Something Else Entirely Third Song', 'Artist A', None),
        ('Only Here Zyxw', '', 's7'),
        ('Only Here Zywx', '', 's7'),
        ('Shared Zyxw Title', '', 's5'),
        ('Only Here Zyxw', 'Somebody Else', 's7'),
        ('Shared Zyxw Title', 'Somebody Else', None),
        ('No Such Title', '', None),
    ])
    def test_song(self, library, title, artist, item_id):
        lines = []
        row = tool_impl._resolve_song_row(library, title, artist, lines)
        assert (row and row['item_id']) == item_id
        assert item_id or 'is not in the library' in lines[-1]

    @pytest.mark.parametrize('title, artist, found', [
        ('album x', None, {'album': 'Album X', 'artist': 'Artist A', 'shared': False}),
        ('Album Y', 'Artist A', {'album': 'Album Y', 'artist': 'Artist A', 'shared': False}),
        ('Greatest Zywx', 'S\u00e9nor Qwertz', {'album': 'Greatest Zyxw', 'artist': 'S\u00e9nor Qwertz', 'shared': True}),
        ('Greatest Zyxw', 'Artist A', None),
        ('Missing Album', None, None),
    ])
    def test_album(self, library, title, artist, found):
        lines = []
        assert tool_impl._find_album(library, title, artist, lines) == found
        is_as_typed = bool(found) and found['album'].lower() == title.lower()
        assert len(lines) == (0 if is_as_typed else 1)

    def test_album_songs_come_in_track_order_and_only_of_that_artist(self, library):
        songs = tool_impl._album_songs(library, 'Album X', 'Artist A', 10)
        assert [song['item_id'] for song in songs] == ['s1', 's2', 's3', 's4']
        assert [song['item_id'] for song in tool_impl._album_songs(library, 'Album X', 'Artist A', 2)] == ['s1', 's3']
        shared = tool_impl._album_songs(library, 'Greatest Zyxw', 'S\u00e9nor Qwertz', 10)
        assert [song['item_id'] for song in shared] == ['s8']


def _named(kind, title, artist, role='similar'):
    return {'words': title or artist, 'kind': kind, 'title': title, 'artist': artist, 'role': role}


@pytest.mark.integration
class TestNamesOfThePlanner:
    @pytest.mark.parametrize('name, kind, title, artist', [
        (_named('artist', '', 'Album X'), 'album', 'Album X', 'Artist A'),
        (_named('song', 'Artist A', ''), 'artist', '', 'Artist A'),
        (_named('album', 'Long Zyxw Title', '', 'play'), 'song', 'Long Zyxw Title', 'Artist A'),
        (_named('album', 'Long Zyxw Title di Artist A', ''), 'song', 'Long Zyxw Title', 'Artist A'),
        (_named('song', 'Only Here Zyxw - Qrst & The Bandname', ''), 'song', 'Only Here Zyxw', 'Qrst & The Bandname'),
        (_named('song', 'No Such Title', 'Artist A'), 'artist', '', 'Artist A'),
    ])
    def test_found_as_something_else(self, library, name, kind, title, artist):
        found = planner._in_library(library, name, [])
        assert found['found'] and (found['kind'], found['title'], found['artist']) == (kind, title, artist)
        assert found['role'] == 'similar'

    def test_a_name_that_is_nowhere_says_so_once(self, library):
        lines = []
        name = _named('artist', '', 'Nobody of the North')
        assert planner._in_library(library, name, lines) == {**name, 'found': False}
        assert lines == ["Artist 'Nobody of the North' is not in the library"]


@pytest.mark.integration
class TestASongWithTheNameOfItsAlbum:
    @pytest.fixture(autouse=True)
    def title_songs(self, library, shared_pg_dsn):
        rows = (
            ('t1', 'Name Of Both', 'Artist A', 'Name of Both', '/a/t/01'),
            ('t2', 'Another Song', 'Artist A', 'Name of Both', '/a/t/02'),
            ('t3', 'Later Both (Remastered)', 'S\u00e9nor Qwertz', 'Later Both (Deluxe)', '/c/t/01'),
            ('t4', 'Name of Both at Night', 'Qrst & The Bandname', 'Other Album', '/b/t/01'),
        )
        with contextlib.closing(psycopg2.connect(shared_pg_dsn)) as conn, conn, conn.cursor() as cur:
            cur.executemany('INSERT INTO score (item_id, title, author, album, file_path) VALUES (%s, %s, %s, %s, %s)', rows)

    @pytest.mark.parametrize('name, kind, title, artist', [
        (_named('album', 'name of both', ''), 'song', 'Name Of Both', 'Artist A'),
        (_named('album', 'Later Both', 'Senor Qwertz', 'play'), 'song', 'Later Both (Remastered)', 'S\u00e9nor Qwertz'),
        ({**_named('album', 'Name of Both', 'Artist A'), 'says_album': True}, 'album', 'Name of Both', 'Artist A'),
        (_named('album', 'Album X', 'Artist A'), 'album', 'Album X', 'Artist A'),
    ])
    def test_the_song_wins_unless_the_request_says_album(self, library, name, kind, title, artist):
        found = planner._in_library(library, name, [])
        assert (found['kind'], found['title'], found['artist']) == (kind, title, artist)

    def test_an_album_of_several_artists_is_not_taken_for_a_missing_artist(self, library):
        assert planner._look_up(library, 'album', 'Greatest Zyxw', 'Somebody Else', []) is None
        assert planner._look_up(library, 'album', 'Greatest Zyxw', '', [])['title'] == 'Greatest Zyxw'

    @pytest.mark.parametrize('typed, title, artist', [
        ('later both senor qwertz', 'Later Both (Remastered)', 'S\u00e9nor Qwertz'),
        ('Senor Qwertz later both', 'Later Both (Remastered)', 'S\u00e9nor Qwertz'),
        ('qrst and the bandname only here zyxw', 'Only Here Zyxw', 'Qrst & The Bandname'),
        ('only here zyxw artist a', None, None),
        ('nothing of the kind', None, None),
    ])
    def test_a_title_and_an_artist_with_nothing_between(self, library, typed, title, artist):
        lines = []
        found = planner._title_and_artist(library, typed, lines)
        assert (found and (found['title'], found['artist'])) == (title and (title, artist))
        assert not any('is not in the library' in line for line in lines)

    @pytest.mark.parametrize('kind, title, between, artist, found', [
        ('song', 'long zyxw title', 'von', 'artist a', [('song', 'Long Zyxw Title', 'Artist A')]),
        ('song', 'only here zyxw', 'and', 'artist a',
         [('song', 'Only Here Zyxw', 'Qrst & The Bandname'), ('artist', '', 'Artist A')]),
        ('song', 'only here zyxw', 'by', 'artist a', [('artist', '', 'Artist A')]),
        ('song', 'only here zyxw', 'and', 'somebody else',
         [('song', 'Only Here Zyxw', 'Qrst & The Bandname'), ('artist', '', 'somebody else')]),
        ('album', 'album x', 'von', 'artist a', [('album', 'Album X', 'Artist A')]),
        ('album', 'album x', 'and', 'senor qwertz', [('album', 'Album X', 'Artist A'), ('artist', '', 'S\u00e9nor Qwertz')]),
    ])
    def test_a_title_and_an_artist_are_one_name_when_the_library_has_it(
        self, library, shared_pg_dsn, monkeypatch, kind, title, between, artist, found
    ):
        monkeypatch.setattr('tasks.mcp_helper.get_db_connection', lambda: psycopg2.connect(shared_pg_dsn))
        request = f'like {title} {between} {artist}'
        entries = [{**_named(kind, title, ''), 'words': title}, {**_named('artist', '', artist), 'words': artist}]
        form = planner.check_form({**planner.blank_form(), 'english': request, 'names': entries}, request)
        lines = []
        read = planner._look_up_names(form, planner._wishes_of_form(form, None), request, lines)
        assert [(name['kind'], name['title'], name['artist']) for name in read['names']] == found
        assert ("Artist 'somebody else' is not in the library" in lines) is (artist == 'somebody else')

    def test_a_title_beside_the_artist(self, library, shared_pg_dsn, monkeypatch):
        monkeypatch.setattr('tasks.mcp_helper.get_db_connection', lambda: psycopg2.connect(shared_pg_dsn))
        form = {
            **planner.blank_form(), 'english': 'Songs like Senor Qwertz later both, about rain', 'journey': [],
            'origin': '', 'lyrics': 'rain', 'names': [{**_named('artist', '', 'Senor Qwertz'), 'guess': False}],
        }
        wishes = planner._wishes_of_form(form, None)
        read = planner._look_up_names(form, wishes, 'songs like senor qwertz later both about rain', [])
        assert [(name['kind'], name['title']) for name in read['names']] == [('song', 'Later Both')]
        assert read['lyrics'] == 'rain' and wishes['filled'] == {}
        assert sorted(tool_impl._artist_titles(library, 'S\u00e9nor Qwertz')) == ['Later Both', 'Other Song']


@pytest.mark.integration
class TestSongsPutInOrderByAText:
    @pytest.fixture
    def vectors(self, shared_pg_dsn, monkeypatch):
        def packed(*numbers):
            return psycopg2.Binary(np.array(numbers, np.float32).tobytes())

        with contextlib.closing(psycopg2.connect(shared_pg_dsn)) as conn, conn, conn.cursor() as cur:
            for table in ('clap_embedding', 'lyrics_embedding'):
                cur.execute(f'DROP TABLE IF EXISTS {table} CASCADE')
                cur.execute(f'CREATE TABLE {table} (item_id TEXT PRIMARY KEY, embedding BYTEA)')
                cur.execute(
                    f'INSERT INTO {table} VALUES (%s, %s), (%s, %s), (%s, %s), (%s, %s)',
                    ('s1', packed(1, 0, 0), 's2', packed(0, 1, 0), 's3', packed(1, 1, 0), 's4', packed(1, 0)))
            cur.execute("INSERT INTO lyrics_embedding VALUES ('s5', NULL)")
        monkeypatch.setattr(config, 'CLAP_EMBEDDING_DIMENSION', 3)
        monkeypatch.setattr(config, 'LYRICS_EMBEDDING_DIMENSION', 3)
        monkeypatch.setattr(calibration, 'EMBEDDING_FETCH_CHUNK', 2)
        monkeypatch.setattr(calibration, 'get_db_connection', lambda: psycopg2.connect(shared_pg_dsn))

    @pytest.mark.parametrize('mode, module', [('audio', clap_text_search), ('lyrics', lyrics_manager)])
    def test_songs_without_a_usable_vector_are_not_ranked(self, vectors, monkeypatch, mode, module):
        monkeypatch.setattr(module, 'embed_text_query', lambda _query: np.array([0.0, 1.0, 0.0], np.float32))
        ranks = calibration.text_ranks(['s1', 's2', 's3', 's4', 's5', 'gone'], 'rain', mode)
        assert ranks == {'s2': 1.0, 's3': pytest.approx(2 / 3), 's1': pytest.approx(1 / 3)}


@pytest.mark.integration
class TestSearchBySeveralArtists:
    def _ids(self, artist, fuzzy=False):
        result = tool_impl._database_genre_query_sync(None, 50, artist=artist, fuzzy_match=fuzzy)
        return {song['item_id'] for song in result['songs']}

    def test_exact_and_whole_word(self, library):
        assert self._ids('Artist A') == {'s1', 's2', 's3', 's4', 's5'}
        assert self._ids(['Artist A', 's\u00e9nor qwertz']) == {'s1', 's2', 's3', 's4', 's5', 's8'}
        assert self._ids(['Bandname', 'Qwertz'], fuzzy=True) == {'s6', 's7', 's8', 's9'}
        assert self._ids(['Bandnam'], fuzzy=True) == set()

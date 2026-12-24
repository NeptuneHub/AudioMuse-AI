# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Real-Postgres coverage of the minimum-songs filter of Artist Similarity.

Drives find_similar_artists and find_dissimilar_artist with in-memory artist profiles against an ephemeral
Postgres seeded with two media servers that hold different songs of the same
artists.

Main Features:
* The minimum counts the songs of the selected server, never the whole catalogue
* The default server also counts legacy rows that have no fp_ id
* The most dissimilar artist follows the same minimum, and an artist without
  songs on the selected server is left out
"""

import numpy as np
import pytest

pytestmark = pytest.mark.integration

psycopg2 = pytest.importorskip('psycopg2')

ON_BOTH = [f'fp_{i}' for i in range(3)]
ONLY_MAIN = [f'fp_{i}' for i in range(3, 5)]


@pytest.fixture
def conn(shared_pg_dsn):
    connection = psycopg2.connect(shared_pg_dsn)
    with connection.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS artist_server_map, track_server_map, music_servers, score CASCADE")
        cur.execute("CREATE TABLE score (item_id TEXT PRIMARY KEY, title TEXT, author TEXT)")
        cur.execute(
            "CREATE TABLE music_servers (server_id TEXT PRIMARY KEY, name TEXT, "
            "server_type TEXT, creds JSONB DEFAULT '{}', music_libraries TEXT DEFAULT '', "
            "is_default BOOLEAN NOT NULL DEFAULT FALSE, track_count INTEGER, "
            "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        cur.execute(
            "CREATE TABLE artist_server_map (artist_name TEXT, server_id TEXT, "
            "provider_artist_id TEXT, PRIMARY KEY (artist_name, server_id))"
        )
        cur.execute(
            "CREATE TABLE track_server_map (item_id TEXT, server_id TEXT, "
            "provider_track_id TEXT, PRIMARY KEY (server_id, provider_track_id))"
        )
        cur.executemany(
            "INSERT INTO music_servers (server_id, name, server_type, is_default) "
            "VALUES (%s, %s, 'jellyfin', %s)",
            [('main', 'Main', True), ('second', 'Second', False)],
        )
        songs = [(item_id, 'Artist A') for item_id in ON_BOTH + ONLY_MAIN]
        songs += [('fp_9', 'Artist B'), ('legacy-1', 'Artist B')]
        songs += [('fp_10', ''), ('fp_11', ''), ('fp_12', None), ('fp_13', None)]
        cur.executemany("INSERT INTO score (item_id, title, author) VALUES (%s, 'T', %s)", songs)
        mapped = [(item_id, 'main') for item_id, _artist in songs if item_id.startswith('fp_')]
        mapped += [(item_id, 'second') for item_id in ON_BOTH + ['fp_9']]
        cur.executemany(
            "INSERT INTO track_server_map (item_id, server_id, provider_track_id) "
            "VALUES (%s, %s, %s)",
            [(item_id, server, f'{server}-{item_id}') for item_id, server in mapped],
        )
    connection.commit()
    yield connection
    connection.rollback()
    with connection.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS artist_server_map, track_server_map, music_servers, score CASCADE")
    connection.commit()
    connection.close()


@pytest.fixture
def found(conn, monkeypatch):
    import tasks.artist_gmm_manager as agm
    from tasks.mediaserver import registry

    def profile(x, y):
        return {'means': np.array([[x, y]], dtype=np.float32), 'weights': [1.0], 'n_components': 1}

    profiles = {
        'Seed': profile(1.0, 0.0),
        'Artist A': profile(1.0, 0.2),
        'Artist B': profile(0.2, 1.0),
        'Not on any server': profile(0.0, 1.0),
    }
    monkeypatch.setattr(agm, 'artist_index', object())
    monkeypatch.setattr(agm, 'artist_map', dict(enumerate(profiles)))
    monkeypatch.setattr(agm, 'reverse_artist_map', {name: i for i, name in enumerate(profiles)})
    monkeypatch.setattr(agm, 'artist_gmm_params', profiles)
    monkeypatch.setattr(registry, 'get_db', lambda: conn)

    def search(min_tracks, server_id=None):
        rows = agm.find_similar_artists('Seed', n=10, min_tracks=min_tracks, server_id=server_id)
        return [row['artist'] for row in rows]

    return search


@pytest.fixture
def farthest(found):
    from tasks.artist_gmm_manager import find_dissimilar_artist

    def search(min_tracks, server_id=None):
        row = find_dissimilar_artist('Seed', min_tracks=min_tracks, server_id=server_id)
        return row and row['artist']

    return search


def test_the_default_server_is_used_when_none_is_selected(found):
    assert found(5) == ['Artist A']
    assert found(6) == []


def test_the_minimum_counts_the_songs_of_the_selected_server(found):
    assert found(3, 'second') == ['Artist A']
    assert found(4, 'second') == []


def test_legacy_rows_count_only_on_the_default_server(found):
    assert found(2, 'main') == ['Artist A', 'Artist B']
    assert found(2, 'second') == ['Artist A']


def test_the_dissimilar_artist_follows_the_same_minimum(farthest):
    assert farthest(2, 'main') == 'Artist B'
    assert farthest(2, 'second') == 'Artist A'
    assert farthest(5, 'main') == 'Artist A'
    assert farthest(6, 'main') is None


def test_an_artist_without_songs_on_the_server_is_left_out(farthest):
    assert farthest(1) == 'Artist B'

# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Artist similarity (ALGORITHM.md section 11) on the five fixture performers.

Each album is one performer, so the artist index built at analysis time holds
every performer; search finds them by a name fragment, similarity ranks the
others without echoing the query artist, and the per-artist track list carries
provider ids.

Main Features:
* /api/search_artists finds a performer by a fragment with its track count
* /api/similar_artists ranks the other performers, honours n, and answers 404
  for an unknown artist and 400 without a query
* min_tracks keeps only artists with enough songs and its default changes nothing
* /api/dissimilar_artist returns the one farthest performer
* /api/artist_tracks lists the performer's clips with provider ids
"""

import urllib.parse

import pytest

from test.e2e.e2e_helpers import assert_no_fp_ids, scalar

pytestmark = pytest.mark.e2e

ARTIST = 'Airmen of Note'


def test_search_artists(stack, api, library, analyzed_library):
    results = api.json('GET', '/api/search_artists?query=Airm')
    assert_no_fp_ids(results)
    assert results, results
    match = next((r for r in results if r.get('artist') == ARTIST or r.get('name') == ARTIST), None)
    assert match is not None, results
    if 'track_count' in match:
        assert match['track_count'] == 3, match


def test_similar_artists(stack, api, library, analyzed_library):
    results = api.json('GET', '/api/similar_artists?artist=' + urllib.parse.quote(ARTIST) + '&n=3')
    assert_no_fp_ids(results)
    assert 1 <= len(results) <= 3, results
    names = [r.get('artist') or r.get('name') for r in results]
    assert ARTIST not in names, names
    assert all('divergence' in r or 'distance' in r or 'score' in r for r in results), results
    with_components = api.json(
        'GET', '/api/similar_artists?artist=' + urllib.parse.quote(ARTIST) + '&n=2&include_component_matches=true'
    )
    assert_no_fp_ids(with_components)
    assert with_components
    assert api.get('/api/similar_artists?artist=Nobody%20Here&n=3').status_code == 404
    assert api.get('/api/similar_artists').status_code == 400


def test_minimum_songs_and_the_dissimilar_artist(stack, api, library, analyzed_library):
    artist = 'artist=' + urllib.parse.quote(ARTIST)
    everyone = api.json('GET', f'/api/similar_artists?{artist}&n=500')
    enough = api.json('GET', f'/api/similar_artists?{artist}&n=500&min_tracks=2')
    assert_no_fp_ids(enough)
    assert all(row['track_count'] >= 2 for row in enough), enough
    assert {row['artist'] for row in enough} >= {
        row['artist'] for row in everyone if row['track_count'] >= 2
    }
    distances = [row['divergence'] for row in enough]
    assert distances == sorted(distances)
    assert ARTIST not in [row['artist'] for row in enough]

    farthest = api.json('GET', f'/api/dissimilar_artist?{artist}&min_tracks=2')
    assert_no_fp_ids(farthest)
    assert farthest == enough[-1]
    anyone = api.json('GET', f'/api/dissimilar_artist?{artist}')
    assert anyone['artist'] != ARTIST
    assert anyone['divergence'] >= farthest['divergence']

    short = f'/api/similar_artists?{artist}&n=3'
    assert api.json('GET', short + '&min_tracks=1') == api.json('GET', short)
    assert api.get(f'/api/similar_artists?{artist}&min_tracks=100000').status_code == 404
    assert api.get(f'/api/dissimilar_artist?{artist}&min_tracks=100000').status_code == 404
    assert api.get('/api/dissimilar_artist?artist=Nobody%20Here').status_code == 404
    assert api.get('/api/dissimilar_artist').status_code == 400


def test_artist_tracks(stack, api, library, analyzed_library):
    tracks = api.json('GET', '/api/artist_tracks?artist=' + urllib.parse.quote(ARTIST))
    assert_no_fp_ids(tracks)
    ids = {t['item_id'] for t in tracks}
    assert ids == {library.pid(k) for k in ('E01', 'E02', 'E03')}, tracks


def test_artist_index_tables(stack, db, library, analyzed_library):
    assert scalar(db, 'SELECT count(*) FROM artist_server_map') >= library.counts['clip_artists']
    assert scalar(db, 'SELECT count(*) FROM artist_metadata_data') >= 1

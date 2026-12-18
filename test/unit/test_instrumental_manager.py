# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Automatic recording classification and scoped search regression tests.

Main Features:
* DCLAP "singing" limits for instrumental and vocals modes, bad vectors and
  lyric markers that disagree.
* Sparse index masks, request-local modes, radios, maps and playlist writes.
"""

from unittest.mock import Mock, patch

import numpy as np
import pytest
from flask import Flask

import config
from app_alchemy import alchemy_bp
from app_instrumental import instrumental_bp
from app_ivf import ivf_bp
from tasks import instrumental_manager as vocals
from tasks.paged_ivf import PagedIvfIndex


def audio(singing):
    text = vocals._text_vectors()[0]
    other = np.zeros_like(text)
    other[np.argmin(np.abs(text))] = 1.0
    other -= (other @ text) * text
    other /= np.linalg.norm(other)
    return (singing * text + np.sqrt(1 - singing ** 2) * other).astype(np.float32)


def evidence(item_id='edition', title='Song A (Instrumental)', moods='instrumental:0.537',
             lyrics=False, singing=-0.05):
    vector = config.LYRICS_INSTRUMENTAL_EMBEDDING.copy()
    axes = np.full(vocals._axis_dimension(), config.LYRICS_INSTRUMENTAL_AXIS_FILL, dtype=np.float32)
    if lyrics:
        vector = np.roll(vector, 1)
        axes[0] = 0.1
    return [item_id, title, moods, vector.tobytes(), axes.tobytes(), audio(singing).tobytes()]


def test_dclap_singing_decides_both_modes_and_tags_only_relax_the_limit():
    rows = [
        evidence(),
        evidence('sung', 'Song B', 'female vocalists:0.52', True, 0.2),
        evidence('heard singing', 'Song C', singing=0.08),
        evidence('wrong lyrics', lyrics=True),
        evidence('jazz horns', 'Song D', 'jazz:0.6,instrumental:0.52,female vocalists:0.53', singing=0.04),
        evidence('untagged quiet', 'Song E', 'rock:0.6', singing=-0.01),
        evidence('untagged faint', 'Song F', 'rock:0.6', singing=0.03),
        evidence('edition faint', 'Song G - Instrumental', 'rock:0.6', singing=0.04),
        evidence('sung but silent', 'Song H', 'rock:0.6', True, 0.02),
        evidence('tagged lyrics', 'Song I', 'instrumental:0.52', True, 0.3),
        evidence('karaoke', 'Song J (Karaoke)', 'pop:0.6', True, 0.3),
        evidence('untitled', '  ', singing=-0.1),
    ]
    assert list(vocals._eligible_rows(rows, vocals.INSTRUMENTAL)) == [
        'edition', 'jazz horns', 'untagged quiet', 'edition faint',
    ]
    assert list(vocals._eligible_rows(rows, vocals.VOCALS)) == ['sung']


@pytest.mark.parametrize('column', [3, 4, 5])
@pytest.mark.parametrize('bad', [None, b'', b'abc', 0., np.nan, np.inf])
def test_bad_vectors_never_pass(column, bad):
    for mode in (vocals.INSTRUMENTAL, vocals.VOCALS):
        row = evidence() if mode == vocals.INSTRUMENTAL else evidence('v', 'Song', 'rock:0.6', True, 0.3)
        row[column] = (np.full(len(row[column]) // 4, bad, dtype=np.float32).tobytes()
                       if isinstance(bad, float) else bad)
        assert not list(vocals._eligible_rows([row], mode))


def test_lyrics_and_axis_must_agree():
    instrumental = evidence()
    sung = evidence('v', 'Song', 'rock:0.6', True, 0.3)
    instrumental[4], sung[4] = sung[4], instrumental[4]
    for mode in (vocals.INSTRUMENTAL, vocals.VOCALS):
        assert not list(vocals._eligible_rows([instrumental, sung], mode))


def test_sparse_filter_reads_the_right_cells_and_preserves_shared_server_mask():
    index = PagedIvfIndex(
        np.eye(2), np.array([0, 1, 1]), ['seed', 'edition', 'other-server'],
        2, 'angular', 'test', Mock(), nprobe=1,
    )
    server = np.array([True, True, False])
    index._availability_mask = Mock(return_value=server)
    cells = {
        0: (np.array([0]), np.array([[1., 0.]], dtype=np.float32)),
        1: (np.array([1, 2]), np.array([[0., 1.], [1., 0.]], dtype=np.float32)),
    }
    index._read_cells = Mock(return_value=cells)
    with vocals.use_mode(vocals.INSTRUMENTAL):
        vocals.current().instrumentals = frozenset(['edition', 'other-server'])
        assert index.query([1, 0], 10)[0] == [1]
        assert list(index._read_cells.call_args.args[0]) == [1]
        assert index.get_vector(0) is not None
    with vocals.use_mode(vocals.VOCALS), patch.object(vocals, '_classify', return_value={'edition'}):
        assert index.query([1, 0], 1)[0] == [1]
    with vocals.use_mode(vocals.MIXED), patch('tasks.instrumental_manager._classify') as classify:
        assert index.query([1, 0], 1)[0] == [0]
        classify.assert_not_called()
    with vocals.use_mode(vocals.INSTRUMENTAL):
        vocals.current().instrumentals = frozenset()
        assert index.query([1, 0], 10) == ([], [])
    assert server.tolist() == [True, True, False]


def test_vocals_fill_top_k_and_check_each_id_once_per_search():
    ids = [str(i) for i in range(90)]
    selection = vocals.VocalFilter(vocals.VOCALS)
    with patch.object(vocals, '_classify', side_effect=lambda batch, mode: set(batch) & {'40', '41'}) as check:
        assert selection.ranked(ids, np.arange(90), 2) == [40, 41]
        assert selection.eligible(['1', '40', '41']) == {'40', '41'}
        assert check.call_count == 2


@pytest.fixture
def client():
    app = Flask(__name__)
    app.testing = True
    for bp in (instrumental_bp, alchemy_bp, ivf_bp):
        app.register_blueprint(bp)
    return app.test_client()


@pytest.mark.parametrize('mode', ['unknown', None, False, [], {}])
def test_invalid_mode_is_not_treated_as_mixed(client, mode):
    assert client.post('/api/alchemy', json={'vocal_mode': mode}).status_code == 400


def test_filtered_alchemy_uses_canonical_ids_and_keeps_query_points(client):
    def generate(**kwargs):
        assert vocals.current().mode == vocals.INSTRUMENTAL
        vocals.current().instrumentals = {'edition'}
        return {'results': [{'item_id': 'sung'}, {'item_id': 'edition'}],
                'add_points': [{'type': 'song', 'item_id': 'sung'}]}

    with patch('app_alchemy.song_alchemy', side_effect=generate), patch(
        'app_alchemy.attach_song_features'
    ), patch('app_server_context.resolve_input_item_ids', return_value={}), patch(
        'app_server_context.translate_ids_for_request', return_value={'sung': 'p1', 'edition': 'p2'}
    ):
        result = client.post('/api/alchemy', json={
            'vocal_mode': vocals.INSTRUMENTAL, 'items': [{'op': 'ADD', 'id': 'sung'}], 'n': 10,
        })
    assert result.status_code == 200
    assert result.json['results'] == [{'item_id': 'p2'}]
    assert result.json['add_points'][0]['item_id'] == 'p1'
    assert result.json['shortfall'] == 9
    assert vocals.current().mode == vocals.MIXED


def test_instant_save_rechecks_evidence_on_canonical_ids(client):
    with patch('app_server_context.resolve_input_item_ids', return_value={'p1': 'sung', 'p2': 'edition'}), patch(
        'tasks.mediaserver.registry.translate_ids', return_value={'edition': 'p2'}
    ), patch('tasks.mediaserver.for_server') as provider, patch.object(
        vocals, '_classify', return_value={'edition'}
    ) as classify:
        request = {'playlist_name': 'Happy', 'track_ids': ['p1', 'p2']}
        provider.return_value.create_instant_playlist.return_value = {'Id': 'created'}
        result = client.post('/api/create_playlist?vocal_mode=instrumental_only', json=request)
        assert result.status_code == 201
        classify.assert_called_once_with(['sung', 'edition'], vocals.INSTRUMENTAL)
        provider.return_value.create_instant_playlist.assert_called_once_with('Happy', ['edition'], None)
        classify.return_value = set()
        assert client.post('/api/create_playlist?vocal_mode=instrumental_only', json=request).status_code == 400
        assert provider.return_value.create_instant_playlist.call_count == 1


def test_seed_check_answers_per_requested_id_without_echoing_canonical_ids(client):
    with patch('app_server_context.resolve_input_item_ids', return_value={'p1': 'fp_sung', 'p2': 'fp_edition'}), patch.object(
        vocals, '_classify', return_value={'fp_edition'}
    ) as classify:
        result = client.get('/api/instrumental?item_id=p1&item_id=p2&vocal_mode=instrumental_only')
        assert result.status_code == 200
        assert result.json == {'mode': vocals.INSTRUMENTAL, 'eligible': [False, True]}
        classify.assert_called_once_with(['fp_sung', 'fp_edition'], vocals.INSTRUMENTAL)
        mixed = client.get('/api/instrumental?item_id=p1')
        assert mixed.json == {'mode': vocals.MIXED, 'eligible': [True]}
        assert classify.call_count == 1
    too_many = '&'.join(f'item_id=p{i}' for i in range(51))
    assert client.get(f'/api/instrumental?{too_many}&vocal_mode=vocals_only').status_code == 400


def test_saved_radio_mode_overrides_caller_and_never_pads_or_writes_empty():
    from tasks import radio_manager

    radio = {'name': 'Happy', 'anchor_id': 3, 'temperature': 0, 'n_results': 10,
             'enabled': True, 'vocal_mode': vocals.INSTRUMENTAL}

    def generate(**kwargs):
        assert vocals.current().mode == vocals.INSTRUMENTAL
        return {'results': [{'item_id': 'vocal'}, {'item_id': 'edition'}]}

    with vocals.use_mode(vocals.VOCALS), patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True), patch(
        'database.get_alchemy_radios', return_value=[radio]
    ), patch(
        'tasks.mediaserver.registry.servers_for_scope', return_value=[None]
    ), patch('tasks.mediaserver.registry.translate_ids', return_value={'edition': 'p2'}), patch.object(
        radio_manager, 'song_alchemy', side_effect=generate
    ), patch.object(vocals, '_classify', return_value={'edition'}) as classify, patch.object(
        radio_manager, 'create_or_replace_playlist'
    ) as save:
        assert radio_manager.run_radio_playlists()['playlists_created'] == 1
        save.assert_called_once_with('Happy', ['edition'])
        classify.return_value = set()
        assert radio_manager.run_radio_playlists()['failed'] == ['Happy']
        assert save.call_count == 1
        assert vocals.current().mode == vocals.VOCALS


def test_filter_is_local_to_each_request_even_with_shared_app_context(client):
    app = client.application
    with app.app_context(), app.test_request_context('/api/alchemy?vocal_mode=instrumental_only', method='POST'):
        assert app.preprocess_request() is None
        assert vocals.current().mode == vocals.INSTRUMENTAL
        with app.test_request_context('/api/search_tracks?vocal_mode=instrumental_only'):
            assert app.preprocess_request() is None
            assert vocals.current().mode == vocals.MIXED
        assert vocals.current().mode == vocals.INSTRUMENTAL


def test_conflicting_parameters_cannot_disable_the_filter(client):
    assert client.post('/api/alchemy?vocal_mode=mixed', json={'vocal_mode': vocals.INSTRUMENTAL}).status_code == 400
    assert client.get('/api/similar_tracks?vocal_mode=mixed&vocal_mode=instrumental_only').status_code == 400


def test_no_eligible_neighbors_is_an_empty_list(client):
    with patch('app_server_context.resolve_request_server_id', return_value=None), patch(
        'app_server_context.resolve_input_item_id', return_value='seed'
    ), patch('app_ivf.find_nearest_neighbors_by_id', return_value=[]):
        response = client.get('/api/similar_tracks?item_id=p1&vocal_mode=instrumental_only')
        assert response.status_code == 200 and response.json == []


def test_radio_api_passes_mode_and_preserves_omitted_update(client):
    settings = {'id': 42, 'anchor_id': 3, 'temperature': 0.1, 'n_results': 10,
                'enabled': True, 'vocal_mode': vocals.INSTRUMENTAL}
    with patch('database.create_alchemy_radio', return_value=settings) as create, patch(
        'database.get_alchemy_radios', return_value=[settings]
    ), patch('database.update_alchemy_radio', return_value=settings) as update:
        assert client.post('/api/radios', json=settings).json['radio'] == settings
        create.assert_called_once_with(3, 0.1, 10, True, vocal_mode=vocals.INSTRUMENTAL)
        assert client.put('/api/radios/42', json={'temperature': 0.2}).status_code == 200
        update.assert_called_once_with(42, 0.2, 10, True)
        assert client.put('/api/radios/42', json={'vocal_mode': vocals.MIXED}).status_code == 200
        update.assert_called_with(42, 0.1, 10, True, vocal_mode=vocals.MIXED)


def test_filtered_map_does_not_modify_shared_bucket():
    import gzip
    import json
    from app_map import _translated_bucket

    original = {'items': [{'item_id': i} for i in ('sung', 'edition', 'other-server')]}
    entry = {'json_bytes': json.dumps(original).encode()}
    with vocals.use_mode(vocals.INSTRUMENTAL), patch(
        'tasks.mediaserver.registry.translate_ids', return_value={'sung': 'p1', 'edition': 'p2'}
    ):
        vocals.current().instrumentals = {'edition', 'other-server'}
        result = _translated_bucket(entry, 'selected', vocals.current())
    assert json.loads(gzip.decompress(result['json_gzip_bytes']))['items'] == [{'item_id': 'p2'}]
    assert json.loads(entry['json_bytes']) == original


@pytest.mark.parametrize('title,moods,singing,expected', [
    ('Song A', 'instrumental:0.55', 0.049, True),
    ('Song A', 'instrumental:0.55', 0.052, False),
    ('Song A (Instrumental)', 'rock:0.6', 0.049, True),
    ('Song A [Instrumental]', 'rock:0.6', 0.052, False),
    ('Song A', 'rock:0.6', -0.001, True),
    ('Song A', 'rock:0.6', 0.002, False),
    ('Song A', 'jazz:0.6,female vocalists:0.55,instrumental:0.54', 0.03, True),
])
def test_instrumental_singing_limits(title, moods, singing, expected):
    row = evidence('id', title, moods, singing=singing)
    assert (list(vocals._eligible_rows([row], vocals.INSTRUMENTAL)) == ['id']) == expected


def test_verdicts_are_reused_until_a_source_row_changes(monkeypatch):
    monkeypatch.setattr(vocals, '_verdicts', {})
    rows = [('positive', '1', '1', '1'), ('rejected', '1', '1', '1')]
    with patch('database.get_db') as db, patch.object(vocals, '_classify') as classify:
        cursor = db.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = rows
        classify.return_value = {'positive'}
        assert vocals.VocalFilter(vocals.INSTRUMENTAL).instrumentals == {'positive'}
        classify.assert_called_once_with(['positive', 'rejected'], vocals.INSTRUMENTAL)
        assert cursor.execute.call_args.args[1] == (vocals._no_lyrics_axes(),)
        classify.return_value = set()
        assert vocals.VocalFilter(vocals.INSTRUMENTAL).instrumentals == {'positive'}
        assert classify.call_count == 1
        for column in (1, 2, 3):
            revised = list(rows[0])
            revised[column] = f'changed {column}'
            rows[0] = tuple(revised)
            assert not vocals.VocalFilter(vocals.INSTRUMENTAL).instrumentals
            classify.assert_called_with(['positive'], vocals.INSTRUMENTAL)


def test_mask_finds_fifty_sparse_neighbors_outside_the_closest_cells():
    ids = [str(i) for i in range(5000)]
    cells = np.arange(len(ids)) % 2
    index = PagedIvfIndex(np.eye(2), cells, ids, 2, 'angular', 'test', Mock(), nprobe=1)
    index._availability_mask = Mock(return_value=None)
    positions = np.flatnonzero(cells == 1)
    vectors = np.tile(np.array([[0., 1.]], dtype=np.float32), (len(positions), 1))
    index._read_cells = Mock(return_value={1: (positions, vectors)})
    with vocals.use_mode(vocals.INSTRUMENTAL):
        eligible = frozenset(ids[1::80])
        vocals.current().instrumentals = eligible
        matches, _ = index.query([1, 0], 50)
        assert len(set(matches)) == 50
        assert all(ids[pos] in eligible for pos in matches)
        assert list(index._read_cells.call_args.args[0]) == [1]

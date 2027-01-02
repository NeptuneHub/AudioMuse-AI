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
* The instrumental map: built in the audio index transaction only with CLAP
  and lyrics on, dropped on failure, loaded with the index, and Only/Exclude
  refused with the reason while it is missing.
* Instrumental probes stop at k, Exclude max distance checks songs once, a
  missing seed stays 404 and filter drops are counted apart.
* Each radio keeps its own mode; anchors store none. Without the map the
  filtered radios keep their playlists and say why; Mixed ones still run.
* A map saved for another index order is refused; a map that cannot be read,
  built or cleaned up never costs the audio index, and the order digest is
  hashed in chunks with the stored format unchanged.
* An all-Mixed radio run keeps the summary it always had.
* With CLAP or lyrics off: no switch, only Mixed accepted, radios run Mixed
  and the summary names them.
* The wizard's default mode starts every switch; invalid or switched off is Mixed.
* The Hierarchy Directory, Artist Similarity and Album Creation have no switch
  and ignore vocal_mode: always Mixed.
"""

from contextlib import nullcontext
from unittest.mock import MagicMock, Mock, patch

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
             lyrics=False, singing=0.2):
    axes = np.full(vocals.LYRICS_AXES, config.LYRICS_INSTRUMENTAL_AXIS_FILL, dtype=np.float32)
    if lyrics:
        axes[0] = 0.1
    size = config.LYRICS_EMBEDDING_DIMENSION * 4
    return [item_id, title, moods, not lyrics, size, axes.tobytes(), audio(singing).tobytes()]


def judged(rows, mode):
    kinds = vocals._judge(rows)
    return [row[0] for row in rows if kinds.get(row[0]) == vocals._KIND[mode]]


@pytest.fixture(autouse=True)
def ready_map(monkeypatch):
    monkeypatch.setattr(config, 'CLAP_ENABLED', True)
    monkeypatch.setattr(config, 'LYRICS_ENABLED', True)
    monkeypatch.setattr(vocals, '_map', vocals._VocalMap({}, {}, np.zeros(0, dtype=np.int8)))


def entered(target):
    manager = MagicMock()
    manager.__enter__.return_value = target
    return manager


def library_conn(rows):
    plain, named = MagicMock(), MagicMock()
    batches = [rows, []]
    named.fetchmany.side_effect = lambda size: batches.pop(0)
    conn = Mock()
    conn.cursor.side_effect = lambda name=None: entered(named if name else plain)
    return conn, plain, named


def test_dclap_singing_decides_both_modes_and_tags_only_relax_the_limit():
    rows = [
        evidence(),
        evidence('sung', 'Song B', 'female vocalists:0.52', True, 0.26),
        evidence('heard singing', 'Song C', singing=0.25),
        evidence('wrong lyrics', lyrics=True),
        evidence('jazz horns', 'Song D', 'jazz:0.6,instrumental:0.52,female vocalists:0.53', singing=0.238),
        evidence('untagged quiet', 'Song E', 'rock:0.6', singing=0.22),
        evidence('untagged faint', 'Song F', 'rock:0.6', singing=0.235),
        evidence('edition faint', 'Song G - Instrumental', 'rock:0.6', singing=0.238),
        evidence('sung but silent', 'Song H', 'rock:0.6', True, 0.23),
        evidence('tagged lyrics', 'Song I', 'instrumental:0.52', True, 0.3),
        evidence('karaoke', 'Song J (Karaoke)', 'pop:0.6', True, 0.3),
        evidence('untitled', '  ', singing=0.15),
    ]
    assert judged(rows, vocals.INSTRUMENTAL) == [
        'edition', 'jazz horns', 'untagged quiet', 'edition faint',
    ]
    assert judged(rows, vocals.VOCALS) == ['sung']


@pytest.mark.parametrize('column', [5, 6])
@pytest.mark.parametrize('bad', [None, b'', b'abc', 0., np.nan, np.inf])
def test_bad_vectors_never_pass(column, bad):
    for mode in (vocals.INSTRUMENTAL, vocals.VOCALS):
        row = evidence() if mode == vocals.INSTRUMENTAL else evidence('v', 'Song', 'rock:0.6', True, 0.3)
        row[column] = (np.full(len(row[column]) // 4, bad, dtype=np.float32).tobytes()
                       if isinstance(bad, float) else bad)
        assert not judged([row], mode)


@pytest.mark.parametrize('size', [None, 0, 12, config.LYRICS_EMBEDDING_DIMENSION * 4 - 4])
def test_missing_or_short_lyrics_vectors_never_pass(size):
    for mode in (vocals.INSTRUMENTAL, vocals.VOCALS):
        row = evidence() if mode == vocals.INSTRUMENTAL else evidence('v', 'Song', 'rock:0.6', True, 0.3)
        row[4] = size
        assert not judged([row], mode)


def test_lyrics_and_axis_must_agree():
    instrumental = evidence()
    sung = evidence('v', 'Song', 'rock:0.6', True, 0.3)
    instrumental[5], sung[5] = sung[5], instrumental[5]
    for mode in (vocals.INSTRUMENTAL, vocals.VOCALS):
        assert not judged([instrumental, sung], mode)


def test_lyrics_axis_count_matches_the_lyrics_analysis():
    from lyrics.lyrics_transcriber import axis_columns

    assert len(axis_columns()) == vocals.LYRICS_AXES
    assert np.isclose(config.LYRICS_INSTRUMENTAL_AXIS_FILL, -1 / np.sqrt(vocals.LYRICS_AXES))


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
    with vocals.use_mode(vocals.MIXED), patch.object(vocals, '_classify') as check:
        assert index.query([1, 0], 1)[0] == [0]
        check.assert_not_called()
    with vocals.use_mode(vocals.INSTRUMENTAL):
        vocals.current().instrumentals = frozenset()
        assert index.query([1, 0], 10) == ([], [])
    assert server.tolist() == [True, True, False]


def test_catalogue_filter_distinguishes_empty_from_mixed_and_follows_map_reload(monkeypatch):
    selection = vocals.VocalFilter(vocals.VOCALS)
    assert selection.matching_ids == frozenset()
    assert vocals.VocalFilter(vocals.MIXED).matching_ids is None
    ids = ['1', '40', '41']
    loaded = vocals._VocalMap(ids, {i: p for p, i in enumerate(ids)}, np.array([0, 2, 2]))
    monkeypatch.setattr(vocals, '_map', loaded)
    assert selection.matching_ids == selection.eligible(ids) == {'40', '41'}
    assert selection.matching_ids is vocals.VocalFilter(vocals.VOCALS).matching_ids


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


def test_legacy_similarity_request_needs_only_the_seed(client):
    def neighbors(seed, **options):
        assert seed == 'seed'
        assert vocals.current().mode == vocals.MIXED
        return [{'item_id': 'neighbor'}]

    with patch('app_server_context.resolve_request_server_id', return_value=None), patch(
        'app_server_context.resolve_input_item_id', return_value='seed'
    ), patch('app_ivf.find_nearest_neighbors_by_id', side_effect=neighbors), patch(
        'app_ivf._serialize_neighbor_results', side_effect=lambda rows, n: rows
    ):
        response = client.get('/api/similar_tracks?item_id=p1')
    assert response.status_code == 200
    assert response.json == [{'item_id': 'neighbor'}]


def test_legacy_alchemy_defaults_to_songs_and_mixed_results(client):
    def generate(**kwargs):
        assert vocals.current().mode == vocals.MIXED
        assert kwargs['add_items'] == [{'type': 'song', 'id': 'a'}]
        assert kwargs['subtract_items'] == [{'type': 'song', 'id': 'b'}]
        return {'results': [{'item_id': 'neighbor'}]}

    with patch('app_alchemy.song_alchemy', side_effect=generate), patch(
        'app_alchemy.attach_song_features'
    ), patch('app_server_context.resolve_input_item_ids', return_value={}), patch(
        'app_server_context.translate_ids_for_request', return_value={'neighbor': 'p2'}
    ):
        response = client.post('/api/alchemy', json={
            'items': [{'op': 'ADD', 'id': 'a'}, {'op': 'SUBTRACT', 'id': 'b'}],
        })
    assert response.status_code == 200
    assert response.json['results'] == [{'item_id': 'p2'}]
    assert 'vocal_mode' not in response.json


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


@pytest.mark.parametrize("mode, wanted", [(vocals.VOCALS, "sung"), (vocals.INSTRUMENTAL, "edition")])
def test_chat_genre_query_filters_before_limit(monkeypatch, mode, wanted):
    from tasks.ai import tool_impl

    ids = ["unknown", "edition", "sung"]
    monkeypatch.setattr(vocals, "_map", vocals._VocalMap(
        ids, {i: p for p, i in enumerate(ids)}, np.array([0, 1, 2], dtype=np.int8),
    ))
    db = MagicMock()
    cur = db.cursor.return_value.__enter__.return_value
    with patch.object(tool_impl, "get_db_connection", return_value=db), patch.object(
        tool_impl, "_server_availability_filter", return_value=("", [])
    ), vocals.use_mode(mode):
        tool_impl._database_genre_query_sync(get_songs=1)
    sql, params = cur.execute.call_args.args
    assert "item_id = ANY(%s)" in sql.partition("LIMIT")[0]
    assert params == [[wanted], 1]


def test_filtered_fingerprint_leaves_room_for_overlapping_seeds():
    from tasks import sonic_fingerprint_manager as sonic

    seeds = ["sung", "edition"]
    tracks = [{"item_id": i, "embedding_vector": np.ones(2)} for i in seeds]
    neighbors = [{"item_id": i} for i in ("edition", "other")]
    with vocals.use_mode(vocals.INSTRUMENTAL), patch.object(
        sonic, "get_top_played_songs", return_value=[{"Id": i} for i in seeds]
    ), patch.object(sonic, "get_last_played_time", return_value=None), patch(
        "tasks.mediaserver.registry.canonical_input_ids", return_value={}
    ), patch("database.get_tracks_by_ids", return_value=tracks), patch.object(
        sonic, "find_nearest_neighbors_by_vector", side_effect=lambda n, **_: neighbors[:n]
    ):
        vocals.current().instrumentals = {"edition", "other"}
        assert [r["item_id"] for r in sonic.generate_sonic_fingerprint(2)] == ["edition", "other"]


@pytest.mark.parametrize("fixed", [False, True])
def test_path_uses_excluded_endpoints_only_for_interpolation(monkeypatch, fixed):
    from tasks import path_manager

    ids = ["start", "a", "b", "end"]
    vectors = {i: np.array([float(p), 0.0]) for p, i in enumerate(ids)}
    details = {i: {"item_id": i, "title": i, "author": i} for i in ids}
    details["start"]["author"] = "a"
    monkeypatch.setattr(path_manager, "MAX_SONGS_PER_ARTIST", 1)
    monkeypatch.setattr(path_manager, "DUPLICATE_DISTANCE_THRESHOLD_EUCLIDEAN", 0.01)
    rows = [details["a"], details["b"]]
    with vocals.use_mode(vocals.INSTRUMENTAL), patch(
        "database.get_score_data_by_ids", side_effect=lambda keys: [details[i] for i in keys]
    ), patch("database.get_tracks_by_ids", side_effect=lambda keys: [details[i] for i in keys]):
        vocals.current().instrumentals = {"a", "b"}
        path, distance = path_manager.find_path_between_songs(
            "start", "end", 2, path_fix_size=fixed, get_vector_fn=vectors.get,
            neighbors_fn=Mock(return_value=rows), neighbors_by_id_fn=Mock(return_value=rows),
            metric="euclidean",
        )
    assert [row["item_id"] for row in path] == ["a", "b"]
    assert distance == pytest.approx(1.0)


def test_instant_save_filters_canonical_ids(client):
    with patch('app_server_context.resolve_input_item_ids', return_value={'p1': 'sung', 'p2': 'edition'}), patch(
        'tasks.mediaserver.registry.translate_ids', return_value={'edition': 'p2'}
    ), patch('tasks.mediaserver.for_server') as provider, patch.object(
        vocals, '_classify', return_value={'edition'}
    ) as classify:
        request = {'playlist_name': 'Happy', 'track_ids': ['p1', 'p2']}
        provider.return_value.create_instant_playlist.return_value = {'Id': 'created'}
        result = client.post('/api/create_playlist?vocal_mode=instrumental_only', json=request)
        assert result.status_code == 201
        assert (result.json['mapped'], result.json['skipped'], result.json['filtered']) == (1, 0, 1)
        assert 'left out by the instrumental filter' in result.json['message']
        classify.assert_called_once_with(['sung', 'edition'], vocals.INSTRUMENTAL)
        provider.return_value.create_instant_playlist.assert_called_once_with('Happy', ['edition'], None)
        classify.return_value = set()
        assert client.post('/api/create_playlist?vocal_mode=instrumental_only', json=request).status_code == 400
        assert provider.return_value.create_instant_playlist.call_count == 1


def test_chat_playlist_reports_filtered_and_unavailable_tracks_separately():
    from app_chat import chat_bp

    app = Flask(__name__)
    app.register_blueprint(instrumental_bp)
    app.register_blueprint(chat_bp, url_prefix="/chat")
    with patch("app_server_context.resolve_input_item_ids", return_value={}), patch(
        "tasks.mediaserver.registry.translate_ids", return_value={"a": "a"}
    ), patch("tasks.mediaserver.for_server") as provider, patch.object(
        vocals, "_classify", return_value={"a", "missing"}
    ):
        provider.return_value.create_instant_playlist.return_value = {"Id": "created"}
        response = app.test_client().post("/chat/api/create_playlist?vocal_mode=vocals_only", json={
            "playlist_name": "Chat", "item_ids": ["a", "missing", "quiet"],
        })
    assert response.status_code == 200
    assert (response.json["mapped"], response.json["skipped"], response.json["filtered"]) == (1, 1, 1)


def test_seed_check_answers_per_requested_id_without_echoing_canonical_ids(client):
    with patch('app_server_context.resolve_input_item_ids', return_value={'p1': 'fp_sung', 'p2': 'fp_edition'}), patch.object(
        vocals, '_classify', return_value={'fp_edition'}
    ) as classify, patch('tasks.mediaserver.registry.translate_ids', side_effect=lambda ids, _: dict.fromkeys(ids)):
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


def test_no_eligible_neighbors_is_an_empty_list_but_a_missing_seed_stays_404(client):
    with patch('app_server_context.resolve_request_server_id', return_value=None), patch(
        'app_server_context.resolve_input_item_id', return_value='seed'
    ), patch('app_ivf.find_nearest_neighbors_by_id', return_value=[]), patch(
        'app_ivf.is_item_indexed', return_value=True
    ) as indexed:
        response = client.get('/api/similar_tracks?item_id=p1&vocal_mode=instrumental_only')
        assert response.status_code == 200 and response.json == []
        indexed.assert_called_once_with('seed')
        indexed.return_value = False
        assert client.get('/api/similar_tracks?item_id=p1&vocal_mode=vocals_only').status_code == 404
        assert client.get('/api/similar_tracks?item_id=p1').status_code == 404


def test_radio_keeps_its_own_mode_and_the_anchor_stores_none(client):
    with patch('database.save_alchemy_anchor', return_value={'id': 3, 'name': 'Calm'}) as save, patch(
        'database.get_alchemy_anchors', return_value=[{'id': 3, 'name': 'Calm', 'created_at': None}]
    ):
        payload = {'name': 'Calm', 'centroid': [0.1] * config.EMBEDDING_DIMENSION, 'vocal_mode': vocals.INSTRUMENTAL}
        assert client.post('/api/anchors', json=payload).status_code == 200
        assert 'vocal_mode' not in save.call_args.kwargs
        assert client.get('/api/anchors').json['anchors'] == [{'id': 3, 'name': 'Calm'}]
    settings = {'id': 42, 'anchor_id': 3, 'name': 'Calm', 'temperature': 0.1, 'n_results': 10,
                'enabled': True, 'vocal_mode': vocals.INSTRUMENTAL}
    with patch('database.create_alchemy_radio', return_value=settings) as create, patch(
        'database.get_alchemy_radios', return_value=[settings]
    ), patch('database.update_alchemy_radio', return_value=settings) as update:
        assert client.get('/api/radios').json['radios'][0]['vocal_mode'] == vocals.INSTRUMENTAL
        assert client.post('/api/radios', json=settings).json['radio'] == settings
        create.assert_called_once_with(3, 0.1, 10, True, vocal_mode=vocals.INSTRUMENTAL)
        assert client.put('/api/radios/42', json={'temperature': 0.2}).status_code == 200
        update.assert_called_once_with(42, 0.2, 10, True)
        assert client.put('/api/radios/42', json={'vocal_mode': vocals.MIXED}).status_code == 200
        update.assert_called_with(42, 0.1, 10, True, vocal_mode=vocals.MIXED)


def test_saving_a_radio_mode_never_waits_for_the_map(client, monkeypatch):
    monkeypatch.setattr(vocals, '_map', None)
    settings = {'id': 42, 'anchor_id': 3, 'name': 'Calm', 'temperature': 0.1, 'n_results': 10,
                'enabled': True, 'vocal_mode': vocals.VOCALS}
    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True), patch(
        'database.create_alchemy_radio', return_value=settings
    ) as create, patch('database.get_alchemy_radios', return_value=[settings]), patch(
        'database.update_alchemy_radio', return_value=settings
    ) as update:
        assert client.post('/api/radios', json=settings).status_code == 200
        create.assert_called_once_with(3, 0.1, 10, True, vocal_mode=vocals.VOCALS)
        assert client.put('/api/radios/42', json={'vocal_mode': vocals.INSTRUMENTAL}).status_code == 200
        update.assert_called_with(42, 0.1, 10, True, vocal_mode=vocals.INSTRUMENTAL)
        assert client.post('/api/alchemy', json={'vocal_mode': vocals.VOCALS}).status_code == 503


def test_with_clap_or_lyrics_off_only_mixed_is_accepted_saves_included(client, monkeypatch):
    monkeypatch.setattr(config, 'LYRICS_ENABLED', False)
    settings = {'id': 42, 'anchor_id': 3, 'name': 'Calm', 'temperature': 0.1, 'n_results': 10,
                'enabled': True, 'vocal_mode': vocals.MIXED}
    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True), patch(
        'database.create_alchemy_radio', return_value=settings
    ) as create, patch('database.get_alchemy_radios', return_value=[settings]), patch(
        'database.update_alchemy_radio', return_value=settings
    ) as update:
        refused = client.post('/api/radios', json={**settings, 'vocal_mode': vocals.INSTRUMENTAL})
        assert refused.status_code == 503 and refused.json['error_code'] == 3006
        assert 'lyrics' in refused.json['error']
        assert client.put('/api/radios/42', json={'vocal_mode': vocals.VOCALS}).status_code == 503
        create.assert_not_called()
        update.assert_not_called()
        assert client.post('/api/radios', json=settings).status_code == 200
        assert client.put('/api/radios/42', json={'n_results': 12}).status_code == 200


def test_mixed_never_needs_the_map_even_with_clap_and_lyrics_off(client, monkeypatch):
    monkeypatch.setattr(vocals, '_map', None)
    monkeypatch.setattr(config, 'CLAP_ENABLED', False)
    monkeypatch.setattr(config, 'LYRICS_ENABLED', False)
    index = PagedIvfIndex(np.eye(2), np.array([0, 1]), ['a', 'b'], 2, 'angular', 'test', Mock(), nprobe=2)
    index._availability_mask = Mock(return_value=None)
    cells = {c: (np.array([c]), np.eye(2, dtype=np.float32)[c:c + 1]) for c in (0, 1)}
    index._read_cells = Mock(side_effect=lambda chunk, cache: {c: cells[c] for c in chunk})
    index.get_vector = Mock(return_value=np.array([1., 0.], dtype=np.float32))
    index._max_distance_cell_ids = Mock(return_value=[0, 1])
    index._scan_cells_db = lambda cell_ids, consume: [consume(*cells[c]) for c in cell_ids]
    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', side_effect=AssertionError('Mixed loads no map')):
        assert index.query([1, 0], 2)[0] == [0, 1]
        assert index.get_max_distance(0)[1] == 1
        assert vocals.filter_rows([{'item_id': 'a'}]) == [{'item_id': 'a'}]
        assert vocals.playlist_ids(['b', 'a']) == ['b', 'a']
        with patch('app_server_context.resolve_input_item_ids', return_value={}), patch(
            'tasks.mediaserver.registry.translate_ids', return_value={'p1': 'p1'}
        ):
            assert client.get('/api/instrumental?item_id=p1&vocal_mode=mixed').json == {
                'mode': vocals.MIXED, 'eligible': [True],
            }
    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True):
        assert 'CLAP and lyrics' in client.get('/api/similar_tracks?item_id=p1&vocal_mode=vocals_only').json['error']


def test_a_stored_radio_filter_runs_as_mixed_while_clap_or_lyrics_is_off(monkeypatch):
    from tasks import radio_manager

    monkeypatch.setattr(config, 'CLAP_ENABLED', False)
    radio = {'name': 'Happy', 'anchor_id': 3, 'temperature': 0, 'n_results': 10,
             'enabled': True, 'vocal_mode': vocals.INSTRUMENTAL}

    def generate(**kwargs):
        assert vocals.current().mode == vocals.MIXED
        return {'results': [{'item_id': 'vocal'}, {'item_id': 'edition'}]}

    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True), patch(
        'database.get_alchemy_radios', return_value=[radio]
    ), patch('tasks.mediaserver.registry.servers_for_scope', return_value=[None]), patch.object(
        radio_manager, 'song_alchemy', side_effect=generate
    ), patch.object(vocals, '_classify', side_effect=AssertionError('Mixed reads no map')), patch.object(
        radio_manager, 'create_or_replace_playlist'
    ) as save, patch.object(radio_manager.logger, 'warning') as warn:
        summary = radio_manager.run_radio_playlists()
    assert summary['playlists_created'] == 1
    assert summary['ran_as_mixed'] == ['Happy']
    assert 'Ran as Mixed while CLAP analysis is off: Happy.' in summary['message']
    save.assert_called_once_with('Happy', ['vocal', 'edition'])
    assert warn.call_args.args[1:] == ('Happy', vocals.INSTRUMENTAL, 'CLAP')


def test_without_the_map_filtered_radios_keep_their_playlists_and_mixed_ones_still_run(monkeypatch):
    from tasks import radio_manager

    monkeypatch.setattr(vocals, '_map', None)
    radios = [
        {'name': 'Happy', 'anchor_id': 3, 'temperature': 0, 'n_results': 10,
         'enabled': True, 'vocal_mode': vocals.INSTRUMENTAL},
        {'name': 'Calm', 'anchor_id': 4, 'temperature': 0, 'n_results': 10,
         'enabled': True, 'vocal_mode': vocals.MIXED},
    ]
    anchors = []

    def generate(add_items, **kwargs):
        anchors.append(add_items[0]['id'])
        return {'results': [{'item_id': 'vocal'}, {'item_id': 'edition'}]}

    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True), patch(
        'database.get_alchemy_radios', return_value=radios
    ), patch('tasks.mediaserver.registry.servers_for_scope', return_value=[None]), patch.object(
        radio_manager, 'song_alchemy', side_effect=generate
    ), patch.object(radio_manager, 'create_or_replace_playlist') as save:
        summary = radio_manager.run_radio_playlists()
    assert anchors == [4]
    save.assert_called_once_with('Calm', ['vocal', 'edition'])
    assert summary['playlists_created'] == 1 and summary['failed'] == ['Happy']
    assert summary['message'].endswith(
        'Filtered radios keep their playlists until the filter is back: Run an analysis to build the instrumental map.'
    )
    assert 'ran_as_mixed' not in summary


@pytest.mark.parametrize('value,clap,expected', [
    ('instrumental_only', True, vocals.INSTRUMENTAL),
    (' Vocals_Only ', True, vocals.VOCALS),
    ('mixed', True, vocals.MIXED),
    ('loud', True, vocals.MIXED),
    ('instrumental_only', False, vocals.MIXED),
])
def test_the_default_mode_comes_from_the_wizard_and_falls_back_to_mixed(monkeypatch, value, clap, expected):
    from pathlib import Path

    import app_setup

    monkeypatch.setattr(config, 'INSTRUMENTAL_FILTER_DEFAULT', value)
    monkeypatch.setattr(config, 'CLAP_ENABLED', clap)
    with patch.object(vocals.logger, 'error') as error:
        assert vocals.default_mode() == expected
    assert error.called == (value == 'loud')
    assert app_setup.ENUM_FIELD_OPTIONS['INSTRUMENTAL_FILTER_DEFAULT'] == list(vocals.MODES)
    assert "'INSTRUMENTAL_FILTER_DEFAULT'" in (Path(__file__).resolve().parents[2] / 'static' / 'setup.js').read_text(
        encoding='utf-8'
    )


@pytest.mark.parametrize('sent,saved', [
    ('  Vocals_Only ', 'vocals_only'),
    ('MIXED', 'mixed'),
    ('only', None),
    (5, None),
    (['mixed'], None),
])
def test_the_setup_save_stores_only_one_of_the_three_default_modes(monkeypatch, sent, saved):
    import app_helper
    import app_setup
    from tasks.mediaserver import registry

    monkeypatch.setattr(app_setup, '_get_allowed_setup_keys', lambda: {'MEDIASERVER_TYPE', 'INSTRUMENTAL_FILTER_DEFAULT'})
    monkeypatch.setattr(app_setup, '_has_admin_user', lambda: True)
    monkeypatch.setattr(app_setup.config, 'AUTH_ENABLED', False)
    monkeypatch.setattr(app_setup.config, 'MEDIASERVER_TYPE', 'jellyfin')
    monkeypatch.setattr(app_setup.config, 'MEDIASERVER_OBSOLETE_FIELDS_BY_TYPE', {'jellyfin': []})
    monkeypatch.setattr(app_setup.config, 'MEDIASERVER_FIELDS_BY_TYPE', {'jellyfin': []})
    monkeypatch.setattr(app_setup.config, 'MEDIASERVER_CONFIG_KEYS', set())
    monkeypatch.setattr(app_setup.config, 'MUSIC_LIBRARIES', '')
    monkeypatch.setattr(app_setup.setup_manager, '_is_valid_server_config', lambda _cfg: True)
    monkeypatch.setattr(app_setup.setup_manager, 'delete_config_values', MagicMock())
    save = MagicMock()
    monkeypatch.setattr(app_setup.setup_manager, 'save_config_values', save)
    monkeypatch.setattr(app_setup.config, 'refresh_config', MagicMock())
    monkeypatch.setattr(registry, 'save_default_server_settings', MagicMock())
    monkeypatch.setattr(app_setup.restart_manager, 'publish_restart_request', MagicMock(return_value=True))
    monkeypatch.setattr(app_setup.restart_manager, 'schedule_flask_restart', MagicMock(return_value=True))
    monkeypatch.setattr(app_helper, 'stop_plugin_tasks_before_restart', MagicMock())
    payload = {'config': {'MEDIASERVER_TYPE': 'jellyfin', 'INSTRUMENTAL_FILTER_DEFAULT': sent}}
    with app_setup.app.test_request_context('/api/setup', method='POST', json=payload):
        result = app_setup.setup_api()
    response, status = result if isinstance(result, tuple) else (result, result.status_code)
    if saved is None:
        assert status == 400 and 'INSTRUMENTAL_FILTER_DEFAULT' in response.get_json()['error']
        save.assert_not_called()
    else:
        assert status == 200
        assert save.call_args.args[0]['INSTRUMENTAL_FILTER_DEFAULT'] == saved


@pytest.mark.parametrize('clap,lyrics', [(True, True), (False, True), (True, False)])
def test_the_switch_and_the_radio_column_render_only_with_clap_and_lyrics_on(monkeypatch, clap, lyrics):
    from pathlib import Path

    from jinja2 import Environment

    root = Path(__file__).resolve().parents[2]
    layout = (root / 'templates' / 'includes' / 'layout.html').read_text(encoding='utf-8')
    macro = layout[:layout.index('{%- endmacro %}') + len('{%- endmacro %}')]
    monkeypatch.setattr(config, 'CLAP_ENABLED', clap)
    monkeypatch.setattr(config, 'LYRICS_ENABLED', lyrics)
    enabled = not vocals.missing_inputs()
    html = Environment().from_string(macro + "{{ vocal_filter('-tab', 'clap/search') }}").render(
        vocal_filter_enabled=enabled, vocal_filter_default='vocals_only'
    )
    assert enabled == (clap and lyrics)
    assert ('data-searches="clap/search"' in html) == enabled
    assert enabled or not html.strip()
    assert html.count(' checked') == int(enabled)
    assert ('value="vocals_only" autocomplete="off" checked' in html) == enabled
    assert ('data-default="vocals_only"' in html) == enabled
    assert 'vocal_filter_enabled=not instrumental_manager.missing_inputs(),' in (root / 'app.py').read_text(
        encoding='utf-8'
    )
    alchemy = (root / 'templates' / 'alchemy.html').read_text(encoding='utf-8')
    assert '{% if vocal_filter_enabled %}<th>Instrumental</th>{% endif %}' in alchemy
    assert '#radio-manager tbody td:last-child { grid-area: del;' in alchemy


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
    ('Song A', 'instrumental:0.55', 0.239, True),
    ('Song A', 'instrumental:0.55', 0.242, False),
    ('Song A (Instrumental)', 'rock:0.6', 0.239, True),
    ('Song A [Instrumental]', 'rock:0.6', 0.242, False),
    ('Song A', 'rock:0.6', 0.229, True),
    ('Song A', 'rock:0.6', 0.232, False),
    ('Song A', 'jazz:0.6,female vocalists:0.55,instrumental:0.54', 0.235, True),
    ('Song A', 'jazz:0.6,instrumental:0.1', 0.235, True),
    ('Song A', 'jazz:0.6,instrumental:0.099', 0.235, False),
])
def test_instrumental_singing_limits(title, moods, singing, expected):
    row = evidence('id', title, moods, singing=singing)
    assert (judged([row], vocals.INSTRUMENTAL) == ['id']) == expected


@pytest.mark.parametrize('score,sung', [('0.099', True), ('0.100', False)])
def test_only_a_real_instrumental_tag_blocks_a_sung_song(score, sung):
    row = evidence('id', 'Song A', f'rock:0.4,instrumental:{score}', True, 0.3)
    assert (judged([row], vocals.VOCALS) == ['id']) == sung


def test_map_build_reads_the_lyrics_marker_in_sql_and_keeps_index_order():
    rows = [evidence('sung', 'Song B', 'rock:0.6', True, 0.3), evidence('edition'), evidence('gone')]
    conn, plain, named = library_conn(rows)
    with patch('tasks.index_build_helpers.store_segmented_blob') as store:
        vocals.store_map(conn, ['edition', 'unsure', 'sung'])
    sql, params = named.execute.call_args.args
    assert 'l.embedding = %s' in sql and 'octet_length(l.embedding)' in sql
    assert params == (np.asarray(config.LYRICS_INSTRUMENTAL_EMBEDDING, dtype=np.float32).tobytes(),)
    assert store.call_args.args[2] == f'{config.INDEX_NAME}__vocal_map'
    blob = store.call_args.args[3]
    head = len(vocals._MAP_HEADER) + vocals._DIGEST_SIZE
    assert blob[:head] == vocals._MAP_HEADER + vocals._order_digest(['edition', 'unsure', 'sung'])
    stored = np.frombuffer(blob[head:], dtype=np.int8).tolist()
    assert stored == [vocals._SILENT, vocals._NEITHER, vocals._SUNG]
    assert [call.args[0] for call in plain.execute.call_args_list] == [
        'SAVEPOINT instrumental_map', 'RELEASE SAVEPOINT instrumental_map',
    ]


@pytest.mark.parametrize('switch', ['CLAP_ENABLED', 'LYRICS_ENABLED', None])
def test_map_needs_clap_lyrics_and_musicnn_evidence(monkeypatch, switch):
    if switch:
        monkeypatch.setattr(config, switch, False)
    conn, plain, named = library_conn([evidence(moods=None), evidence('quiet', 'Song', '', singing=-0.1)])
    with patch('tasks.index_build_helpers.store_segmented_blob') as store:
        vocals.store_map(conn, ['edition', 'quiet'])
    store.assert_not_called()
    assert named.execute.called is (switch is None)
    assert plain.execute.call_args_list[1].args[0] == vocals._DELETE_MAP
    reason = vocals.unavailable_reason()
    assert (reason.startswith('Enable ') and 'run an analysis' in reason) if switch else reason is None


@pytest.mark.parametrize('failure,code', [
    (RuntimeError('evidence row malformed'), 3006),
    (type('DatabaseError', (Exception,), {'__module__': 'psycopg2'})('relation missing'), 4002),
])
def test_failed_map_build_keeps_the_index_and_drops_the_old_map(failure, code):
    conn, plain, named = library_conn([])
    named.execute.side_effect = failure
    with patch('tasks.index_build_helpers.store_segmented_blob') as store, patch(
        'error.error_manager.record'
    ) as record:
        vocals.store_map(conn, ['edition'])
    store.assert_not_called()
    assert [call.args[0] for call in plain.execute.call_args_list] == [
        'SAVEPOINT instrumental_map', 'ROLLBACK TO SAVEPOINT instrumental_map', vocals._DELETE_MAP,
    ]
    assert record.call_args.args[0] == code


def test_a_failed_cleanup_after_a_failed_map_build_still_keeps_the_audio_build():
    conn, plain, named = library_conn([])
    named.execute.side_effect = RuntimeError('evidence row malformed')

    def run(sql, *params):
        if sql == vocals._DELETE_MAP:
            raise RuntimeError('lock timeout')

    plain.execute.side_effect = run
    with patch('error.error_manager.record') as record:
        vocals.store_map(conn, ['edition'])
    assert [call.args[0] for call in plain.execute.call_args_list] == [
        'SAVEPOINT instrumental_map', 'ROLLBACK TO SAVEPOINT instrumental_map', vocals._DELETE_MAP,
        'ROLLBACK TO SAVEPOINT instrumental_map',
    ]
    record.assert_called_once()


@pytest.mark.parametrize('failure', ['read', 'build'])
def test_an_unreadable_map_never_breaks_the_index_load_and_drops_the_old_map(monkeypatch, failure):
    from tasks import ivf_manager

    ids = ['edition', 'sung']
    blob = vocals._MAP_HEADER + vocals._order_digest(ids) + bytes([vocals._SILENT, vocals._SUNG])
    conn = MagicMock()
    conn.autocommit = False
    cursor = conn.cursor.return_value.__enter__.return_value
    index = Mock(generation='g2')
    monkeypatch.setattr(vocals, '_map', vocals._VocalMap({0: 'old'}, {'old': 0}, np.array([vocals._SILENT], dtype=np.int8)))
    for name in ('ivf_index', 'id_map', 'reverse_id_map'):
        monkeypatch.setattr(ivf_manager, name, None)
    read = patch('tasks.index_build_helpers.load_segmented_blob', return_value=blob)
    if failure == 'read':
        read = patch('tasks.index_build_helpers.load_segmented_blob', side_effect=RuntimeError('statement timeout'))
    built = patch.object(vocals, '_VocalMap', side_effect=MemoryError('no room')) if failure == 'build' else nullcontext()
    with read, built, patch('database.get_db', return_value=conn), patch(
        'tasks.paged_ivf.load_paged_ivf_index', return_value=(index, dict(enumerate(ids)), {i: p for p, i in enumerate(ids)})
    ):
        ivf_manager.load_ivf_index_for_querying(force_reload=True)
    assert ivf_manager.ivf_index is index and vocals._map is None
    statements = [call.args[0] for call in cursor.execute.call_args_list]
    assert statements[0] == 'SAVEPOINT instrumental_map_read'
    assert statements[1] == ('ROLLBACK TO SAVEPOINT instrumental_map_read' if failure == 'read' else 'RELEASE SAVEPOINT instrumental_map_read')
    assert vocals.playlist_ids(ids) == ids
    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True):
        assert vocals.unavailable_reason() == 'Run an analysis to build the instrumental map.'


def test_the_song_order_digest_is_read_in_chunks_but_stays_the_stored_format():
    import hashlib

    ids = [f'fp_{n:040d}' for n in range(20000)]
    expected = hashlib.sha256('\n'.join(ids).encode('utf-8')).digest()
    assert vocals._order_digest(ids) == vocals._order_digest(iter(ids)) == expected
    assert vocals._order_digest([]) == hashlib.sha256(b'').digest()


def test_an_all_mixed_radio_run_keeps_the_summary_it_always_had():
    from tasks import radio_manager

    radios = [{'name': name, 'anchor_id': anchor, 'temperature': 0, 'n_results': 10, 'enabled': True,
               'vocal_mode': vocals.MIXED} for name, anchor in (('Calm', 4), ('Night', 5))]

    def generate(add_items, **kwargs):
        return {'results': [{'item_id': 'a'}] if add_items[0]['id'] == 4 else []}

    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True), patch(
        'database.get_alchemy_radios', return_value=radios
    ), patch('tasks.mediaserver.registry.servers_for_scope', return_value=[None]), patch.object(
        radio_manager, 'song_alchemy', side_effect=generate
    ), patch.object(vocals, '_classify', side_effect=AssertionError('Mixed reads no map')), patch.object(
        radio_manager, 'create_or_replace_playlist'
    ):
        summary = radio_manager.run_radio_playlists()
    assert summary == {'message': 'Created 1 server radio playlist(s).', 'radios_enabled': 2, 'servers_enabled': 1,
                       'playlists_created': 1, 'failed': ['Night']}


def test_a_map_from_another_build_of_the_index_is_refused_and_mixed_still_works(monkeypatch):
    ids = ['edition', 'unsure', 'sung']
    kinds = np.array([vocals._SILENT, vocals._NEITHER, vocals._SUNG], dtype=np.int8)
    with patch.object(vocals, '_judge_library', return_value=kinds), patch(
        'tasks.index_build_helpers.store_segmented_blob'
    ) as store:
        vocals.store_map(MagicMock(), ids)
    blob = store.call_args.args[3]
    assert blob.startswith(vocals._MAP_HEADER) and blob.endswith(kinds.tobytes())

    def load(order, stored=blob):
        id_map = dict(enumerate(order))
        with patch('tasks.index_build_helpers.load_segmented_blob', return_value=stored):
            vocals.load_map(Mock(), id_map, {item_id: pos for pos, item_id in id_map.items()}, generation='new')

    load(ids)
    assert vocals.VocalFilter(vocals.INSTRUMENTAL).eligible(ids) == {'edition'}
    old_ids = ['sung', 'edition', 'unsure']
    assert vocals.VocalFilter(vocals.INSTRUMENTAL).mask(old_ids, None, 'old').tolist() == [False, True, False]
    load(list(reversed(ids)))
    assert vocals._map is None
    load(ids, kinds.tobytes())
    assert vocals.VocalFilter(vocals.VOCALS).eligible(ids) == {'sung'}
    load(list(reversed(ids)))
    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True):
        assert vocals.unavailable_reason() == 'Run an analysis to build the instrumental map.'
    assert vocals.filter_rows([{'item_id': 'sung'}]) == [{'item_id': 'sung'}]


def test_map_loads_with_the_index_and_answers_both_modes(monkeypatch):
    id_map = {0: 'edition', 1: 'unsure', 2: 'sung'}
    reverse = {item_id: position for position, item_id in id_map.items()}
    blob = np.array([vocals._SILENT, vocals._NEITHER, vocals._SUNG], dtype=np.int8).tobytes()
    with patch('tasks.index_build_helpers.load_segmented_blob', return_value=blob) as load:
        vocals.load_map(Mock(), id_map, reverse)
    assert load.call_args.args[2] == f'{config.INDEX_NAME}__vocal_map'
    assert vocals.unavailable_reason() is None
    wanted = ['edition', 'unsure', 'sung', 'new']
    assert vocals.VocalFilter(vocals.INSTRUMENTAL).eligible(wanted) == {'edition'}
    assert vocals.VocalFilter(vocals.VOCALS).eligible(wanted) == {'sung'}
    assert vocals.playlist_ids(['sung', 'edition'], vocals.INSTRUMENTAL) == ['edition']
    with patch('tasks.index_build_helpers.load_segmented_blob', return_value=blob[:2]):
        vocals.load_map(Mock(), id_map, reverse)
    assert vocals._map is None
    monkeypatch.setattr(config, 'LYRICS_ENABLED', False)
    with patch('tasks.index_build_helpers.load_segmented_blob', return_value=blob) as load:
        vocals.load_map(Mock(), id_map, reverse)
    load.assert_not_called()
    assert vocals._map is None


def test_filtered_requests_name_the_missing_map(client, monkeypatch):
    monkeypatch.setattr(vocals, '_map', None)
    with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True) as ensure, patch(
        'app_server_context.resolve_input_item_ids', return_value={}
    ), patch('tasks.mediaserver.registry.translate_ids', return_value={'p1': 'p1'}):
        result = client.get('/api/similar_tracks?item_id=p1&vocal_mode=instrumental_only')
        assert result.status_code == 503 and result.json['error_code'] == 3006
        assert result.json['error'] == 'Run an analysis to build the instrumental map.'
        assert result.json['error_message'].startswith('The instrumental filter is not available.')
        assert client.get('/api/instrumental').status_code == 503
        assert client.get('/api/instrumental?item_id=p1').json == {'mode': vocals.MIXED, 'eligible': [True]}
        assert ensure.called
        monkeypatch.setattr(config, 'CLAP_ENABLED', False)
        assert 'CLAP' in client.get('/api/similar_tracks?item_id=p1&vocal_mode=vocals_only').json['error']
        with vocals.use_mode(vocals.INSTRUMENTAL), pytest.raises(RuntimeError, match='CLAP'):
            vocals.playlist_ids(['edition'])


def test_audio_index_build_and_load_carry_the_map(monkeypatch):
    from tasks import ivf_manager

    for name in ('ivf_index', 'id_map', 'reverse_id_map'):
        monkeypatch.setattr(ivf_manager, name, None)
    conn = Mock()
    steps = []
    conn.commit.side_effect = lambda: steps.append('commit')
    with patch('tasks.index_build_helpers.stream_embeddings_to_buffer',
               return_value=(np.ones((2, 4), dtype=np.float32), ['a', 'b'])), patch(
        'tasks.paged_ivf.build_and_store_paged_ivf', return_value=True
    ), patch.object(vocals, 'store_map', side_effect=lambda db, ids: steps.append(('map', db, list(ids)))):
        ivf_manager.build_and_store_ivf_index(conn)
    assert steps == [('map', conn, ['a', 'b']), 'commit']
    loaded = (Mock(), {0: 'a'}, {'a': 0})
    with patch('database.get_db', return_value=conn), patch(
        'tasks.paged_ivf.load_paged_ivf_index', return_value=loaded
    ), patch.object(vocals, 'load_map') as load:
        ivf_manager.load_ivf_index_for_querying(force_reload=True)
    load.assert_called_once_with(conn, {0: 'a'}, {'a': 0}, generation=loaded[0].generation)
    with patch('database.get_db', return_value=conn), patch(
        'tasks.paged_ivf.load_paged_ivf_index', return_value=None
    ), patch.object(vocals, 'drop_map') as drop:
        ivf_manager.load_ivf_index_for_querying(force_reload=True)
    drop.assert_called_once_with()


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


def test_sparse_vocals_across_batches_use_the_correct_index_order(monkeypatch):
    from tasks.neural_fingerprint_index import _allowed_tracks

    ids = [str(i) for i in range(1500)]
    kinds = np.zeros(len(ids), dtype=np.int8)
    kinds[-2:] = vocals._SUNG
    reverse = {item_id: i for i, item_id in enumerate(ids)}
    cells = np.zeros(len(ids), dtype=int)
    cells[-2:] = 1
    index = PagedIvfIndex(np.eye(2), cells, ids, 2, 'angular', 'test', Mock(), nprobe=1)
    monkeypatch.setattr(vocals, '_map', vocals._VocalMap(ids, reverse, kinds, index.generation))
    index._availability_mask = Mock(return_value=None)
    index._read_cells = Mock(return_value={1: (np.array([1498, 1499]), np.eye(2, dtype=np.float32))})
    pack = Mock(ids=np.array(ids[::-1]), build_id='recording')
    with vocals.use_mode(vocals.VOCALS), patch('tasks.neural_fingerprint_index._availability_mask', return_value=None):
        with patch.object(vocals, '_classify', side_effect=AssertionError('audio map already in index order')):
            assert index.query([1, 0], 2)[0] == [1498, 1499]
        assert list(index._read_cells.call_args.args[0]) == [1]
        assert np.flatnonzero(_allowed_tracks(pack, ['1499'])).tolist() == [1]
        assert np.flatnonzero(_allowed_tracks(pack, [])).tolist() == [0, 1]


def test_instrumental_probe_reads_nearest_held_cells_and_stops_once_full():
    ids = ['a', 'b', 'c', 'd']
    centroids = np.array([[1., 0.], [0.8, 0.6], [0., 1.], [-1., 0.]], dtype=np.float32)
    index = PagedIvfIndex(centroids, np.arange(4), ids, 2, 'angular', 'test', Mock(), nprobe=1)
    index._availability_mask = Mock(return_value=None)
    cells = {c: (np.array([c]), centroids[c:c + 1]) for c in range(4)}
    index._read_cells = Mock(side_effect=lambda chunk, cache: {c: cells[c] for c in chunk})
    with vocals.use_mode(vocals.INSTRUMENTAL):
        vocals.current().instrumentals = frozenset(['b', 'c', 'd'])
        assert index.query([1, 0], 1)[0] == [1]
        assert [list(call.args[0]) for call in index._read_cells.call_args_list] == [[1]]
        index._read_cells.reset_mock()
        assert index.query([1, 0], 2)[0] == [1, 2]
        assert [list(call.args[0]) for call in index._read_cells.call_args_list] == [[1], [2]]


def test_vocals_max_distance_checks_the_farthest_songs_in_one_pass():
    ids = [str(i) for i in range(6)]
    vectors = np.array([[1, 0], [0.9, 0.1], [0.6, 0.4], [0, 1], [0.1, 0.9], [-1, 0]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = PagedIvfIndex(np.eye(2), np.array([0, 0, 0, 1, 1, 1]), ids, 2, 'angular', 'test', Mock(), nprobe=1)
    index._availability_mask = Mock(return_value=None)
    index.get_vector = Mock(return_value=vectors[0])
    index._max_distance_cell_ids = Mock(return_value=[0, 1])
    cells = {0: (np.arange(3), vectors[:3]), 1: (np.arange(3, 6), vectors[3:])}
    index._scan_cells_db = lambda cell_ids, consume: [consume(*cells[c]) for c in cell_ids]
    with vocals.use_mode(vocals.VOCALS), patch.object(
        vocals, '_classify', side_effect=lambda batch, mode: set(batch) & {'2', '3'}
    ) as check:
        distance, far = index.get_max_distance(0)
        assert far == 3 and np.isclose(distance, 1.0)
        assert check.call_count == 1


def test_vocals_max_distance_finds_match_beyond_first_64_and_excludes_seed():
    ids = ['seed', 'sung'] + [str(i) for i in range(65)]
    vectors = np.array([[1., 0.], [0., 1.]] + [[-1., 0.]] * 65, dtype=np.float32)
    index = PagedIvfIndex(np.eye(2), np.zeros(len(ids)), ids, 2, 'angular', 'test', Mock(), nprobe=1)
    server = np.ones(len(ids), dtype=bool)
    server[-1] = False
    index._availability_mask = Mock(return_value=server)
    index.get_vector = Mock(return_value=vectors[0])
    index._scan_cells_db = lambda cells, consume: consume(np.arange(len(ids)), vectors)
    with vocals.use_mode(vocals.VOCALS), patch.object(
        vocals, '_classify', return_value={'seed', 'sung', ids[-1]}
    ):
        assert index.get_max_distance(0, nprobe=0) == (1.0, 1)
        server[1] = False
        assert index.get_max_distance(0, nprobe=0) == (0.0, None)


@pytest.mark.parametrize('map_ready', [True, False])
def test_the_hierarchy_directory_ignores_vocal_mode_and_lists_every_song(monkeypatch, map_ready):
    from pathlib import Path

    from app_hyperbolic import hyperbolic_bp

    if not map_ready:
        monkeypatch.setattr(vocals, '_map', None)
        monkeypatch.setattr(config, 'LYRICS_ENABLED', False)
    app = Flask(__name__)
    app.testing = True
    for bp in (instrumental_bp, hyperbolic_bp):
        app.register_blueprint(bp)
    client = app.test_client()
    nodes = {'calm': {'leaf': True, 'items': []}}
    flat = {'calm': ['edition', 'sung']}
    seen = []

    def build(node_id, server_id=None):
        seen.append(vocals.current().mode)
        tracks = [{'id': i, 'type': 'track', 'name': i} for i in flat['calm']]
        return {'id': 'calm', 'type': 'folder', 'leaf': True, 'children_count': 2, 'items': tracks}, {}

    with patch('tasks.hyperbolic_manager.warmup_hyperbolic_tree_cache'), patch(
        'tasks.hyperbolic_manager.build_hyperbolic_tree', side_effect=build
    ), patch('tasks.hyperbolic_manager.tree_for_server', return_value={'nodes': nodes, 'flat_ids': flat}), patch(
        'app_server_context.resolve_request_server_id', return_value=None
    ), patch('app_server_context.translate_ids_for_request', side_effect=lambda ids: {i: i for i in ids}), patch.object(
        vocals, '_classify', side_effect=AssertionError('the tree never filters')
    ):
        answers = [client.get('/api/hyperbolic/tree?node_id=calm' + suffix) for suffix in (
            '', '&vocal_mode=mixed', '&vocal_mode=instrumental_only', '&vocal_mode=vocals_only',
        )]
    assert {answer.status_code for answer in answers} == {200}
    assert all(answer.json == answers[0].json for answer in answers)
    assert [item['id'] for item in answers[0].json['node']['items']] == ['edition', 'sung']
    assert seen == [vocals.MIXED] * 4
    root = Path(__file__).resolve().parents[2]
    page = (root / 'templates' / 'hyperbolic.html').read_text(encoding='utf-8')
    assert "vocal_filter('-tree'" not in page and 'vocal_filter(' in page
    assert "'hyperbolic/tree'" not in (root / 'static' / 'vocal_filter.js').read_text(encoding='utf-8')


def test_filtered_empty_path_is_distinct_from_a_missing_endpoint():
    from app_path import path_bp

    app = Flask(__name__)
    app.register_blueprint(instrumental_bp)
    app.register_blueprint(path_bp)
    url = "/api/find_path?start_song_id=a&end_song_id=b&vocal_mode=vocals_only"
    with patch("app_server_context.resolve_input_item_ids", return_value={}), patch(
        "app_path.find_path_between_songs", side_effect=[([], 0.0), (None, 0.0)]
    ):
        client = app.test_client()
        result = client.get(url)
        assert result.status_code == 200 and result.json == {"path": [], "total_distance": 0.0}
        assert client.get(url).status_code == 404


def test_filtered_empty_answers_are_not_reported_as_missing():
    from app_clap_search import clap_search_bp

    app = Flask(__name__)
    app.testing = True
    for bp in (instrumental_bp, clap_search_bp):
        app.register_blueprint(bp)
    client = app.test_client()
    with patch('config.CLAP_ENABLED', True), patch(
        'tasks.clap_text_search.is_clap_cache_loaded', return_value=True
    ), patch('app_server_context.resolve_request_server_id', return_value=None), patch(
        'app_server_context.resolve_input_item_id', return_value='seed'
    ), patch('tasks.clap_text_search.search_by_song', return_value=[]), patch(
        'app_helper.attach_song_features'
    ):
        result = client.post('/api/clap/search_by_song?vocal_mode=vocals_only', json={'item_id': 'p1'})
        assert result.status_code == 200 and result.json == {'results': [], 'count': 0}
        assert client.post('/api/clap/search_by_song', json={'item_id': 'p1'}).status_code == 404


def test_artist_similarity_and_album_creation_ignore_vocal_mode(monkeypatch):
    from pathlib import Path

    from app_album_creation import album_creation_bp
    from app_artist_similarity import artist_similarity_bp
    from tasks import album_creation_manager

    monkeypatch.setattr(vocals, '_map', None)
    monkeypatch.setattr(config, 'LYRICS_ENABLED', False)
    app = Flask(__name__)
    app.testing = True
    for bp in (instrumental_bp, artist_similarity_bp, album_creation_bp):
        app.register_blueprint(bp)
    client = app.test_client()
    seen = []

    def similar(*args, **kwargs):
        seen.append(vocals.current().mode)
        return [{'artist': 'Band B'}]

    def album(*args, **kwargs):
        seen.append(vocals.current().mode)
        raise album_creation_manager.AlbumSeedNotFound('few')

    with patch('app_server_context.resolve_request_server_id', return_value=None), patch(
        'app_artist_similarity.find_similar_artists', side_effect=similar
    ), patch('app_server_context.scope_artist_results', return_value=[{'artist': 'Band B'}]), patch(
        'tasks.mediaserver.registry.has_secondary_servers', return_value=False
    ), patch('app_album_creation._seed_arguments', return_value={'item_id': 'seed'}), patch(
        'app_album_creation.album_manager.create_album', side_effect=album
    ), patch('app_album_creation.album_manager.is_enabled', return_value=True):
        for suffix in ('', '&vocal_mode=instrumental_only', '&vocal_mode=vocals_only', '&vocal_mode=garbage'):
            artists = client.get('/api/similar_artists?artist=Band A' + suffix)
            assert artists.status_code == 200 and artists.json[0]['artist'] == 'Band B'
            made = client.post('/api/album_creation/generate?seed_type=song' + suffix,
                               json={'seed_type': 'song', 'item_id': 'p1'})
            assert made.status_code == 404 and 'instrumental' not in made.json['error']
    assert seen == [vocals.MIXED] * 8
    script = (Path(__file__).resolve().parents[2] / 'static' / 'vocal_filter.js').read_text(encoding='utf-8')
    assert "'similar_artists'" not in script and "'album_creation/generate'" not in script
    assert "'artist_tracks'" not in script
    for page in ('artist_similarity.html', 'album_creation.html'):
        assert 'vocal_filter(' not in (Path(__file__).resolve().parents[2] / 'templates' / page).read_text(encoding='utf-8')

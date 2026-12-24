# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for app_alchemy anchor create and rename validation.

Registers the alchemy blueprint and posts payloads to confirm the anchor
endpoints reject bad input before touching persistence.

Main Features:
* Whitespace-only anchor names return 400 on create and rename.
* Non-list and empty centroid payloads return 400.
* Malformed exclusions payloads return 400; valid ones reach persistence
  with parsed distances and omitted exclusions are stored as None.
* A centroid that could never be used (wrong size, non-finite, oversized number)
  returns 400 instead of saving an anchor every feature would ignore.
* Malformed inclusions payloads (wrong vector size, non-finite, oversized or
  non-numeric values, bad weight, non-boolean seed, bad group or signature)
  return 400; valid ones reach persistence with parsed weights, seed flags,
  groups and signatures, stamped with the current embedding model and
  dimension; inclusions from a run under another model are refused; omitted
  inclusions are stored as None.
* The legacy payload (name + centroid + exclusions, no inclusions) keeps working.
* The optional run items are stored as a recipe beside the include points, and
  the Edit endpoint gives them back with the selected server's ids; an anchor
  without a recipe is returned as one item, itself.
"""

import pytest
from unittest.mock import patch
from flask import Flask

import config
from app_alchemy import alchemy_bp
from tasks.song_alchemy import anchor_embedding_tag

DIM = config.EMBEDDING_DIMENSION
CENTROID = [0.1] * DIM


@pytest.fixture(autouse=True)
def readable_model_file(tmp_path, monkeypatch):
    model = tmp_path / 'musicnn_embedding.onnx'
    model.write_bytes(b'embedding-model-under-test')
    monkeypatch.setattr(config, 'EMBEDDING_MODEL_PATH', str(model))
    return model


@pytest.fixture
def app():
    app = Flask(__name__)
    app.register_blueprint(alchemy_bp)
    app.config['TESTING'] = True
    return app


@pytest.fixture
def client(app):
    return app.test_client()


class TestCreateAnchorValidation:
    @patch('database.save_alchemy_anchor')
    def test_whitespace_only_name_returns_400(self, mock_save, client):
        response = client.post('/api/anchors', json={'name': '   ', 'centroid': CENTROID})
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor name is required'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_non_list_centroid_returns_400(self, mock_save, client):
        response = client.post('/api/anchors', json={'name': 'My Anchor', 'centroid': 'not-a-list'})
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor centroid is required and must be a list'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @pytest.mark.parametrize(
        'centroid',
        [[0.1, 0.2], [0.1] * (DIM + 1), [float('nan')] + [0.1] * (DIM - 1), ['x'] + [0.1] * (DIM - 1), [10 ** 400] + [0.1] * (DIM - 1)],
    )
    @patch('database.save_alchemy_anchor')
    def test_centroid_that_cannot_be_used_returns_400(self, mock_save, client, centroid):
        response = client.post('/api/anchors', json={'name': 'My Anchor', 'centroid': centroid})
        assert response.status_code == 400
        assert response.get_json()['error'] == f'Anchor centroid must be a list of {DIM} finite numbers'
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_empty_list_centroid_returns_400(self, mock_save, client):
        response = client.post('/api/anchors', json={'name': 'My Anchor', 'centroid': []})
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor centroid is required and must be a list'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()


class TestCreateAnchorExclusionsValidation:
    @patch('database.save_alchemy_anchor')
    def test_non_list_exclusions_returns_400(self, mock_save, client):
        response = client.post(
            '/api/anchors',
            json={'name': 'A', 'centroid': CENTROID, 'exclusions': 'nope'},
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor exclusions must be a list'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_non_object_exclusion_entry_returns_400(self, mock_save, client):
        response = client.post(
            '/api/anchors',
            json={'name': 'A', 'centroid': CENTROID, 'exclusions': [[0.0, 1.0]]},
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Each anchor exclusion must be an object'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_exclusion_entry_without_vector_returns_400(self, mock_save, client):
        response = client.post(
            '/api/anchors',
            json={'name': 'A', 'centroid': CENTROID, 'exclusions': [{'distance': 0.2}]},
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Each anchor exclusion needs a non-empty vector list'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_exclusion_entry_with_non_numeric_distance_returns_400(self, mock_save, client):
        response = client.post(
            '/api/anchors',
            json={
                'name': 'A',
                'centroid': CENTROID,
                'exclusions': [{'vector': [0.0, 1.0], 'distance': 'far'}],
            },
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor exclusion distance must be a number'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_exclusion_entry_with_infinite_distance_returns_400(self, mock_save, client):
        response = client.post(
            '/api/anchors',
            json={
                'name': 'A',
                'centroid': CENTROID,
                'exclusions': [{'vector': [0.0, 1.0], 'distance': float('inf')}],
            },
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor exclusion distance must be a finite number'
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_valid_exclusions_are_passed_to_save(self, mock_save, client):
        mock_save.return_value = {'id': 3, 'name': 'A'}
        response = client.post(
            '/api/anchors',
            json={
                'name': 'A',
                'centroid': CENTROID,
                'exclusions': [{'vector': [0.0, 1.0], 'distance': '0.3'}],
            },
        )
        assert response.status_code == 200
        assert mock_save.call_args.args == (
            'A',
            CENTROID,
            [{'vector': [0.0, 1.0], 'distance': 0.3}],
        )

    @patch('database.save_alchemy_anchor')
    def test_missing_exclusions_saves_none(self, mock_save, client):
        mock_save.return_value = {'id': 3, 'name': 'A'}
        response = client.post('/api/anchors', json={'name': 'A', 'centroid': CENTROID})
        assert response.status_code == 200
        assert mock_save.call_args.args == ('A', CENTROID, None)

    @patch('database.save_alchemy_anchor')
    def test_empty_exclusions_list_saves_none(self, mock_save, client):
        mock_save.return_value = {'id': 3, 'name': 'A'}
        response = client.post(
            '/api/anchors', json={'name': 'A', 'centroid': CENTROID, 'exclusions': []}
        )
        assert response.status_code == 200
        assert mock_save.call_args.args == ('A', CENTROID, None)


VECTOR_A = [1.0] + [0.0] * (DIM - 1)
VECTOR_B = [0.0, 1.0] + [0.0] * (DIM - 2)
SIZE_ERROR = f'Each anchor inclusion needs a vector of {DIM} finite numbers'


class TestCreateAnchorInclusionsValidation:
    @pytest.mark.parametrize(
        'inclusions, error',
        [
            ('nope', 'Anchor inclusions must be a list'),
            ([VECTOR_A], 'Each anchor inclusion must be an object'),
            ([{'weight': 1.0}], SIZE_ERROR),
            ([{'vector': [0.0, 1.0]}], SIZE_ERROR),
            ([{'vector': VECTOR_A + [0.0]}], SIZE_ERROR),
            ([{'vector': ['x'] + VECTOR_A[1:]}], SIZE_ERROR),
            ([{'vector': [True] + VECTOR_A[1:]}], SIZE_ERROR),
            ([{'vector': [float('nan')] + VECTOR_A[1:]}], SIZE_ERROR),
            ([{'vector': VECTOR_A, 'weight': 'heavy'}], 'Anchor inclusion weight must be a number'),
            (
                [{'vector': VECTOR_A, 'weight': -1.0}],
                'Anchor inclusion weight must be a finite number, 0 or greater',
            ),
            (
                [{'vector': VECTOR_A, 'weight': float('inf')}],
                'Anchor inclusion weight must be a finite number, 0 or greater',
            ),
            ([{'vector': VECTOR_A, 'seed': 'false'}], 'Anchor inclusion seed must be true or false'),
            ([{'vector': [10 ** 400] + VECTOR_A[1:]}], SIZE_ERROR),
            ([{'vector': VECTOR_A, 'weight': 10 ** 400}], 'Anchor inclusion weight must be a number'),
            ([{'vector': VECTOR_A, 'group': -1}], 'Anchor inclusion group must be a whole number, 0 or greater'),
            ([{'vector': VECTOR_A, 'group': True}], 'Anchor inclusion group must be a whole number, 0 or greater'),
            ([{'vector': VECTOR_A, 'signature': ['only title']}], 'Anchor inclusion signature must be a [title, artist] pair'),
        ],
    )
    @patch('database.save_alchemy_anchor')
    def test_malformed_inclusions_return_400(self, mock_save, client, inclusions, error):
        response = client.post(
            '/api/anchors',
            json={'name': 'A', 'centroid': CENTROID, 'inclusions': inclusions},
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == error
        assert response.get_json()['error_code'] == 1003
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_valid_inclusions_are_stamped_and_passed_to_save(self, mock_save, client):
        mock_save.return_value = {'id': 3, 'name': 'A'}
        response = client.post(
            '/api/anchors',
            json={
                'name': 'A',
                'centroid': CENTROID,
                'inclusions': [
                    {'vector': VECTOR_A, 'weight': '2', 'seed': True, 'group': 0, 'signature': ['song', 'band']},
                    {'vector': VECTOR_B, 'group': 1},
                ],
                'inclusions_embedding': anchor_embedding_tag(),
            },
        )
        assert response.status_code == 200
        assert mock_save.call_args.args == ('A', CENTROID, None)
        assert mock_save.call_args.kwargs == {
            'inclusions': {
                **anchor_embedding_tag(),
                'points': [
                    {'vector': VECTOR_A, 'weight': 2.0, 'seed': True, 'group': 0, 'signature': ['song', 'band']},
                    {'vector': VECTOR_B, 'weight': 1.0, 'seed': False, 'group': 1, 'signature': None},
                ],
            }
        }

    @patch('database.save_alchemy_anchor')
    def test_points_over_the_ceiling_keep_half_per_side_and_still_save(self, mock_save, client, monkeypatch):
        monkeypatch.setattr(config, 'ALCHEMY_ANCHOR_MAX_STORED_POINTS', 4)
        mock_save.return_value = {'id': 3, 'name': 'A'}
        inclusions = [
            {'vector': VECTOR_A, 'weight': 0.2},
            {'vector': VECTOR_A, 'weight': 0.9},
            {'vector': VECTOR_A, 'weight': 0.5},
        ]
        exclusions = [{'vector': [0.0, float(i)]} for i in range(3)]
        response = client.post(
            '/api/anchors',
            json={'name': 'A', 'centroid': CENTROID, 'inclusions': inclusions, 'exclusions': exclusions},
        )
        assert response.status_code == 200
        assert response.get_json()['dropped_points'] == {'inclusions': 1, 'exclusions': 1}
        saved_exclusions = mock_save.call_args.args[2]
        saved_inclusions = mock_save.call_args.kwargs['inclusions']
        assert [e['vector'] for e in saved_exclusions] == [[0.0, 0.0], [0.0, 1.0]], 'first exclusions kept'
        assert [p['weight'] for p in saved_inclusions['points']] == [0.9, 0.5], 'heaviest points kept'

    @patch('database.save_alchemy_anchor')
    def test_points_within_the_ceiling_are_all_stored_whatever_the_split(self, mock_save, client, monkeypatch):
        monkeypatch.setattr(config, 'ALCHEMY_ANCHOR_MAX_STORED_POINTS', 4)
        mock_save.return_value = {'id': 3, 'name': 'A'}
        response = client.post(
            '/api/anchors',
            json={
                'name': 'A', 'centroid': CENTROID,
                'inclusions': [{'vector': VECTOR_A, 'weight': 0.1 * (i + 1)} for i in range(3)],
                'exclusions': [{'vector': [0.0, 1.0]}],
            },
        )
        assert response.status_code == 200
        assert response.get_json()['dropped_points'] == {'inclusions': 0, 'exclusions': 0}
        assert len(mock_save.call_args.kwargs['inclusions']['points']) == 3
        assert len(mock_save.call_args.args[2]) == 1
        response = client.post(
            '/api/anchors',
            json={'name': 'A', 'centroid': CENTROID, 'inclusions': [{'vector': VECTOR_A} for _ in range(4)]},
        )
        assert response.status_code == 200
        assert len(mock_save.call_args.kwargs['inclusions']['points']) == 4

    @patch('database.save_alchemy_anchor')
    def test_inclusions_from_a_run_under_another_model_are_refused(self, mock_save, client):
        stale = {**anchor_embedding_tag(), 'embedding_model_sha256': 'another-model'}
        response = client.post(
            '/api/anchors',
            json={
                'name': 'A',
                'centroid': CENTROID,
                'inclusions': [{'vector': VECTOR_A}],
                'inclusions_embedding': stale,
            },
        )
        assert response.status_code == 400
        assert 'different embedding model' in response.get_json()['error']
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor')
    def test_missing_inclusions_saves_none(self, mock_save, client):
        mock_save.return_value = {'id': 3, 'name': 'A'}
        response = client.post('/api/anchors', json={'name': 'A', 'centroid': CENTROID})
        assert response.status_code == 200
        assert mock_save.call_args.kwargs == {'inclusions': None}


class TestRenameAnchorValidation:
    @patch('database.update_alchemy_anchor_name')
    def test_whitespace_only_name_returns_400(self, mock_update, client):
        response = client.put('/api/anchors/7', json={'name': '   '})
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor name is required'
        assert response.get_json()['error_code'] == 1003
        mock_update.assert_not_called()


STAMPED_POINT = {'vector': VECTOR_A, 'weight': 1.0, 'seed': False, 'group': None, 'signature': None}


@pytest.fixture
def server_context(monkeypatch):
    import app_server_context
    from tasks.mediaserver import registry

    canonical = {'song-1': 'fp_one', 'song-2': 'fp_two'}
    monkeypatch.setattr(app_server_context, 'selected_server_scope', lambda data=None: ('srv-a', True))
    monkeypatch.setattr(
        app_server_context, 'resolve_input_item_ids',
        lambda ids, data=None: {str(i): canonical.get(str(i), str(i)) for i in ids},
    )
    monkeypatch.setattr(
        app_server_context, 'resolve_artist_identifier',
        lambda identifier, data=None: {'artist-9': 'Some Band'}.get(identifier, identifier),
    )
    monkeypatch.setattr(
        app_server_context, 'translate_ids_for_request', lambda ids: {'fp_one': 'song-1'} if 'fp_one' in ids else {}
    )
    monkeypatch.setattr(
        registry, 'artist_ids_for_names', lambda names, server_id=None: {'Some Band': 'artist-9'}
    )


def _save(client, **extra):
    return client.post(
        '/api/anchors',
        json={'name': 'A', 'centroid': CENTROID, 'inclusions': [{'vector': VECTOR_A}], **extra},
    )


@pytest.mark.usefixtures('server_context')
class TestAnchorRecipeIsStored:
    @patch('database.get_alchemy_anchors', return_value=[{'id': 3, 'name': 'A'}, {'id': 4, 'name': 'B'}])
    @patch('database.save_alchemy_anchor', return_value={'id': 3, 'name': 'A'})
    def test_items_are_stored_with_catalogue_ids_and_the_server(self, mock_save, _anchors, client):
        response = _save(client, subtract_distance=0.25, items=[
            {'op': 'ADD', 'type': 'song', 'id': 'song-1', 'label': 'one'},
            {'op': 'add', 'id': 'song-2'},
            {'op': 'ADD', 'type': 'artist', 'id': 'artist-9', 'label': 'Some Band'},
            {'op': 'ADD', 'type': 'anchor', 'id': 4, 'label': 'B'},
            {'op': 'SUBTRACT', 'type': 'playlist', 'id': 'pl-1', 'label': 'Skip these'},
        ])
        assert response.status_code == 200
        assert response.get_json() == {
            'anchor': {'id': 3, 'name': 'A'}, 'dropped_points': {'inclusions': 0, 'exclusions': 0},
        }
        assert mock_save.call_args.kwargs['inclusions']['recipe'] == {
            'items': [
                {'op': 'ADD', 'type': 'song', 'id': 'fp_one', 'label': 'one'},
                {'op': 'ADD', 'type': 'song', 'id': 'fp_two', 'label': ''},
                {'op': 'ADD', 'type': 'artist', 'id': 'Some Band', 'label': 'Some Band'},
                {'op': 'ADD', 'type': 'anchor', 'id': '4', 'label': 'B'},
                {'op': 'SUBTRACT', 'type': 'playlist', 'id': 'pl-1', 'label': 'Skip these'},
            ],
            'subtract_distance': 0.25,
            'server_id': 'srv-a',
        }

    @pytest.mark.parametrize('extra', [
        {}, {'items': []}, {'items': None}, {'subtract_distance': 0.2},
        {'items': [{'op': 'ADD', 'type': 'song'}, {'op': 'KEEP', 'id': 'x'}, {'op': 'ADD', 'type': 'album', 'id': 'x'}]},
    ])
    @patch('database.save_alchemy_anchor', return_value={'id': 3, 'name': 'A'})
    def test_a_save_without_usable_items_stores_what_it_always_did(self, mock_save, client, extra):
        assert _save(client, **extra).status_code == 200
        assert mock_save.call_args.kwargs == {
            'inclusions': {**anchor_embedding_tag(), 'points': [STAMPED_POINT]}
        }

    @patch('database.save_alchemy_anchor', return_value={'id': 3, 'name': 'A'})
    def test_items_without_inclusions_are_ignored(self, mock_save, client):
        response = client.post('/api/anchors', json={
            'name': 'A', 'centroid': CENTROID, 'items': [{'op': 'ADD', 'type': 'song', 'id': 'song-1'}],
        })
        assert response.status_code == 200
        assert mock_save.call_args.kwargs == {'inclusions': None}

    @patch('database.get_alchemy_anchors', return_value=[{'id': 3, 'name': 'A'}])
    @patch('database.save_alchemy_anchor', return_value={'id': 3, 'name': 'A'})
    def test_an_anchor_saved_over_itself_keeps_no_items(self, mock_save, _anchors, client):
        items = [{'op': 'ADD', 'type': 'anchor', 'id': '3'}, {'op': 'ADD', 'type': 'song', 'id': 'song-1'}]
        assert _save(client, items=items).status_code == 200
        assert 'recipe' not in mock_save.call_args.kwargs['inclusions']
        assert client.post('/api/anchors', json={
            'name': 'A copy', 'centroid': CENTROID, 'inclusions': [{'vector': VECTOR_A}], 'items': items,
        }).status_code == 200
        assert len(mock_save.call_args.kwargs['inclusions']['recipe']['items']) == 2, 'a copy keeps them'

    @pytest.mark.parametrize('items', ['nope', {'id': 'x'}, ['song-1']])
    @patch('database.save_alchemy_anchor')
    def test_malformed_items_return_400(self, mock_save, client, items):
        response = _save(client, items=items)
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Anchor items must be a list of objects'
        mock_save.assert_not_called()

    @patch('database.save_alchemy_anchor', return_value={'id': 3, 'name': 'A'})
    def test_the_playlist_of_a_point_is_kept_on_both_sides(self, mock_save, client):
        response = client.post('/api/anchors', json={
            'name': 'A', 'centroid': CENTROID,
            'inclusions': [{'vector': VECTOR_A, 'playlist': 'pl-1'}, {'vector': VECTOR_B, 'playlist': 7}],
            'exclusions': [{'vector': VECTOR_B, 'distance': 0.2, 'playlist': 'pl-2'}],
        })
        assert response.status_code == 200
        points = mock_save.call_args.kwargs['inclusions']['points']
        assert points[0] == {**STAMPED_POINT, 'playlist': 'pl-1'}
        assert 'playlist' not in points[1]
        assert mock_save.call_args.args[2] == [{'vector': VECTOR_B, 'distance': 0.2, 'playlist': 'pl-2'}]


def _stored_anchor(items, server_id='srv-a', distance=0.25):
    return {
        'id': 3, 'name': 'A', 'centroid': CENTROID, 'exclusions': None, 'created_at': None,
        'inclusions': {
            **anchor_embedding_tag(), 'points': [STAMPED_POINT],
            'recipe': {'items': items, 'subtract_distance': distance, 'server_id': server_id},
        },
    }


@pytest.mark.usefixtures('server_context')
class TestGetAnchorForEditing:
    ITEMS = [
        {'op': 'ADD', 'type': 'song', 'id': 'fp_one', 'label': 'one'},
        {'op': 'ADD', 'type': 'song', 'id': 'fp_gone', 'label': 'gone'},
        {'op': 'ADD', 'type': 'artist', 'id': 'Some Band', 'label': 'Some Band'},
        {'op': 'ADD', 'type': 'mood', 'id': 'happy:2', 'label': 'Happy'},
        {'op': 'ADD', 'type': 'anchor', 'id': '4', 'label': 'old name'},
        {'op': 'ADD', 'type': 'anchor', 'id': '5', 'label': 'deleted anchor'},
        {'op': 'SUBTRACT', 'type': 'playlist', 'id': 'pl-1', 'label': 'Skip these'},
    ]

    @patch('app_alchemy._cached_all_playlists', return_value=[{'Id': 'pl-1', 'Name': 'Skip these'}])
    @patch('database.get_alchemy_anchors', return_value=[{'id': 4, 'name': 'new name'}])
    @patch('database.get_alchemy_anchor_by_id')
    def test_items_come_back_with_the_ids_of_the_server(self, mock_get, _anchors, _playlists, client):
        mock_get.return_value = _stored_anchor(self.ITEMS)
        response = client.get('/api/anchors/3')
        assert response.status_code == 200
        assert 'fp_' not in response.get_data(as_text=True)
        assert 'vector' not in response.get_data(as_text=True)
        assert response.get_json() == {
            'anchor': {'id': 3, 'name': 'A'},
            'items': [
                {'op': 'ADD', 'type': 'song', 'id': 'song-1', 'label': 'one'},
                {'op': 'ADD', 'type': 'artist', 'id': 'artist-9', 'label': 'Some Band'},
                {'op': 'ADD', 'type': 'mood', 'id': 'happy:2', 'label': 'Happy'},
                {'op': 'ADD', 'type': 'anchor', 'id': '4', 'label': 'new name'},
                {'op': 'SUBTRACT', 'type': 'playlist', 'id': 'pl-1', 'label': 'Skip these'},
            ],
            'subtract_distance': 0.25,
            'single_block': False,
            'unavailable': [{'type': 'song', 'label': 'gone'}, {'type': 'anchor', 'label': 'deleted anchor'}],
        }

    @patch('app_alchemy._cached_all_playlists')
    @patch('database.get_alchemy_anchor_by_id')
    def test_a_playlist_of_another_server_is_reported_without_asking_the_server(self, mock_get, mock_list, client):
        mock_get.return_value = _stored_anchor(self.ITEMS[-1:], server_id='srv-b')
        body = client.get('/api/anchors/3').get_json()
        assert body['items'] == []
        assert body['unavailable'] == [{'type': 'playlist', 'label': 'Skip these'}]
        mock_list.assert_not_called()

    @pytest.mark.parametrize('inclusions', [None, {'points': []}, {'points': [], 'recipe': None}, {'recipe': {'items': []}}])
    @patch('app_alchemy._cached_all_playlists')
    @patch('database.get_alchemy_anchor_by_id')
    def test_an_old_anchor_opens_as_one_block(self, mock_get, mock_list, client, inclusions):
        mock_get.return_value = {**_stored_anchor([]), 'inclusions': inclusions}
        assert client.get('/api/anchors/3').get_json() == {
            'anchor': {'id': 3, 'name': 'A'},
            'items': [{'op': 'ADD', 'type': 'anchor', 'id': '3', 'label': 'A'}],
            'subtract_distance': None, 'single_block': True, 'unavailable': [],
        }
        mock_list.assert_not_called()

    @patch('database.get_alchemy_anchor_by_id', return_value=None)
    def test_unknown_anchor_returns_404(self, _get, client):
        assert client.get('/api/anchors/99').status_code == 404

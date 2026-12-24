# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the app_alchemy radio endpoints and run logic.

Exercises the radio list, create, update, delete, and run-playlists routes
with mocked persistence and alchemy calls to check validation and batching.

Main Features:
* Create validation for required fields, temperature, n_results, and duplicates.
* Update, delete, and unknown-radio 404 handling.
* Run generates playlists for enabled radios only, upserts, and isolates failures.
* Run scope: the endpoint targets the selected server, and the similarity index
  is loaded on demand so a run on a queue worker still finds tracks.
* Playlists of a recipe are read again before the run: only their points change,
  a failed read keeps the stored ones, a shared playlist is read once and a
  radio without playlists asks the music server nothing.
"""

import pytest
from unittest.mock import patch, MagicMock
from flask import Flask

import config
from app_alchemy import alchemy_bp
from error import error_manager
from error.error_dictionary import ERR_INDEX_EMPTY


@pytest.fixture
def app():
    app = Flask(__name__)
    app.register_blueprint(alchemy_bp)
    app.config['TESTING'] = True
    return app


@pytest.fixture
def client(app):
    return app.test_client()


class TestListRadios:
    @patch('database.get_alchemy_radios')
    def test_returns_radio_list(self, mock_get, client):
        mock_get.return_value = [
            {
                'id': 1,
                'anchor_id': 5,
                'name': 'Chill',
                'temperature': 1.0,
                'n_results': 100,
                'enabled': True,
            },
            {
                'id': 2,
                'anchor_id': 7,
                'name': 'Rock',
                'temperature': 0.5,
                'n_results': 50,
                'enabled': False,
            },
        ]
        response = client.get('/api/radios')
        assert response.status_code == 200
        payload = response.get_json()
        assert payload == {
            'radios': [
                {
                    'id': 1,
                    'anchor_id': 5,
                    'name': 'Chill',
                    'temperature': 1.0,
                    'n_results': 100,
                    'enabled': True,
                },
                {
                    'id': 2,
                    'anchor_id': 7,
                    'name': 'Rock',
                    'temperature': 0.5,
                    'n_results': 50,
                    'enabled': False,
                },
            ]
        }


class TestCreateRadioValidation:
    @patch('database.create_alchemy_radio')
    def test_missing_anchor_id_returns_400(self, mock_create, client):
        response = client.post('/api/radios', json={'temperature': 1.0, 'n_results': 100})
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Radio anchor is required'
        assert response.get_json()['error_code'] == 1003
        mock_create.assert_not_called()

    @patch('database.create_alchemy_radio')
    def test_missing_temperature_falls_back_to_the_configured_default(
        self, mock_create, client
    ):
        mock_create.return_value = {'id': 1}
        response = client.post('/api/radios', json={'anchor_id': 5, 'n_results': 100})
        assert response.status_code == 200
        assert mock_create.call_args.args[1] == config.ALCHEMY_TEMPERATURE

    @patch('database.create_alchemy_radio')
    def test_missing_n_results_falls_back_to_the_configured_default(
        self, mock_create, client
    ):
        mock_create.return_value = {'id': 1}
        response = client.post('/api/radios', json={'anchor_id': 5, 'temperature': 1.0})
        assert response.status_code == 200
        assert mock_create.call_args.args[2] == config.ALCHEMY_DEFAULT_N_RESULTS

    @patch('database.create_alchemy_radio')
    def test_only_an_anchor_is_required_to_create_a_radio(self, mock_create, client):
        mock_create.return_value = {'id': 1}
        response = client.post('/api/radios', json={'anchor_id': 5})
        assert response.status_code == 200
        assert mock_create.call_args.args[1] == config.ALCHEMY_TEMPERATURE
        assert mock_create.call_args.args[2] == config.ALCHEMY_DEFAULT_N_RESULTS

    @patch('database.create_alchemy_radio')
    def test_non_numeric_temperature_returns_400(self, mock_create, client):
        response = client.post(
            '/api/radios', json={'anchor_id': 5, 'temperature': 'hot', 'n_results': 100}
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Radio temperature must be a number'
        assert response.get_json()['error_code'] == 1003
        mock_create.assert_not_called()

    @patch('database.create_alchemy_radio')
    def test_negative_temperature_returns_400(self, mock_create, client):
        response = client.post(
            '/api/radios', json={'anchor_id': 5, 'temperature': -1, 'n_results': 100}
        )
        assert response.status_code == 400
        assert response.get_json()['error'] == 'Radio temperature must be 0 or greater'
        assert response.get_json()['error_code'] == 1003
        mock_create.assert_not_called()

    @patch('database.create_alchemy_radio')
    def test_non_finite_temperature_returns_400(self, mock_create, client):
        for bad_value in ('NaN', 'Infinity', 'inf'):
            response = client.post(
                '/api/radios',
                data='{"anchor_id": 5, "temperature": '
                + ('"' + bad_value + '"' if bad_value == 'inf' else bad_value)
                + ', "n_results": 100}',
                content_type='application/json',
            )
            assert response.status_code == 400
            assert response.get_json()['error'] == 'Radio temperature must be a finite number'
            assert response.get_json()['error_code'] == 1003
        mock_create.assert_not_called()

    @patch('database.create_alchemy_radio')
    def test_n_results_below_one_returns_400(self, mock_create, client):
        for bad_value in (0, -1):
            response = client.post(
                '/api/radios', json={'anchor_id': 5, 'temperature': 1.0, 'n_results': bad_value}
            )
            assert response.status_code == 400
        mock_create.assert_not_called()

    @patch('database.create_alchemy_radio')
    def test_n_results_above_the_frontend_maximum_is_accepted(self, mock_create, client):
        mock_create.return_value = {
            'id': 1, 'anchor_id': 5, 'temperature': 1.0,
            'n_results': config.ALCHEMY_MAX_N_RESULTS + 500,
        }
        response = client.post(
            '/api/radios',
            json={
                'anchor_id': 5, 'temperature': 1.0,
                'n_results': config.ALCHEMY_MAX_N_RESULTS + 500,
            },
        )
        assert response.status_code in (200, 201)
        assert mock_create.call_args.args[2] == config.ALCHEMY_MAX_N_RESULTS + 500

    @patch('database.create_alchemy_radio')
    def test_valid_payload_creates_radio(self, mock_create, client):
        mock_create.return_value = {
            'id': 1,
            'anchor_id': 5,
            'temperature': 1.0,
            'n_results': 100,
            'enabled': True,
        }
        response = client.post(
            '/api/radios', json={'anchor_id': 5, 'temperature': 1.0, 'n_results': 100}
        )
        assert response.status_code == 200
        assert response.get_json() == {
            'radio': {
                'id': 1,
                'anchor_id': 5,
                'temperature': 1.0,
                'n_results': 100,
                'enabled': True,
            }
        }
        mock_create.assert_called_once_with(5, 1.0, 100, True)

    @patch('database.create_alchemy_radio')
    def test_duplicate_anchor_returns_400(self, mock_create, client):
        mock_create.return_value = None
        response = client.post(
            '/api/radios', json={'anchor_id': 5, 'temperature': 1.0, 'n_results': 100}
        )
        assert response.status_code == 400
        assert 'error' in response.get_json()


class TestUpdateRadio:
    @patch('database.get_alchemy_radios')
    @patch('database.update_alchemy_radio')
    def test_omitted_settings_keep_the_stored_values(self, mock_update, mock_list, client):
        mock_list.return_value = [
            {'id': 3, 'anchor_id': 1, 'temperature': 2.5, 'n_results': 77, 'enabled': True}
        ]
        mock_update.return_value = {'id': 3}
        response = client.put('/api/radios/3', json={'enabled': False})
        assert response.status_code == 200
        assert mock_update.call_args.args == (3, 2.5, 77, False)

    @patch('database.get_alchemy_radios')
    @patch('database.update_alchemy_radio')
    def test_omitted_settings_on_an_unknown_radio_fall_back_to_the_defaults(
        self, mock_update, mock_list, client
    ):
        mock_list.return_value = []
        mock_update.return_value = None
        response = client.put('/api/radios/3', json={'enabled': False})
        assert response.status_code == 404
        assert mock_update.call_args.args == (
            3, config.ALCHEMY_TEMPERATURE, config.ALCHEMY_DEFAULT_N_RESULTS, False
        )

    @patch('database.update_alchemy_radio')
    def test_unknown_radio_returns_404(self, mock_update, client):
        mock_update.return_value = None
        response = client.put(
            '/api/radios/3', json={'temperature': 0.5, 'n_results': 20, 'enabled': False}
        )
        assert response.status_code == 404

    @patch('database.update_alchemy_radio')
    def test_valid_update_saves_disabled_state(self, mock_update, client):
        mock_update.return_value = {
            'id': 3,
            'anchor_id': 5,
            'temperature': 0.5,
            'n_results': 20,
            'enabled': False,
        }
        response = client.put(
            '/api/radios/3', json={'temperature': 0.5, 'n_results': 20, 'enabled': False}
        )
        assert response.status_code == 200
        mock_update.assert_called_once_with(3, 0.5, 20, False)


class TestDeleteRadio:
    @patch('database.delete_alchemy_radio')
    def test_unknown_radio_returns_404(self, mock_delete, client):
        mock_delete.return_value = False
        response = client.delete('/api/radios/9')
        assert response.status_code == 404

    @patch('database.delete_alchemy_radio')
    def test_delete_returns_ok(self, mock_delete, client):
        mock_delete.return_value = True
        response = client.delete('/api/radios/9')
        assert response.status_code == 200
        assert response.get_json() == {'deleted': True}
        mock_delete.assert_called_once_with(9)


class TestRunRadioPlaylistsEndpoint:
    @patch('tasks.radio_manager.run_radio_playlists')
    def test_returns_summary(self, mock_run, client):
        mock_run.return_value = {
            'message': 'Created 2 radio playlist(s) from 2 enabled radio(s).',
            'radios_enabled': 2,
            'playlists_created': 2,
            'failed': [],
        }
        response = client.post('/api/radios/run')
        assert response.status_code == 200
        assert response.get_json()['playlists_created'] == 2
        mock_run.assert_called_once_with(server_scope='default')

    @patch('app_server_context.resolve_request_server_id')
    @patch('tasks.radio_manager.run_radio_playlists')
    def test_runs_only_on_the_selected_server(self, mock_run, mock_resolve, client):
        mock_resolve.return_value = 'srv-navidrome'
        mock_run.return_value = {'playlists_created': 1, 'failed': []}
        response = client.post('/api/radios/run?server=Navidrome')
        assert response.status_code == 200
        mock_run.assert_called_once_with(server_scope='srv-navidrome')

    @patch('app_server_context.resolve_request_server_id')
    @patch('tasks.radio_manager.run_radio_playlists')
    def test_unknown_server_returns_400(self, mock_run, mock_resolve, client):
        mock_resolve.side_effect = ValueError("Unknown server 'ghost'")
        response = client.post('/api/radios/run?server=ghost')
        assert response.status_code == 400
        mock_run.assert_not_called()

    @patch('tasks.radio_manager.run_radio_playlists')
    def test_failure_returns_generic_error(self, mock_run, client):
        mock_run.side_effect = RuntimeError('internal detail that must stay in logs')
        response = client.post('/api/radios/run')
        assert response.status_code == 500
        payload = response.get_json()
        assert 'internal detail' not in payload['error']


class TestRunRadioPlaylists:
    @pytest.fixture(autouse=True)
    def loaded_index(self):
        with patch('tasks.ivf_manager.ensure_ivf_index_loaded', return_value=True) as mock_ensure:
            yield mock_ensure

    def _radio(self, radio_id, anchor_id, name, temperature=1.0, n_results=100, enabled=True):
        return {
            'id': radio_id,
            'anchor_id': anchor_id,
            'name': name,
            'temperature': temperature,
            'n_results': n_results,
            'enabled': enabled,
        }

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_creates_playlists_for_enabled_radios_only(
        self, mock_alchemy, mock_upsert, mock_get_radios
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [
            self._radio(1, 10, 'Chill', temperature=0.5, n_results=30),
            self._radio(2, 11, 'Rock', enabled=False),
        ]
        mock_alchemy.return_value = {'results': [{'item_id': 'a'}, {'item_id': 'b'}]}

        summary = run_radio_playlists()

        mock_alchemy.assert_called_once_with(
            add_items=[{'type': 'anchor', 'id': 10}], n_results=30, temperature=0.5
        )
        mock_upsert.assert_called_once_with('Chill', ['a', 'b'])
        assert summary['playlists_created'] == 1
        assert summary['radios_enabled'] == 1

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_upserts_after_generation(self, mock_alchemy, mock_upsert, mock_get_radios):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]
        mock_alchemy.return_value = {'results': [{'item_id': 'a'}]}
        order_tracker = MagicMock()
        order_tracker.attach_mock(mock_alchemy, 'alchemy')
        order_tracker.attach_mock(mock_upsert, 'upsert')

        run_radio_playlists()

        names = [c[0] for c in order_tracker.mock_calls]
        assert names.index('alchemy') < names.index('upsert')

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_one_failing_radio_does_not_block_others(
        self, mock_alchemy, mock_upsert, mock_get_radios
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [
            self._radio(1, 10, 'Broken'),
            self._radio(2, 11, 'Chill'),
        ]
        mock_alchemy.side_effect = [RuntimeError('boom'), {'results': [{'item_id': 'x'}]}]

        summary = run_radio_playlists()

        mock_upsert.assert_called_once_with('Chill', ['x'])
        assert summary['playlists_created'] == 1
        assert summary['failed'] == ['Broken']

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_playlist')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_fallback_create_playlist_none_counts_radio_as_failed(
        self, mock_alchemy, mock_upsert, mock_create, mock_get_radios
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]
        mock_alchemy.return_value = {'results': [{'item_id': 'a'}]}
        mock_upsert.side_effect = NotImplementedError()
        mock_create.return_value = None

        summary = run_radio_playlists()

        mock_create.assert_called_once_with('Chill', ['a'])
        assert summary['playlists_created'] == 0
        assert summary['failed'] == ['Chill']

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_playlist')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_fallback_create_playlist_success_counts_radio_created(
        self, mock_alchemy, mock_upsert, mock_create, mock_get_radios
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]
        mock_alchemy.return_value = {'results': [{'item_id': 'a'}]}
        mock_upsert.side_effect = NotImplementedError()
        mock_create.return_value = {'Id': 'p1'}

        summary = run_radio_playlists()

        assert summary['playlists_created'] == 1
        assert summary['failed'] == []

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_radio_with_no_results_creates_no_playlist(
        self, mock_alchemy, mock_upsert, mock_get_radios
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Empty')]
        mock_alchemy.return_value = {'results': []}

        summary = run_radio_playlists()

        mock_upsert.assert_not_called()
        assert summary['playlists_created'] == 0
        assert summary['failed'] == ['Empty']

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_an_ignored_anchor_names_its_problem_instead_of_no_tracks(
        self, mock_alchemy, mock_upsert, mock_get_radios, caplog
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]
        mock_alchemy.return_value = {
            'results': [],
            'ignored_anchors': [
                {'id': 10, 'name': 'Chill', 'problem': 'its centroid has 2 values but the embedding has 200'}
            ],
        }

        with caplog.at_level('ERROR'):
            summary = run_radio_playlists()

        mock_upsert.assert_not_called()
        assert summary['failed'] == ['Chill']
        assert "anchor 'Chill' was ignored: its centroid has 2 values" in caplog.text
        assert 'no tracks available' not in caplog.text

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_an_ignored_anchor_name_cannot_forge_log_lines(
        self, mock_alchemy, mock_upsert, mock_get_radios, caplog
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]
        mock_alchemy.return_value = {
            'results': [],
            'ignored_anchors': [
                {'id': 10, 'name': 'Chill\n2026-09-16 ERROR forged line', 'problem': 'bad\rproblem'}
            ],
        }

        with caplog.at_level('ERROR'):
            run_radio_playlists()

        assert '\n2026-09-16 ERROR forged line' not in caplog.text
        assert "anchor 'Chill 2026-09-16 ERROR forged line' was ignored: bad problem" in caplog.text

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.song_alchemy')
    def test_loads_the_similarity_index_before_picking_tracks(
        self, mock_alchemy, mock_get_radios, loaded_index
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]
        mock_alchemy.return_value = {'results': []}

        run_radio_playlists()

        loaded_index.assert_called_once_with()

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.song_alchemy')
    def test_unavailable_index_fails_the_run_instead_of_every_radio(
        self, mock_alchemy, mock_get_radios, loaded_index
    ):
        from tasks.radio_manager import run_radio_playlists

        loaded_index.return_value = False
        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]

        with pytest.raises(error_manager.AudioMuseError, match='similarity index is not available') as raised:
            run_radio_playlists()

        assert raised.value.code == ERR_INDEX_EMPTY, (
            'a missing index is an index error, not the generic search error the '
            'scheduled radio falls back to'
        )
        mock_alchemy.assert_not_called()

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_reports_progress_before_the_index_load_and_per_radio(
        self, mock_alchemy, _mock_upsert, mock_get_radios
    ):
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [
            self._radio(1, 10, 'Chill'),
            self._radio(2, 11, 'Rock'),
        ]
        mock_alchemy.return_value = {'results': [{'item_id': 'a'}]}

        beats = []
        run_radio_playlists(report=lambda message, progress: beats.append((message, progress)))

        assert len(beats) == 3
        assert 'index' in beats[0][0].lower(), (
            'the index load is the slowest step of the run, so the first beat must '
            'land before it or the maintenance pass fails a row that is still alive'
        )
        assert [b[1] for b in beats] == [1, 50.0, 100.0]
        assert "Chill" in beats[1][0] and "Rock" in beats[2][0]

    @patch('database.get_alchemy_radios')
    @patch('tasks.radio_manager.create_or_replace_playlist')
    @patch('tasks.radio_manager.song_alchemy')
    def test_a_raising_report_callback_cannot_fail_the_run(
        self, mock_alchemy, mock_upsert, mock_get_radios
    ):
        """Progress reporting writes to the database; losing that connection must not
        cost the user their playlists."""
        from tasks.radio_manager import run_radio_playlists

        mock_get_radios.return_value = [self._radio(1, 10, 'Chill')]
        mock_alchemy.return_value = {'results': [{'item_id': 'a'}]}

        def _broken(message, progress):
            raise RuntimeError('database is gone')

        summary = run_radio_playlists(report=_broken)

        mock_upsert.assert_called_once_with('Chill', ['a'])
        assert summary['playlists_created'] == 1
        assert summary['failed'] == []


DIM = config.EMBEDDING_DIMENSION


def _vector(value):
    return [float(value)] * DIM


def _points(*values):
    import numpy as np

    return [{'vector': np.array(_vector(v)), 'weight': 1.0 / len(values)} for v in values]


@pytest.mark.usefixtures('music_server')
class TestRadiosFollowTheirPlaylists:
    SONG = {'vector': _vector(1), 'weight': 1.0, 'seed': True, 'group': 0, 'signature': ['song', 'band']}
    LAST = {'vector': _vector(9), 'weight': 1.0, 'seed': False, 'group': 2, 'signature': None}
    OLD = {'vector': _vector(2), 'weight': 1.0, 'seed': False, 'group': 1, 'signature': None, 'playlist': 'pl-in'}
    OLD_OUT = {'vector': _vector(3), 'distance': 0.3, 'playlist': 'pl-out'}
    PLAIN_OUT = {'vector': _vector(4), 'distance': 0.3}

    @pytest.fixture
    def music_server(self, monkeypatch):
        import contextlib
        from tasks import radio_manager
        from tasks.mediaserver import registry

        self.bound, self.saved = [], []
        self.anchors = {}
        self.listing = MagicMock(return_value=[
            {'Id': 'pl-in', 'Name': 'More of this'}, {'Id': 'pl-out', 'Name': 'Less of this'},
        ])
        self.read = MagicMock(side_effect=lambda playlist_id: _points(5, 6) if playlist_id == 'pl-in' else _points(7))

        @contextlib.contextmanager
        def bind(server, conn=None):
            self.bound.append(server and server['server_id'])
            yield

        monkeypatch.setattr(registry, 'bind', bind)
        monkeypatch.setattr(registry, 'servers_for_scope', lambda scope, conn=None: [None])
        monkeypatch.setattr('tasks.ivf_manager.ensure_ivf_index_loaded', lambda: True)
        monkeypatch.setattr(radio_manager, 'get_all_playlists', self.listing)
        monkeypatch.setattr(radio_manager, '_playlist_anchor_points', self.read)
        monkeypatch.setattr(radio_manager, 'anchor_embedding_problem', lambda anchor: None)
        monkeypatch.setattr(radio_manager, 'song_alchemy', lambda **kwargs: {'results': [{'item_id': 'a'}]})
        monkeypatch.setattr(radio_manager, 'create_or_replace_playlist', lambda name, ids: {'Id': 'out'})
        monkeypatch.setattr('database.get_alchemy_anchor_by_id', lambda anchor_id: self.anchors[anchor_id])
        monkeypatch.setattr('database.get_alchemy_radios', lambda: [
            {
                'id': anchor_id, 'anchor_id': anchor_id, 'name': anchor['name'], 'temperature': 1.0,
                'n_results': 5, 'enabled': True, 'recipe': (anchor['inclusions'] or {}).get('recipe'),
            }
            for anchor_id, anchor in self.anchors.items()
        ])
        monkeypatch.setattr(
            'database.update_alchemy_anchor_points',
            lambda anchor, centroid, exclusions, inclusions: self.saved.append(
                (anchor['id'], centroid, exclusions, inclusions)) or True,
        )

    def _anchor(self, anchor_id=1, name='Radio', items=None, points=None, exclusions=None):
        recipe = {
            'items': items or [
                {'op': 'ADD', 'type': 'song', 'id': 'fp_x', 'label': 'x'},
                {'op': 'ADD', 'type': 'playlist', 'id': 'pl-in', 'label': 'More of this'},
                {'op': 'SUBTRACT', 'type': 'playlist', 'id': 'pl-out', 'label': 'Less of this'},
            ],
            'subtract_distance': 0.3, 'server_id': 'srv-a',
        }
        self.anchors[anchor_id] = {
            'id': anchor_id, 'name': name, 'centroid': _vector(0), 'created_at': 'then',
            'exclusions': [self.OLD_OUT, self.PLAIN_OUT] if exclusions is None else exclusions,
            'inclusions': {'dimension': DIM, 'points': points or [self.SONG, self.OLD, self.LAST], 'recipe': recipe},
        }

    def _run(self):
        from tasks.radio_manager import run_radio_playlists

        return run_radio_playlists()

    def test_only_the_points_of_the_playlists_change(self):
        self._anchor()
        summary = self._run()
        (_, centroid, exclusions, inclusions), = self.saved
        fresh = {'weight': 0.5, 'seed': False, 'group': 1, 'signature': None, 'playlist': 'pl-in'}
        assert inclusions['points'] == [
            self.SONG, {'vector': _vector(5), **fresh}, {'vector': _vector(6), **fresh}, self.LAST,
        ]
        assert exclusions == [
            {'vector': _vector(7), 'distance': 0.3, 'playlist': 'pl-out'}, self.PLAIN_OUT,
        ]
        assert centroid == pytest.approx(_vector((1 + 5.5 + 9) / 3))
        assert inclusions['recipe']['server_id'] == 'srv-a'
        assert set(self.bound[:2]) == {'srv-a'}, 'read on the server the anchor was saved on'
        assert 'playlists_kept' not in summary
        assert summary['playlists_created'] == 1

    def test_nothing_is_written_when_the_playlist_did_not_change(self):
        fresh = {'weight': 1.0, 'seed': False, 'group': 1, 'signature': None, 'playlist': 'pl-in'}
        self.read.side_effect = lambda playlist_id: _points(2) if playlist_id == 'pl-in' else _points(3)
        self._anchor(points=[self.SONG, {'vector': _vector(2), **fresh}])
        self._run()
        assert self.saved == []

    def test_a_playlist_that_was_empty_at_first_joins_later(self):
        self._anchor(points=[self.SONG], exclusions=[])
        self._run()
        (_, _centroid, exclusions, inclusions), = self.saved
        assert [p['group'] for p in inclusions['points']] == [0, 1, 1]
        assert [e['playlist'] for e in exclusions] == ['pl-out']

    @pytest.mark.parametrize('failure', ['empty', 'raises', 'missing', 'listing raises'])
    def test_a_playlist_that_cannot_be_read_keeps_the_last_known_songs(self, failure):
        self._anchor()
        if failure == 'empty':
            self.read.side_effect = lambda playlist_id: []
        elif failure == 'raises':
            self.read.side_effect = RuntimeError('down')
        elif failure == 'missing':
            self.listing.return_value = []
        else:
            self.listing.side_effect = RuntimeError('down')
        summary = self._run()
        assert self.saved == []
        assert summary['playlists_created'] == 1 and summary['failed'] == []
        assert summary['playlists_kept'] == ['More of this (Radio)', 'Less of this (Radio)']
        assert 'last known songs' in summary['message']
        assert self.listing.call_count == 1, 'a dead server is asked once, not once per playlist'

    def test_one_failed_playlist_does_not_hold_back_the_other(self):
        self._anchor()
        self.read.side_effect = lambda playlist_id: _points(5) if playlist_id == 'pl-in' else []
        summary = self._run()
        (_, _centroid, exclusions, _inclusions), = self.saved
        assert exclusions == [self.OLD_OUT, self.PLAIN_OUT]
        assert summary['playlists_kept'] == ['Less of this (Radio)']

    def test_a_shared_playlist_is_read_once(self):
        self._anchor(1, 'Radio one')
        self._anchor(2, 'Radio two')
        self._run()
        assert self.listing.call_count == 1
        assert sorted(c.args[0] for c in self.read.call_args_list) == ['pl-in', 'pl-out']
        assert [saved[0] for saved in self.saved] == [1, 2]

    def test_a_recreated_playlist_is_found_by_name_and_remembered(self):
        self._anchor()
        self.listing.return_value = [{'Id': 'pl-new', 'Name': 'More of this'}, {'Id': 'pl-out', 'Name': 'Less of this'}]
        self.read.side_effect = lambda playlist_id: _points(5)
        self._run()
        (_, _centroid, _exclusions, inclusions), = self.saved
        assert [p.get('playlist') for p in inclusions['points']] == [None, 'pl-new', None]
        assert inclusions['recipe']['items'][1]['id'] == 'pl-new'

    def test_a_radio_never_reads_the_playlist_it_writes(self):
        self._anchor(name='More of this')
        summary = self._run()
        assert [c.args[0] for c in self.read.call_args_list] == ['pl-out']
        assert summary['playlists_kept'] == ['More of this (More of this)']

    def test_a_radio_without_playlists_asks_the_music_server_nothing(self):
        self._anchor(1, items=[{'op': 'ADD', 'type': 'song', 'id': 'fp_x', 'label': 'x'}])
        self._anchor(2, 'Old')
        self.anchors[2]['inclusions'] = None
        summary = self._run()
        self.listing.assert_not_called()
        self.read.assert_not_called()
        assert self.saved == []
        assert set(summary) == {'message', 'radios_enabled', 'servers_enabled', 'playlists_created', 'failed'}


class TestDeletePlaylistsBySuffix:
    @patch('tasks.mediaserver.config')
    @patch('tasks.mediaserver.jellyfin.get_all_playlists')
    @patch('tasks.mediaserver.jellyfin.delete_playlist')
    def test_only_deletes_radio_suffix_playlists(self, mock_delete, mock_get, mock_config):
        from tasks.mediaserver import delete_playlists_by_suffix

        mock_config.MEDIASERVER_TYPE = 'jellyfin'
        mock_get.return_value = [
            {'Id': '1', 'Name': 'Chill_radio'},
            {'Id': '2', 'Name': 'Rock_automatic'},
            {'Id': '3', 'Name': 'My Favorites'},
            {'Id': '4', 'Name': 'Jazz_radio'},
        ]
        mock_delete.return_value = True

        delete_playlists_by_suffix('_radio')

        assert mock_delete.call_count == 2
        deleted_ids = [c[0][0] for c in mock_delete.call_args_list]
        assert deleted_ids == ['1', '4']

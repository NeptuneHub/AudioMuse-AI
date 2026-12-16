# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Multi-server registry, context, translation and matcher-tier behaviour.

Covers the concurrent-server support added on top of the historical
single-server design, asserting that an unset context reproduces the default
behaviour and that a bound server overrides credentials and library filters.

Main Features:
* Active-server context accessors, nesting, reset isolation, and the
  bound-server-base credential merge.
* Credential masking/merge, config-derived creds, and registry row normalization.
* Matcher tiers and safe canonical/provider id translation.
* Server-scope resolution (``servers_for_scope`` / ``has_secondary_servers``).
* BoundServer runs dispatcher calls inside the selected server's context.
* Sweep alignment: keyset pagination, per-server failure isolation, pruning
  and catalogue-cache bounds.
* Registry mutators roll back and re-raise on write failures; canonicalization
  restores session settings on caller-provided connections.
* Stored clustering playlists group per server for the UI (default first,
  deleted/NULL server rows kept, registry failure fails open).
"""

import gc
import inspect
import json
import logging
import sys
import types
import weakref
from contextlib import nullcontext

import pytest
import taskqueue
from flask import Flask
from unittest.mock import MagicMock


class TestServerContext:
    def test_unset_context_returns_defaults(self):
        from tasks.mediaserver import context

        assert context.active_type('jellyfin') == 'jellyfin'
        assert context.active_creds() is None
        assert context.active_creds({'url': 'x'}) == {'url': 'x'}
        assert context.active_libraries('libs') == 'libs'
        assert context.active_server_id() is None

    def test_use_server_overrides_then_restores(self):
        from tasks.mediaserver import context

        server = {
            'server_id': 's1',
            'server_type': 'plex',
            'creds': {'url': 'u', 'token': 't'},
            'music_libraries': 'onlythis',
        }
        with context.use_server(server):
            assert context.active_type('jellyfin') == 'plex'
            assert context.active_creds() == {'url': 'u', 'token': 't'}
            assert context.active_libraries('libs') == 'onlythis'
            assert context.active_server_id() == 's1'
        assert context.active_type('jellyfin') == 'jellyfin'
        assert context.active_creds() is None
        assert context.active_server_id() is None

    def test_nested_use_server_restores_inner(self):
        from tasks.mediaserver import context

        outer = {'server_id': 'a', 'server_type': 'navidrome', 'creds': {'url': 'a'}, 'music_libraries': ''}
        inner = {'server_id': 'b', 'server_type': 'plex', 'creds': {'url': 'b'}, 'music_libraries': ''}
        with context.use_server(outer):
            with context.use_server(inner):
                assert context.active_server_id() == 'b'
            assert context.active_server_id() == 'a'
        assert context.active_server_id() is None

    def test_use_server_none_falls_back_to_config(self):
        from tasks.mediaserver import context

        with context.use_server(None):
            assert context.active_type('jellyfin') == 'jellyfin'
            assert context.active_creds() is None

    def test_bound_server_creds_win_over_empty_caller_fields(self):
        from tasks.mediaserver import context

        server = {
            'server_id': 's1',
            'server_type': 'plex',
            'creds': {'url': 'http://secondary', 'token': 'stok'},
            'music_libraries': '',
        }
        with context.use_server(server):
            merged = context.active_creds({'url': '', 'token': 'caller-token'})
            assert merged == {'url': 'http://secondary', 'token': 'caller-token'}
            assert context.active_creds() == {'url': 'http://secondary', 'token': 'stok'}

    def test_active_creds_merge_matrix(self):
        from tasks.mediaserver import context

        server = {
            'server_id': 's1',
            'server_type': 'jellyfin',
            'creds': {'url': 'u', 'token': 't', 'user_id': 'id'},
            'music_libraries': '',
        }
        with context.use_server(server):
            assert context.active_creds({'token': 'T2'}) == {
                'url': 'u', 'token': 'T2', 'user_id': 'id'
            }
            assert context.active_creds({'url': '', 'token': '', 'user_id': ''}) == {
                'url': 'u', 'token': 't', 'user_id': 'id'
            }
            assert context.active_creds(None) == {'url': 'u', 'token': 't', 'user_id': 'id'}
        assert context.active_creds({'token': 'T2'}) == {'token': 'T2'}
        assert context.active_creds(None) is None


class TestCredHelpers:
    def test_mask_hides_secret_fields(self):
        import app_server_context as asc

        masked = asc.mask_creds({
            'url': 'http://x',
            'user': 'me',
            'token': 'secret',
            'password': 'pw',
            'api_key': 'oss-key',
        })
        assert masked['url'] == 'http://x'
        assert masked['user'] == 'me'
        assert masked['token'] == asc.CRED_MASK
        assert masked['password'] == asc.CRED_MASK
        assert masked['api_key'] == asc.CRED_MASK

    def test_mask_leaves_empty_secret_empty(self):
        import app_server_context as asc

        masked = asc.mask_creds({'url': 'http://x', 'token': ''})
        assert masked['token'] == ''

    def test_merge_preserves_masked_secret(self):
        import app_server_context as asc

        existing = {'url': 'http://old', 'token': 'realsecret'}
        incoming = {'url': 'http://new', 'token': asc.CRED_MASK}
        merged = asc.merge_creds(existing, incoming)
        assert merged['url'] == 'http://new'
        assert merged['token'] == 'realsecret'

    def test_merge_accepts_new_secret(self):
        import app_server_context as asc

        merged = asc.merge_creds({'token': 'old'}, {'token': 'brandnew'})
        assert merged['token'] == 'brandnew'

    def test_merge_clears_api_key_when_empty_string_sent(self):
        import app_server_context as asc

        merged = asc.merge_creds(
            {'url': 'http://x', 'api_key': 'old-key', 'user': 'u', 'password': 'p'},
            {'api_key': '', 'user': 'u', 'password': 'p'},
        )
        assert merged['api_key'] == ''
        assert merged['user'] == 'u'


class TestRequestServerResolution:
    def test_reads_server_from_json_body_when_helper_gets_no_data(self, monkeypatch):
        from flask import Flask
        import app_server_context as context
        from tasks.mediaserver import registry

        monkeypatch.setattr(
            registry,
            'get_server',
            lambda server_id, conn=None: {'server_id': server_id} if server_id == 'secondary' else None,
        )
        monkeypatch.setattr(registry, 'get_server_by_name', lambda name, conn=None: None)
        app = Flask(__name__)
        with app.test_request_context(
            '/search', method='POST', json={'server': 'secondary'}
        ):
            assert context.resolve_request_server_id() == 'secondary'


class TestRegistryPureHelpers:
    def test_creds_from_config_per_type(self, monkeypatch):
        import config
        from tasks.mediaserver import registry

        monkeypatch.setattr(config, 'NAVIDROME_URL', 'http://nd', raising=False)
        monkeypatch.setattr(config, 'NAVIDROME_USER', 'user1', raising=False)
        monkeypatch.setattr(config, 'NAVIDROME_PASSWORD', 'pw1', raising=False)
        monkeypatch.setattr(config, 'NAVIDROME_API_KEY', '', raising=False)
        assert registry.creds_from_config('navidrome') == {
            'url': 'http://nd',
            'user': 'user1',
            'password': 'pw1',
            'api_key': '',
        }

        monkeypatch.setattr(config, 'PLEX_URL', 'http://plex', raising=False)
        monkeypatch.setattr(config, 'PLEX_TOKEN', 'ptok', raising=False)
        assert registry.creds_from_config('plex') == {'url': 'http://plex', 'token': 'ptok'}

    def test_a_default_row_holding_a_credential_the_config_cannot_carry_is_bound(self, monkeypatch):
        import config
        from tasks.mediaserver import registry

        monkeypatch.setattr(config, 'MEDIASERVER_TYPE', 'lyrion', raising=False)
        monkeypatch.setattr(config, 'MUSIC_LIBRARIES', '', raising=False)
        monkeypatch.setattr(config, 'LYRION_URL', 'http://lms:9000', raising=False)
        plain = {'server_type': 'lyrion', 'music_libraries': '', 'creds': {'url': 'http://lms:9000'}}
        assert registry._config_projection_lost(plain) is False
        protected = {'server_type': 'lyrion', 'music_libraries': '',
                     'creds': {'url': 'http://lms:9000', 'user': 'admin', 'password': 'secret'}}
        assert registry._config_projection_lost(protected) is True
        blank_extra = {'server_type': 'lyrion', 'music_libraries': '',
                       'creds': {'url': 'http://lms:9000', 'user': '', 'password': ''}}
        assert registry._config_projection_lost(blank_extra) is False

    def test_normalize_row(self):
        from tasks.mediaserver import registry

        row = {
            'server_id': 's1', 'name': 'Home', 'server_type': 'jellyfin',
            'creds': {'url': 'u', 'token': 't'}, 'music_libraries': None,
            'is_default': True,
        }
        norm = registry.normalize_row(row)
        assert norm['music_libraries'] == ''
        assert norm['is_default'] is True
        assert norm['creds'] == {'url': 'u', 'token': 't'}

    def test_translate_ids_identity_for_default(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: {'server_id': 'def'})
        conn = MagicMock()
        assert registry.translate_ids(['A', 'B'], None, conn=conn) == {'A': 'A', 'B': 'B'}
        assert registry.translate_ids(['A', 'B'], 'def', conn=conn) == {'A': 'A', 'B': 'B'}

    def test_translate_ids_secondary_uses_map(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: {'server_id': 'def'})
        cursor = MagicMock()
        cursor.fetchall.return_value = [('A', 'provA')]
        conn = MagicMock()
        conn.cursor.return_value = cursor
        result = registry.translate_ids(['A', 'B'], 'sec', conn=conn)
        assert result == {'A': 'provA'}


class TestDefaultServerContextSelfHeal:
    DEFAULT_ROW = {
        'server_id': 'def', 'name': 'Home', 'server_type': 'jellyfin',
        'creds': {'url': 'http://jf:8096', 'user_id': 'uid', 'token': 'tok'},
        'music_libraries': '', 'is_default': True,
    }

    @staticmethod
    def _patch_registry(monkeypatch, row):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: dict(row))
        registry.invalidate_server_cache()

    @staticmethod
    def _patch_config(monkeypatch, server_type='jellyfin', url='http://jf:8096',
                      user_id='uid', token='tok', libraries=''):
        import config

        monkeypatch.setattr(config, 'MEDIASERVER_TYPE', server_type, raising=False)
        monkeypatch.setattr(config, 'MUSIC_LIBRARIES', libraries, raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_URL', url, raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_USER_ID', user_id, raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_TOKEN', token, raising=False)

    def test_projection_matching_the_default_row_keeps_it_on_the_config_path(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch)

        assert registry.context_for('def', conn=MagicMock()) is None
        assert registry.context_for(None, conn=MagicMock()) is None

    def test_config_without_the_default_credentials_binds_the_registry_row(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch, url='', user_id='', token='')

        ctx = registry.context_for('def', conn=MagicMock())
        assert ctx['creds']['url'] == 'http://jf:8096'
        assert ctx['server_id'] == 'def'

    def test_config_naming_another_provider_binds_the_registry_row(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch, server_type='navidrome')

        assert registry.context_for('def', conn=MagicMock())['server_type'] == 'jellyfin'

    def test_stale_url_left_by_a_wizard_change_binds_the_registry_row(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch, url='http://old-jf:8096')

        assert registry.context_for('def', conn=MagicMock())['creds']['url'] == 'http://jf:8096'

    def test_stale_token_left_by_a_wizard_change_binds_the_registry_row(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch, token='revoked')

        assert registry.context_for('def', conn=MagicMock())['creds']['token'] == 'tok'

    def test_library_filter_disagreeing_with_the_default_row_binds_the_registry_row(self, monkeypatch):
        from tasks.mediaserver import registry

        row = dict(self.DEFAULT_ROW, music_libraries='Music')
        self._patch_registry(monkeypatch, row)
        self._patch_config(monkeypatch, libraries='')

        assert registry.context_for('def', conn=MagicMock())['music_libraries'] == 'Music'

    def test_worker_that_never_hydrated_config_still_builds_a_real_provider_url(self, monkeypatch):
        from tasks.mediaserver import context, jellyfin, registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch, url='', user_id='', token='')

        with context.use_server(registry.context_for('def', conn=MagicMock())):
            assert jellyfin._jellyfin_base_url() == 'http://jf:8096'
            assert context.active_type('none') == 'jellyfin'

    def test_default_row_without_credentials_is_never_bound_over_a_usable_config(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, dict(self.DEFAULT_ROW, creds={}))
        self._patch_config(monkeypatch)

        assert registry.context_for('def', conn=MagicMock()) is None

    def test_no_default_server_configured_still_means_the_config_path(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: None)

        assert registry.context_for(None, conn=MagicMock()) is None

    def test_warning_latch_is_rearmed_when_the_server_cache_is_invalidated(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch, url='', user_id='', token='')

        registry.context_for('def', conn=MagicMock())
        assert registry._warned_once['projection'] is True
        registry.invalidate_server_cache()
        assert registry._warned_once['projection'] is False

    def test_analysis_binds_the_default_row_even_when_the_job_carries_no_server_id(self, monkeypatch):
        from tasks.analysis import helper
        from tasks.mediaserver import registry

        self._patch_registry(monkeypatch, self.DEFAULT_ROW)
        self._patch_config(monkeypatch, url='', user_id='', token='')
        monkeypatch.setattr(registry, 'get_db', lambda: MagicMock(), raising=False)

        assert helper._bind_server_context(None)['creds']['url'] == 'http://jf:8096'


class TestServerScopes:
    @staticmethod
    def _server(server_id, default=False):
        return {
            'server_id': server_id, 'name': server_id, 'server_type': 'jellyfin',
            'creds': {}, 'music_libraries': '', 'is_default': default,
        }

    def test_empty_registry_means_legacy_default(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'list_servers', lambda conn=None: [])
        assert registry.servers_for_scope('all') == [None]
        assert registry.servers_for_scope('default') == [None]

    def test_registry_failure_means_legacy_default(self, monkeypatch):
        from tasks.mediaserver import registry

        def boom(conn=None):
            raise RuntimeError('registry down')

        monkeypatch.setattr(registry, 'list_servers', boom)
        assert registry.servers_for_scope('all') == [None]

    def test_a_lost_connection_fails_the_batch_instead_of_shrinking_it_to_default(self, monkeypatch):
        import psycopg2

        from tasks.mediaserver import registry

        def dropped(conn=None):
            raise psycopg2.OperationalError('connection lost')

        monkeypatch.setattr(registry, 'list_servers', dropped)
        with pytest.raises(psycopg2.OperationalError):
            registry.servers_for_scope('all')

    def test_default_scope_returns_only_default(self, monkeypatch):
        from tasks.mediaserver import registry

        default = self._server('a', default=True)
        secondary = self._server('b')
        monkeypatch.setattr(registry, 'list_servers', lambda conn=None: [default, secondary])
        assert registry.servers_for_scope('default') == [default]
        assert registry.servers_for_scope('all') == [default, secondary]

    def test_specific_scope_matches_id_or_name(self, monkeypatch):
        from tasks.mediaserver import registry

        default = self._server('a', default=True)
        secondary = self._server('b')
        monkeypatch.setattr(registry, 'list_servers', lambda conn=None: [default, secondary])
        assert registry.servers_for_scope('b') == [secondary]
        assert registry.servers_for_scope('B') == [secondary]
        assert registry.servers_for_scope('nope') == []

    def test_has_secondary_servers_queries_registry(self):
        from tasks.mediaserver import registry

        cursor = MagicMock()
        conn = MagicMock()
        conn.cursor.return_value = cursor
        cursor.fetchone.return_value = (True,)
        assert registry.has_secondary_servers(conn=conn) is True
        cursor.fetchone.return_value = (False,)
        assert registry.has_secondary_servers(conn=conn) is False

    def test_has_secondary_servers_cached_until_invalidated(self, monkeypatch):
        from tasks.mediaserver import registry

        registry.invalidate_server_cache()
        cursor = MagicMock()
        cursor.fetchone.return_value = (True,)
        conn = MagicMock()
        conn.cursor.return_value = cursor
        monkeypatch.setattr(registry, 'get_db', lambda: conn)
        try:
            assert registry.has_secondary_servers() is True
            assert registry.has_secondary_servers() is True
            assert cursor.execute.call_count == 1
            registry.invalidate_server_cache()
            assert registry.has_secondary_servers() is True
            assert cursor.execute.call_count == 2
        finally:
            registry.invalidate_server_cache()


class TestRegistryMutatorRollback:
    def test_add_server_rolls_back_and_reraises_on_insert_failure(self):
        from tasks.mediaserver import registry

        db = MagicMock()
        cur = db.cursor.return_value
        cur.fetchone.return_value = (True,)

        def explode(sql, params=None):
            if sql.startswith('INSERT INTO music_servers'):
                raise RuntimeError('insert failed')

        cur.execute.side_effect = explode
        with pytest.raises(RuntimeError, match='insert failed'):
            registry.add_server('Home', 'jellyfin', {'url': 'u'}, conn=db)
        db.rollback.assert_called_once()
        db.commit.assert_not_called()

    def test_set_default_rolls_back_and_reraises_on_update_failure(self):
        from tasks.mediaserver import registry

        db = MagicMock()
        cur = db.cursor.return_value

        def explode(sql, params=None):
            if 'SET is_default = TRUE' in sql:
                raise RuntimeError('update failed')

        cur.execute.side_effect = explode
        with pytest.raises(RuntimeError, match='update failed'):
            registry.set_default('sid', conn=db)
        db.rollback.assert_called_once()
        db.commit.assert_not_called()


class TestMatcherTiers:
    def test_path_is_top_tier(self):
        from tasks.provider_migration_matcher import match_tracks

        old = [{
            'item_id': 'A', 'title': 't', 'author': 'a', 'album': 'al',
            'file_path': '/music/same.flac',
        }]
        new = [
            {'id': 'by_path', 'title': 'zzz', 'artist': 'q', 'album': 'w', 'path': '/music/same.flac'},
            {'id': 'by_meta', 'title': 't', 'artist': 'a', 'album': 'al', 'path': '/other.flac'},
        ]
        result = match_tracks(old, new)
        assert result['matches']['A'] == 'by_path'
        assert result['match_tiers']['A'] == 'path'

    def test_metadata_fallback_when_paths_differ(self):
        from tasks.provider_migration_matcher import match_tracks

        old = [{
            'item_id': 'A', 'title': 't', 'author': 'a', 'album': 'al',
            'file_path': '/jellyfin/x.flac',
        }]
        new = [{'id': 'n1', 'title': 't', 'artist': 'a', 'album': 'al', 'path': '/navidrome/y.flac'}]
        result = match_tracks(old, new)
        assert result['matches'] == {'A': 'n1'}
        assert result['match_tiers']['A'] == 'exact_meta'

    def test_an_11th_server_matches_on_a_path_the_default_server_never_had(self):
        from tasks.provider_migration_matcher import match_tracks

        old = [{
            'item_id': 'A', 'title': 't', 'author': 'a', 'album': 'al',
            'file_path': None,
            'file_paths': ['/srv5/music/song.flac', '/srv7/media/song.flac'],
        }]
        new = [
            {'id': 'right', 'title': 'zzz', 'artist': 'q', 'album': 'w',
             'path': '/srv7/media/song.flac'},
            {'id': 'wrong', 'title': 't', 'artist': 'a', 'album': 'al',
             'path': '/elsewhere/other.flac'},
        ]
        result = match_tracks(old, new)
        assert result['matches']['A'] == 'right'
        assert result['match_tiers']['A'] == 'path'

    def test_tail_tier_uses_every_server_path_when_mount_prefixes_differ(self):
        from tasks.provider_migration_matcher import match_tracks

        old = [{
            'item_id': 'A', 'title': 't', 'author': 'a', 'album': 'al',
            'file_paths': ['/srv5/Artist/Album/01 - Song.flac'],
        }]
        new = [{'id': 'n1', 'title': 'zzz', 'artist': 'q', 'album': 'w',
                'path': '/mnt/plex/Artist/Album/01 - Song.flac'}]
        result = match_tracks(old, new)
        assert result['matches'] == {'A': 'n1'}
        assert result['match_tiers']['A'] == 'tail'


class TestBoundServer:
    def test_for_server_runs_call_in_context(self, monkeypatch):
        from tasks import mediaserver
        from tasks.mediaserver import registry, context

        fake_ctx = {
            'server_id': 's2', 'server_type': 'plex',
            'creds': {'url': 'u', 'token': 't'}, 'music_libraries': 'lib',
        }
        monkeypatch.setattr(registry, 'context_for', lambda sid, conn=None: fake_ctx)

        captured = {}

        def fake_get_all_songs(user_creds=None, provider_type=None, apply_filter=True):
            captured['type'] = context.active_type('none')
            captured['creds'] = context.active_creds()
            return []

        monkeypatch.setattr(mediaserver, 'get_all_songs', fake_get_all_songs)
        mediaserver.for_server('s2').get_all_songs()
        assert captured['type'] == 'plex'
        assert captured['creds'] == {'url': 'u', 'token': 't'}
        assert context.active_type('none') == 'none'

    def test_default_server_uses_config_path(self, monkeypatch):
        from tasks import mediaserver
        from tasks.mediaserver import registry, context

        monkeypatch.setattr(registry, 'context_for', lambda sid, conn=None: None)
        captured = {}

        def fake_get_all_songs(user_creds=None, provider_type=None, apply_filter=True):
            captured['type'] = context.active_type('fallback')
            captured['creds'] = context.active_creds()
            return []

        monkeypatch.setattr(mediaserver, 'get_all_songs', fake_get_all_songs)
        mediaserver.for_server(None).get_all_songs()
        assert captured['type'] == 'fallback'
        assert captured['creds'] is None


class TestFingerprintAsId:
    def test_default_translates_via_map_with_identity_fallback(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: {'server_id': 'def'})
        cursor = MagicMock()
        cursor.fetchall.return_value = [('fp_1', 'prov1')]
        conn = MagicMock()
        conn.cursor.return_value = cursor
        result = registry.translate_ids(['fp_1', 'raw2'], None, conn=conn)
        assert result == {'fp_1': 'prov1', 'raw2': 'raw2'}

    def test_default_identity_when_no_default_server(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: None)
        conn = MagicMock()
        assert registry.translate_ids(['a', 'b'], None, conn=conn) == {'a': 'a', 'b': 'b'}

    def test_default_dropped_canonical_ids_log_info(self, monkeypatch, caplog):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: {'server_id': 'def'})
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        conn = MagicMock()
        conn.cursor.return_value = cursor
        with caplog.at_level(logging.INFO):
            result = registry.translate_ids(['fp_deadbeef', 'legacy'], None, conn=conn)
        assert result == {'legacy': 'legacy'}
        assert 'no mapping on the default server' in caplog.text


class TestReverseTranslation:
    def test_default_maps_known_and_falls_back_to_identity(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: {'server_id': 'def'})
        cursor = MagicMock()
        cursor.fetchall.return_value = [('jelly1', 'fp_1')]
        conn = MagicMock()
        conn.cursor.return_value = cursor
        result = registry.reverse_translate_ids(['jelly1', 'legacy2'], None, conn=conn)
        assert result == {'jelly1': 'fp_1', 'legacy2': 'legacy2'}

    def test_secondary_drops_unknown(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: {'server_id': 'def'})
        cursor = MagicMock()
        cursor.fetchall.return_value = [('nav1', 'fp_1')]
        conn = MagicMock()
        conn.cursor.return_value = cursor
        result = registry.reverse_translate_ids(['nav1', 'ghost'], 'sec', conn=conn)
        assert result == {'nav1': 'fp_1'}


class TestCanonicalInputIds:
    def test_provider_ids_resolve_and_canonical_pass_through(self, monkeypatch):
        from tasks.mediaserver import registry

        monkeypatch.setattr(
            registry,
            'reverse_translate_ids',
            lambda ids, server_id=None, conn=None: {'nav1': 'fp_a'},
        )
        result = registry.canonical_input_ids(['nav1', 'fp_b', 'ghost'], 'sec')
        assert result == {'nav1': 'fp_a', 'fp_b': 'fp_b', 'ghost': 'ghost'}

    def test_registry_failure_falls_back_to_identity(self, monkeypatch):
        from tasks.mediaserver import registry

        def boom(ids, server_id=None, conn=None):
            raise RuntimeError('registry down')

        monkeypatch.setattr(registry, 'reverse_translate_ids', boom)
        result = registry.canonical_input_ids(['x', 'y'])
        assert result == {'x': 'x', 'y': 'y'}

    def test_empty_input_returns_empty_mapping(self):
        from tasks.mediaserver import registry

        assert registry.canonical_input_ids([]) == {}
        assert registry.canonical_input_ids([None, '']) == {}


class TestSonicFingerprintProviderRecency:
    @staticmethod
    def _patch_fingerprint_sources(monkeypatch, top_songs, canonical_by_provider, tracks):
        import database
        from tasks import sonic_fingerprint_manager as sfm
        from tasks.mediaserver import registry

        monkeypatch.setattr(
            sfm, 'get_top_played_songs',
            lambda limit=None, user_creds=None: list(top_songs),
        )
        monkeypatch.setattr(
            registry, 'canonical_input_ids',
            lambda ids, server_id=None, conn=None: dict(canonical_by_provider),
        )
        monkeypatch.setattr(database, 'get_tracks_by_ids', lambda ids: list(tracks))
        asked = []

        def fake_last_played(item_id, user_creds=None):
            asked.append(item_id)
            return None

        monkeypatch.setattr(sfm, 'get_last_played_time', fake_last_played)
        return sfm, asked

    def test_last_played_is_asked_with_the_provider_id_never_the_canonical_id(self, monkeypatch):
        import numpy as np

        sfm, asked = self._patch_fingerprint_sources(
            monkeypatch,
            [{'Id': 'jelly1'}],
            {'jelly1': 'fp_a'},
            [{'item_id': 'fp_a', 'embedding_vector': np.array([1.0, 0.0])}],
        )

        results = sfm.generate_sonic_fingerprint(num_neighbors=1)

        assert asked == ['jelly1']
        assert results == [{'item_id': 'fp_a', 'distance': 0.0}]

    def test_unmapped_provider_id_stays_its_own_seed_and_recency_key(self, monkeypatch):
        import numpy as np

        sfm, asked = self._patch_fingerprint_sources(
            monkeypatch,
            [{'Id': 'legacy9'}],
            {},
            [{'item_id': 'legacy9', 'embedding_vector': np.array([0.0, 1.0])}],
        )

        results = sfm.generate_sonic_fingerprint(num_neighbors=1)

        assert asked == ['legacy9']
        assert results == [{'item_id': 'legacy9', 'distance': 0.0}]


class TestAnalysisCanonicalResolution:
    def test_attaches_known_canonical_ids_and_keeps_unknown_temporary(self, monkeypatch):
        import tasks.analysis.helper as helper
        from tasks.mediaserver import registry

        monkeypatch.setattr(
            registry,
            'reverse_translate_ids',
            lambda ids, server_id, conn=None: {'provider-known': 'fp_known'},
        )
        tracks = [{'Id': 'provider-known'}, {'Id': 'provider-new'}]

        helper.attach_catalog_item_ids(tracks, server_id='server-b')

        assert [helper.catalog_item_id(track) for track in tracks] == [
            'fp_known', 'provider-new'
        ]


class TestServerWorkMap:

    def _cursor(self, pages_by_sql):
        executed = []
        cur = MagicMock()
        state = {'sql': None}

        def execute(sql, params=None):
            executed.append((sql, params))
            state['sql'] = sql

        def fetchall():
            key = 'legacy' if 'FROM score s\n' in state['sql'] or (
                'NOT LIKE' in state['sql']
            ) else 'mapped'
            pages = pages_by_sql.get(key, [])
            return pages.pop(0) if pages else []

        cur.execute.side_effect = execute
        cur.fetchall.side_effect = fetchall
        cur.__iter__.side_effect = lambda: iter(fetchall())
        return cur, executed

    @staticmethod
    def _scan_sql(executed):
        return [sql for sql, _params in executed if sql.startswith('SELECT')]

    def _patch_db(self, monkeypatch, cur):
        import tasks.analysis.helper as helper

        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cur
        db_cm = MagicMock()
        db_cm.__enter__.return_value = conn
        db_cm.__exit__.return_value = False
        monkeypatch.setattr(helper, 'get_db', lambda: db_cm)
        return conn

    def test_mask_bits_reflect_what_each_track_already_has(self, monkeypatch):
        import tasks.analysis.helper as helper

        cur, _ = self._cursor({'mapped': [[
            ('p-done', True, True, True, True),
            ('p-no-embedding', False, True, True, True),
            ('p-no-clap', True, False, True, True),
            ('p-no-lyrics', True, True, False, True),
            ('p-no-base', True, True, True, False),
        ]]})
        self._patch_db(monkeypatch, cur)

        monkeypatch.setattr(helper, '_is_default_server', lambda sid: False)
        work_map = helper.load_server_work_map('srv', True, True)
        done = helper.work_done_bits(True, True)

        assert work_map['p-done'] & done == done
        assert not work_map['p-no-embedding'] & helper.WORK_MUSICNN
        assert not work_map['p-no-clap'] & helper.WORK_CLAP
        assert not work_map['p-no-lyrics'] & helper.WORK_LYRICS
        assert not work_map['p-no-base'] & helper.WORK_BASE
        assert work_map['p-no-clap'] & done != done
        assert work_map['p-no-base'] & done != done

    def test_disabled_features_are_not_required(self, monkeypatch):
        import tasks.analysis.helper as helper

        cur, executed = self._cursor({'mapped': [[('p1', True, True, True, True)]]})
        self._patch_db(monkeypatch, cur)

        monkeypatch.setattr(helper, '_is_default_server', lambda sid: False)
        work_map = helper.load_server_work_map('srv', False, False)
        done = helper.work_done_bits(False, False)

        assert done == (helper.WORK_MUSICNN | helper.WORK_BASE)
        assert work_map['p1'] & done == done
        sql = self._scan_sql(executed)[0]
        assert 'clap_embedding' not in sql
        assert 'lyrics_embedding' not in sql

    def test_the_neural_column_follows_base_so_each_bit_lands_on_its_own_stage(self, monkeypatch):
        import tasks.analysis.helper as helper

        cur, executed = self._cursor({'mapped': [[
            ('p-no-neural', True, True, True, True, False),
            ('p-no-base', True, True, True, False, True),
        ]]})
        self._patch_db(monkeypatch, cur)

        monkeypatch.setattr(helper, '_is_default_server', lambda sid: False)
        work_map = helper.load_server_work_map('srv', True, True, neural_available=True)

        assert work_map['p-no-neural'] & helper.WORK_BASE
        assert not work_map['p-no-neural'] & helper.WORK_NEURAL
        assert not work_map['p-no-base'] & helper.WORK_BASE
        assert work_map['p-no-base'] & helper.WORK_NEURAL
        sql = self._scan_sql(executed)[0]
        assert sql.index('s.scale IS NOT NULL') < sql.index('e.neural_fingerprint IS NOT NULL')
        helper.load_server_work_map('srv', True, True)
        assert 'neural_fingerprint' not in self._scan_sql(executed)[-1]

    def test_album_work_masks_is_a_bounded_per_album_query(self, monkeypatch):
        import tasks.analysis.helper as helper

        cur, executed = self._cursor({'mapped': [[
            ('p-done', True, True, True, True),
            ('p-no-clap', True, False, True, True),
        ]]})
        self._patch_db(monkeypatch, cur)

        monkeypatch.setattr(helper, '_is_default_server', lambda sid: False)
        masks = helper.album_work_masks(['p-done', 'p-no-clap'], 'srv', True, True)
        done = helper.work_done_bits(True, True)

        assert masks['p-done'] & done == done
        assert masks['p-no-clap'] & done != done
        sql = executed[0][0]
        assert '= ANY(%s)' in sql
        assert 'LIMIT' not in sql

    def test_album_work_masks_default_server_includes_legacy(self, monkeypatch):
        import tasks.analysis.helper as helper

        cur, _ = self._cursor({
            'mapped': [[('p1', True, True, True, True)]],
            'legacy': [[('legacy-id', True, True, True, True)]],
        })
        self._patch_db(monkeypatch, cur)
        monkeypatch.setattr(helper, '_is_default_server', lambda sid: True)
        masks = helper.album_work_masks(['p1', 'legacy-id'], 'srv-def', True, True)
        assert 'p1' in masks and 'legacy-id' in masks

    def test_default_server_also_sees_legacy_rows_but_a_secondary_does_not(
        self, monkeypatch
    ):
        import tasks.analysis.helper as helper

        cur, _ = self._cursor({
            'mapped': [[('p1', True, True, True, True)]],
            'legacy': [[('legacy-id', True, True, True, True)]],
        })
        self._patch_db(monkeypatch, cur)
        monkeypatch.setattr(helper, '_is_default_server', lambda sid: sid == 'srv-def')
        default_map = helper.load_server_work_map('srv-def', True, True)

        cur2, _ = self._cursor({
            'mapped': [[('p1', True, True, True, True)]],
            'legacy': [[('legacy-id', True, True, True, True)]],
        })
        self._patch_db(monkeypatch, cur2)
        secondary_map = helper.load_server_work_map('srv-b', True, True)

        assert 'legacy-id' in default_map
        assert 'legacy-id' not in secondary_map
        assert 'p1' in secondary_map

    def test_one_streamed_pass_planned_for_the_whole_result(self, monkeypatch):
        import tasks.analysis.helper as helper

        cur, executed = self._cursor({'mapped': [[
            ('p1', True, True, True, True),
            ('p2', True, True, True, True),
            ('p3', True, True, True, True),
        ]]})
        conn = self._patch_db(monkeypatch, cur)

        monkeypatch.setattr(helper, '_is_default_server', lambda sid: False)
        work_map = helper.load_server_work_map('srv', True, True, chunk_size=2)

        assert sorted(work_map) == ['p1', 'p2', 'p3']
        assert executed[0] == ('SET LOCAL cursor_tuple_fraction = 1.0', None)
        assert [params for _sql, params in executed[1:]] == [('srv',)]
        scan = self._scan_sql(executed)[0]
        assert 'ORDER BY' not in scan and 'LIMIT' not in scan
        assert cur.itersize == 2
        assert [c.kwargs.get('name') for c in conn.cursor.call_args_list] == [
            None, 'work_map_mapped'
        ]

    def test_default_server_streams_mapped_then_legacy_in_one_transaction(self, monkeypatch):
        import tasks.analysis.helper as helper

        cur, executed = self._cursor({
            'mapped': [[('p1', True, True, True, True)]],
            'legacy': [[('legacy-id', True, True, True, True)]],
        })
        conn = self._patch_db(monkeypatch, cur)
        monkeypatch.setattr(helper, '_is_default_server', lambda sid: True)
        work_map = helper.load_server_work_map('srv-def', True, True)

        assert sorted(work_map) == ['legacy-id', 'p1']
        assert executed[0][0] == 'SET LOCAL cursor_tuple_fraction = 1.0'
        assert [params for _sql, params in executed[1:]] == [('srv-def',), ()]
        assert all('LIMIT' not in sql for sql in self._scan_sql(executed))
        assert [c.kwargs.get('name') for c in conn.cursor.call_args_list] == [
            None, 'work_map_mapped', 'work_map_legacy'
        ]


class TestSingleTranslationPoint:
    def test_dispatcher_translates_once_for_bound_server(self, monkeypatch):
        from tasks import mediaserver
        from tasks.mediaserver import registry

        calls = {}

        class FakeProvider:
            @staticmethod
            def create_instant_playlist(name, ids, creds=None):
                calls['ids'] = list(ids)
                return {'Id': 'p1'}

        monkeypatch.setattr(mediaserver, '_provider', lambda provider_type=None: FakeProvider)
        seen = []

        def fake_translate(ids, sid, conn=None):
            seen.append(sid)
            return {'fp_a': 'nav1'}

        monkeypatch.setattr(registry, 'translate_ids', fake_translate)
        ctx = {'server_id': 'sec', 'server_type': 'navidrome', 'creds': {'url': 'u'}, 'music_libraries': ''}
        with mediaserver.use_server(ctx):
            result = mediaserver.create_instant_playlist('P', ['fp_a', 'fp_b'])
        assert result == {'Id': 'p1'}
        assert calls['ids'] == ['nav1']
        assert seen == ['sec']

    def test_endpoint_helper_passes_untranslated_ids_to_dispatcher(self, monkeypatch):
        import app_server_context as asc
        from tasks import mediaserver
        from tasks.mediaserver import registry

        monkeypatch.setattr(
            registry, 'translate_ids', lambda ids, sid, conn=None: {'fp_a': 'nav1'}
        )
        captured = {}

        class Bound:
            def create_instant_playlist(self, name, ids, creds=None):
                captured['ids'] = list(ids)
                return {'Id': 'p9'}

        monkeypatch.setattr(mediaserver, 'for_server', lambda sid, conn=None: Bound())
        info = asc.create_instant_playlist_for_server('P', ['fp_a', 'fp_b'], 'sec')
        assert captured['ids'] == ['fp_a', 'fp_b']
        assert info['mapped'] == 1
        assert info['skipped'] == 1
        assert info['result'] == {'Id': 'p9'}

    def test_no_available_tracks_raises(self, monkeypatch):
        import app_server_context as asc
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'translate_ids', lambda ids, sid, conn=None: {})
        with pytest.raises(ValueError):
            asc.create_instant_playlist_for_server('P', ['fp_a'], 'sec')

    def test_translation_failure_never_leaks_internal_ids(self, monkeypatch):
        import database
        from tasks import mediaserver
        from tasks.mediaserver import registry

        def fail_translation(*_args, **_kwargs):
            raise RuntimeError('mapping unavailable')

        monkeypatch.setattr(registry, 'translate_ids', fail_translation)
        monkeypatch.setattr(database, 'connect_raw', fail_translation)

        with pytest.raises(ValueError, match='could not be translated'):
            mediaserver._to_server_ids(['fp_internal'])

    def test_translation_failure_raises_instead_of_truncating_mixed_playlists(self, monkeypatch):
        import database
        from tasks import mediaserver
        from tasks.mediaserver import registry

        def fail_translation(*_args, **_kwargs):
            raise RuntimeError('mapping unavailable')

        monkeypatch.setattr(registry, 'translate_ids', fail_translation)
        monkeypatch.setattr(database, 'connect_raw', fail_translation)

        with pytest.raises(mediaserver.PlaylistIdTranslationError):
            mediaserver._to_server_ids(['fp_internal', 'legacy-7'])

    def test_translation_failure_sends_pure_legacy_ids_unchanged_on_default_server(
        self, monkeypatch
    ):
        import database
        from tasks import mediaserver
        from tasks.mediaserver import registry

        def fail_translation(*_args, **_kwargs):
            raise RuntimeError('mapping unavailable')

        monkeypatch.setattr(registry, 'translate_ids', fail_translation)
        monkeypatch.setattr(database, 'connect_raw', fail_translation)

        assert mediaserver._to_server_ids(['legacy-7', 'legacy-8']) == [
            'legacy-7',
            'legacy-8',
        ]

    def test_translation_failure_with_unreachable_default_lookup_refuses_passthrough(
        self, monkeypatch
    ):
        import database
        from tasks import mediaserver
        from tasks.mediaserver import registry

        def fail(*_args, **_kwargs):
            raise RuntimeError('db unavailable')

        monkeypatch.setattr(registry, 'translate_ids', fail)
        monkeypatch.setattr(database, 'connect_raw', fail)
        monkeypatch.setattr(registry, 'get_default_server_id', fail)
        monkeypatch.setattr(mediaserver.context, 'active_server_id', lambda: 'srv-2')

        with pytest.raises(mediaserver.PlaylistIdTranslationError):
            mediaserver._to_server_ids(['legacy-7'])


def _legacy_cursor(legacy_rows, canonical_rows=()):
    import numpy as np
    from tasks import simhash as _sh
    from tasks.paged_ivf import pack_directory

    canonical_rows = list(canonical_rows)
    legacy_rows = list(legacy_rows)
    blobs = {str(item_id): blob for item_id, blob in canonical_rows + legacy_rows}

    all_ids = list(blobs.keys())
    ivf_blob = (
        pack_directory(
            np.zeros((1, _sh.SIGNATURE_BITS), dtype=np.float32),
            np.zeros(len(all_ids), dtype=np.uint32),
            all_ids, _sh.SIGNATURE_BITS, 'angular',
        )
        if all_ids else None
    )

    class ScanCursor:
        def __init__(self, rows):
            self._batches = [rows, []]
            self.itersize = None

        def execute(self, sql, params=None):
            pass

        def fetchmany(self, size):
            return self._batches.pop(0) if self._batches else []

        def close(self):
            pass

    class FetchCursor:
        def __init__(self):
            self._rows = []
            self._one = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=None):
            if 'ivf_dir' in sql:
                self._one = (ivf_blob,) if ('name = %s' in sql and ivf_blob) else None
                self._rows = []
                return
            wanted = list(params[0]) if params else []
            self._rows = [(i, blobs[i]) for i in wanted if i in blobs]

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._rows

        def close(self):
            pass

    class FakeConn:
        def __init__(self):
            self._scans = [list(canonical_rows), list(legacy_rows)]

        def cursor(self, name=None):
            if name is None:
                return FetchCursor()
            return ScanCursor(self._scans.pop(0) if self._scans else [])

    cursor = MagicMock()
    cursor.connection = FakeConn()
    cursor.fetchone.side_effect = [(len(legacy_rows),), (len(canonical_rows),)]
    return cursor


class TestIndexRepoint:

    def _patched(self, monkeypatch, blob, stored, invalidated):
        from tasks import index_build_helpers, paged_ivf

        monkeypatch.setattr(
            index_build_helpers, 'load_segmented_blob',
            lambda conn, table, name: blob if name.startswith('music_library') else None,
        )
        monkeypatch.setattr(
            index_build_helpers, 'store_segmented_blob',
            lambda conn, table, name, data, max_part_size_mb=None: stored.__setitem__(name, data),
        )
        monkeypatch.setattr(
            paged_ivf, 'invalidate_global_cell_cache', invalidated.append
        )

    def test_repoints_ids_and_leaves_every_vector_alone(self, monkeypatch):
        import numpy as np
        from tasks import fingerprint_canonicalize as canonicalize
        from tasks.paged_ivf import pack_directory, unpack_directory

        centroids = np.arange(8, dtype=np.float32).reshape(2, 4)
        id2cell = np.array([0, 1, 0], dtype=np.uint32)
        blob = pack_directory(
            centroids, id2cell, ['jf_1', 'jf_2', 'jf_3'], 4, 'angular',
            normalized=True, storage_dtype=1,
        )
        stored, invalidated = {}, []
        self._patched(monkeypatch, blob, stored, invalidated)

        cursor = MagicMock()
        cursor.fetchall.return_value = [('main_map', json.dumps(['jf_1', 'jf_2', 'jf_3']))]
        canonicalize._repoint_indexes(
            cursor, {'jf_1': 'fp_2aa', 'jf_3': 'fp_2aa'}
        )

        written = stored['music_library__ivf_dir']
        new_centroids, new_id2cell, new_ids, dim, metric, normalized, dtype = (
            unpack_directory(written)
        )
        assert new_ids == ['fp_2aa', 'jf_2', 'fp_2aa']
        assert np.array_equal(new_centroids, centroids)
        assert np.array_equal(new_id2cell, id2cell)
        assert (dim, metric, normalized, dtype) == (4, 'angular', True, 1)
        assert invalidated == ['music_library']

        update = [c for c in cursor.execute.call_args_list if 'UPDATE' in c.args[0]]
        assert json.loads(update[0].args[1][0]) == ['fp_2aa', 'jf_2', 'fp_2aa']

    def test_no_renames_writes_nothing(self, monkeypatch):
        from tasks import fingerprint_canonicalize as canonicalize

        stored, invalidated = {}, []
        self._patched(monkeypatch, b'', stored, invalidated)
        cursor = MagicMock()
        canonicalize._repoint_indexes(cursor, {})
        assert stored == {} and invalidated == []
        cursor.execute.assert_not_called()

    def test_a_broken_index_does_not_abort_the_migration(self, monkeypatch):
        from tasks import fingerprint_canonicalize as canonicalize
        from tasks import index_build_helpers

        def explode(conn, table, name):
            raise RuntimeError('corrupt directory blob')

        monkeypatch.setattr(index_build_helpers, 'load_segmented_blob', explode)
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        canonicalize._repoint_indexes(cursor, {'jf_1': 'fp_2aa'})


def _patch_provider_durations(monkeypatch, durations):
    from tasks import fingerprint_canonicalize as canonicalize

    monkeypatch.setattr(
        canonicalize, '_fetch_provider_durations',
        lambda source_id, conn: dict(durations),
    )
    monkeypatch.setattr(
        canonicalize, '_durations_for_rows',
        lambda cur, ids, rows, provider_durations, source_id: {
            ids[int(row)]: provider_durations.get(ids[int(row)]) for row in rows
        },
    )


class TestEmbeddingCanonicalization:
    def test_builds_canonical_ids_from_stored_embeddings(self, monkeypatch):
        import numpy as np
        from tasks import simhash
        from tasks import fingerprint_canonicalize as canonicalize

        _patch_provider_durations(monkeypatch, {})
        embedding = np.sin(np.arange(200, dtype=np.float32)).tobytes()
        cursor = _legacy_cursor([('legacy-provider-id', embedding)])
        mapping, duplicate_mapping, _durations = canonicalize._build_mapping(
            cursor, 'srv'
        )
        assert mapping == {
            'legacy-provider-id': simhash.canonical_id_str(simhash.embedding_signature(embedding))
        }
        assert duplicate_mapping == {}

    def test_same_audio_copies_with_matching_duration_merge(self, monkeypatch):
        import numpy as np
        from tasks import fingerprint_canonicalize as canonicalize

        _patch_provider_durations(
            monkeypatch, {'copy-one': 200.0, 'copy-two': 200.0}
        )
        embedding = np.sin(np.arange(200, dtype=np.float32)).tobytes()
        cursor = _legacy_cursor([
            ('copy-one', embedding),
            ('copy-two', embedding),
        ])
        mapping, duplicate_mapping, _durations = canonicalize._build_mapping(
            cursor, 'srv'
        )
        assert list(mapping.keys()) == ['copy-one']
        assert duplicate_mapping == {'copy-two': next(iter(mapping.values()))}

    def test_same_audio_copies_with_different_duration_never_merge(self, monkeypatch):
        import numpy as np
        from tasks import fingerprint_canonicalize as canonicalize

        _patch_provider_durations(
            monkeypatch, {'copy-one': 200.0, 'copy-two': 210.0}
        )
        embedding = np.sin(np.arange(200, dtype=np.float32)).tobytes()
        cursor = _legacy_cursor([
            ('copy-one', embedding),
            ('copy-two', embedding),
        ])
        mapping, duplicate_mapping, _durations = canonicalize._build_mapping(
            cursor, 'srv'
        )
        assert duplicate_mapping == {}
        assert set(mapping.keys()) == {'copy-one', 'copy-two'}
        assert mapping['copy-one'] != mapping['copy-two']

    def test_same_audio_copies_with_unknown_duration_never_merge(self, monkeypatch):
        import numpy as np
        from tasks import fingerprint_canonicalize as canonicalize

        _patch_provider_durations(monkeypatch, {})
        embedding = np.sin(np.arange(200, dtype=np.float32)).tobytes()
        cursor = _legacy_cursor([
            ('copy-one', embedding),
            ('copy-two', embedding),
        ])
        mapping, duplicate_mapping, _durations = canonicalize._build_mapping(
            cursor, 'srv'
        )
        assert duplicate_mapping == {}
        assert set(mapping.keys()) == {'copy-one', 'copy-two'}

    def test_same_signature_different_audio_never_merges(self, monkeypatch):
        import numpy as np
        from tasks import simhash
        from tasks import fingerprint_canonicalize as canonicalize

        _patch_provider_durations(
            monkeypatch, {'copy-one': 200.0, 'copy-two': 200.0}
        )
        half = simhash.SIGNATURE_BITS // 2
        first = np.concatenate(
            [np.full(half, 1.0), np.full(half, -1.0)]
        ).astype(np.float32)
        second = first.copy()
        second[0:half:2] = 2.0
        second[1:half:2] = 0.1
        second[half::2] = -2.0
        second[half + 1::2] = -0.1
        assert simhash.embedding_signature(first) == simhash.embedding_signature(second)
        assert simhash.cosine_distance(first, second) > 0.01

        cursor = _legacy_cursor([
            ('copy-one', first.tobytes()),
            ('copy-two', second.tobytes()),
        ])
        mapping, duplicate_mapping, _durations = canonicalize._build_mapping(
            cursor, 'srv'
        )
        assert duplicate_mapping == {}
        assert set(mapping.keys()) == {'copy-one', 'copy-two'}
        assert mapping['copy-one'] != mapping['copy-two']

    def test_preserves_recovered_default_provider_id(self):
        from tasks.fingerprint_canonicalize import _default_provider_ids

        cursor = MagicMock()
        cursor.fetchall.return_value = [('legacy-score-id', 'current-jellyfin-id')]

        result = _default_provider_ids(cursor, 'default-server', {'legacy-score-id': 'fp_hash'})

        assert result == {'legacy-score-id': 'current-jellyfin-id'}

    def test_passed_conn_session_settings_restored(self, monkeypatch):
        from tasks import fingerprint_canonicalize as canonicalize

        class SessionCursor:
            def __init__(self, conn):
                self._conn = conn
                self._last_sql = None

            def execute(self, sql, params=None):
                self._last_sql = sql
                self._conn.executed.append((sql, params))

            def fetchone(self):
                if self._last_sql == "SHOW statement_timeout":
                    return ('600s',)
                return (None,)

            def close(self):
                pass

        class SessionConn:
            def __init__(self):
                self._autocommit = True
                self.autocommit_events = []
                self.executed = []
                self.commits = 0

            @property
            def autocommit(self):
                return self._autocommit

            @autocommit.setter
            def autocommit(self, value):
                self._autocommit = value
                self.autocommit_events.append(value)

            def cursor(self):
                return SessionCursor(self)

            def commit(self):
                self.commits += 1

            def rollback(self):
                pass

        monkeypatch.setattr(
            canonicalize, '_build_mapping', lambda cur, source_id: ({}, {}, {})
        )
        monkeypatch.setattr(
            canonicalize.registry, 'get_default_server_id', lambda conn=None: 'sid'
        )
        conn = SessionConn()

        result = canonicalize.canonicalize_fingerprinted_ids(conn=conn)

        assert result == {'relabelled': 0, 'duplicates': 0}
        sqls = [sql for sql, _params in conn.executed]
        assert sqls == [
            "SHOW statement_timeout",
            "SET statement_timeout = 0",
            "SELECT pg_advisory_xact_lock(%s)",
            "SET statement_timeout = %s",
        ]
        assert conn.executed[3][1] == ('600s',)
        assert conn.autocommit_events == [False, True]
        assert conn.autocommit is True
        assert conn.commits >= 1


def _candidate_selects(executed):
    return [
        e for e in executed
        if e[0].lstrip().startswith('SELECT') and e[1] is not None
    ]


class TestAlignmentQueuedTwiceIsNotAnError:
    def test_an_alignment_an_earlier_attempt_queued_reports_its_own_id(self, monkeypatch):
        import taskqueue
        from tasks import multiserver_sync as sync

        db = MagicMock()
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        db.cursor.return_value.__enter__ = lambda _self: cursor
        db.cursor.return_value.__exit__ = lambda *_a: False
        monkeypatch.setattr(sync, 'connect_raw', lambda *a, **k: db)
        monkeypatch.setattr(
            sync.registry, 'get_default_server_id', lambda *_a, **_k: 'server-1'
        )

        def enqueue(*_args, **_kwargs):
            raise taskqueue.TaskNotQueued('already exists')

        monkeypatch.setattr(taskqueue, 'enqueue', enqueue)

        result = sync.enqueue_server_alignment(task_id='align-1')

        assert result == 'align-1', (
            'the restart handshake retries the post-commit step under the same ids, '
            'so a row that already carries its func means the alignment IS queued'
        )


class TestSweepAlignment:
    def test_dequeued_single_sweep_honours_wiped_row_before_any_work(self, monkeypatch):
        from tasks import multiserver_sync as sync
        from tasks import task_run
        from taskqueue import TaskCancelled

        close = MagicMock()

        def cancelled(force=False):
            raise TaskCancelled('wiped-sweep has no task_status row any more')

        reporter_factory = MagicMock()
        get_server = MagicMock()
        sweep_one = MagicMock()
        provider_fetch = MagicMock()
        monkeypatch.setattr(task_run, 'make_cancel_check', lambda *a, **k: (cancelled, close))
        monkeypatch.setattr(task_run, 'make_task_reporter', reporter_factory)
        monkeypatch.setattr(sync.registry, 'get_server', get_server)
        monkeypatch.setattr(sync, '_sweep_one', sweep_one)
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', provider_fetch)
        db = MagicMock()

        with pytest.raises(TaskCancelled):
            sync.sweep_server('server-1', task_id='wiped-sweep', conn=db)

        reporter_factory.assert_not_called()
        get_server.assert_not_called()
        sweep_one.assert_not_called()
        provider_fetch.assert_not_called()
        db.cursor.assert_not_called()
        db.commit.assert_not_called()
        close.assert_called_once_with()

    def test_dequeued_recovery_sweep_honours_wiped_row_before_any_work(self, monkeypatch):
        from tasks import multiserver_sync as sync
        from tasks import task_run
        from taskqueue import TaskCancelled

        close = MagicMock()

        def cancelled(force=False):
            raise TaskCancelled('wiped-recovery-replacement was revoked')

        reporter_factory = MagicMock()
        list_servers = MagicMock()
        sweep_one = MagicMock()
        provider_fetch = MagicMock()
        monkeypatch.setattr(task_run, 'make_cancel_check', lambda *a, **k: (cancelled, close))
        monkeypatch.setattr(task_run, 'make_task_reporter', reporter_factory)
        monkeypatch.setattr(sync.registry, 'list_servers', list_servers)
        monkeypatch.setattr(sync, '_sweep_one', sweep_one)
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', provider_fetch)
        db = MagicMock()

        with pytest.raises(TaskCancelled):
            sync.sweep_all_secondary_servers(
                task_id='wiped-recovery-replacement', conn=db, server_ids=['server-1']
            )

        reporter_factory.assert_not_called()
        list_servers.assert_not_called()
        sweep_one.assert_not_called()
        provider_fetch.assert_not_called()
        db.cursor.assert_not_called()
        db.commit.assert_not_called()
        close.assert_called_once_with()

    def test_iter_unmapped_local_rows_keyset_pagination(self):
        from tasks import multiserver_sync as sync

        pages = [
            [
                ('a1', 't1', 'au1', 'al1', 'aa1', None, ['/srv-b/p1'], 213.4),
                ('a2', 't2', 'au2', 'al2', 'aa2', None, [], None),
            ],
            [
                ('a3', 't3', 'au3', 'al3', 'aa3', None, [], None),
                ('a4', 't4', 'au4', 'al4', 'aa4', None, [], None),
            ],
            [
                ('a5', 't5', 'au5', 'al5', 'aa5', None, [], None),
            ],
            [],
        ]
        executed = []
        cursor = MagicMock()
        cursor.execute.side_effect = lambda sql, params=None: executed.append((sql, params))
        cursor.fetchall.side_effect = list(pages)
        conn = MagicMock()
        conn.cursor.return_value = cursor

        chunks = list(sync._iter_unmapped_local_rows(conn, 'srv', chunk_size=2))

        assert [len(chunk) for chunk in chunks] == [2, 2, 1]
        assert [row['item_id'] for chunk in chunks for row in chunk] == [
            'a1', 'a2', 'a3', 'a4', 'a5'
        ]
        assert chunks[0][0] == {
            'item_id': 'a1', 'title': 't1', 'author': 'au1',
            'album': 'al1', 'album_artist': 'aa1', 'file_path': None,
            'file_paths': ['/srv-b/p1'], 'duration': 213.4,
        }
        assert len(executed) == 4
        assert all('ORDER BY s.item_id LIMIT %s' in sql for sql, _params in executed)
        assert [params[0] for _sql, params in executed] == ['', 'a2', 'a4', 'a5']
        assert all(params[1] == 'srv' and params[2] == 2 for _sql, params in executed)

    def test_sweep_all_isolates_per_server_failures(self, monkeypatch):
        from tasks import multiserver_sync as sync

        servers = [
            {'server_id': 's1', 'name': 'One', 'server_type': 'navidrome', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
            {'server_id': 's2', 'name': 'Two', 'server_type': 'plex', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
        ]
        from tasks import task_run

        monkeypatch.setattr(sync.registry, 'list_servers', lambda conn=None: servers)
        reports = []
        monkeypatch.setattr(
            task_run, 'make_task_reporter',
            lambda task_id, task_type, initial, **kwargs: (
                lambda message, progress, **k: reports.append((message, progress))
            ),
        )
        monkeypatch.setattr(
            task_run, 'make_cancel_check',
            lambda *a, **k: (lambda force=False: None, lambda: None),
        )

        def fake_sweep(server, db, report, base, span, cancel, task_id=None,
                       full_refresh=False):
            if server['server_id'] == 's1':
                raise RuntimeError('provider down')
            return {'server_id': server['server_id'], 'matched': 3}

        monkeypatch.setattr(sync, '_sweep_one', fake_sweep)
        db = MagicMock()

        result = sync.sweep_all_secondary_servers(task_id='tid', conn=db)

        assert result['servers'] == [{'server_id': 's2', 'matched': 3}]
        assert result['failed_servers'] == ['One'], (
            'one provider being down must not fail the alignment the other got; '
            'the queue records SUCCESS from this summary and the failed server is '
            'named in its message'
        )
        assert 'One' in result['message']
        db.rollback.assert_called_once()
        assert reports[-1][1] == 100
        db.close.assert_not_called()

    def test_sweep_all_raises_when_every_server_fails(self, monkeypatch):
        from tasks import multiserver_sync as sync
        from tasks import task_run

        servers = [
            {'server_id': 's1', 'name': 'One', 'server_type': 'navidrome', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
        ]
        monkeypatch.setattr(sync.registry, 'list_servers', lambda conn=None: servers)
        monkeypatch.setattr(
            task_run, 'make_task_reporter',
            lambda *a, **k: (lambda message, progress, **kw: None),
        )
        monkeypatch.setattr(
            task_run, 'make_cancel_check',
            lambda *a, **k: (lambda force=False: None, lambda: None),
        )

        def fake_sweep(*_a, **_k):
            raise RuntimeError('provider down')

        monkeypatch.setattr(sync, '_sweep_one', fake_sweep)

        conn = MagicMock()

        with pytest.raises(RuntimeError, match='every selected server'):
            sync.sweep_all_secondary_servers(task_id='tid', conn=conn)

    def test_aligned_server_is_noop_without_fetch(self, monkeypatch):
        from tasks import multiserver_sync as sync

        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 5)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 0)
        fetched = []
        monkeypatch.setattr(
            sync.provider_probe, 'fetch_all_tracks',
            lambda *a, **k: fetched.append(1) or [],
        )
        summary = sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None,
        )
        assert summary['aligned'] is True
        assert fetched == []

    def test_empty_catalogue_sweep_is_noop_without_fetch_even_on_full_refresh(self, monkeypatch):
        from tasks import multiserver_sync as sync

        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 0)
        fetched = []
        monkeypatch.setattr(
            sync.provider_probe, 'fetch_all_tracks',
            lambda *a, **k: fetched.append(1) or [],
        )
        summary = sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None,
            full_refresh=True,
        )
        assert summary['aligned'] is True
        assert summary['empty_catalogue'] is True
        assert fetched == []

    def test_sweep_all_reports_first_analysis_message_on_empty_catalogue(self, monkeypatch):
        from tasks import multiserver_sync as sync

        servers = [
            {'server_id': 's1', 'name': 'One', 'server_type': 'navidrome', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
        ]
        from tasks import task_run

        monkeypatch.setattr(sync.registry, 'list_servers', lambda conn=None: servers)
        reports = []
        monkeypatch.setattr(
            task_run, 'make_task_reporter',
            lambda task_id, task_type, initial, **kwargs: (
                lambda message, progress, **k: reports.append((message, progress))
            ),
        )
        monkeypatch.setattr(
            task_run, 'make_cancel_check',
            lambda *a, **k: (lambda force=False: None, lambda: None),
        )
        monkeypatch.setattr(
            sync, '_sweep_one',
            lambda server, db, report, base, span, cancel, task_id=None,
            full_refresh=False: {
                'server_id': server['server_id'], 'matched': 0, 'aligned': True,
                'empty_catalogue': True, 'tier_counts': {},
            },
        )

        result = sync.sweep_all_secondary_servers(task_id='tid', conn=MagicMock())

        assert len(result['servers']) == 1
        assert 'Nothing analyzed yet' in result['message'], (
            'the recap the queue writes is the message the sweep returns'
        )
        assert 'Nothing analyzed yet' in reports[-1][0]

    def test_sweep_all_names_the_failed_servers_even_when_the_rest_were_empty(
        self, monkeypatch
    ):
        from tasks import multiserver_sync as sync
        from tasks import task_run

        servers = [
            {'server_id': 's1', 'name': 'One', 'server_type': 'navidrome', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
            {'server_id': 's2', 'name': 'Two', 'server_type': 'navidrome', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
        ]
        monkeypatch.setattr(sync.registry, 'list_servers', lambda conn=None: servers)
        monkeypatch.setattr(
            task_run, 'make_task_reporter',
            lambda *a, **k: (lambda message, progress, **kw: None),
        )
        monkeypatch.setattr(
            task_run, 'make_cancel_check',
            lambda *a, **k: (lambda force=False: None, lambda: None),
        )

        def fake_sweep(server, db, report, base, span, cancel, task_id=None,
                       full_refresh=False):
            if server['server_id'] == 's1':
                raise RuntimeError('provider down')
            return {
                'server_id': server['server_id'], 'matched': 0, 'aligned': True,
                'empty_catalogue': True, 'tier_counts': {},
            }

        monkeypatch.setattr(sync, '_sweep_one', fake_sweep)

        result = sync.sweep_all_secondary_servers(task_id='tid', conn=MagicMock())

        assert result['failed_servers'] == ['One']
        assert 'Nothing analyzed yet' in result['message']
        assert 'Failed: One' in result['message'], (
            'the recap must not read as a clean no-op when a server was down; the '
            'empty-catalogue wording used to drop the failed list entirely'
        )

    def test_sweep_all_lets_a_declared_permanent_failure_through(self, monkeypatch):
        from tasks import multiserver_sync as sync
        from tasks import task_run
        from taskqueue import TaskFailed

        servers = [
            {'server_id': 's1', 'name': 'One', 'server_type': 'navidrome', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
            {'server_id': 's2', 'name': 'Two', 'server_type': 'navidrome', 'creds': {},
             'music_libraries': '', 'is_default': False, 'enabled': True},
        ]
        monkeypatch.setattr(sync.registry, 'list_servers', lambda conn=None: servers)
        monkeypatch.setattr(
            task_run, 'make_task_reporter',
            lambda *a, **k: (lambda message, progress, **kw: None),
        )
        monkeypatch.setattr(
            task_run, 'make_cancel_check',
            lambda *a, **k: (lambda force=False: None, lambda: None),
        )

        def fake_sweep(*_a, **_k):
            raise TaskFailed('unsupported media-server type')

        monkeypatch.setattr(sync, '_sweep_one', fake_sweep)

        conn = MagicMock()

        with pytest.raises(TaskFailed):
            sync.sweep_all_secondary_servers(task_id='tid', conn=conn)

    def test_unmapped_rows_matched_and_written(self, monkeypatch):
        from tasks import multiserver_sync as sync

        rows = [{
            'item_id': 'fp_1', 'title': 't', 'author': 'a', 'album': 'al',
            'album_artist': 'a', 'file_path': '/x.flac',
        }]
        target = [{'id': 'nav1', 'title': 't', 'artist': 'a', 'album': 'al', 'path': '/x.flac'}]
        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 1)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 1)
        monkeypatch.setattr(sync, '_iter_unmapped_local_rows', lambda conn, sid, **k: iter([rows]))
        monkeypatch.setattr(sync, '_iter_mapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: set())
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', lambda *a, **k: target)
        written = {}
        monkeypatch.setattr(
            sync, '_write_matches',
            lambda db, sid, result, paths=None: written.update(result['matches'])
            or len(result['matches']),
        )
        summary = sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None,
        )
        assert summary['matched'] == 1
        assert summary['pruned'] == 0
        assert written == {'fp_1': 'nav1'}

    def test_collect_artist_maps_requires_name_and_id(self):
        from tasks import multiserver_sync as sync

        tracks = [
            {'artist': 'Art', 'artist_id': 'a1'},
            {'artist': None, 'album_artist': 'Alb', 'artist_id': 'a2'},
            {'artist': 'NoId', 'artist_id': None},
            {'artist': 'Art', 'artist_id': 'a9'},
        ]
        assert sync._collect_artist_maps(tracks) == {'Art': 'a9', 'Alb': 'a2'}

    def test_sweep_aligns_artists_and_metadata_from_fetched_catalogue(self, monkeypatch):
        from tasks import multiserver_sync as sync

        target = [
            {'id': 'p1', 'title': 't', 'artist': 'Art', 'artist_id': 'a9',
             'album': 'al', 'path': '/x.flac'},
            {'id': 'p2', 'title': 't2', 'artist': 'Art', 'artist_id': 'a9',
             'album': 'al', 'path': '/y.flac'},
        ]
        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 1)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 1)
        monkeypatch.setattr(sync, '_iter_unmapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_iter_mapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: set())
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', lambda *a, **k: target)
        monkeypatch.setattr(sync, '_write_matches', lambda db, sid, result, paths=None: 0)
        staged = []
        monkeypatch.setattr(
            sync, '_stage_track_metadata',
            lambda db, tracks: staged.append([t['id'] for t in tracks]),
        )
        refreshed = {}
        monkeypatch.setattr(
            sync, '_refresh_mapped_metadata',
            lambda db, sid: refreshed.update({'sid': sid}) or 7,
        )
        written = {}
        monkeypatch.setattr(
            sync.registry, 'upsert_artist_maps',
            lambda sid, mapping, conn=None: written.update({sid: dict(mapping)})
            or len(mapping),
        )
        summary = sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1',
             'creds': {}, 'is_default': False},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None,
        )
        assert staged == [['p1', 'p2']]
        assert written == {'s1': {'Art': 'a9'}}
        assert refreshed == {'sid': 's1'}
        assert summary['artists'] == 1
        assert summary['refreshed'] == 7

    def test_write_artist_maps_empty_is_noop(self, monkeypatch):
        from tasks import multiserver_sync as sync

        calls = []
        monkeypatch.setattr(
            sync.registry, 'upsert_artist_maps',
            lambda sid, mapping, conn=None: calls.append((sid, mapping)) or len(mapping),
        )
        assert sync._write_artist_maps(MagicMock(), {'server_id': 's1'}, {}) == 0
        assert calls == []
        assert sync._write_artist_maps(
            MagicMock(), {'server_id': 's1', 'is_default': False}, {'A': '1'}
        ) == 1
        assert calls == [('s1', {'A': '1'})]

    def test_refresh_writes_the_path_to_the_map_row_never_to_the_shared_score_row(self):
        from tasks import multiserver_sync as sync

        executed = []
        cur = MagicMock()
        cur.execute.side_effect = lambda sql, params=None: executed.append(
            (str(sql), params)
        )
        cur.fetchone.return_value = ('sweep_track_meta',)
        cur.rowcount = 3
        db = MagicMock()
        db.cursor.return_value = cur

        assert sync._refresh_mapped_metadata(db, 'srv') == 3
        db.commit.assert_called_once()
        assert any('DROP TABLE' in sql for sql, _p in executed)

        score_update = next(sql for sql, _p in executed if 'UPDATE score' in sql)
        assert 'file_path' not in score_update
        order_by = score_update.split('ORDER BY', 1)[1]
        assert 'CASE m.match_tier' in order_by, 'the strongest-tier file must feed the metadata refresh'
        assert order_by.index('CASE m.match_tier') < order_by.index('m.provider_track_id')

        map_update = next(
            sql for sql, _p in executed if 'UPDATE track_server_map' in sql
        )
        assert 'file_path' in map_update

    def test_refresh_mapped_metadata_skips_when_stage_table_absent(self):
        from tasks import multiserver_sync as sync

        cur = MagicMock()
        cur.fetchone.return_value = (None,)
        db = MagicMock()
        db.cursor.return_value = cur
        assert sync._refresh_mapped_metadata(db, 'srv') == 0
        db.commit.assert_not_called()

    def test_strip_nul_removes_null_bytes(self):
        from tasks import multiserver_sync as sync

        assert sync._strip_nul('a\x00b') == 'ab'
        assert sync._strip_nul('clean') == 'clean'
        assert sync._strip_nul(None) is None
        assert sync._strip_nul(2020) == 2020
        maps = sync._collect_artist_maps(
            [{'artist': 'AB\x00CD', 'artist_id': 'id\x001'}]
        )
        assert maps == {'ABCD': 'id1'}

    def test_full_refresh_binds_server_filters_and_prunes(self, monkeypatch):
        from tasks import multiserver_sync as sync

        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 3)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 0)
        monkeypatch.setattr(sync, '_iter_unmapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_iter_mapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: set())
        seen = {}

        def fake_fetch(stype, creds, apply_filter=False):
            seen['apply_filter'] = apply_filter
            seen['bound_server'] = sync.ms_context.active_server_id()
            return [{'id': 'nav1'}]

        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', fake_fetch)

        def fake_prune(db, sid, present_ids, refused=None):
            seen['pruned_for'] = sid
            seen['present_ids'] = present_ids
            return 2

        monkeypatch.setattr(sync, 'prune_stale_mappings', fake_prune)
        monkeypatch.setattr(sync, '_write_matches', lambda db, sid, result, paths=None: 0)
        summary = sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1',
             'creds': {}, 'music_libraries': 'Rock', 'is_default': False, 'enabled': True},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None, full_refresh=True,
        )
        assert seen['apply_filter'] is True
        assert seen['bound_server'] == 's1'
        assert seen['pruned_for'] == 's1'
        assert seen['present_ids'] == {'nav1'}
        assert summary['pruned'] == 2

    def test_fetched_catalogue_is_released_after_indexing(self, monkeypatch):
        from tasks import multiserver_sync as sync

        class TrackList(list):
            pass

        rows = [{
            'item_id': 'fp_1', 'title': 't', 'author': 'a', 'album': 'al',
            'album_artist': 'a', 'file_path': '/x.flac',
        }]
        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 1)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 1)
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: set())
        monkeypatch.setattr(sync, '_write_matches', lambda db, sid, result, paths=None: 0)
        holder = {}

        def fake_fetch(*a, **k):
            tracks = TrackList(
                {'id': f'nav{i}', 'title': 't', 'artist': 'a', 'album': 'al',
                 'path': f'/x{i}.flac'}
                for i in range(3)
            )
            holder['ref'] = weakref.ref(tracks)
            return tracks

        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', fake_fetch)
        released = {}

        def fake_iter(conn, sid, **k):
            gc.collect()
            released['catalogue_freed'] = holder['ref']() is None
            return iter([rows])

        monkeypatch.setattr(sync, '_iter_unmapped_local_rows', fake_iter)
        monkeypatch.setattr(sync, '_iter_mapped_local_rows', lambda conn, sid, **k: iter([]))
        sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None,
        )
        assert released.get('catalogue_freed') is True

    def test_chunked_matching_never_maps_one_provider_track_twice(self, monkeypatch):
        from tasks import multiserver_sync as sync

        row = {
            'title': 't', 'author': 'a', 'album': 'al',
            'album_artist': 'a', 'file_path': '/x.flac',
        }
        chunk1 = [dict(row, item_id='fp_1')]
        chunk2 = [dict(row, item_id='fp_2')]
        target = [{'id': 'nav1', 'title': 't', 'artist': 'a', 'album': 'al', 'path': '/x.flac'}]
        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 2)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 2)
        monkeypatch.setattr(
            sync, '_iter_unmapped_local_rows', lambda conn, sid, **k: iter([chunk1, chunk2])
        )
        monkeypatch.setattr(sync, '_iter_mapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: set())
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', lambda *a, **k: target)
        written = {}
        monkeypatch.setattr(
            sync, '_write_matches',
            lambda db, sid, result, paths=None: written.update(result['matches'])
            or len(result['matches']),
        )
        summary = sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None,
        )
        assert written == {'fp_1': 'nav1'}
        assert summary['matched'] == 1

    def test_enqueue_sweep_supersedes_active_sweeps_with_all_server_alignment(self, monkeypatch):
        import app_music_servers as msrv

        monkeypatch.setattr(msrv, 'get_active_main_task', lambda task_type=None: None)
        monkeypatch.setattr(msrv, 'main_task_start_lock', nullcontext)
        db = MagicMock()
        monkeypatch.setattr(msrv, 'get_db', lambda: db)
        monkeypatch.setattr(
            msrv, '_claim_replacement_sweep', lambda task_id: [('old-task', 1.0)]
        )
        monkeypatch.setattr(msrv, '_record_superseded_sweep_history', lambda records: None)
        cancelled = []
        monkeypatch.setattr(
            msrv, '_cleanup_superseded_sweep_jobs', lambda ids: cancelled.extend(ids)
        )
        enqueued = {}

        def fake_enqueue(func, **kwargs):
            enqueued['func'] = func
            enqueued.update(kwargs)
            assert not db.commit.called, (
                'the staged sweep row must only become durable together with its '
                'job: a commit before the enqueue published a func-less row a '
                'crash left stranded for the stale sweep'
            )

        monkeypatch.setattr(taskqueue, 'enqueue', fake_enqueue)
        task_id = msrv._enqueue_sweep()
        assert cancelled == ['old-task']
        assert enqueued['func'] == 'tasks.multiserver_sync.sweep_all_secondary_servers'
        assert enqueued['task_id'] == task_id
        assert enqueued['conn'] is db
        assert db.commit.called

    @pytest.mark.parametrize(
        'blocking_type,consulted_before_refusal',
        [
            ('cleaning', ['cleaning']),
            ('provider_migration', ['cleaning', 'provider_migration']),
        ],
    )
    def test_enqueue_sweep_refuses_while_a_track_map_rewriter_is_live(
        self, monkeypatch, blocking_type, consulted_before_refusal
    ):
        import app_music_servers as msrv

        active = {'task_id': 'blocker-1', 'task_type': blocking_type, 'status': 'RUNNING'}
        consulted = []

        def fake_active(task_type=None):
            consulted.append(task_type)
            return active if task_type == blocking_type else None

        monkeypatch.setattr(msrv, 'get_active_main_task', fake_active)
        monkeypatch.setattr(msrv, 'main_task_start_lock', nullcontext)
        db = MagicMock()
        monkeypatch.setattr(msrv, 'get_db', lambda: db)
        claimed = []
        monkeypatch.setattr(
            msrv, '_claim_replacement_sweep',
            lambda task_id: claimed.append(task_id) or [],
        )
        enqueued = []
        monkeypatch.setattr(
            taskqueue, 'enqueue', lambda *a, **k: enqueued.append(a)
        )

        assert msrv._enqueue_sweep() is None
        assert consulted == consulted_before_refusal
        assert claimed == []
        assert enqueued == []
        assert not db.commit.called

    def test_sweep_replacement_fails_closed_if_the_whole_old_set_cannot_be_revoked(
        self, monkeypatch
    ):
        import app_music_servers as msrv

        cur = MagicMock()
        cur.__enter__.return_value = cur
        cur.fetchall.return_value = [('old-1', 1.0), ('old-2', 2.0)]
        cur.rowcount = 1
        db = MagicMock()
        db.cursor.return_value = cur
        monkeypatch.setattr(msrv, 'get_db', lambda: db)
        monkeypatch.setattr(msrv, 'main_task_start_lock', nullcontext)
        monkeypatch.setattr(msrv, 'get_active_main_task', lambda task_type=None: None)
        enqueue = MagicMock()
        monkeypatch.setattr(taskqueue, 'enqueue', enqueue)

        assert msrv._enqueue_sweep() is None
        db.rollback.assert_called_once()
        db.commit.assert_not_called()
        enqueue.assert_not_called()

    def test_enqueue_server_alignment_targets_the_default_server_with_no_app_context(
        self, monkeypatch
    ):
        from tasks import multiserver_sync as sync

        cur = MagicMock()
        executed = []
        cur.execute.side_effect = lambda sql, params=None: executed.append((sql, params))
        cur.fetchall.return_value = []
        cur.__enter__.return_value = cur
        db = MagicMock()
        db.cursor.return_value = cur
        monkeypatch.setattr(sync, 'connect_raw', lambda: db)
        monkeypatch.setattr(
            sync.registry, 'get_default_server_id', lambda conn=None: 'srv-default'
        )
        enqueued = {}

        def fake_enqueue(func, **kwargs):
            enqueued['func'] = func
            enqueued.update(kwargs)

        monkeypatch.setattr(taskqueue, 'enqueue', fake_enqueue)

        task_id = sync.enqueue_server_alignment(message='after the migration')

        assert task_id
        assert enqueued['func'] == 'tasks.multiserver_sync.sweep_server'
        assert enqueued['args'] == ('srv-default',)
        assert enqueued['kwargs'] == {'task_id': task_id, 'parent_task_id': None}
        assert enqueued['task_type'] == sync.SWEEP_TASK_TYPE
        assert enqueued['conn'] is db

    def test_alignment_enqueued_as_a_child_carries_its_parent_into_the_sweep_kwargs(
        self, monkeypatch
    ):
        from tasks import multiserver_sync as sync

        cur = MagicMock()
        cur.fetchall.return_value = []
        cur.__enter__.return_value = cur
        db = MagicMock()
        db.cursor.return_value = cur
        monkeypatch.setattr(sync, 'connect_raw', lambda: db)
        monkeypatch.setattr(
            sync.registry, 'get_default_server_id', lambda conn=None: 'srv-default'
        )
        enqueued = {}

        def fake_enqueue(func, **kwargs):
            enqueued['func'] = func
            enqueued.update(kwargs)

        monkeypatch.setattr(taskqueue, 'enqueue', fake_enqueue)

        task_id = sync.enqueue_server_alignment(
            server_id='srv-1',
            message='after the migration',
            parent_task_id='migration-1',
        )

        assert task_id
        assert enqueued['parent_task_id'] == 'migration-1'
        assert enqueued['kwargs'] == {
            'task_id': task_id, 'parent_task_id': 'migration-1',
        }
        bound = inspect.signature(sync.sweep_server).bind(
            *enqueued['args'], **enqueued['kwargs']
        )
        assert bound.arguments['parent_task_id'] == 'migration-1'

    def test_sweep_progress_write_keeps_the_parent_instead_of_promoting_the_child_to_a_root(
        self, monkeypatch
    ):
        from tasks import multiserver_sync as sync
        import config

        fake_flask_app = types.ModuleType('flask_app')
        fake_flask_app.app = Flask('sweep-parent-test')
        monkeypatch.setitem(sys.modules, 'flask_app', fake_flask_app)

        saved = []
        from tasks import task_run
        monkeypatch.setattr(
            task_run, 'save_task_status',
            lambda task_id, task_type, status, **kwargs: saved.append(
                (task_id, status, kwargs)
            ),
        )
        monkeypatch.setattr(
            task_run, 'make_cancel_check',
            lambda *a, **k: (lambda force=False: None, lambda: None),
        )
        monkeypatch.setattr(
            sync.registry, 'get_server',
            lambda server_id, conn=None: {
                'server_id': server_id, 'name': 'Nav', 'server_type': 'navidrome',
                'creds': {}, 'music_libraries': '',
            },
        )

        def fake_sweep_one(server, db, report, base, span, cancel, task_id=None,
                           full_refresh=False):
            report(f"Aligning {server['name']}: 3 tracks to match...", 50)
            return {
                'server_id': server['server_id'], 'matched': 2, 'unmapped': 3,
                'tier_counts': {},
            }

        monkeypatch.setattr(sync, '_sweep_one', fake_sweep_one)

        sync.sweep_server(
            'srv-1', task_id='sweep-1', conn=MagicMock(), parent_task_id='migration-1',
        )

        assert len(saved) == 4, 'opening write, start line, the sweep line, the final line'
        assert all(status == config.TASK_STATUS_RUNNING for _tid, status, _kw in saved), (
            'the reporter narrates and only narrates; the SUCCESS row is written by '
            'the queue from what sweep_server returns'
        )
        assert all(task_id == 'sweep-1' for task_id, _status, _kw in saved)
        assert [kw.get('parent_task_id') for _tid, _status, kw in saved] == [
            'migration-1', 'migration-1', 'migration-1', 'migration-1',
        ]

    def test_a_sweep_queued_by_a_migration_outlives_its_finished_parent(self, monkeypatch):
        from tasks import multiserver_sync as sync
        from tasks import task_run
        import config

        fake_flask_app = types.ModuleType('flask_app')
        fake_flask_app.app = Flask('sweep-after-migration')
        monkeypatch.setitem(sys.modules, 'flask_app', fake_flask_app)
        monkeypatch.setattr(task_run, 'save_task_status', lambda *a, **k: True)
        monkeypatch.setattr(task_run, '_open_check_connection', lambda: object())
        monkeypatch.setattr(
            task_run, '_read_task_statuses',
            lambda _conn, _ids: {
                'sweep-1': config.TASK_STATUS_RUNNING,
                'migration-1': config.TASK_STATUS_SUCCESS,
            },
        )
        monkeypatch.setattr(
            sync.registry, 'get_server',
            lambda server_id, conn=None: {
                'server_id': server_id, 'name': 'Nav', 'server_type': 'navidrome',
                'creds': {}, 'music_libraries': '',
            },
        )
        monkeypatch.setattr(
            sync, '_sweep_one',
            lambda server, db, report, base, span, cancel, task_id=None,
            full_refresh=False: {
                'server_id': server['server_id'], 'matched': 2, 'unmapped': 3,
                'tier_counts': {},
            },
        )

        result = sync.sweep_server(
            'srv-1', task_id='sweep-1', conn=MagicMock(), parent_task_id='migration-1',
        )

        assert result['matched'] == 2, (
            'the migration queues this alignment BEFORE it publishes its restart and '
            'finishes, so by the time a restarted worker claims it the parent row is '
            'SUCCESS; a sweep that treated a finished parent as a cancel would revoke '
            'itself on its first line and the artist ids the swap cleared would never '
            'be rebuilt, with nothing but an INFO line to say so'
        )

    def test_root_sweep_reports_a_null_parent_so_it_stays_its_own_root(self, monkeypatch):
        from tasks import multiserver_sync as sync

        fake_flask_app = types.ModuleType('flask_app')
        fake_flask_app.app = Flask('sweep-root-test')
        monkeypatch.setitem(sys.modules, 'flask_app', fake_flask_app)

        saved = []
        from tasks import task_run
        monkeypatch.setattr(
            task_run, 'save_task_status',
            lambda task_id, task_type, status, **kwargs: saved.append(kwargs),
        )

        report = task_run.make_task_reporter(
            'sweep-1', sync.SWEEP_TASK_TYPE, 'Starting alignment...', prefix='Sweep-srv-1',
        )
        report('Aligning...', 40)

        assert len(saved) == 2, 'the opening write, then the progress line'
        assert saved[-1].get('parent_task_id') is None
        assert saved[-1]['progress'] == 40
        assert saved[-1]['details']['message'] == 'Aligning...'
        assert saved[-1]['details']['status_message'] == 'Aligning...'

    def test_enqueue_server_alignment_queues_nothing_without_a_server(self, monkeypatch):
        from tasks import multiserver_sync as sync

        db = MagicMock()
        monkeypatch.setattr(sync, 'connect_raw', lambda: db)
        monkeypatch.setattr(
            sync.registry, 'get_default_server_id', lambda conn=None: None
        )
        called = []
        monkeypatch.setattr(
            taskqueue, 'enqueue', lambda *a, **k: called.append(1)
        )

        assert sync.enqueue_server_alignment() is None
        assert called == []

    def test_repeated_automatic_alignment_coalesces_into_one_live_root(self, monkeypatch):
        from tasks import multiserver_sync as sync

        cur = MagicMock()
        cur.__enter__.return_value = cur
        cur.fetchall.return_value = [('already-live',)]
        db = MagicMock()
        db.cursor.return_value = cur
        monkeypatch.setattr(sync, 'connect_raw', lambda: db)
        monkeypatch.setattr(
            sync.registry, 'get_default_server_id', lambda conn=None: 'srv-default'
        )
        enqueue = MagicMock()
        monkeypatch.setattr(taskqueue, 'enqueue', enqueue)

        assert sync.enqueue_server_alignment() == 'already-live'
        enqueue.assert_not_called()
        assert not any(
            call.args and str(call.args[0]).startswith('INSERT INTO task_status')
            for call in cur.execute.call_args_list
        )

    def test_dashboard_metrics_count_each_servers_analyzed_songs_locally(self, monkeypatch):
        import app_dashboard as dash

        monkeypatch.setattr(dash, '_table_exists', lambda cur, name: True)
        cur = MagicMock()
        cur.fetchall.return_value = [
            ('s1', 'Jellyfin', 'jellyfin', True, 188032, 188000),
            ('s2', 'PLEX', 'plex', False, 46, 46),
            ('s3', 'Fresh', 'navidrome', False, 0, 0),
        ]
        cur.fetchone.return_value = (188046,)
        rows = dash._collect_music_server_metrics(cur)
        assert rows[0]['unique_songs'] == 188000
        assert rows[0]['duplicate_copies'] == 32
        assert rows[0]['resolved'] == 188032
        assert rows[1]['unique_songs'] == 46
        assert rows[1]['duplicate_copies'] == 0
        assert rows[1]['resolved'] == 46
        assert all('server_songs' not in r for r in rows)

    def test_sweep_stores_server_track_count(self, monkeypatch):
        from tasks import multiserver_sync as sync

        target = [{'id': 'nav1', 'title': 't', 'artist': 'a', 'album': 'al', 'path': '/x.flac'}]
        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 1)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 1)
        monkeypatch.setattr(sync, '_iter_unmapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_iter_mapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: set())
        monkeypatch.setattr(sync, '_write_matches', lambda db, sid, result, paths=None: 0)
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', lambda *a, **k: target)
        stored = {}
        monkeypatch.setattr(
            sync, '_store_server_track_count',
            lambda db, sid, count: stored.update({sid: count}),
        )
        sync._sweep_one(
            {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None,
        )
        assert stored == {'s1': 1}

    def test_an_empty_fetch_from_a_mapped_server_fails_that_server_instead_of_counting_zero(
        self, monkeypatch
    ):
        from tasks import multiserver_sync as sync

        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 3)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 1)
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: {'nav1', 'nav2'})
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', lambda *a, **k: [])
        stored = {}
        monkeypatch.setattr(
            sync, '_store_server_track_count',
            lambda db, sid, count: stored.update({sid: count}),
        )
        pruned = []
        monkeypatch.setattr(
            sync, 'prune_stale_mappings',
            lambda db, sid, present, **k: pruned.append(sid) or 0,
        )

        with pytest.raises(RuntimeError, match=r'N1 returned no tracks while the catalogue still holds songs for it \(2 mapped\)'):
            sync._sweep_one(
                {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
                MagicMock(), lambda *a, **k: None, 5, 95, lambda: None, full_refresh=True,
            )

        assert stored == {}, 'a failed lookup must not overwrite the stored track count with 0'
        assert pruned == []

    def test_an_empty_fetch_from_the_unmapped_default_server_fails_it_too(self, monkeypatch):
        from tasks import multiserver_sync as sync

        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 3)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 3)
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: set())
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', lambda *a, **k: [])
        stored = {}
        monkeypatch.setattr(
            sync, '_store_server_track_count',
            lambda db, sid, count: stored.update({sid: count}),
        )

        with pytest.raises(RuntimeError, match='returned no tracks while the catalogue still holds songs'):
            sync._sweep_one(
                {'server_id': 's0', 'server_type': 'navidrome', 'name': 'Main', 'creds': {}, 'is_default': True},
                MagicMock(), lambda *a, **k: None, 5, 95, lambda: None, full_refresh=True,
            )

        assert stored == {}

    def test_a_small_fetch_still_prunes_with_no_ratio_guard(self, monkeypatch):
        from tasks import multiserver_sync as sync

        cursor = MagicMock()
        cursor.fetchone.return_value = (100,)
        cursor.rowcount = 0
        db = MagicMock()
        db.cursor.return_value = cursor
        staged = []
        monkeypatch.setattr(
            sync, "execute_values", lambda cur, sql, rows, **kw: staged.extend(rows)
        )

        sync.prune_stale_mappings(db, 's1', {str(i) for i in range(10)})

        assert len(staged) == 10
        assert any(
            'DELETE FROM track_server_map' in str(c.args[0])
            for c in cursor.execute.call_args_list
        )
        db.commit.assert_called_once()

    def test_an_empty_fetch_never_unbinds_the_server(self, monkeypatch):
        from tasks import multiserver_sync as sync

        cursor = MagicMock()
        cursor.rowcount = 0
        db = MagicMock()
        db.cursor.return_value = cursor
        staged = []
        monkeypatch.setattr(
            sync, "execute_values", lambda cur, sql, rows, **kw: staged.extend(rows)
        )

        assert sync.prune_stale_mappings(db, 's1', set()) == 0
        assert sync.prune_stale_mappings(db, 's1', {'', None}) == 0

        assert staged == []
        assert not any(
            'DELETE FROM track_server_map' in str(c.args[0])
            for c in cursor.execute.call_args_list
        ), 'an empty list is what a failed library lookup returns; it must not wipe the mappings'
        db.commit.assert_not_called()

    def test_a_real_prune_invalidates_the_paged_ivf_hyperbolic_and_neural_masks(self, monkeypatch):
        from tasks import multiserver_sync as sync

        cursor = MagicMock()
        cursor.fetchone.return_value = (2,)
        cursor.rowcount = 1
        db = MagicMock()
        db.cursor.return_value = cursor
        monkeypatch.setattr(sync, "execute_values", lambda cur, sql, rows, **kw: None)

        paged_calls = []
        hyperbolic_calls = []
        monkeypatch.setattr(
            "tasks.paged_ivf.invalidate_availability_cache",
            lambda server_id=None: paged_calls.append(server_id),
        )
        monkeypatch.setattr(
            "tasks.hyperbolic_index.invalidate_availability_cache",
            lambda server_id=None: hyperbolic_calls.append(server_id),
        )

        neural_calls = []
        monkeypatch.setattr(
            "tasks.neural_fingerprint_index.invalidate_availability_cache",
            lambda server_id=None: neural_calls.append(server_id),
        )

        removed = sync.prune_stale_mappings(db, 's1', {'a', 'b'})

        assert removed == 1
        assert paged_calls == ['s1']
        assert hyperbolic_calls == ['s1']
        assert neural_calls == ['s1']

    def test_a_noop_prune_invalidates_no_mask(self, monkeypatch):
        from tasks import multiserver_sync as sync

        cursor = MagicMock()
        cursor.fetchone.return_value = (2,)
        cursor.rowcount = 0
        db = MagicMock()
        db.cursor.return_value = cursor
        monkeypatch.setattr(sync, "execute_values", lambda cur, sql, rows, **kw: None)

        paged_calls = []
        hyperbolic_calls = []
        monkeypatch.setattr(
            "tasks.paged_ivf.invalidate_availability_cache",
            lambda server_id=None: paged_calls.append(server_id),
        )
        monkeypatch.setattr(
            "tasks.hyperbolic_index.invalidate_availability_cache",
            lambda server_id=None: hyperbolic_calls.append(server_id),
        )

        neural_calls = []
        monkeypatch.setattr(
            "tasks.neural_fingerprint_index.invalidate_availability_cache",
            lambda server_id=None: neural_calls.append(server_id),
        )

        removed = sync.prune_stale_mappings(db, 's1', {'a', 'b'})

        assert removed == 0
        assert paged_calls == []
        assert hyperbolic_calls == []
        assert neural_calls == []


class TestFirstRunSetupWizardServerApi:

    @staticmethod
    def _request_context(**kwargs):
        from flask import Flask

        return Flask('setup-wizard-test').test_request_context(
            '/api/servers', **kwargs
        )

    def test_mutations_allowed_while_setup_is_needed(self, monkeypatch):
        import app_music_servers as msrv
        import config
        from flask import g

        monkeypatch.setattr(config, 'AUTH_ENABLED', True, raising=False)
        with self._request_context():
            g.setup_needed = True
            assert msrv._is_admin_caller() is True
            assert msrv._forbid_non_admin() is None

    def test_mutations_forbidden_once_setup_is_complete(self, monkeypatch):
        import app_music_servers as msrv
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True, raising=False)
        with self._request_context():
            result = msrv._forbid_non_admin()
        assert result is not None
        assert result[1] == 403

    _SEED_ROW = {
        'server_id': 'seed', 'name': 'Jellyfin', 'server_type': 'jellyfin',
        'creds': {}, 'music_libraries': '', 'is_default': True,
    }
    _CONFIGURED_ROW = {
        'server_id': 'd1', 'name': 'Navidrome', 'server_type': 'navidrome',
        'creds': {'url': 'http://nd:4533', 'user': 'u', 'password': 'p'},
        'music_libraries': '', 'is_default': True,
    }

    def test_credential_less_seed_row_is_a_placeholder(self, monkeypatch):
        import app_music_servers as msrv

        monkeypatch.setattr(
            msrv.registry, 'get_default_server', lambda conn=None: self._SEED_ROW
        )
        assert msrv._placeholder_default() == self._SEED_ROW

    def test_configured_default_is_not_a_placeholder(self, monkeypatch):
        import app_music_servers as msrv

        monkeypatch.setattr(
            msrv.registry, 'get_default_server', lambda conn=None: self._CONFIGURED_ROW
        )
        assert msrv._placeholder_default() is None

    def _add_plex(self, monkeypatch, default_row, mapped=0):
        import app_music_servers as msrv
        from flask import g

        created = {
            'server_id': 'new', 'name': 'Plex', 'server_type': 'plex',
            'creds': {'url': 'http://plex:32400', 'token': 'tok'},
            'music_libraries': '', 'is_default': True,
        }
        added = {}
        deleted = []

        def fake_add(**kwargs):
            added.update(kwargs)
            return 'new'

        monkeypatch.setattr(msrv.registry, 'get_default_server', lambda conn=None: default_row)
        monkeypatch.setattr(msrv.registry, 'get_default_server_id', lambda conn=None: 'new')
        monkeypatch.setattr(msrv.registry, 'get_server_by_name', lambda name, conn=None: None)
        monkeypatch.setattr(msrv.registry, 'add_server', fake_add)
        monkeypatch.setattr(msrv.registry, 'get_server', lambda sid, conn=None: created)
        monkeypatch.setattr(msrv.registry, 'mapped_count', lambda sid, conn=None: mapped)
        monkeypatch.setattr(
            msrv.registry, 'delete_server',
            lambda sid, conn=None: deleted.append(sid) or True,
        )
        monkeypatch.setattr(msrv, '_apply_default_to_config', lambda: True)
        monkeypatch.setattr(msrv, '_enqueue_sweep', lambda *a, **k: 'sweep-1')

        with self._request_context(
            method='POST',
            json={
                'name': 'Plex', 'server_type': 'plex',
                'creds': {'url': 'http://plex:32400', 'token': 'tok'},
            },
        ):
            g.setup_needed = True
            _body, status = msrv.add_server()
        return added, deleted, status

    def test_first_real_server_replaces_and_removes_the_seed_row(self, monkeypatch):
        added, deleted, status = self._add_plex(monkeypatch, default_row=self._SEED_ROW)
        assert status == 201
        assert added['make_default'] is True
        assert deleted == ['seed']

    def test_seed_row_with_mappings_is_demoted_but_kept(self, monkeypatch):
        added, deleted, status = self._add_plex(
            monkeypatch, default_row=self._SEED_ROW, mapped=42
        )
        assert status == 201
        assert added['make_default'] is True
        assert deleted == []

    def test_added_server_stays_secondary_when_a_default_is_configured(self, monkeypatch):
        added, deleted, status = self._add_plex(
            monkeypatch, default_row=self._CONFIGURED_ROW
        )
        assert status == 201
        assert added['make_default'] is False
        assert deleted == []


class TestDefaultServerRestartAcknowledgement:
    def test_default_change_waits_for_restart_before_enqueuing_alignment(self, monkeypatch):
        import app_music_servers as msrv
        from flask import Flask

        events = []
        monkeypatch.setattr(msrv, '_forbid_non_admin', lambda: None)
        monkeypatch.setattr(
            msrv.registry, 'get_server',
            lambda server_id: {'server_id': server_id},
        )
        monkeypatch.setattr(
            msrv.registry, 'set_default', lambda server_id: events.append('registry')
        )
        monkeypatch.setattr(
            msrv, '_apply_default_to_config',
            lambda: events.append('restart-ack') or True,
        )
        monkeypatch.setattr(
            msrv, '_enqueue_sweep', lambda *a, **k: events.append('sweep') or 'sweep-1'
        )
        monkeypatch.setattr(msrv, 'servers_for_ui', lambda: {'servers': []})

        with Flask('default-order').test_request_context(method='POST'):
            response = msrv.set_default_server('s2')

        assert response.status_code == 200
        assert events == ['registry', 'restart-ack', 'sweep']

    def test_unacknowledged_restart_still_succeeds_warns_and_sweeps(self, monkeypatch):
        import app_music_servers as msrv
        from flask import Flask

        monkeypatch.setattr(msrv, '_forbid_non_admin', lambda: None)
        monkeypatch.setattr(
            msrv.registry, 'get_server',
            lambda server_id: {'server_id': server_id},
        )
        monkeypatch.setattr(msrv.registry, 'set_default', lambda server_id: None)
        monkeypatch.setattr(msrv, '_apply_default_to_config', lambda: False)
        sweep = MagicMock(return_value='sweep-1')
        monkeypatch.setattr(msrv, '_enqueue_sweep', sweep)
        monkeypatch.setattr(msrv, 'servers_for_ui', lambda: {'servers': []})

        with Flask('default-failure').test_request_context(method='POST'):
            response, status = msrv.set_default_server('s2')

        assert status == 200
        body = response.get_json()
        assert body['restart_acknowledged'] is False
        assert body['warning']
        sweep.assert_called_once()

    def test_the_default_change_never_waits_the_full_background_ack_deadline(
        self, monkeypatch
    ):
        import app_music_servers as msrv
        import restart_manager

        publish = MagicMock(return_value=True)
        monkeypatch.setattr(restart_manager, 'publish_restart_request', publish)
        monkeypatch.setattr(msrv.config, 'refresh_config', lambda: None)

        assert msrv._apply_default_to_config() is True

        waited = publish.call_args.kwargs['timeout_seconds']
        assert waited == restart_manager.CONTROL_ACK_ADVISORY_TIMEOUT_SECONDS
        assert waited <= 5.0


class TestSonicFingerprintDefaultsPerServer:

    @staticmethod
    def _call(monkeypatch, selected, server_row):
        import app_server_context
        import app_sonic_fingerprint as sf
        from flask import Flask
        from tasks.mediaserver import registry

        monkeypatch.setattr(
            app_server_context, 'resolve_request_server_id',
            lambda data=None: selected,
        )
        monkeypatch.setattr(registry, 'get_server', lambda sid, conn=None: server_row)
        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: server_row)

        app = Flask('sonic-defaults-test')
        with app.test_request_context('/api/config/defaults'):
            return sf.get_media_server_defaults().get_json()

    def test_selected_navidrome_secondary_describes_itself(self, monkeypatch):
        payload = self._call(
            monkeypatch,
            selected='s2',
            server_row={
                'server_id': 's2', 'name': 'Nav', 'server_type': 'navidrome',
                'creds': {'url': 'http://nd', 'user': 'bob', 'password': 'p'},
                'music_libraries': '', 'is_default': False,
            },
        )
        assert payload['server_type'] == 'navidrome'
        assert payload['default_user'] == 'bob'
        assert 'password' not in payload

    def test_selected_emby_secondary_returns_its_user_id(self, monkeypatch):
        payload = self._call(
            monkeypatch,
            selected='s3',
            server_row={
                'server_id': 's3', 'name': 'Emb', 'server_type': 'emby',
                'creds': {'url': 'http://emby', 'user_id': 'uid-9', 'token': 'secret'},
                'music_libraries': '', 'is_default': False,
            },
        )
        assert payload['server_type'] == 'emby'
        assert payload['default_user_id'] == 'uid-9'
        assert 'token' not in payload
        assert 'secret' not in str(payload)

    def test_no_selection_describes_the_default_server(self, monkeypatch):
        payload = self._call(
            monkeypatch,
            selected=None,
            server_row={
                'server_id': 'd1', 'name': 'Main', 'server_type': 'jellyfin',
                'creds': {'url': 'http://jf', 'user_id': 'uid-1', 'token': 't'},
                'music_libraries': '', 'is_default': True,
            },
        )
        assert payload['server_type'] == 'jellyfin'
        assert payload['default_user_id'] == 'uid-1'

    def test_registry_failure_falls_back_to_config(self, monkeypatch):
        import app_server_context
        import app_sonic_fingerprint as sf
        from flask import Flask
        from tasks.mediaserver import registry

        def boom(conn=None):
            raise RuntimeError('registry down')

        monkeypatch.setattr(
            app_server_context, 'resolve_request_server_id', lambda data=None: None
        )
        monkeypatch.setattr(registry, 'get_default_server', boom)
        monkeypatch.setattr(sf, 'MEDIASERVER_TYPE', 'jellyfin')
        monkeypatch.setattr(sf, 'JELLYFIN_USER_ID', 'cfg-user')

        app = Flask('sonic-defaults-test')
        with app.test_request_context('/api/config/defaults'):
            payload = sf.get_media_server_defaults().get_json()
        assert payload['server_type'] == 'jellyfin'
        assert payload['default_user_id'] == 'cfg-user'


class TestUseRequestServerBinding:
    DEFAULT_ROW = TestDefaultServerContextSelfHeal.DEFAULT_ROW
    SECONDARY_ROW = {
        'server_id': 's2', 'name': 'Nav', 'server_type': 'navidrome',
        'creds': {'url': 'http://nd', 'user': 'bob', 'password': 'p'},
        'music_libraries': '', 'is_default': False,
    }

    @classmethod
    def _patch_binding(cls, monkeypatch):
        from tasks.mediaserver import registry

        TestDefaultServerContextSelfHeal._patch_config(monkeypatch)
        monkeypatch.setattr(registry, 'get_db', lambda: MagicMock(), raising=False)
        monkeypatch.setattr(registry, 'get_default_server', lambda conn=None: dict(cls.DEFAULT_ROW))
        monkeypatch.setattr(
            registry, 'get_server',
            lambda sid, conn=None: dict(cls.SECONDARY_ROW) if sid == 's2' else None,
        )
        registry.invalidate_server_cache()

    @classmethod
    def _bound_id(cls, monkeypatch, selected):
        import app_server_context
        from flask import Flask
        from tasks.mediaserver import context

        cls._patch_binding(monkeypatch)
        monkeypatch.setattr(
            app_server_context, 'resolve_request_server_id', lambda data=None: selected
        )

        app = Flask('use-request-server-test')
        with app.test_request_context('/api/whatever'):
            with app_server_context.use_request_server() as yielded:
                return yielded, context.active_server_id()

    def test_explicitly_selecting_the_default_server_still_scopes_to_its_id(self, monkeypatch):
        assert self._bound_id(monkeypatch, 'def') == ('def', 'def')

    def test_selecting_a_secondary_server_scopes_to_that_server(self, monkeypatch):
        assert self._bound_id(monkeypatch, 's2') == ('s2', 's2')

    def test_no_selection_leaves_the_union_catalogue_unscoped(self, monkeypatch):
        assert self._bound_id(monkeypatch, None) == (None, None)

    def test_binding_a_vanished_server_id_raises_instead_of_scoping_to_default(self, monkeypatch):
        from tasks.mediaserver import registry

        self._patch_binding(monkeypatch)
        with pytest.raises(ValueError):
            registry.bind({'server_id': 'ghost'})


class TestPluginApiUseServerBinding:
    @classmethod
    def _bound_id(cls, monkeypatch, selected):
        from plugin import api as plugin_api
        from tasks.mediaserver import context

        TestUseRequestServerBinding._patch_binding(monkeypatch)

        with plugin_api.use_server(selected):
            return context.active_server_id()

    def test_explicitly_passing_the_default_server_id_still_scopes_to_it(self, monkeypatch):
        assert self._bound_id(monkeypatch, 'def') == 'def'

    def test_passing_a_secondary_server_scopes_to_that_server(self, monkeypatch):
        assert self._bound_id(monkeypatch, 's2') == 's2'

    def test_none_keeps_the_legacy_unscoped_default(self, monkeypatch):
        assert self._bound_id(monkeypatch, None) is None


class TestRegistrySeeding:

    @staticmethod
    def _cursor(existing=0, rows=None):
        cur = MagicMock()
        cur.fetchone.return_value = (existing,)
        cur.fetchall.return_value = rows or []
        cur.rowcount = 0
        cur.executed = []
        cur.execute.side_effect = lambda sql, params=None: cur.executed.append((sql, params))
        return cur

    def test_unconfigured_install_seeds_nothing(self, monkeypatch):
        import config
        import database

        monkeypatch.setattr(config, 'MEDIASERVER_TYPE', 'jellyfin', raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_URL', '', raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_USER_ID', '', raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_TOKEN', '', raising=False)

        cur = self._cursor(existing=0)
        database._seed_registry_from_legacy_config(cur)

        assert not any('INSERT INTO music_servers' in sql for sql, _p in cur.executed)

    def test_configured_legacy_install_is_migrated(self, monkeypatch):
        import config
        import database

        monkeypatch.setattr(config, 'MEDIASERVER_TYPE', 'jellyfin', raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_URL', 'http://jf:8096', raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_USER_ID', 'uid', raising=False)
        monkeypatch.setattr(config, 'JELLYFIN_TOKEN', 'tok', raising=False)

        cur = self._cursor(existing=0)
        database._seed_registry_from_legacy_config(cur)

        inserts = [p for sql, p in cur.executed if 'INSERT INTO music_servers' in sql]
        assert len(inserts) == 1
        assert inserts[0][2] == 'jellyfin'

    def test_existing_registry_is_never_reseeded(self, monkeypatch):
        import database

        cur = self._cursor(existing=1)
        database._seed_registry_from_legacy_config(cur)

        assert not any('INSERT INTO music_servers' in sql for sql, _p in cur.executed)

    def test_phantom_row_is_removed_at_boot(self):
        import database

        cur = self._cursor(rows=[('seed', 'Jellyfin', 'jellyfin', {})])
        database._drop_unconfigured_servers(cur)

        deletes = [(sql, p) for sql, p in cur.executed if 'DELETE FROM music_servers' in sql]
        assert len(deletes) == 1
        assert deletes[0][1] == (['seed'],)
        assert 'NOT EXISTS' in deletes[0][0]
        assert 'track_server_map' in deletes[0][0]

    def test_configured_rows_are_left_alone(self):
        import database

        cur = self._cursor(rows=[
            ('d1', 'Nav', 'navidrome',
             {'url': 'http://nd', 'user': 'u', 'password': 'p'}),
        ])
        database._drop_unconfigured_servers(cur)

        assert not any('DELETE FROM music_servers' in sql for sql, _p in cur.executed)


class TestDashboardHasNoLegacyScoreScan:
    def test_per_server_metrics_never_scan_score(self, monkeypatch):
        import app_dashboard as dash

        monkeypatch.setattr(dash, '_table_exists', lambda cur, name: True)

        def _boom(*a, **k):
            raise AssertionError('per-server metrics must not scan score')

        monkeypatch.setattr(dash, '_counted_or_none', _boom)
        cur = MagicMock()
        cur.fetchall.return_value = [('d1', 'Main', 'jellyfin', True, 40, 40)]
        cur.fetchone.return_value = (40,)

        rows = dash._collect_music_server_metrics(cur)

        assert rows[0]['resolved'] == 40
        assert not hasattr(dash, '_LEGACY_UNMAPPED_DONE')


class TestLyrionFolderFilterIsAnchored:
    def test_substring_of_a_folder_name_does_not_match(self):
        from tasks.mediaserver import lyrion

        song = {'FilePath': '/music/classic rock anthology/01.flac', 'url': ''}
        assert lyrion._song_in_target_paths(song, {'rock'}) is False

    def test_real_folder_matches(self):
        from tasks.mediaserver import lyrion

        song = {'FilePath': '/music/rock/band q/01.flac', 'url': ''}
        assert lyrion._song_in_target_paths(song, {'rock'}) is True

    def test_full_configured_path_matches(self):
        from tasks.mediaserver import lyrion

        song = {'FilePath': '/music/myfolder/x.flac', 'url': ''}
        assert lyrion._song_in_target_paths(song, {'/music/myfolder'}) is True


class TestLyrionPercentEncodedFolderFilter:
    ENCODED_TRACK_URL = (
        'file:///media/Fonoteca/_SACD/Jaco%20Pastorius/'
        'Jaco%20Pastorius%20-%20Truth%2C%20Liberty%20%26%20Soul%20(SACD)/07-Bluesette.dsf'
    )

    def _album_track_response(self, url):
        return {'titles_loop': [{'id': 193579, 'url': url}]}

    def test_album_matches_target_with_spaces(self, monkeypatch):
        from tasks.mediaserver import lyrion

        monkeypatch.setattr(
            lyrion,
            '_jsonrpc_request',
            lambda *args, **kwargs: self._album_track_response(self.ENCODED_TRACK_URL),
        )
        assert lyrion._album_has_tracks_in_target_path(193579, {'jaco pastorius'}) is True

    def test_album_matches_full_folder_path_target_with_spaces(self, monkeypatch):
        from tasks.mediaserver import lyrion

        monkeypatch.setattr(
            lyrion,
            '_jsonrpc_request',
            lambda *args, **kwargs: self._album_track_response(self.ENCODED_TRACK_URL),
        )
        target_paths = {'/media/fonoteca/_sacd/jaco pastorius'}
        assert lyrion._album_has_tracks_in_target_path(193579, target_paths) is True

    def test_album_does_not_match_another_artist_with_spaces(self, monkeypatch):
        from tasks.mediaserver import lyrion

        monkeypatch.setattr(
            lyrion,
            '_jsonrpc_request',
            lambda *args, **kwargs: self._album_track_response(self.ENCODED_TRACK_URL),
        )
        assert lyrion._album_has_tracks_in_target_path(193579, {'miles davis'}) is False

    def test_album_with_space_free_path_still_matches(self, monkeypatch):
        from tasks.mediaserver import lyrion

        url = 'file:///media/Fonoteca/Rock/Artist/Album/01.flac'
        monkeypatch.setattr(
            lyrion,
            '_jsonrpc_request',
            lambda *args, **kwargs: self._album_track_response(url),
        )
        assert lyrion._album_has_tracks_in_target_path(1, {'rock'}) is True
        assert lyrion._album_has_tracks_in_target_path(1, {'/media/fonoteca/rock'}) is True

    def test_path_is_under_decodes_percent_encoded_track_path(self):
        from tasks.mediaserver import lyrion

        track_path = 'file:///media/fonoteca/_sacd/jaco%20pastorius/07-bluesette.dsf'
        assert lyrion._path_is_under(track_path, '/media/fonoteca/_sacd/jaco pastorius') is True
        assert lyrion._path_is_under(track_path, 'jaco pastorius') is True
        assert lyrion._path_is_under(track_path, '/media/fonoteca/_sacd/miles davis') is False

    def test_song_in_target_paths_decodes_raw_url_field(self):
        from tasks.mediaserver import lyrion

        song = {'url': self.ENCODED_TRACK_URL, 'FilePath': ''}
        assert lyrion._song_in_target_paths(song, {'jaco pastorius'}) is True
        assert lyrion._song_in_target_paths(
            song, {'/media/fonoteca/_sacd/jaco pastorius'}
        ) is True
        assert lyrion._song_in_target_paths(song, {'miles davis'}) is False

    def test_target_paths_decode_percent_encoded_library_names(self, monkeypatch):
        from tasks.mediaserver import lyrion

        monkeypatch.setattr(
            lyrion.config, 'MUSIC_LIBRARIES', '/media/Fonoteca/_SACD/Jaco%20Pastorius'
        )
        assert lyrion._get_target_paths_for_filtering() == {
            '/media/fonoteca/_sacd/jaco pastorius'
        }


class TestServerParamCoercion:
    def test_int_server_id_reaches_the_registry_as_text_then_a_clean_400(self, monkeypatch):
        from flask import Flask
        import app_server_context as ctx
        from tasks.mediaserver import registry

        seen = []

        def record(value, conn=None):
            seen.append(value)
            return None

        monkeypatch.setattr(registry, 'get_server', record)
        monkeypatch.setattr(registry, 'get_server_by_name', record)

        app = Flask('server-param-test')
        with app.test_request_context('/api/x', method='POST', json={'server': 12345}):
            with pytest.raises(ValueError, match="Unknown server '12345'"):
                ctx.resolve_request_server_id()

        assert seen == ['12345', '12345']

    def test_structured_server_value_is_rejected(self):
        from flask import Flask
        import app_server_context as ctx

        app = Flask('server-param-test')
        with app.test_request_context('/api/x', method='POST', json={'server': ['a', 'b']}):
            with pytest.raises(ValueError):
                ctx.resolve_request_server_id()


class TestPlaylistGrouping:
    @staticmethod
    def _row(name, item_id, server_id):
        return {
            'playlist_name': name, 'item_id': item_id,
            'title': f'Title {item_id}', 'author': 'Artist', 'server_id': server_id,
        }

    @staticmethod
    def _servers(monkeypatch, servers):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'list_servers', lambda conn=None: servers)
        monkeypatch.setattr(
            registry, 'translate_ids',
            lambda ids, server_id, conn=None: {str(i): str(i) for i in ids},
        )

    def test_playlist_rows_group_per_server_with_default_first(self, monkeypatch):
        import app_server_context as ctx

        self._servers(monkeypatch, [
            {'server_id': 's1', 'name': 'One', 'is_default': True},
            {'server_id': 's2', 'name': 'Two', 'is_default': False},
        ])
        result = ctx.group_playlist_rows_by_server([
            self._row('Rock', 'i2', 's2'),
            self._row('Rock', 'i1', 's1'),
            self._row('Jazz', 'i3', 's2'),
        ])
        assert result['multi_server'] is True
        assert [g['server_name'] for g in result['servers']] == ['One', 'Two']
        assert result['servers'][0]['is_default'] is True
        assert list(result['servers'][0]['playlists']) == ['Rock']
        assert sorted(result['servers'][1]['playlists']) == ['Jazz', 'Rock']
        assert result['servers'][1]['playlists']['Jazz'] == [
            {'item_id': 'i3', 'title': 'Title i3', 'author': 'Artist'}
        ]

    def test_single_server_install_reports_multi_server_false(self, monkeypatch):
        import app_server_context as ctx

        self._servers(monkeypatch, [
            {'server_id': 's1', 'name': 'One', 'is_default': True},
        ])
        result = ctx.group_playlist_rows_by_server([self._row('Rock', 'i1', 's1')])
        assert result['multi_server'] is False
        assert [g['server_id'] for g in result['servers']] == ['s1']

    def test_servers_without_playlists_get_no_empty_group(self, monkeypatch):
        import app_server_context as ctx

        self._servers(monkeypatch, [
            {'server_id': 's1', 'name': 'One', 'is_default': True},
            {'server_id': 's2', 'name': 'Two', 'is_default': False},
        ])
        result = ctx.group_playlist_rows_by_server([self._row('Rock', 'i1', 's1')])
        assert [g['server_id'] for g in result['servers']] == ['s1']

    def test_rows_for_a_deleted_server_survive_under_their_stored_id(self, monkeypatch):
        import app_server_context as ctx

        self._servers(monkeypatch, [
            {'server_id': 's1', 'name': 'One', 'is_default': True},
            {'server_id': 's2', 'name': 'Two', 'is_default': False},
        ])
        result = ctx.group_playlist_rows_by_server([
            self._row('Rock', 'i1', 's1'),
            self._row('Old', 'i9', 'gone'),
        ])
        assert [g['server_id'] for g in result['servers']] == ['s1', 'gone']
        assert result['servers'][1]['server_name'] == 'gone'
        assert result['servers'][1]['is_default'] is False

    def test_null_server_rows_group_under_the_default_server_label(self, monkeypatch):
        import app_server_context as ctx

        self._servers(monkeypatch, [])
        result = ctx.group_playlist_rows_by_server([self._row('Rock', 'i1', None)])
        assert result['multi_server'] is False
        assert result['servers'][0]['server_name'] == 'default server'
        assert result['servers'][0]['server_id'] is None

    def test_known_server_item_ids_are_translated_to_provider_ids(self, monkeypatch):
        import app_server_context as ctx
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'list_servers', lambda conn=None: [
            {'server_id': 's1', 'name': 'One', 'is_default': True},
        ])
        monkeypatch.setattr(
            registry, 'translate_ids',
            lambda ids, server_id, conn=None: {'i1': 'prov1'},
        )
        result = ctx.group_playlist_rows_by_server([
            self._row('Rock', 'i1', 's1'),
            self._row('Rock', 'i2', 's1'),
        ])
        assert result['servers'][0]['playlists']['Rock'] == [
            {'item_id': 'prov1', 'title': 'Title i1', 'author': 'Artist'}
        ]

    def test_registry_failure_still_returns_every_row_grouped(self, monkeypatch):
        import app_server_context as ctx
        from tasks.mediaserver import registry

        def boom(conn=None):
            raise RuntimeError('registry down')

        monkeypatch.setattr(registry, 'list_servers', boom)
        result = ctx.group_playlist_rows_by_server([
            self._row('Rock', 'i1', 's1'),
            self._row('Jazz', 'i2', 's2'),
        ])
        grouped = {g['server_id']: g['playlists'] for g in result['servers']}
        assert set(grouped) == {'s1', 's2'}
        assert list(grouped['s1']) == ['Rock']
        assert list(grouped['s2']) == ['Jazz']


class TestSweepKeepsDuplicateFiles:
    def test_write_matches_maps_every_file_of_a_song(self, monkeypatch):
        from tasks import multiserver_sync

        written = {}
        monkeypatch.setattr(multiserver_sync.registry, 'upsert_track_maps',
                            lambda server_id, mapping, conn=None: written.update(mapping) or len(mapping))
        result = {
            'matches': {'fp_1': 'n-1'},
            'match_tiers': {'fp_1': 'path'},
            'extra_matches': {'n-2': 'fp_1'},
            'extra_match_tiers': {'n-2': 'path'},
        }
        count = multiserver_sync._write_matches(None, 'srv', result, {'n-1': '/a.flac', 'n-2': '/a copy.flac'})
        assert count == 2
        assert written == {'n-1': ('fp_1', 'path', '/a.flac'), 'n-2': ('fp_1', 'path', '/a copy.flac')}


class TestSweepRefusesWhileAPreviewRuns:
    def test_a_running_title_preview_blocks_a_sweep(self, monkeypatch):
        import app_music_servers

        preview = {'task_id': 'p1', 'task_type': 'naming_preview', 'status': 'RUNNING'}
        monkeypatch.setattr(
            app_music_servers, 'get_active_main_task',
            lambda task_type=None, **k: preview if task_type == 'naming_preview' else None,
        )
        assert app_music_servers._task_blocking_a_sweep() == preview


class TestSweepReadTransaction:
    def test_the_read_transaction_ends_before_the_catalogue_fetch(self, monkeypatch):
        from tasks import multiserver_sync as sync

        db = MagicMock()
        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 5)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 3)
        commits_at_fetch = []

        def fetch(*a, **k):
            commits_at_fetch.append(db.commit.call_count)
            raise RuntimeError('stop after the fetch starts')

        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', fetch)
        with pytest.raises(RuntimeError, match='stop after the fetch starts'):
            sync._sweep_one(
                {'server_id': 's1', 'server_type': 'navidrome', 'name': 'N1', 'creds': {}},
                db, lambda *a, **k: None, 5, 95, lambda: None,
            )
        assert commits_at_fetch and commits_at_fetch[0] >= 1, (
            'a whole-catalogue fetch takes minutes and must not keep a snapshot open'
        )


class TestProjectionWarning:
    def test_extra_credentials_bind_the_row_without_the_restart_warning(self, monkeypatch, caplog):
        import config
        from tasks.mediaserver import registry

        monkeypatch.setattr(config, 'MEDIASERVER_TYPE', 'lyrion', raising=False)
        monkeypatch.setattr(config, 'MUSIC_LIBRARIES', '', raising=False)
        monkeypatch.setattr(config, 'LYRION_URL', 'http://lms:9000', raising=False)
        registry.invalidate_server_cache()
        row = {'server_id': 'd', 'name': 'Lyrion', 'server_type': 'lyrion', 'music_libraries': '',
               'creds': {'url': 'http://lms:9000', 'user': 'admin', 'password': 'secret'}}
        with caplog.at_level('WARNING', logger=registry.logger.name):
            assert registry._default_context(row) == row
        assert 'Restart the process' not in caplog.text


class TestSweepKeepsDuplicatesOfMappedSongs:
    def test_the_sweep_maps_duplicate_copies_of_songs_already_mapped_on_the_server(self, monkeypatch):
        from tasks import multiserver_sync as sync

        mapped_song = {'item_id': 'fp_1', 'title': 'Song', 'author': 'A', 'album': 'Al', 'album_artist': 'A',
                       'file_path': None, 'file_paths': [], 'duration': 200.1}
        target = [
            {'id': 'known', 'title': 'Song', 'artist': 'A', 'album': 'Al', 'path': '/m/Song.flac', 'duration': 200.0},
            {'id': 'copy', 'title': 'Song', 'artist': 'A', 'album': 'Al', 'path': '/m/copy/Song.mp3', 'duration': 200.2},
        ]
        monkeypatch.setattr(sync, '_local_track_count', lambda conn: 1)
        monkeypatch.setattr(sync, 'unmapped_local_count', lambda conn, sid: 0)
        monkeypatch.setattr(sync, '_iter_unmapped_local_rows', lambda conn, sid, **k: iter([]))
        monkeypatch.setattr(sync, '_iter_mapped_local_rows', lambda conn, sid, **k: iter([[mapped_song]]))
        monkeypatch.setattr(sync, '_already_mapped_ids', lambda db, sid: {'known'})
        monkeypatch.setattr(sync.provider_probe, 'fetch_all_tracks', lambda *a, **k: [dict(t) for t in target])
        monkeypatch.setattr(sync, 'prune_stale_mappings', lambda *a, **k: 0)
        monkeypatch.setattr(sync, '_store_server_track_count', lambda *a, **k: None)
        monkeypatch.setattr(sync, '_stage_track_metadata', lambda *a, **k: None)
        monkeypatch.setattr(sync, '_refresh_mapped_metadata', lambda *a, **k: 0)
        monkeypatch.setattr(sync, '_write_artist_maps', lambda *a, **k: 0)
        written = []
        monkeypatch.setattr(sync, '_write_matches', lambda db, sid, result, paths=None: written.append(result))

        summary = sync._sweep_one(
            {'server_id': 's1', 'server_type': 'jellyfin', 'name': 'J', 'creds': {}},
            MagicMock(), lambda *a, **k: None, 5, 95, lambda: None, full_refresh=True,
        )

        assert [r['extra_matches'] for r in written] == [{'copy': 'fp_1'}]
        assert summary['duplicate_files'] == 1

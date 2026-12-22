# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the app_auth before-request guard and user hashing.

Drives the JWT-cookie and bearer-token checks, admin-path enforcement, and
the create/verify user helpers with mocked persistence.

Main Features:
* JWT cookie sessions validated against the user row: unknown user,
  missing claims, stale iat after a password change, and DB-role authority.
* Bearer compare_digest checks and admin-path 403 or login redirect.
* current_password confirmation gates on password change and delete
  endpoints, with the bearer exemption and self-change cookie re-issue.
* Argon2 create/verify roundtrip with empty, invalid-role, and duplicate guards.
* SSO accounts: the marker never reaches argon2, no password change or
  confirmation for them, the session flag, and the open SSO routes.
"""

import datetime
from unittest.mock import MagicMock

import jwt as pyjwt
import pytest
from flask import Flask, Blueprint, g

import app_auth


def _token(secret, sub='alice', role='user', iat_offset_seconds=0, **extra):
    now = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
        seconds=iat_offset_seconds
    )
    payload = {'sub': sub, 'role': role, 'iat': now, 'exp': now + datetime.timedelta(hours=1)}
    payload.update(extra)
    for key, value in list(payload.items()):
        if value is None:
            del payload[key]
    return pyjwt.encode(payload, secret, algorithm='HS256')


def _session_row(username='alice', role='user', password_changed_at=None, disabled=False):
    return {
        'username': username,
        'role': role,
        'password_changed_at': password_changed_at,
        'disabled': disabled,
    }


@pytest.fixture
def app():
    app = Flask(__name__)
    app.add_url_rule('/login', 'login_page', lambda: 'login')
    dash = Blueprint('dashboard_bp', __name__)
    dash.add_url_rule('/dashboard', 'dashboard_page', lambda: 'dash')
    app.register_blueprint(dash)
    return app


class _RecordingHasher:
    STORED = '$argon2id$stored-hash'
    DECOY = '$argon2id$decoy-hash'

    def __init__(self):
        self.hashed = []
        self.verified = []

    def hash(self, password):
        self.hashed.append(password)
        return self.DECOY

    def verify(self, stored, password):
        import argon2

        self.verified.append(stored)
        raise argon2.exceptions.VerifyMismatchError()


def _fake_db(fetchone=None):
    cur = MagicMock()
    cur.__enter__ = lambda self: self
    cur.__exit__ = lambda self, *a: None
    cur.fetchone.return_value = fetchone
    db = MagicMock()
    db.cursor.return_value = cur
    return db, cur


class TestCheckAuthNeededJwt:
    def test_auth_disabled_passes_as_admin(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', False)
        with app.test_request_context('/api/foo'):
            result = app_auth.check_auth_needed('secret')
            assert result is None
            assert g.auth_role == 'admin'

    def test_valid_token_sets_role_and_user(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: _session_row(username=u))
        secret = 'unit-secret'
        token = _token(secret)
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is None
            assert g.auth_role == 'user'
            assert g.auth_user == 'alice'
            assert g.auth_method == 'session'

    def test_db_role_wins_over_token_role_claim(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        monkeypatch.setattr(
            app_auth, 'get_session_user', lambda u: _session_row(username=u, role='user')
        )
        secret = 'unit-secret'
        token = _token(secret, role='admin')
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is None
            assert g.auth_role == 'user'

    def test_token_without_sub_rejected(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: _session_row(username=u))
        secret = 'unit-secret'
        token = _token(secret, sub=None)
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401

    def test_token_without_iat_rejected(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: _session_row(username=u))
        secret = 'unit-secret'
        token = pyjwt.encode({'sub': 'alice', 'role': 'user'}, secret, algorithm='HS256')
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401

    def test_token_for_unknown_user_rejected(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: None)
        secret = 'unit-secret'
        token = _token(secret)
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401

    def test_token_for_disabled_user_rejected(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        monkeypatch.setattr(
            app_auth,
            'get_session_user',
            lambda u: _session_row(username=u, disabled=True),
        )
        secret = 'unit-secret'
        token = _token(secret)
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401

    def test_token_issued_before_password_change_rejected(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        changed_at = (
            datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=60)
        ).replace(microsecond=0, tzinfo=None)
        monkeypatch.setattr(
            app_auth,
            'get_session_user',
            lambda u: _session_row(username=u, password_changed_at=changed_at),
        )
        secret = 'unit-secret'
        stale = _token(secret, iat_offset_seconds=-120)
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={stale}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401
        fresh = _token(secret)
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={fresh}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is None
            assert g.auth_user == 'alice'

    def test_db_error_fails_closed(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')

        def boom(_):
            raise RuntimeError("db down")

        monkeypatch.setattr(app_auth, 'get_session_user', boom)
        secret = 'unit-secret'
        token = _token(secret)
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401

    def test_absurd_iat_fails_closed_not_500(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        changed_at = (
            datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=60)
        ).replace(microsecond=0, tzinfo=None)
        monkeypatch.setattr(
            app_auth,
            'get_session_user',
            lambda u: _session_row(username=u, password_changed_at=changed_at),
        )
        secret = 'unit-secret'
        now = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
        token = pyjwt.encode(
            {'sub': 'alice', 'role': 'user', 'iat': -(10 ** 25), 'exp': now + 3600},
            secret,
            algorithm='HS256',
        )
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401

    def test_iat_equal_to_changed_at_is_accepted_one_second_earlier_rejected(
        self, app, monkeypatch
    ):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        changed_at = (
            datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=60)
        ).replace(microsecond=0, tzinfo=None)
        monkeypatch.setattr(
            app_auth,
            'get_session_user',
            lambda u: _session_row(username=u, password_changed_at=changed_at),
        )
        secret = 'unit-secret'
        epoch = int(changed_at.replace(tzinfo=datetime.timezone.utc).timestamp())
        same_second = pyjwt.encode(
            {'sub': 'alice', 'role': 'user', 'iat': epoch, 'exp': epoch + 3600},
            secret,
            algorithm='HS256',
        )
        with app.test_request_context(
            '/api/foo', headers={'Cookie': f'audiomuse_jwt={same_second}'}
        ):
            result = app_auth.check_auth_needed(secret)
            assert result is None
        one_before = pyjwt.encode(
            {'sub': 'alice', 'role': 'user', 'iat': epoch - 1, 'exp': epoch + 3600},
            secret,
            algorithm='HS256',
        )
        with app.test_request_context(
            '/api/foo', headers={'Cookie': f'audiomuse_jwt={one_before}'}
        ):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401

    def test_empty_secret_rejects_present_cookie(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        token = pyjwt.encode({'sub': 'x', 'role': 'admin'}, 'whatever', algorithm='HS256')
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed('')
            assert result is not None
            assert result[1] == 401

    def test_tampered_token_is_unauthorized(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        secret = 'unit-secret'
        token = pyjwt.encode({'sub': 'alice', 'role': 'user'}, secret, algorithm='HS256') + 'tamper'
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            result = app_auth.check_auth_needed(secret)
            assert result is not None
            assert result[1] == 401


class TestSessionLogoutRevocation:
    def _app(self):
        flask_app = Flask(__name__)
        flask_app.add_url_rule('/login', 'login_page', lambda: 'login')
        flask_app.add_url_rule('/logout', 'logout_endpoint', app_auth.logout_endpoint, methods=['POST'])
        return flask_app

    def test_issued_sessions_carry_a_unique_jti(self):
        secret = 'unit-secret'
        first = pyjwt.decode(app_auth._issue_session_token('alice', 'user', secret), secret, algorithms=['HS256'])
        second = pyjwt.decode(app_auth._issue_session_token('alice', 'user', secret), secret, algorithms=['HS256'])
        assert first['jti'] and second['jti']
        assert first['jti'] != second['jti']

    def test_a_revoked_jti_is_rejected(self, monkeypatch):
        import config

        secret = 'unit-secret'
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: _session_row(username=u))
        token = app_auth._issue_session_token('alice', 'user', secret)
        db, cur = _fake_db()
        cur.fetchone.return_value = (1,)
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        assert app_auth._session_from_token(token, secret) is None
        sql, params = cur.execute.call_args.args
        assert 'app_config' in sql
        assert params[0].startswith(config.SESSION_REVOKED_KEY_PREFIX)

    def test_a_token_without_a_revocation_row_remains_valid(self, monkeypatch):
        secret = 'unit-secret'
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: _session_row(username=u))
        token = app_auth._issue_session_token('alice', 'user', secret)
        db, cur = _fake_db()
        cur.fetchone.return_value = None
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        assert app_auth._session_from_token(token, secret) == ('alice', 'user', False)

    def test_tokens_without_a_jti_skip_the_revocation_lookup(self, monkeypatch):
        secret = 'unit-secret'
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: _session_row(username=u))
        monkeypatch.setattr(app_auth, '_get_db', lambda: pytest.fail('legacy tokens have no jti to look up'))
        token = _token(secret, sub='alice')
        assert app_auth._session_from_token(token, secret) == ('alice', 'user', False)

    def test_logout_records_the_cookie_jti(self, monkeypatch):
        import config

        secret = 'unit-secret'
        monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: secret)
        token = app_auth._issue_session_token('alice', 'user', secret)
        jti = pyjwt.decode(token, secret, algorithms=['HS256'])['jti']
        db, cur = _fake_db()
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        client = self._app().test_client()
        client.set_cookie('audiomuse_jwt', token)
        response = client.post('/logout')
        assert response.status_code == 302
        inserts = [call.args for call in cur.execute.call_args_list if call.args[0].startswith('INSERT')]
        assert inserts[0][1][0] == config.SESSION_REVOKED_KEY_PREFIX + jti
        db.commit.assert_called_once_with()

    def test_logout_without_a_cookie_does_not_write_revocations(self, monkeypatch):
        monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: 'unit-secret')
        monkeypatch.setattr(app_auth, '_get_db', lambda: pytest.fail('no cookie, no revocation write'))
        response = self._app().test_client().post('/logout')
        assert response.status_code == 302

    def test_logout_still_clears_the_cookie_when_storage_fails(self, monkeypatch):
        secret = 'unit-secret'
        monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: secret)
        token = app_auth._issue_session_token('alice', 'user', secret)

        def db_down():
            raise RuntimeError('database unavailable')

        monkeypatch.setattr(app_auth, '_get_db', db_down)
        client = self._app().test_client()
        client.set_cookie('audiomuse_jwt', token)
        response = client.post('/logout')
        assert response.status_code == 302
        assert 'audiomuse_jwt=;' in response.headers.get('Set-Cookie', '')


class TestOidcSidFallbackRevocation:
    def test_subject_and_sid_logout_also_records_the_sidless_key(self, monkeypatch):
        import config

        issuer, client = 'https://idp/', 'client'
        marker = app_auth.sso_password_marker(issuer, 'subject-1')
        db, cur = _fake_db()
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        app_auth.record_oidc_logout(issuer, client, 'subject-1', 'sid-1', 123)
        stored = [
            call.args[1][0] for call in cur.execute.call_args_list
            if call.args[0].startswith('INSERT')
        ]
        assert stored == [
            config.OIDC_REVOCATION_KEY_PREFIX
            + app_auth._oidc_revocation_key(issuer, client, marker, 'sid-1'),
            config.OIDC_REVOCATION_KEY_PREFIX
            + app_auth._oidc_sidless_key(issuer, client, marker),
        ]

    def test_a_session_without_sid_checks_the_sidless_key(self):
        import config

        issuer, client = 'https://idp/', 'client'
        marker = app_auth.sso_password_marker(issuer, 'subject-1')
        session = {'issuer': issuer, 'client_id': client, 'marker': marker, 'sid': '', 'iat': 10}
        db, cur = _fake_db()
        assert app_auth._oidc_session_revoked(cur, session) is False
        _, params = cur.execute.call_args.args
        assert params[1] == [
            config.OIDC_REVOCATION_KEY_PREFIX
            + app_auth._oidc_revocation_key(issuer, client, marker, ''),
            config.OIDC_REVOCATION_KEY_PREFIX
            + app_auth._oidc_sidless_key(issuer, client, marker),
        ]

    def test_a_session_with_sid_does_not_check_the_sidless_key(self):
        import config

        issuer, client = 'https://idp/', 'client'
        marker = app_auth.sso_password_marker(issuer, 'subject-1')
        session = {'issuer': issuer, 'client_id': client, 'marker': marker, 'sid': 'sid-1', 'iat': 10}
        db, cur = _fake_db()
        assert app_auth._oidc_session_revoked(cur, session) is False
        _, params = cur.execute.call_args.args
        assert params[1] == [
            config.OIDC_REVOCATION_KEY_PREFIX
            + app_auth._oidc_revocation_key(issuer, client, marker, ''),
        ]
        assert params[3] == [
            config.OIDC_REVOCATION_KEY_PREFIX
            + app_auth._oidc_revocation_key(issuer, client, '', 'sid-1'),
            config.OIDC_REVOCATION_KEY_PREFIX
            + app_auth._oidc_revocation_key(issuer, client, marker, 'sid-1'),
        ]


class TestConfirmPasswordErrorUnit:
    def test_verifies_the_acting_user(self, app, monkeypatch):
        calls = []

        def fake_verify(username, password):
            calls.append((username, password))
            return 'admin'

        monkeypatch.setattr(app_auth, 'verify_additional_user', fake_verify)
        with app.test_request_context('/api/users/5/password'):
            g.auth_user, g.auth_method = 'root', 'session'
            assert app_auth._confirm_password_error({'current_password': 'pw'}) is None
        assert calls == [('root', 'pw')]

    def test_wrong_password_reports_incorrect(self, app, monkeypatch):
        monkeypatch.setattr(app_auth, 'verify_additional_user', lambda u, p: None)
        with app.test_request_context('/api/users/5/password'):
            g.auth_user, g.auth_method = 'root', 'session'
            err = app_auth._confirm_password_error({'current_password': 'bad'})
        assert 'incorrect' in err.lower()

    @pytest.mark.parametrize('data', [None, {}, {'current_password': ''}, {'current_password': 5}])
    def test_missing_password_is_required_without_verify_call(self, app, monkeypatch, data):
        def fake_verify(username, password):
            raise AssertionError("must not verify")

        monkeypatch.setattr(app_auth, 'verify_additional_user', fake_verify)
        with app.test_request_context('/api/users/5/password'):
            g.auth_user, g.auth_method = 'root', 'session'
            err = app_auth._confirm_password_error(data)
        assert 'required' in err.lower()

    def test_session_without_username_is_required(self, app, monkeypatch):
        monkeypatch.setattr(app_auth, 'verify_additional_user', lambda u, p: 'admin')
        with app.test_request_context('/api/users/5/password'):
            g.auth_user, g.auth_method = None, 'session'
            err = app_auth._confirm_password_error({'current_password': 'pw'})
        assert 'required' in err.lower()

    def test_bearer_is_exempt_without_verify_call(self, app, monkeypatch):
        def fake_verify(username, password):
            raise AssertionError("must not verify")

        monkeypatch.setattr(app_auth, 'verify_additional_user', fake_verify)
        with app.test_request_context('/api/users/5'):
            g.auth_user, g.auth_method = None, 'bearer'
            assert app_auth._confirm_password_error({}) is None


class TestCheckAuthNeededBearer:
    def test_bearer_uses_compare_digest(self, app, monkeypatch):
        import config
        import secrets as _secrets

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', 'tok-123')
        calls = []
        real = _secrets.compare_digest

        def spy(a, b):
            calls.append((a, b))
            return real(a, b)

        monkeypatch.setattr(app_auth.secrets, 'compare_digest', spy)
        with app.test_request_context('/api/foo', headers={'Authorization': 'Bearer tok-123'}):
            result = app_auth.check_auth_needed('s')
            assert result is None
            assert g.auth_role == 'admin'
            assert g.auth_method == 'bearer'
        assert (b'tok-123', b'tok-123') in calls

    def test_bearer_wrong_token_rejected(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', 'tok-123')
        with app.test_request_context('/api/foo', headers={'Authorization': 'Bearer nope'}):
            result = app_auth.check_auth_needed('s')
            assert result is not None
            assert result[1] == 401

    def test_bearer_ignored_when_api_token_unset(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'API_TOKEN', '')
        with app.test_request_context('/api/foo', headers={'Authorization': 'Bearer anything'}):
            result = app_auth.check_auth_needed('s')
            assert result is not None
            assert result[1] == 401


class TestAdminPathEnforcement:
    def test_non_admin_gets_403_on_admin_api(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        with app.test_request_context('/api/analysis/start'):
            g.auth_role = 'user'
            result = app_auth.check_admin_needed()
        assert result is not None
        assert result[1] == 403

    def test_admin_passes_admin_api(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        with app.test_request_context('/api/analysis/start'):
            g.auth_role = 'admin'
            result = app_auth.check_admin_needed()
        assert result is None

    def test_non_admin_page_redirects(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        with app.test_request_context('/analysis'):
            g.auth_role = 'user'
            result = app_auth.check_admin_needed()
        assert result is not None
        assert result.status_code == 302

    def test_users_path_not_admin_gated(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        with app.test_request_context('/api/users'):
            g.auth_role = 'user'
            result = app_auth.check_admin_needed()
        assert result is None

    @pytest.mark.parametrize(
        'path,expected',
        [
            ('/setup', True),
            ('/api/setup', True),
            ('/api/migration/session/start', True),
            ('/api/analysis', True),
            ('/api/analysis/exclusions/clear', True),
            ('/api/clustering', True),
            ('/api/cron', True),
            ('/api/backup', True),
            ('/api/cancel/abc-123', True),
            ('/api/rebuild_map_cache', True),
            ('/api/clap/cache/refresh', True),
            ('/api/lyrics/cache/refresh', True),
            ('/api/sem_grove/cache/refresh', True),
            ('/api/users', False),
            ('/api/anchors', False),
            ('/api/anchors/5', False),
            ('/api/clap/search', False),
            ('/api/clap/search_by_song', False),
            ('/api/clap/warmup', False),
            ('/chat/api/create_playlist', False),
            ('/dashboard', False),
            ('/login', False),
            ('/', False),
        ],
    )
    def test_is_admin_path_matrix(self, path, expected):
        assert app_auth.is_admin_path(path) is expected


class TestSetupBarrierAllowsSetupApiSubtree:
    @pytest.mark.parametrize(
        'path,allowed',
        [
            ('/api/setup', True),
            ('/api/setup/plex/pin', True),
            ('/api/setup/plex/pin/12345', True),
            ('/api/setup/providers/libraries', True),
            ('/api/setup/lyrics-api/analyze', True),
            ('/api/servers', True),
            ('/api/servers/test', True),
            ('/api/servers/libraries', True),
            ('/api/servers/align', True),
            ('/api/servers/abc123/default', True),
            ('/api/status/task-1', True),
            ('/api/cancel/task-1', True),
            ('/api/analysis/start', False),
            ('/api/playlists', False),
        ],
    )
    def test_setup_api_subtree_reachable_during_first_run(self, app, monkeypatch, path, allowed):
        monkeypatch.setattr(app_auth, 'setup_status', lambda: (True, None))
        with app.test_request_context(path):
            result = app_auth.auth_setup_barrier()
        if allowed:
            assert result is None
        else:
            assert result is not None
            assert result[1] == 403

    def test_setup_needed_flag_is_exposed_to_handlers(self, app, monkeypatch):
        from flask import g

        monkeypatch.setattr(app_auth, 'setup_status', lambda: (True, None))
        with app.test_request_context('/api/servers'):
            assert app_auth.auth_setup_barrier() is None
            assert g.setup_needed is True

    def test_no_setup_flag_once_setup_is_complete_and_both_checks_run_in_order(
        self, app, monkeypatch
    ):
        from flask import g

        calls = []
        monkeypatch.setattr(app_auth, 'setup_status', lambda: (False, None))
        monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: 'jwt-secret-abc')
        monkeypatch.setattr(
            app_auth,
            'check_auth_needed',
            lambda secret: calls.append(('auth', secret)),
        )
        monkeypatch.setattr(app_auth, 'check_admin_needed', lambda: calls.append(('admin',)))
        with app.test_request_context('/api/servers'):
            assert app_auth.auth_setup_barrier() is None
            assert getattr(g, 'setup_needed', False) is False
        assert calls == [('auth', 'jwt-secret-abc'), ('admin',)]

    def test_auth_rejection_is_returned_without_reaching_the_admin_check(self, app, monkeypatch):
        calls = []
        monkeypatch.setattr(app_auth, 'setup_status', lambda: (False, None))
        monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: 'jwt-secret-abc')

        def _auth(secret):
            calls.append('auth')
            return 'unauthorized-sentinel', 401

        def _admin():
            calls.append('admin')
            return 'forbidden-sentinel', 403

        monkeypatch.setattr(app_auth, 'check_auth_needed', _auth)
        monkeypatch.setattr(app_auth, 'check_admin_needed', _admin)
        with app.test_request_context('/api/servers'):
            assert app_auth.auth_setup_barrier() == ('unauthorized-sentinel', 401)
        assert calls == ['auth']

    def _unreadable_admin_count(self, monkeypatch, error):
        import config as _cfg
        from tasks.setup_manager import SetupManager

        monkeypatch.setattr(SetupManager, '_is_valid_server_config', lambda self, cfg: True)
        monkeypatch.setattr(_cfg, 'AUTH_ENABLED', True)

        def _count():
            raise error

        monkeypatch.setattr(app_auth, 'count_admin_users', _count)

    def test_a_lost_database_answers_503_not_setup_required(self, app, monkeypatch):
        operational_error = type('OperationalError', (Exception,), {'__module__': 'psycopg2'})
        self._unreadable_admin_count(monkeypatch, operational_error('server closed the connection'))

        with app.test_request_context('/api/last_task'):
            response, status = app_auth.auth_setup_barrier()
            body = response.get_json()
        with app.test_request_context('/dashboard'):
            page = app_auth.auth_setup_barrier()

        assert status == 503, (
            'a database outage used to answer every API call with 403 "Setup required" and '
            'send every page to the setup wizard, as if the install had been wiped'
        )
        assert body['error_code'] == 4001
        assert 'server closed' not in str(body)
        assert page.status_code == 503
        assert page.mimetype == 'text/plain'

    @pytest.mark.parametrize('path', ['/chat/api/chatPlaylist', '/external/get_score'])
    def test_a_lost_database_answers_json_on_every_json_api_prefix(self, app, monkeypatch, path):
        operational_error = type('OperationalError', (Exception,), {'__module__': 'psycopg2'})
        self._unreadable_admin_count(monkeypatch, operational_error('server closed the connection'))

        with app.test_request_context(path):
            response, status = app_auth.auth_setup_barrier()
            body = response.get_json()

        assert status == 503, (
            'the chat page and external integrations call response.json(); a text/plain '
            '503 hid the structured outage from them'
        )
        assert body['error_code'] == 4001

    def test_the_outage_comes_back_from_the_same_call_that_saw_it(self, monkeypatch):
        operational_error = type('OperationalError', (Exception,), {'__module__': 'psycopg2'})
        failure = operational_error('down')
        self._unreadable_admin_count(monkeypatch, failure)

        with Flask(__name__).test_request_context('/'):
            assert app_auth.setup_status() == (True, failure)
            assert app_auth.check_setup_needed() is True
            assert not hasattr(g, 'setup_check_error'), (
                'a yes/no check must not leave the failure behind on flask.g for a later '
                'caller to pick up'
            )

    def test_a_missing_users_table_still_opens_the_setup_wizard(self, app, monkeypatch):
        from flask import g

        database_error = type('DatabaseError', (Exception,), {'__module__': 'psycopg2'})
        self._unreadable_admin_count(monkeypatch, database_error('relation does not exist'))

        with app.test_request_context('/api/servers'):
            assert app_auth.auth_setup_barrier() is None
            assert g.setup_needed is True

    def test_admin_rejection_is_returned_when_auth_passes(self, app, monkeypatch):
        monkeypatch.setattr(app_auth, 'setup_status', lambda: (False, None))
        monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: 'jwt-secret-abc')
        monkeypatch.setattr(app_auth, 'check_auth_needed', lambda secret: None)
        monkeypatch.setattr(app_auth, 'check_admin_needed', lambda: ('forbidden-sentinel', 403))
        with app.test_request_context('/api/servers'):
            assert app_auth.auth_setup_barrier() == ('forbidden-sentinel', 403)


class TestPasswordHashingUnit:
    def test_create_user_stores_argon2_hash(self, monkeypatch):
        db, cur = _fake_db(fetchone=(1,))
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        ok, err = app_auth.create_additional_user('alice', 'pw-secret', 'user')
        assert ok is True
        assert err is None
        params = cur.execute.call_args[0][1]
        assert params[0] == 'alice'
        assert params[1].startswith('$argon2')
        assert params[2] == 'user'
        assert params[1] != 'pw-secret'

    def test_create_user_rejects_empty_username(self):
        ok, err = app_auth.create_additional_user('', 'pw', 'user')
        assert ok is False
        assert 'Username' in err

    def test_create_user_rejects_empty_password(self):
        ok, err = app_auth.create_additional_user('bob', '', 'user')
        assert ok is False
        assert 'Password' in err

    def test_create_user_rejects_invalid_role(self):
        ok, err = app_auth.create_additional_user('bob', 'pw', 'superuser')
        assert ok is False
        assert 'role' in err.lower()

    @pytest.mark.parametrize(
        'username',
        [
            'ad\nmin', 'ad\tmin', 'evil\u202egnp.exe', 'adm\u200bin', 'adm\u200din', 'admin\ufeff',
            'admin\u00ad', 'ad\u2028min', 'admin\u3164', 'admin\ufe0f', 'admin\U000e0041', '\ud800admin',
        ],
        ids=[
            'newline', 'tab', 'rtl-override', 'zero-width-space', 'zero-width-joiner', 'bom',
            'soft-hyphen', 'line-separator', 'hangul-filler', 'variation-selector', 'tag-letter', 'lone-surrogate',
        ],
    )
    @pytest.mark.parametrize('create', ['local', 'wizard'])
    def test_an_invisible_character_is_refused_before_hashing_and_the_database(self, monkeypatch, username, create):
        monkeypatch.setattr(app_auth, '_get_db', lambda: pytest.fail('a refused username must not reach the database'))
        monkeypatch.setattr(app_auth, '_get_password_hasher', lambda: pytest.fail('a refused username must not be hashed'))
        if create == 'local':
            ok, err = app_auth.create_additional_user(username, 'pw', 'user')
        else:
            ok, err = app_auth.upsert_admin_user(username, 'pw')
        assert (ok, err) == (False, app_auth.USERNAME_INVISIBLE_MESSAGE)

    @pytest.mark.parametrize('create', ['local', 'wizard'])
    def test_a_too_long_username_keeps_its_message(self, monkeypatch, create):
        monkeypatch.setattr(app_auth, '_get_db', lambda: pytest.fail('a refused username must not reach the database'))
        if create == 'local':
            assert app_auth.create_additional_user('x' * 129, 'pw', 'user') == (False, 'Username is too long.')
        else:
            assert app_auth.upsert_admin_user('x' * 129, 'pw') == (False, 'Username is too long.')

    @pytest.mark.parametrize(
        'username',
        ['Jos\u00e9', 'Zo\u00eb Ann', '\u5c71\u7530', '\u0395\u03bb\u03ad\u03bd\u03b7', "o'brien", 'ana-maria_2', 'x' * 128],
        ids=['accent', 'space', 'cjk', 'greek', 'apostrophe', 'punctuation', 'max-length'],
    )
    def test_ordinary_international_names_are_still_created(self, monkeypatch, username):
        db, cur = _fake_db(fetchone=(1,))
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        assert app_auth.create_additional_user(username, 'pw', 'user') == (True, None)
        assert cur.execute.call_args[0][1][0] == username

    def test_duplicate_username_returns_error(self, monkeypatch):
        db, cur = _fake_db(fetchone=None)
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        ok, err = app_auth.create_additional_user('alice', 'pw', 'user')
        assert ok is False
        assert 'exists' in err.lower()

    def test_verify_accepts_correct_password(self, monkeypatch):
        from argon2 import PasswordHasher

        stored = PasswordHasher().hash('correct-horse')
        db, cur = _fake_db(fetchone=(stored, 'admin', False))
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        assert app_auth.verify_additional_user('alice', 'correct-horse') == 'admin'

    def test_verify_rejects_wrong_password(self, monkeypatch):
        from argon2 import PasswordHasher

        stored = PasswordHasher().hash('correct-horse')
        db, cur = _fake_db(fetchone=(stored, 'admin', False))
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        assert app_auth.verify_additional_user('alice', 'wrong') is None

    def test_verify_rejects_a_disabled_local_user_even_with_the_correct_password(self, monkeypatch):
        from argon2 import PasswordHasher

        stored = PasswordHasher().hash('correct-horse')
        db, cur = _fake_db(fetchone=(stored, 'admin', True))
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        assert app_auth.verify_additional_user('alice', 'correct-horse') is None

    def test_verify_unknown_user_returns_none(self, monkeypatch):
        db, cur = _fake_db(fetchone=None)
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        assert app_auth.verify_additional_user('ghost', 'pw') is None

    def test_update_password_stamps_changed_at(self, monkeypatch):
        db, cur = _fake_db()
        cur.rowcount = 1
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        ok, err = app_auth.update_additional_user_password(7, 'new-pw')
        assert ok is True
        assert err is None
        sql, params = cur.execute.call_args[0]
        assert 'password_changed_at' in sql
        assert params[0].startswith('$argon2')
        assert isinstance(params[1], datetime.datetime)
        assert params[1].microsecond == 0
        assert params[2] == 7


def _install_endpoint_mocks(monkeypatch, target_role='user', verify_result='user',
                            update_result=(True, None), delete_result=("deleted", None)):
    import config

    verify_calls = []
    monkeypatch.setattr(config, 'AUTH_ENABLED', True)
    monkeypatch.setattr(
        app_auth,
        'get_additional_user_by_id',
        lambda user_id: {'id': int(user_id), 'username': 'bob', 'role': target_role},
    )

    def fake_verify(username, password):
        verify_calls.append((username, password))
        return verify_result if password == 'right-pw' else None

    monkeypatch.setattr(app_auth, 'verify_additional_user', fake_verify)
    monkeypatch.setattr(
        app_auth, 'update_additional_user_password', lambda user_id, pw: update_result
    )
    monkeypatch.setattr(
        app_auth, 'delete_additional_user_safe', lambda user_id: delete_result
    )
    monkeypatch.setattr(
        app_auth, 'create_additional_user', lambda username, pw, role=None: (True, None)
    )
    monkeypatch.setattr(app_auth, '_jwt_secret', lambda: 'unit-secret')
    return verify_calls


def _status(result):
    if isinstance(result, tuple):
        return result[1]
    return result.status_code


class TestPasswordChangeConfirmation:
    def test_self_change_requires_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        with app.test_request_context(
            '/api/users/5/password', method='PUT', json={'password': 'new'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'user', 'bob', 'session'
            result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 400
        assert 'required' in result[0].get_json()['error'].lower()

    def test_self_change_rejects_wrong_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        with app.test_request_context(
            '/api/users/5/password',
            method='PUT',
            json={'password': 'new', 'current_password': 'wrong'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'user', 'bob', 'session'
            result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 400
        assert 'incorrect' in result[0].get_json()['error'].lower()

    def test_self_change_succeeds_and_reissues_cookie(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        with app.test_request_context(
            '/api/users/5/password',
            method='PUT',
            json={'password': 'new', 'current_password': 'right-pw'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'user', 'bob', 'session'
            result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 200
        set_cookie = result.headers.get('Set-Cookie', '')
        assert 'audiomuse_jwt=' in set_cookie

    def test_admin_changing_other_user_requires_own_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users/5/password', method='PUT', json={'password': 'new'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 400

    def test_admin_changing_other_user_with_password_no_cookie_reissue(self, app, monkeypatch):
        verify_calls = _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users/5/password',
            method='PUT',
            json={'password': 'new', 'current_password': 'right-pw'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 200
        assert 'audiomuse_jwt=' not in (result.headers.get('Set-Cookie') or '')
        assert verify_calls == [('root', 'right-pw')]

    def test_non_admin_cannot_change_other_user(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        with app.test_request_context(
            '/api/users/5/password',
            method='PUT',
            json={'password': 'new', 'current_password': 'right-pw'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'user', 'mallory', 'session'
            result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 403

    def test_non_admin_gets_403_not_404_for_unknown_id(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        monkeypatch.setattr(app_auth, 'get_additional_user_by_id', lambda user_id: None)
        with app.test_request_context(
            '/api/users/999/password',
            method='PUT',
            json={'password': 'new', 'current_password': 'right-pw'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'user', 'mallory', 'session'
            result = app_auth.update_user_password_endpoint(999)
        assert _status(result) == 403

    def test_admin_gets_404_for_unknown_id(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        monkeypatch.setattr(app_auth, 'get_additional_user_by_id', lambda user_id: None)
        with app.test_request_context(
            '/api/users/999/password',
            method='PUT',
            json={'password': 'new', 'current_password': 'right-pw'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.update_user_password_endpoint(999)
        assert _status(result) == 404

    def test_bearer_caller_exempt_from_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        with app.test_request_context(
            '/api/users/5/password', method='PUT', json={'password': 'new'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', None, 'bearer'
            result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 200


class TestDeleteConfirmation:
    def test_delete_requires_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context('/api/users/5', method='DELETE'):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.delete_user_endpoint(5)
        assert _status(result) == 400
        assert 'required' in result[0].get_json()['error'].lower()

    def test_delete_rejects_wrong_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users/5', method='DELETE', json={'current_password': 'wrong'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.delete_user_endpoint(5)
        assert _status(result) == 400
        assert 'incorrect' in result[0].get_json()['error'].lower()

    def test_delete_succeeds_with_current_password(self, app, monkeypatch):
        verify_calls = _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users/5', method='DELETE', json={'current_password': 'right-pw'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.delete_user_endpoint(5)
        assert _status(result) == 200
        assert verify_calls == [('root', 'right-pw')]

    def test_bearer_delete_exempt_from_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        with app.test_request_context('/api/users/5', method='DELETE'):
            g.auth_role, g.auth_user, g.auth_method = 'admin', None, 'bearer'
            result = app_auth.delete_user_endpoint(5)
        assert _status(result) == 200

    def test_self_delete_still_blocked(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users/5', method='DELETE', json={'current_password': 'right-pw'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'bob', 'session'
            result = app_auth.delete_user_endpoint(5)
        assert _status(result) == 400
        assert 'own account' in result[0].get_json()['error'].lower()


class TestCreateUserConfirmation:
    def test_create_requires_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users', method='POST', json={'username': 'new', 'password': 'pw'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.create_user_endpoint()
        assert _status(result) == 400
        assert 'required' in result[0].get_json()['error'].lower()

    def test_create_rejects_wrong_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users',
            method='POST',
            json={'username': 'new', 'password': 'pw', 'current_password': 'wrong'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.create_user_endpoint()
        assert _status(result) == 400
        assert 'incorrect' in result[0].get_json()['error'].lower()

    def test_create_succeeds_with_current_password(self, app, monkeypatch):
        verify_calls = _install_endpoint_mocks(monkeypatch, verify_result='admin')
        with app.test_request_context(
            '/api/users',
            method='POST',
            json={'username': 'new', 'password': 'pw', 'current_password': 'right-pw'},
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', 'root', 'session'
            result = app_auth.create_user_endpoint()
        assert _status(result) == 201
        assert verify_calls == [('root', 'right-pw')]

    def test_bearer_create_exempt_from_current_password(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        with app.test_request_context(
            '/api/users', method='POST', json={'username': 'new', 'password': 'pw'}
        ):
            g.auth_role, g.auth_user, g.auth_method = 'admin', None, 'bearer'
            result = app_auth.create_user_endpoint()
        assert _status(result) == 201


class TestSetUserDisabledEndpoint:
    @staticmethod
    def _set_auth(monkeypatch, role, user, method, sso=None):
        monkeypatch.setitem(g.__dict__, 'auth_role', role)
        monkeypatch.setitem(g.__dict__, 'auth_user', user)
        monkeypatch.setitem(g.__dict__, 'auth_method', method)
        if sso is not None:
            monkeypatch.setitem(g.__dict__, 'auth_sso', sso)

    def _setup(self, monkeypatch, target=None, core_result=("ok", None)):
        _install_endpoint_mocks(monkeypatch)
        if target is None:
            target = {
                'id': 5, 'username': 'bob', 'role': 'user', 'sso': False, 'disabled': False,
            }
        monkeypatch.setattr(app_auth, 'get_additional_user_by_id', lambda user_id: target)
        calls = []

        def fake_set_disabled(user_id, disabled):
            calls.append((user_id, disabled))
            return core_result

        monkeypatch.setattr(app_auth, 'set_local_user_disabled', fake_set_disabled)
        monkeypatch.setattr(
            app_auth,
            '_confirm_password_error',
            lambda data: pytest.fail('disabling a user must not ask for a password'),
        )
        return calls

    @pytest.mark.parametrize('is_sso', [False, True])
    def test_an_admin_can_disable_a_local_account_without_a_password(self, app, monkeypatch, is_sso):
        calls = self._setup(monkeypatch)
        with app.test_request_context(
            '/api/users/5/disabled', method='PUT', json={'disabled': True}
        ):
            self._set_auth(monkeypatch, 'admin', 'root-sso' if is_sso else 'root', 'session', is_sso)
            result = app_auth.set_user_disabled_endpoint(5)
        assert _status(result) == 200
        assert result.get_json() == {'status': 'ok', 'disabled': True}
        assert calls == [(5, True)]

    def test_disabling_defaults_true_and_enabling_passes_false(self, app, monkeypatch):
        calls = self._setup(monkeypatch)
        for body, expected in (({}, True), ({'disabled': False}, False)):
            with app.test_request_context(
                '/api/users/5/disabled', method='PUT', json=body
            ):
                self._set_auth(monkeypatch, 'admin', 'root', 'session')
                result = app_auth.set_user_disabled_endpoint(5)
            assert _status(result) == 200
            assert calls[-1] == (5, expected)

    def test_a_non_boolean_flag_is_refused_before_the_database(self, app, monkeypatch):
        calls = self._setup(monkeypatch)
        with app.test_request_context(
            '/api/users/5/disabled', method='PUT', json={'disabled': 'yes'}
        ):
            self._set_auth(monkeypatch, 'admin', 'root', 'session')
            result = app_auth.set_user_disabled_endpoint(5)
        assert _status(result) == 400
        assert calls == []

    def test_non_admin_cannot_disable_a_user(self, app, monkeypatch):
        calls = self._setup(monkeypatch)
        with app.test_request_context(
            '/api/users/5/disabled', method='PUT', json={'disabled': True}
        ):
            self._set_auth(monkeypatch, 'user', 'mallory', 'session')
            result = app_auth.set_user_disabled_endpoint(5)
        assert _status(result) == 403
        assert calls == []

    def test_an_admin_cannot_disable_their_own_account(self, app, monkeypatch):
        target = {'id': 5, 'username': 'root', 'role': 'admin', 'sso': False, 'disabled': False}
        calls = self._setup(monkeypatch, target=target)
        with app.test_request_context(
            '/api/users/5/disabled', method='PUT', json={'disabled': True}
        ):
            self._set_auth(monkeypatch, 'admin', 'root', 'session')
            result = app_auth.set_user_disabled_endpoint(5)
        assert _status(result) == 400
        assert 'own account' in result[0].get_json()['error'].lower()
        assert calls == []

    @pytest.mark.parametrize('status,message', [
        ('sso', 'SSO accounts are managed at the identity provider.'),
        ('last_admin', 'At least one active administrator account must remain.'),
    ])
    def test_sso_and_last_admin_refusals_are_reported_as_bad_requests(
        self, app, monkeypatch, status, message
    ):
        calls = self._setup(monkeypatch, core_result=(status, message))
        with app.test_request_context(
            '/api/users/5/disabled', method='PUT', json={'disabled': True}
        ):
            self._set_auth(monkeypatch, 'admin', 'root-sso', 'session', True)
            result = app_auth.set_user_disabled_endpoint(5)
        assert _status(result) == 400
        assert result[0].get_json()['error'] == message
        assert calls == [(5, True)]


class TestSsoAccountsUnit:
    def test_marker_is_prefixed_and_bound_to_issuer_and_subject(self):
        marker = app_auth.sso_password_marker('https://idp/', 'sub-1')
        assert marker.startswith(app_auth.SSO_PASSWORD_PREFIX)
        assert marker == app_auth.sso_password_marker('https://idp/', 'sub-1')
        assert marker != app_auth.sso_password_marker('https://other/', 'sub-1')
        assert marker != app_auth.sso_password_marker('https://idp/', 'sub-2')

    @pytest.mark.parametrize(
        'username',
        ['', '   ', None, 42, 'x' * 129, 'ad\nmin', 'evil\u202egnp.exe', 'adm\u200bin', 'ad\u2028min'],
        ids=['empty', 'blank', 'none', 'number', 'too-long', 'newline', 'rtl-override', 'zero-width', 'line-separator'],
    )
    def test_an_unusable_username_is_refused_with_three_values_before_the_database(self, monkeypatch, username):
        monkeypatch.setattr(app_auth, '_get_db', lambda: pytest.fail('an unusable username must not reach the database'))
        assert app_auth.sso_login_user(username, 'oidc:m', False) == (None, None, app_auth.SSO_INVALID_USERNAME)

    def test_password_login_refuses_an_sso_row_and_never_verifies_the_marker(self, monkeypatch):
        marker = app_auth.sso_password_marker('https://idp/', 's')
        db, cur = _fake_db(fetchone=(marker, 'admin', False))
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        hasher = _RecordingHasher()
        monkeypatch.setattr(app_auth, '_get_password_hasher', lambda: hasher)
        monkeypatch.setattr(app_auth, '_decoy_hashes', [])
        assert app_auth.verify_additional_user('alice', marker) is None
        assert app_auth.verify_additional_user('alice', 'oidc:anything') is None
        assert marker not in hasher.verified, 'an SSO marker is not an argon2 hash and must never be verified'

    @pytest.mark.parametrize('account', ['unknown', 'sso', 'disabled', 'local'])
    def test_every_refused_login_costs_exactly_one_password_check(self, monkeypatch, account):
        rows = {
            'unknown': None,
            'sso': (app_auth.sso_password_marker('https://idp/', 's'), 'admin', False),
            'disabled': (_RecordingHasher.STORED, 'user', True),
            'local': (_RecordingHasher.STORED, 'user', False),
        }
        db, cur = _fake_db(fetchone=rows[account])
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        hasher = _RecordingHasher()
        monkeypatch.setattr(app_auth, '_get_password_hasher', lambda: hasher)
        monkeypatch.setattr(app_auth, '_decoy_hashes', [])
        assert app_auth.verify_additional_user('someone', 'wrong-pw') is None
        assert app_auth.verify_additional_user('someone', 'wrong-pw') is None
        expected = _RecordingHasher.STORED if account == 'local' else _RecordingHasher.DECOY
        assert hasher.verified == [expected, expected], (
            'an unknown or SSO username must cost the same argon2 work as a wrong password'
        )
        assert len(hasher.hashed) == (0 if account == 'local' else 1), 'the decoy is hashed once and reused'

    def test_confirmation_tells_an_sso_session_it_has_no_password(self, app, monkeypatch):
        monkeypatch.setattr(
            app_auth, 'verify_additional_user',
            lambda u, p: pytest.fail('an SSO account has no password to verify'),
        )
        with app.test_request_context('/api/users'):
            with monkeypatch.context() as patch:
                patch.setattr(g, 'auth_user', 'alice', raising=False)
                patch.setattr(g, 'auth_method', 'session', raising=False)
                patch.setattr(g, 'auth_sso', True, raising=False)
                err = app_auth._confirm_password_error({'current_password': 'x'})
        assert err == app_auth.SSO_NO_PASSWORD_MESSAGE

    def test_password_change_is_refused_for_an_sso_account(self, app, monkeypatch):
        _install_endpoint_mocks(monkeypatch)
        monkeypatch.setattr(
            app_auth, 'get_additional_user_by_id',
            lambda user_id: {'id': int(user_id), 'username': 'bob', 'role': 'user', 'sso': True},
        )
        monkeypatch.setattr(
            app_auth, 'update_additional_user_password',
            lambda user_id, pw: pytest.fail('the SSO binding must never be overwritten by a password'),
        )
        with app.test_request_context(
            '/api/users/5/password', method='PUT',
            json={'password': 'new', 'current_password': 'right-pw'},
        ):
            with monkeypatch.context() as patch:
                patch.setattr(g, 'auth_role', 'admin', raising=False)
                patch.setattr(g, 'auth_user', 'root', raising=False)
                patch.setattr(g, 'auth_method', 'session', raising=False)
                result = app_auth.update_user_password_endpoint(5)
        assert _status(result) == 400
        assert 'SSO' in result[0].get_json()['error']

    @pytest.mark.parametrize('sso', [True, False])
    def test_session_copies_the_sso_flag_of_the_row(self, app, monkeypatch, sso):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        row = _session_row(username='alice')
        row['sso'] = sso
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: row)
        secret = 'unit-secret'
        if sso:
            monkeypatch.setattr(config, 'OIDC_ENABLED', True)
            monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp/')
            monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'client')
            monkeypatch.setattr(config, 'OIDC_USER_GROUP', 'audiomuse-users')
            monkeypatch.setattr(config, 'OIDC_ADMIN_GROUP', 'audiomuse-admins')
            row.update(id=1, sso_marker='oidc:marker')
            monkeypatch.setattr(app_auth, '_get_db', lambda: MagicMock())
            monkeypatch.setattr(app_auth, '_oidc_session_revoked', lambda *args: False)
            token = _token(secret, sub='alice', oidc={
                'issuer': 'https://idp/', 'client_id': 'client', 'marker': 'oidc:marker',
                'sid': 'session', 'iat': 1, 'user_id': 1,
                'user_group': 'audiomuse-users', 'admin_group': 'audiomuse-admins',
                'config_fingerprint': app_auth.oidc_config_fingerprint(secret),
            })
        else:
            token = _token(secret, sub='alice')
        with app.test_request_context('/api/foo', headers={'Cookie': f'audiomuse_jwt={token}'}):
            assert app_auth.check_auth_needed(secret) is None
            assert g.auth_sso is sso

    def test_revocation_query_error_rolls_back_the_request_connection(self, app, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp/')
        monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'client')
        monkeypatch.setattr(config, 'OIDC_USER_GROUP', 'audiomuse-users')
        monkeypatch.setattr(config, 'OIDC_ADMIN_GROUP', 'audiomuse-admins')
        row = _session_row(username='alice')
        row.update(id=1, sso=True, sso_marker='oidc:marker')
        monkeypatch.setattr(app_auth, 'get_session_user', lambda u: row)
        db = MagicMock()
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)

        def fail(cur, session, lock=False):
            raise RuntimeError('database failed')

        monkeypatch.setattr(app_auth, '_oidc_session_revoked', fail)
        secret = 'unit-secret'
        token = _token(secret, sub='alice', oidc={
            'issuer': 'https://idp/', 'client_id': 'client', 'marker': 'oidc:marker',
            'sid': 'session', 'iat': 1, 'user_id': 1,
            'user_group': 'audiomuse-users', 'admin_group': 'audiomuse-admins',
            'config_fingerprint': app_auth.oidc_config_fingerprint(secret),
        })
        with app.test_request_context('/api/foo'):
            assert app_auth._session_from_token(token, secret) is None
        db.rollback.assert_called_once_with()

    @pytest.mark.parametrize('path', ['/auth/oidc/start', '/auth/oidc/callback', '/auth/oidc/backchannel-logout'])
    def test_barrier_leaves_the_sso_routes_open(self, app, monkeypatch, path):
        monkeypatch.setattr(app_auth, 'setup_status', lambda: (False, None))
        monkeypatch.setattr(
            app_auth, 'check_auth_needed',
            lambda secret: pytest.fail('the provider redirect arrives without a session'),
        )
        with app.test_request_context(path):
            assert app_auth.auth_setup_barrier() is None

    def test_user_list_exposes_the_sso_flag_and_never_the_hash(self, monkeypatch):
        created = datetime.datetime(2026, 1, 1)
        cur = MagicMock()
        cur.__enter__ = lambda self: self
        cur.__exit__ = lambda self, *a: None
        cur.fetchall.return_value = [
            {'id': 1, 'username': 'alice', 'role': 'admin', 'created_at': created,
             'sso': False, 'disabled': True},
            {'id': 2, 'username': 'bob', 'role': 'user', 'created_at': created,
             'sso': True, 'disabled': False},
        ]
        db = MagicMock()
        db.cursor.return_value = cur
        monkeypatch.setattr(app_auth, '_get_db', lambda: db)
        users = app_auth.list_additional_users()
        assert [u['sso'] for u in users] == [False, True]
        assert [u['disabled'] for u in users] == [True, False]
        assert all('password_hash' not in u for u in users)
        sql, params = cur.execute.call_args[0]
        assert 'password_hash LIKE %s AS sso' in sql
        assert 'disabled' in sql
        assert params == ('oidc:%',)


class TestBrowserOriginChecks:
    def _app(self):
        app = Flask(__name__)
        app.add_url_rule('/login', 'login_page', lambda: 'login')
        app.add_url_rule('/auth', 'auth_endpoint', app_auth.auth_endpoint, methods=['POST'])
        app.add_url_rule('/logout', 'logout_endpoint', app_auth.logout_endpoint, methods=['POST'])
        dash = Blueprint('dashboard_bp', __name__)
        dash.add_url_rule('/dashboard', 'dashboard_page', lambda: 'dash')
        app.register_blueprint(dash)
        return app

    @pytest.mark.parametrize('path', ['/auth', '/logout'])
    @pytest.mark.parametrize('headers', [
        {'Origin': 'https://evil.example.test'},
        {'Origin': 'null'},
        {'Referer': 'https://evil.example.test/page'},
        {},
        {'Origin': 'https://evil.example.test', 'X-Forwarded-Host': 'music.test'},
        {'Origin': 'https://music.test.evil.example.test'},
        {'Origin': 'https://['},
    ])
    def test_cross_site_browser_posts_are_refused(self, path, headers):
        client = self._app().test_client()
        response = client.post(
            path, data={'user': 'alice', 'password': 'pw'}, base_url='https://music.test',
            headers={'Sec-Fetch-Site': 'cross-site', **headers},
        )
        assert response.status_code == 403

    @pytest.mark.parametrize('address,headers', [
        ('http://10.0.0.5:8000', {}),
        ('http://music.test', {}),
        ('http://10.0.0.5:8000', {'X-Forwarded-Host': 'music.test'}),
        ('http://music.test', {'X-Forwarded-Proto': 'http', 'X-Forwarded-Host': 'music.test'}),
        ('http://music.test', {'X-Forwarded-Proto': 'https', 'X-Forwarded-Port': '443'}),
        ('http://music.test', {'X-Forwarded-Proto': 'https', 'X-Forwarded-Port': '80'}),
    ])
    @pytest.mark.parametrize('browser', [
        {'Origin': 'https://music.test', 'Sec-Fetch-Site': 'same-origin'},
        {'Origin': 'https://music.test:8443', 'Sec-Fetch-Site': 'same-origin'},
        {'Origin': 'null', 'Sec-Fetch-Site': 'same-origin'},
        {'Origin': 'https://portal.music.test', 'Sec-Fetch-Site': 'same-site'},
        {'Origin': 'http://music.test:8080'},
        {'Origin': 'null'},
    ])
    def test_no_proxy_setup_blocks_a_login_or_logout(self, address, headers, browser):
        client = self._app().test_client()
        response = client.post('/logout', base_url=address, headers={**headers, **browser})
        assert response.status_code == 302

    @pytest.mark.parametrize('headers', [
        {'Origin': 'http://192.168.3.201:8000'},
        {'Origin': 'null', 'Referer': 'http://192.168.3.201:8000/'},
    ])
    def test_an_http_form_upgraded_to_https_on_the_same_host_is_allowed(self, headers):
        client = self._app().test_client()
        response = client.post(
            '/logout', base_url='https://192.168.3.201:8000',
            headers={'Sec-Fetch-Site': 'cross-site', **headers},
        )
        assert response.status_code == 302

    @pytest.mark.parametrize('forwarded', ['music.test', 'edge.test, music.test'])
    def test_an_upgraded_form_behind_a_proxy_that_rewrites_the_host_is_allowed(self, forwarded):
        client = self._app().test_client()
        assert client.post('/logout', base_url='http://10.0.0.5:8000', headers={
            'Sec-Fetch-Site': 'cross-site', 'Origin': 'http://music.test', 'X-Forwarded-Host': forwarded,
        }).status_code == 302

    @pytest.mark.parametrize('request_url,headers', [
        ('http://192.168.3.201:8000', {'Origin': 'http://192.168.3.201:8000'}),
        ('https://192.168.3.201:8000', {
            'Origin': 'https://192.168.3.201:8000',
            'Referer': 'https://192.168.3.201:8000/login',
        }),
        ('http://192.168.3.201:8000', {}),
    ])
    def test_same_origin_ip_http_https_and_direct_posts_are_allowed(self, request_url, headers):
        client = self._app().test_client()
        response = client.post('/logout', base_url=request_url, headers=headers)
        assert response.status_code == 302

    def test_same_origin_login_on_an_ip_is_allowed(self, monkeypatch):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        monkeypatch.setattr(app_auth, 'count_admin_users', lambda: 1)
        monkeypatch.setattr(app_auth, 'verify_additional_user', lambda user, pw: 'admin')
        monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: 'secret')
        client = self._app().test_client()
        response = client.post(
            '/auth', data={'user': 'admin', 'password': 'pw'},
            base_url='http://192.168.3.201:8000',
            headers={'Origin': 'http://192.168.3.201:8000'},
        )
        assert response.status_code == 302
        assert response.headers['Location'].endswith('/dashboard')

    def test_auto_callback_url_uses_request_host_without_appending_forwarded_ports(self):
        with self._app().test_request_context(
            '/setup', base_url='https://music.test:8443',
            headers={'X-Forwarded-Port': '443'},
        ):
            assert app_auth.oidc_auto_callback_url() == 'https://music.test:8443/auth/oidc/callback'
            assert app_auth.oidc_auto_backchannel_logout_url() == (
                'https://music.test:8443/auth/oidc/backchannel-logout'
            )


class TestLogAndUrlHygiene:
    @pytest.mark.parametrize(
        'url',
        [
            'https://idp.example.test/a\nb',
            'https://idp.example.test/a\rb',
            'https://idp.example.test/a\tb',
            'https://idp.example.test/a b',
            'https://idp.example.test/' + chr(0x202E) + 'x',
            'https://idp.example.test/' + chr(0x200B),
            'https://idp.example.test/' + chr(0x2028) + 'x',
        ],
        ids=['newline', 'carriage-return', 'tab', 'space', 'rtl-override', 'zero-width', 'line-separator'],
    )
    def test_a_url_with_whitespace_or_control_characters_is_refused(self, url):
        assert app_auth.http_url_problem(url, 'issuer URL') == 'The issuer URL must be a full http:// or https:// URL.'

    @pytest.mark.parametrize(
        'url',
        [
            'https://idp.example.test/application/o/audiomuse/',
            'http://192.168.1.20:9000/realms/home',
            'https://idp.example.test/a%20b?x=1#frag',
            'https://xn--bcher-kva.example/',
        ],
    )
    def test_ordinary_urls_are_still_accepted(self, url):
        assert app_auth.http_url_problem(url, 'issuer URL') is None

    def test_a_forged_path_cannot_add_a_log_line_before_setup(self, app, monkeypatch, caplog):
        monkeypatch.setattr(app_auth, 'setup_status', lambda: (True, None))
        with caplog.at_level('WARNING'):
            with app.test_request_context('/api/x%0A[INFO]-forged%0D'):
                assert '\n' in app_auth.request.path
                app_auth.auth_setup_barrier()
        messages = [record.getMessage() for record in caplog.records if 'setup is still required' in record.getMessage()]
        assert messages
        assert all('\n' not in m for m in messages)
        assert all('\r' not in m for m in messages)

    def test_a_forged_path_cannot_add_a_log_line_for_a_normal_user(self, app, monkeypatch, caplog):
        import config

        monkeypatch.setattr(config, 'AUTH_ENABLED', True)
        with caplog.at_level('WARNING'):
            with app.test_request_context('/api/setup/x%0A[INFO]-forged'):
                assert '\n' in app_auth.request.path
                with monkeypatch.context() as patch:
                    patch.setattr(g, 'auth_role', 'user', raising=False)
                    patch.setattr(g, 'auth_user', 'bob', raising=False)
                    app_auth.check_admin_needed()
        messages = [record.getMessage() for record in caplog.records if 'denied access' in record.getMessage()]
        assert messages
        assert all('\n' not in m for m in messages)

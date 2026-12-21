# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""User-management tests against a real Postgres database.

Runs app_auth user create, verify, count, and delete logic against a live
audiomuse_users table to confirm password hashing and the admin-safety
gate behave against real SQL.

Main Features:
* Argon2 create/verify roundtrip and duplicate-username rejection.
* Admin-user counting and refusing to delete the last admin.
* Password updates stamping ``password_changed_at`` for session revocation.
* SSO accounts: created password-less, role synced from the admin group, the
  last admin never demoted, local or foreign usernames never taken over, a
  renamed identity keeping its one account, and concurrent first logins
  collapsing to one row.
"""

import datetime
import os
import sys
import tempfile
import threading
import time

import pytest

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import psycopg2
except Exception:  # pragma: no cover - psycopg2 is in test/requirements.txt
    psycopg2 = None


_USERS_DDL = (
    "CREATE TABLE audiomuse_users (id SERIAL PRIMARY KEY, "
    "username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, "
    "role TEXT NOT NULL DEFAULT 'user', disabled BOOLEAN NOT NULL DEFAULT FALSE, "
    "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
    "password_changed_at TIMESTAMP, oidc_role_iat BIGINT)"
)


@pytest.fixture(scope='session')
def pg_dsn():
    if psycopg2 is None:
        pytest.skip("psycopg2 not importable")
    dsn = os.environ.get('AUDIOMUSE_TEST_DATABASE_URL')
    if dsn:
        try:
            psycopg2.connect(dsn).close()
        except Exception as e:
            pytest.fail(f"AUDIOMUSE_TEST_DATABASE_URL is set but not reachable, refusing to skip: {e}")
        yield dsn
        return
    try:
        import pgserver
    except Exception:
        pytest.skip(
            "No test database. Set AUDIOMUSE_TEST_DATABASE_URL to a disposable "
            "DB, or `pip install pgserver` for an ephemeral local instance."
        )
    data_dir = tempfile.mkdtemp(prefix='audiomuse_pg_')
    server = pgserver.get_server(data_dir)
    try:
        yield server.get_uri()
    finally:
        server.cleanup()


@pytest.fixture
def users_db(pg_dsn, monkeypatch):
    conn = psycopg2.connect(pg_dsn)
    conn.autocommit = False
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS audiomuse_users CASCADE")
        cur.execute("DROP TABLE IF EXISTS app_config")
        cur.execute(_USERS_DDL)
        cur.execute(
            "CREATE TABLE app_config (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
            "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
    conn.commit()
    import app_auth

    monkeypatch.setattr(app_auth, '_get_db', lambda: conn)
    yield conn, app_auth
    conn.close()


def _user_id(conn, username):
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM audiomuse_users WHERE username = %s", (username,))
        return cur.fetchone()[0]


@pytest.mark.integration
class TestCreateAndVerifyUserRealDb:
    def test_create_stores_argon2_and_verify_roundtrip(self, users_db):
        conn, app_auth = users_db
        ok, err = app_auth.create_additional_user('alice', 'pw-1', 'admin')
        assert ok is True
        assert err is None
        with conn.cursor() as cur:
            cur.execute(
                "SELECT password_hash, role FROM audiomuse_users WHERE username = %s",
                ('alice',),
            )
            row = cur.fetchone()
        assert row is not None
        assert row[0].startswith('$argon2')
        assert row[1] == 'admin'
        assert app_auth.verify_additional_user('alice', 'pw-1') == 'admin'
        assert app_auth.verify_additional_user('alice', 'wrong') is None

    def test_duplicate_username_rejected(self, users_db):
        conn, app_auth = users_db
        ok1, _ = app_auth.create_additional_user('bob', 'pw', 'user')
        ok2, err2 = app_auth.create_additional_user('bob', 'pw2', 'user')
        assert ok1 is True
        assert ok2 is False
        assert 'exists' in err2.lower()

    def test_count_admin_users_reflects_inserts(self, users_db):
        conn, app_auth = users_db
        assert app_auth.count_admin_users() == 0
        app_auth.create_additional_user('a1', 'pw', 'admin')
        app_auth.create_additional_user('u1', 'pw', 'user')
        assert app_auth.count_admin_users() == 1
        app_auth.create_additional_user('a2', 'pw', 'admin')
        assert app_auth.count_admin_users() == 2


@pytest.mark.integration
class TestDeleteLastAdminGateRealDb:
    def test_refuses_to_delete_last_local_admin_when_sso_admin_exists(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('local-admin', 'pw', 'admin')
        marker = app_auth.sso_password_marker('https://idp/', 'subject')
        assert app_auth.sso_login_user('sso-admin', marker, True)[2] is None
        status, message = app_auth.delete_additional_user_safe(_user_id(conn, 'local-admin'))
        assert status == 'last_admin'
        assert 'local administrator' in message
        assert app_auth.count_local_admin_users() == 1
    def test_refuses_to_delete_last_admin(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('only-admin', 'pw', 'admin')
        uid = _user_id(conn, 'only-admin')
        status, err = app_auth.delete_additional_user_safe(uid)
        assert status == 'last_admin'
        assert app_auth.count_admin_users() == 1

    def test_deletes_non_last_admin(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('admin-1', 'pw', 'admin')
        app_auth.create_additional_user('admin-2', 'pw', 'admin')
        uid = _user_id(conn, 'admin-2')
        status, err = app_auth.delete_additional_user_safe(uid)
        assert status == 'deleted'
        assert app_auth.count_admin_users() == 1


@pytest.mark.integration
class TestLocalUserDisableRealDb:
    def test_disabling_local_user_blocks_password_login_and_stamps_session_revocation(self, users_db):
        _, app_auth = users_db
        app_auth.create_additional_user('local-admin', 'pw', 'admin')
        app_auth.create_additional_user('bob', 'bob-pw', 'user')
        conn = users_db[0]
        uid = _user_id(conn, 'bob')
        before = _age_stamp(conn, 'bob')
        assert app_auth.set_local_user_disabled(uid, True) == ('ok', None)
        row = app_auth.get_session_user('bob')
        assert row['disabled'] is True
        assert row['password_changed_at'] > before
        assert app_auth.verify_additional_user('bob', 'bob-pw') is None
        listed = {u['username']: u for u in app_auth.list_additional_users()}
        assert listed['bob']['disabled'] is True
        assert app_auth.set_local_user_disabled(uid, False) == ('ok', None)
        assert app_auth.get_session_user('bob')['disabled'] is False
        assert app_auth.verify_additional_user('bob', 'bob-pw') == 'user'

    def test_last_local_admin_can_be_disabled_only_when_another_active_admin_exists(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('local-admin', 'pw', 'admin')
        uid = _user_id(conn, 'local-admin')
        status, message = app_auth.set_local_user_disabled(uid, True)
        assert status == 'last_admin'
        assert 'active administrator' in message
        assert app_auth.list_additional_users()[0]['disabled'] is False
        marker = app_auth.sso_password_marker('https://idp/', 'sub-admin')
        assert app_auth.sso_login_user('root-sso', marker, True)[2] is None
        assert app_auth.count_local_admin_users() == 1
        assert app_auth.set_local_user_disabled(uid, True) == ('ok', None)
        assert app_auth.count_local_admin_users() == 0
        assert app_auth.count_admin_users() == 2
        assert app_auth.sso_login_user('root-sso', marker, True)[2] is None
        sso_id = _user_id(conn, 'root-sso')
        assert app_auth.set_local_user_disabled(sso_id, True)[0] == 'sso'
        assert app_auth.verify_additional_user('local-admin', 'pw') is None
        assert app_auth.delete_additional_user_safe(sso_id)[0] == 'last_admin'
        assert app_auth.delete_additional_user_safe(uid) == ('deleted', None)

    def test_the_documented_recovery_delete_removes_disabled_admin_rows(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('local-admin', 'pw', 'admin')
        marker = app_auth.sso_password_marker('https://idp/', 'sub-admin')
        assert app_auth.sso_login_user('root-sso', marker, True)[2] is None
        uid = _user_id(conn, 'local-admin')
        assert app_auth.set_local_user_disabled(uid, True)[0] == 'ok'
        with conn.cursor() as cur:
            cur.execute("DELETE FROM audiomuse_users WHERE role = 'admin'")
            assert cur.rowcount == 2
        conn.commit()
        assert app_auth.get_session_user('local-admin') is None
        assert app_auth.count_admin_users() == 0


def _age_stamp(conn, username, seconds=60):
    aged = datetime.datetime.now(datetime.timezone.utc).replace(
        microsecond=0, tzinfo=None
    ) - datetime.timedelta(seconds=seconds)
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE audiomuse_users SET password_changed_at = %s WHERE username = %s",
            (aged, username),
        )
    conn.commit()
    return aged


@pytest.mark.integration
class TestPasswordChangeStampRealDb:
    def test_create_stamps_password_changed_at(self, users_db):
        _, app_auth = users_db
        before = datetime.datetime.now(datetime.timezone.utc).replace(
            microsecond=0, tzinfo=None
        )
        app_auth.create_additional_user('dave', 'pw', 'user')
        row = app_auth.get_session_user('dave')
        after = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

        assert row['username'] == 'dave'
        stamp = row['password_changed_at']
        assert stamp.microsecond == 0
        assert before <= stamp <= after

    def test_update_password_advances_changed_at(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('carol', 'old-pw', 'user')
        uid = _user_id(conn, 'carol')
        aged = _age_stamp(conn, 'carol')
        ok, err = app_auth.update_additional_user_password(uid, 'new-pw')
        assert ok is True
        assert err is None
        after = app_auth.get_session_user('carol')
        assert after['password_changed_at'] is not None
        assert after['password_changed_at'] > aged
        assert app_auth.verify_additional_user('carol', 'new-pw') == 'user'
        assert app_auth.verify_additional_user('carol', 'old-pw') is None

    def test_upsert_admin_advances_changed_at(self, users_db):
        conn, app_auth = users_db
        ok, _ = app_auth.upsert_admin_user('wizard', 'pw-1')
        assert ok is True
        first = app_auth.get_session_user('wizard')
        assert first['password_changed_at'] is not None
        aged = _age_stamp(conn, 'wizard')
        ok, _ = app_auth.upsert_admin_user('wizard', 'pw-2')
        assert ok is True
        second = app_auth.get_session_user('wizard')
        assert second['password_changed_at'] > aged
        assert app_auth.verify_additional_user('wizard', 'pw-2') == 'admin'
        assert app_auth.verify_additional_user('wizard', 'pw-1') is None

    def test_get_session_user_unknown_returns_none(self, users_db):
        _, app_auth = users_db
        assert app_auth.get_session_user('ghost') is None


def _hash_of(conn, username):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT password_hash, role FROM audiomuse_users WHERE username = %s", (username,)
        )
        return cur.fetchone()


@pytest.mark.integration
class TestSsoLoginRealDb:
    def test_first_login_creates_an_account_without_a_password(self, users_db):
        conn, app_auth = users_db
        marker = app_auth.sso_password_marker('https://idp/', 'sub-1')
        assert app_auth.sso_login_user('erin', marker, False) == ('erin', 'user', None)
        assert _hash_of(conn, 'erin') == (marker, 'user')
        assert app_auth.verify_additional_user('erin', marker) is None
        assert app_auth.get_session_user('erin')['sso'] is True
        listed = app_auth.list_additional_users()
        assert [(u['username'], u['sso']) for u in listed] == [('erin', True)]
        assert all('password_hash' not in u for u in listed)

    def test_role_follows_the_admin_group_at_every_login(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('local-admin', 'pw', 'admin')
        marker = app_auth.sso_password_marker('https://idp/', 'sub-2')
        assert app_auth.sso_login_user('frank', marker, False) == ('frank', 'user', None)
        assert app_auth.sso_login_user('frank', marker, True) == ('frank', 'admin', None)
        assert app_auth.count_admin_users() == 2
        assert app_auth.sso_login_user('frank', marker, False) == ('frank', 'user', None)
        assert _hash_of(conn, 'frank') == (marker, 'user')

    def test_the_last_admin_is_never_demoted(self, users_db):
        conn, app_auth = users_db
        marker = app_auth.sso_password_marker('https://idp/', 'sub-3')
        assert app_auth.sso_login_user('gina', marker, True) == ('gina', 'admin', None)
        assert app_auth.sso_login_user('gina', marker, False) == (None, None, app_auth.SSO_LAST_ADMIN)
        assert _hash_of(conn, 'gina') == (marker, 'admin'), (
            'zero admins would send every request back to the unauthenticated setup wizard'
        )

    def test_a_local_account_is_never_taken_over(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('hank', 'pw-local', 'admin')
        marker = app_auth.sso_password_marker('https://idp/', 'sub-4')
        assert app_auth.sso_login_user('hank', marker, True) == (None, None, app_auth.SSO_USERNAME_TAKEN)
        assert app_auth.verify_additional_user('hank', 'pw-local') == 'admin'

    def test_another_identity_cannot_reuse_an_sso_username(self, users_db):
        conn, app_auth = users_db
        first = app_auth.sso_password_marker('https://idp/', 'sub-5')
        second = app_auth.sso_password_marker('https://idp/', 'sub-6')
        assert app_auth.sso_login_user('ivy', first, False) == ('ivy', 'user', None)
        assert app_auth.sso_login_user('ivy', second, True) == (None, None, app_auth.SSO_USERNAME_TAKEN)
        assert _hash_of(conn, 'ivy') == (first, 'user')

    def test_concurrent_first_logins_create_one_account(self, users_db, pg_dsn, monkeypatch):
        conn, app_auth = users_db
        local = threading.local()
        monkeypatch.setattr(app_auth, '_get_db', lambda: local.conn)
        marker = app_auth.sso_password_marker('https://idp/', 'sub-7')
        gate = threading.Barrier(2)
        results = []

        def login():
            local.conn = psycopg2.connect(pg_dsn)
            try:
                gate.wait()
                results.append(app_auth.sso_login_user('jack', marker, False))
            finally:
                local.conn.close()

        threads = [threading.Thread(target=login) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results == [('jack', 'user', None), ('jack', 'user', None)]
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM audiomuse_users WHERE username = 'jack'")
            assert cur.fetchone()[0] == 1

    def test_a_renamed_identity_keeps_one_account_and_loses_admin_with_its_group(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('local-admin', 'pw', 'admin')
        marker = app_auth.sso_password_marker('https://idp/', 'sub-8')
        assert app_auth.sso_login_user('kate', marker, True) == ('kate', 'admin', None)
        assert app_auth.sso_login_user('kate-renamed', marker, False) == ('kate', 'user', None)
        assert app_auth.get_session_user('kate')['role'] == 'user', (
            'a session issued before the rename must lose admin with the group'
        )
        assert app_auth.get_session_user('kate-renamed') is None
        with conn.cursor() as cur:
            cur.execute("SELECT username FROM audiomuse_users WHERE password_hash = %s", (marker,))
            assert [r[0] for r in cur.fetchall()] == ['kate']


@pytest.mark.integration
class TestOidcRevocationRealDb:
    def test_session_policy_changes_and_privilege_escalation_require_new_login(self, users_db, monkeypatch):
        _, app_auth = users_db
        import config

        issuer = 'https://idp/'
        marker = app_auth.sso_password_marker(issuer, 'subject')
        secret = 'a' * 48
        for key, value in {
            'OIDC_ENABLED': True, 'OIDC_ISSUER_URL': issuer, 'OIDC_CLIENT_ID': 'client',
            'OIDC_USER_GROUP': 'users', 'OIDC_ADMIN_GROUP': 'admins', 'OIDC_GROUPS_CLAIM': 'groups',
            'OIDC_VERIFY_TLS': True,
        }.items():
            monkeypatch.setattr(config, key, value)
        session = {'issuer': issuer, 'client_id': 'client', 'marker': marker, 'sid': '',
                   'iat': int(time.time()), 'user_group': 'users', 'admin_group': 'admins'}
        assert app_auth.sso_login_user('alice', marker, False, session)[2] is None
        token = app_auth._issue_session_token('alice', 'user', secret, oidc_session=session)
        assert app_auth._session_from_token(token, secret) == ('alice', 'user', True)
        assert app_auth.sso_login_user('alice', marker, True, dict(session, iat=session['iat'] + 1))[2] is None
        assert app_auth._session_from_token(token, secret) == ('alice', 'user', True)
        monkeypatch.setattr(config, 'OIDC_GROUPS_CLAIM', 'other_groups')
        assert app_auth._session_from_token(token, secret) is None
        monkeypatch.setattr(config, 'OIDC_GROUPS_CLAIM', 'groups')
        monkeypatch.setattr(config, 'OIDC_VERIFY_TLS', False)
        assert app_auth._session_from_token(token, secret) is None

    def test_older_provider_claims_cannot_restore_revoked_admin_role(self, users_db):
        _, app_auth = users_db
        app_auth.create_additional_user('local-admin', 'pw', 'admin')
        issuer = 'https://idp/'
        marker = app_auth.sso_password_marker(issuer, 'subject')
        now = int(time.time())
        session = {'issuer': issuer, 'client_id': 'client', 'marker': marker, 'sid': '', 'iat': now}
        assert app_auth.sso_login_user('alice', marker, True, session)[2] is None
        assert session['user_id'] == app_auth.get_session_user('alice')['id']
        assert app_auth.sso_login_user('alice', marker, False, dict(session, iat=now + 1))[2] is None
        for stale in (now, now + 1):
            assert app_auth.sso_login_user('alice', marker, True, dict(session, iat=stale))[2] == app_auth.SSO_STALE_LOGIN
        assert app_auth.get_session_user('alice')['role'] == 'user'
        assert app_auth.sso_login_user('alice', marker, True, dict(session, iat=now + 2))[2] is None

    def test_provider_logout_revokes_matching_sessions_and_prevents_recreation(self, users_db, monkeypatch):
        conn, app_auth = users_db
        import config

        issuer = 'https://idp/'
        client_id = 'audiomuse'
        subject = 'subject-1'
        marker = app_auth.sso_password_marker(issuer, subject)
        secret = 'a' * 48
        now = int(time.time())
        for key, value in {
            'OIDC_ENABLED': True, 'OIDC_ISSUER_URL': issuer, 'OIDC_CLIENT_ID': client_id,
            'OIDC_USER_GROUP': 'audiomuse-users', 'OIDC_ADMIN_GROUP': 'audiomuse-admins',
        }.items():
            monkeypatch.setattr(config, key, value)

        def login(sid, issued_at):
            session = {'issuer': issuer, 'client_id': client_id, 'marker': marker, 'sid': sid,
                       'iat': issued_at, 'user_group': 'audiomuse-users', 'admin_group': 'audiomuse-admins'}
            result = app_auth.sso_login_user('alice', marker, False, oidc_session=session)
            if result[2]:
                return result[2]
            session['user_id'] = app_auth.get_session_user('alice')['id']
            return app_auth._issue_session_token('alice', 'user', secret, oidc_session=session)

        first = login('sid-1', now)
        second = login('sid-2', now)
        assert app_auth._session_from_token(first, secret) == ('alice', 'user', True)
        assert app_auth._session_from_token(second, secret) == ('alice', 'user', True)
        app_auth.record_oidc_logout(issuer, client_id, None, 'sid-1', now)
        assert app_auth._session_from_token(first, secret) is None
        assert app_auth._session_from_token(second, secret) == ('alice', 'user', True)
        app_auth.record_oidc_logout(issuer, client_id, subject, None, now)
        assert app_auth._session_from_token(second, secret) is None
        assert app_auth._session_from_token(app_auth._issue_session_token('alice', 'user', secret), secret) is None
        user_id = app_auth.get_session_user('alice')['id']
        assert app_auth.delete_additional_user_safe(user_id)[0] == 'deleted'
        assert login('sid-2', now) == app_auth.SSO_SESSION_REVOKED
        assert app_auth.get_session_user('alice') is None
        fresh = login('sid-3', now + 1)
        assert app_auth._session_from_token(fresh, secret) == ('alice', 'user', True)
        assert app_auth._session_from_token(second, secret) is None
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM app_config WHERE key LIKE 'oidc-revocation:%'")
            assert cur.fetchone()[0] == 2
        app_auth.record_oidc_logout(issuer, client_id, subject, None, now)
        assert app_auth._session_from_token(fresh, secret) == ('alice', 'user', True)

    def test_disabling_oidc_erases_provider_configuration_and_cannot_reseed_it(self, users_db, pg_dsn, monkeypatch):
        conn, app_auth = users_db
        import config
        from tasks.setup_manager import SetupManager

        monkeypatch.setattr(config, 'refresh_config', lambda: None)
        manager = SetupManager(pg_dsn)
        provider_values = dict(config._OIDC_PROVIDER_DEFAULTS, OIDC_ENABLED=True,
                               OIDC_ISSUER_URL='https://old-idp/', OIDC_CLIENT_ID='old-client',
                               OIDC_CLIENT_SECRET='old-secret', OIDC_CA_CERT='old-certificate')
        manager.save_config_values(dict(provider_values, AUTH_ENABLED=True))
        before = manager.get_raw_overrides()
        assert before['OIDC_CLIENT_SECRET'] == 'old-secret'
        assert before['OIDC_CA_CERT'] == 'old-certificate'
        marker = app_auth.sso_password_marker('https://old-idp/', 'subject')
        assert app_auth.sso_login_user('alice', marker, False) == ('alice', 'user', None)
        assert app_auth.create_additional_user('local-admin', 'password', 'admin') == (True, None)
        assert app_auth.count_local_admin_users() == 1
        old_local = app_auth.get_session_user('local-admin')['password_changed_at']
        _age_password_stamp(conn, 'alice')
        old_sso = app_auth.get_session_user('alice')['password_changed_at']
        manager.save_config_values({'OIDC_ENABLED': False}, clear_oidc_config=True)
        stored = manager.get_raw_overrides()
        assert stored['OIDC_ENABLED'] == 'False'
        assert not any(key in stored for key in config._OIDC_PROVIDER_DEFAULTS)
        assert stored['AUTH_ENABLED'] == 'True'
        assert app_auth.get_session_user('alice')['password_changed_at'] > old_sso
        assert app_auth.get_session_user('local-admin')['password_changed_at'] == old_local
        assert app_auth.verify_additional_user('local-admin', 'password') == 'admin'

        from types import SimpleNamespace
        stale = SimpleNamespace(**provider_values, _OIDC_PROVIDER_DEFAULTS=config._OIDC_PROVIDER_DEFAULTS)
        manager.persist_missing_config_values(stale)
        assert not any(key in manager.get_raw_overrides() for key in config._OIDC_PROVIDER_DEFAULTS)
        manager.save_config_values({'OIDC_ENABLED': True, 'OIDC_CLIENT_SECRET': 'new-secret'})
        stale.OIDC_ENABLED = False
        manager.persist_missing_config_values(stale)
        assert manager.get_raw_overrides()['OIDC_CLIENT_SECRET'] == 'new-secret'

    def test_policy_change_persists_session_revocation(self, users_db, pg_dsn, monkeypatch):
        conn, app_auth = users_db
        import config
        from tasks.setup_manager import SetupManager

        monkeypatch.setattr(config, 'refresh_config', lambda: None)
        manager = SetupManager(pg_dsn)
        marker = app_auth.sso_password_marker('https://idp/', 'subject')
        assert app_auth.sso_login_user('alice', marker, False)[2] is None
        _age_password_stamp(conn, 'alice')
        before = app_auth.get_session_user('alice')['password_changed_at']
        manager.save_config_values({'OIDC_GROUPS_CLAIM': 'new-groups'}, invalidate_oidc_sessions=True)
        changed = app_auth.get_session_user('alice')['password_changed_at']
        assert changed > before
        assert changed.microsecond == 0


def _age_password_stamp(conn, username):
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE audiomuse_users SET password_changed_at = "
            "date_trunc('second', CURRENT_TIMESTAMP) - INTERVAL '60 seconds' "
            "WHERE username = %s",
            (username,),
        )
    conn.commit()


def _usernames(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT username FROM audiomuse_users ORDER BY id")
        return [row[0] for row in cur.fetchall()]


@pytest.mark.integration
class TestUsernameCaseTwinsRealDb:
    @pytest.mark.parametrize('twin', ['Admin', 'ADMIN', '\uff21dmin'], ids=['capital', 'upper', 'fullwidth'])
    def test_a_local_user_cannot_copy_an_existing_name_in_another_case(self, users_db, twin):
        conn, app_auth = users_db
        assert app_auth.create_additional_user('admin', 'pw', 'admin') == (True, None)
        assert app_auth.create_additional_user(twin, 'pw', 'user') == (False, app_auth.USERNAME_CASE_TWIN_MESSAGE)
        assert _usernames(conn) == ['admin']

    def test_the_exact_name_keeps_the_already_exists_message(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('admin', 'pw', 'admin')
        ok, err = app_auth.create_additional_user('admin', 'pw', 'user')
        assert ok is False
        assert 'already exists' in err

    def test_sso_cannot_create_a_twin_of_a_local_account(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('admin', 'pw-local', 'admin')
        marker = app_auth.sso_password_marker('https://idp/', 'sub-twin')
        assert app_auth.sso_login_user('ADMIN', marker, True) == (None, None, app_auth.SSO_USERNAME_TAKEN)
        assert _usernames(conn) == ['admin']
        assert app_auth.verify_additional_user('admin', 'pw-local') == 'admin'

    def test_a_local_user_cannot_copy_an_sso_name_in_another_case(self, users_db):
        conn, app_auth = users_db
        marker = app_auth.sso_password_marker('https://idp/', 'sub-erin')
        assert app_auth.sso_login_user('erin', marker, False) == ('erin', 'user', None)
        assert app_auth.create_additional_user('Erin', 'pw', 'admin') == (False, app_auth.USERNAME_CASE_TWIN_MESSAGE)
        assert _usernames(conn) == ['erin']

    def test_the_wizard_admin_cannot_copy_an_existing_name_in_another_case(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('admin', 'pw', 'user')
        assert app_auth.upsert_admin_user('Admin', 'pw') == (False, app_auth.USERNAME_CASE_TWIN_MESSAGE)
        assert _hash_of(conn, 'admin')[1] == 'user'
        assert app_auth.upsert_admin_user('admin', 'pw-2') == (True, None)
        assert app_auth.verify_additional_user('admin', 'pw-2') == 'admin'

    def test_twins_made_before_the_rule_keep_working(self, users_db):
        conn, app_auth = users_db
        marker = app_auth.sso_password_marker('https://idp/', 'sub-old')
        app_auth.create_additional_user('admin', 'pw', 'admin')
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO audiomuse_users (username, password_hash, role) VALUES (%s, %s, 'user')",
                ('Admin', marker),
            )
        conn.commit()
        assert app_auth.sso_login_user('Admin', marker, False) == ('Admin', 'user', None)
        assert app_auth.verify_additional_user('admin', 'pw') == 'admin'
        assert app_auth.upsert_admin_user('admin', 'pw-2') == (True, None)
        assert _usernames(conn) == ['admin', 'Admin']

    def test_different_names_are_still_created(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('admin', 'pw', 'admin')
        marker = app_auth.sso_password_marker('https://idp/', 'sub-admin2')
        assert app_auth.create_additional_user('admin2', 'pw', 'user') == (True, None)
        assert app_auth.sso_login_user('administrator', marker, False) == ('administrator', 'user', None)
        assert _usernames(conn) == ['admin', 'admin2', 'administrator']

    def test_concurrent_twins_create_one_account(self, users_db, pg_dsn, monkeypatch):
        conn, app_auth = users_db
        local = threading.local()
        monkeypatch.setattr(app_auth, '_get_db', lambda: local.conn)
        gate = threading.Barrier(2)
        results = {}

        def create(name):
            local.conn = psycopg2.connect(pg_dsn)
            try:
                gate.wait()
                results[name] = app_auth.create_additional_user(name, 'pw', 'user')
            finally:
                local.conn.close()

        threads = [threading.Thread(target=create, args=(name,)) for name in ('kim', 'KIM')]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(ok for ok, _ in results.values()) == [False, True]
        assert len(_usernames(conn)) == 1


@pytest.mark.integration
class TestLoginTimingRealDb:
    def test_unknown_and_sso_usernames_take_as_long_as_a_wrong_password(self, users_db):
        conn, app_auth = users_db
        app_auth.create_additional_user('local-user', 'pw-local', 'user')
        app_auth.sso_login_user('sso-user', app_auth.sso_password_marker('https://idp/', 'sub-t'), False)
        app_auth.verify_additional_user('nobody', 'warm-up')

        def median_seconds(username):
            times = []
            for _ in range(5):
                start = time.perf_counter()
                assert app_auth.verify_additional_user(username, 'wrong-password') is None
                times.append(time.perf_counter() - start)
            return sorted(times)[2]

        wrong_password = median_seconds('local-user')
        for username in ('nobody', 'sso-user'):
            ratio = median_seconds(username) / wrong_password
            assert 0.5 < ratio < 2.0, (
                f'{username}: {ratio:.2f}x the time of a wrong password lets a caller tell which usernames exist'
            )

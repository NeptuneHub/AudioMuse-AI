# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Centralized authentication and user-management layer.

Owns everything behind the auth/setup barrier and the ``audiomuse_users``
table, and exposes ``init_app`` so ``app.py`` can wire the barrier as a
``before_request`` guard. Table creation itself lives in ``database.init_db``
so a cold start only calls one init routine.

Main Features:
* Role constants, password hashing, and CRUD helpers for user accounts.
* The ``check_setup_needed`` / ``check_auth_needed`` / ``check_admin_needed``
  barrier guards and the ``/login``, ``/auth``, ``/logout``, ``/api/users`` routes.
  The barrier still fails closed when the admin count cannot be read, but a lost
  database connection answers 503 (``ERR_DB_CONNECTION`` as JSON on the paths
  whose callers read JSON: ``/api/``, ``/chat/api/``, ``/external/``) instead of
  sending every request to the setup wizard as if the install were new.
  ``setup_status`` returns the verdict and the outage together, so the barrier
  reads the failure from the call that saw it; ``check_setup_needed`` is the
  plain yes/no for everyone else.
* Sessions validated against the users table on every request: deleting a
  user, disabling a local user or changing a password revokes that user's
  live JWT sessions, and the row's role is authoritative over token claims.
  SSO sessions additionally check revocation rows stored in app_config.
* Admins can disable or re-enable local accounts without a password
  confirmation; disabled local accounts cannot sign in. SSO accounts stay
  managed at the provider and cannot be disabled here.
* User creation, password changes, and user deletion require the acting
  session user to confirm with their own password (bearer-token callers
  exempt).
* One-shot legacy env -> users-table seed and the startup JWT-secret resolution.
* SSO (OIDC) accounts are ordinary rows whose ``password_hash`` is an
  ``oidc:`` marker of issuer and subject: password login refuses them, and
  ``sso_login_user`` creates them or re-syncs their role, never demoting the
  last admin. The OIDC flow itself lives in ``app_oidc``.
* Every new username (local, wizard admin or SSO) is refused when it holds
  invisible or control characters, or differs from an existing name only by case.
* Login and logout refuse only what the browser itself marks cross-site; proxy
  headers cannot block them.
"""

import datetime
import hashlib
import hmac
import json
import logging
import os
import secrets
import ssl
import unicodedata
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from flask import (
    current_app,
    g,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    url_for,
)
import jwt as pyjwt
from psycopg2.extras import DictCursor

from tz_helper import UTC_NOW_SQL, to_local_str
from error.error_dictionary import (
    ERR_CONFIG_INVALID,
    ERR_DB_CONNECTION,
    ERR_DB_QUERY,
    ERR_FORBIDDEN,
    ERR_INVALID_REQUEST,
    ERR_NOT_FOUND,
    ERR_UNAUTHORIZED,
)
from error.error_manager import classify
from error.responses import json_error, json_exception, wants_json_error

logger = logging.getLogger(__name__)

_API_SETUP_PATH = '/api/setup'


def _original_request_is_https():
    """True when the original request was HTTPS, honoring X-Forwarded-Proto from a
    TLS-terminating reverse proxy even when ProxyFix is disabled. Single source of
    truth for the Secure cookie flag so the decision can't drift per call site."""
    if request.is_secure:
        return True
    forwarded_proto = request.headers.get('X-Forwarded-Proto', '').split(',')[0].strip().lower()
    if forwarded_proto:
        return forwarded_proto == 'https'
    try:
        from tls_listener import is_tls_peer
        return is_tls_peer(request.environ.get('REMOTE_ADDR'), request.environ.get('REMOTE_PORT'))
    except Exception:
        return False


# --- User model constants ---------------------------------------------------

USER_ROLE_USER = 'user'
USER_ROLE_ADMIN = 'admin'
_VALID_USER_ROLES = (USER_ROLE_USER, USER_ROLE_ADMIN)


def _normalize_role(role):
    if role is None:
        return USER_ROLE_USER
    if not isinstance(role, str):
        return None
    role = role.strip().lower()
    if role not in _VALID_USER_ROLES:
        return None
    return role


SSO_PASSWORD_PREFIX = 'oidc:'
_SSO_HASH_PATTERN = SSO_PASSWORD_PREFIX + '%'
SSO_NO_PASSWORD_MESSAGE = (
    "This account signs in with SSO and has no password here. "
    "Use a local account for this action."
)
SSO_USERNAME_TAKEN = 'username_taken'
SSO_LAST_ADMIN = 'last_admin'
SSO_RETRY = 'retry'
SSO_ERROR = 'error'
SSO_INVALID_USERNAME = 'invalid_username'
SSO_SESSION_REVOKED = 'session_revoked'
SSO_STALE_LOGIN = 'stale_login'
SESSION_SECONDS = 8 * 3600
SESSION_REVOCATION_SECONDS = SESSION_SECONDS + 15 * 60
OIDC_REVOCATION_SECONDS = SESSION_REVOCATION_SECONDS

USERNAME_MAX_LENGTH = 128
USERNAME_TOO_LONG_MESSAGE = "Username is too long."
USERNAME_INVISIBLE_MESSAGE = "Username contains invisible or control characters."
USERNAME_CASE_TWIN_MESSAGE = (
    "A user with that name already exists, written with different capital letters."
)
_INVISIBLE_CATEGORIES = frozenset(('Cc', 'Cf', 'Cs', 'Zl', 'Zp'))
_INVISIBLE_FILLERS = frozenset(
    '\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u3164\uffa0'
    + ''.join(map(chr, range(0xFE00, 0xFE10)))
    + ''.join(map(chr, range(0xE0100, 0xE01F0)))
)


def _username_problem(username):
    if len(username) > USERNAME_MAX_LENGTH:
        return USERNAME_TOO_LONG_MESSAGE
    for character in username:
        if character in _INVISIBLE_FILLERS or unicodedata.category(character) in _INVISIBLE_CATEGORIES:
            return USERNAME_INVISIBLE_MESSAGE
    return None


def _username_key(username):
    return unicodedata.normalize('NFKC', username).casefold()


def _new_username_has_case_twin(cur, username):
    key = _username_key(username)
    cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
    cur.execute("SELECT username FROM audiomuse_users")
    names = [row[0] for row in cur.fetchall()]
    return username not in names and any(_username_key(name) == key for name in names)


OIDC_START_PATH = '/auth/oidc/start'
OIDC_CALLBACK_PATH = '/auth/oidc/callback'
OIDC_BACKCHANNEL_LOGOUT_PATH = '/auth/oidc/backchannel-logout'
OIDC_FLOW_COOKIE = 'audiomuse_oidc_flow'
PROVIDER_CERTIFICATE_HINT = (
    'The provider certificate (OIDC_CA_CERT) must be one or more PEM certificates, '
    'each starting with -----BEGIN CERTIFICATE-----.'
)
_AUTH_OPEN_PATHS = ('/login', '/auth', '/logout', OIDC_START_PATH, OIDC_CALLBACK_PATH,
                    OIDC_BACKCHANNEL_LOGOUT_PATH)


def oidc_auto_callback_url():
    scheme = 'https' if _original_request_is_https() else 'http'
    return f'{scheme}://{request.host}{request.script_root}{OIDC_CALLBACK_PATH}'


def oidc_auto_backchannel_logout_url():
    return oidc_auto_callback_url().removesuffix(OIDC_CALLBACK_PATH) + OIDC_BACKCHANNEL_LOGOUT_PATH


def oidc_issuer_from_input(value):
    """Accept the issuer or the full OpenID configuration URL copied from a provider."""
    if not isinstance(value, str):
        return ''
    value = value.strip()
    suffix = '/.well-known/openid-configuration'
    if value.rstrip('/').endswith(suffix):
        return value.rstrip('/').removesuffix(suffix)
    return value


def http_url_problem(url, what):
    try:
        parts = urlsplit(url)
        valid = (
            parts.scheme in ('http', 'https')
            and bool(parts.hostname)
            and (parts.port or 0) >= 0
            and not any(
                character.isspace() or unicodedata.category(character) in _INVISIBLE_CATEGORIES
                for character in url
            )
        )
    except ValueError:
        valid = False
    return None if valid else f'The {what} must be a full http:// or https:// URL.'


def oidc_url_problem(url, what, *, issuer=False):
    problem = http_url_problem(url, what)
    if problem:
        return problem
    parts = urlsplit(url)
    if '\\' in url or '|' in url or parts.port == 0:
        return f'The {what} contains an invalid URL character or port.'
    if parts.username is not None or parts.password is not None or '#' in url:
        return f'The {what} must not contain credentials or a fragment.'
    if issuer and '?' in url:
        return f'The {what} must not contain a query string.'
    return None


def pinned_certificate_context(certificate):
    certs = x509.load_pem_x509_certificates(certificate.strip().encode('ascii'))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # NOSONAR(S5527) - CA and bundle pins keep hostname checking; a single pinned certificate is matched by its exact fingerprint
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    # A single pasted certificate may be an exact server certificate, even
    # when it has CA extensions. The HTTPS connection checks the certificate
    # fingerprint or the endpoint hostname after the verified handshake.
    if len(certs) == 1:
        context.check_hostname = False  # NOSONAR(S5527) - a single pin matches the exact certificate fingerprint; any other leaf must match the hostname
        context.oidc_pin = certs[0].fingerprint(hashes.SHA256())
    context.verify_flags |= getattr(ssl, 'VERIFY_X509_PARTIAL_CHAIN', 0)
    context.load_verify_locations(cadata=certificate)
    if not context.cert_store_stats().get('x509'):
        raise ValueError('no certificate found')
    return context


def provider_certificate_problem(certificate):
    if 'PRIVATE KEY' in certificate:
        return (
            'The provider certificate field holds a private key: paste only the certificate, '
            'never its key.'
        )
    try:
        pinned_certificate_context(certificate)
    except (ssl.SSLError, ValueError, TypeError):
        return PROVIDER_CERTIFICATE_HINT
    return None


def sso_password_marker(issuer, subject):
    digest = hashlib.sha256(f'{issuer}|{subject}'.encode('utf-8')).hexdigest()
    return SSO_PASSWORD_PREFIX + digest


def oidc_config_values():
    import config as cfg

    return {
        key: getattr(cfg, key) for key in cfg._OIDC_PROVIDER_DEFAULTS
        if key != 'OIDC_BUTTON_LABEL'
    }


def oidc_config_fingerprint(secret, values=None):
    """Bind SSO cookies to the provider and its authorization policy."""
    values = dict(values) if values is not None else oidc_config_values()
    values['OIDC_ISSUER_URL'] = oidc_issuer_from_input(values['OIDC_ISSUER_URL']).rstrip('/')
    data = json.dumps(values, sort_keys=True, ensure_ascii=True).encode('ascii')
    return hmac.new(secret.encode('utf-8'), b'oidc-config\0' + data, hashlib.sha256).hexdigest()


def _is_sso_hash(stored):
    return isinstance(stored, str) and stored.startswith(SSO_PASSWORD_PREFIX)


MASKED_SERVER_URL = '*****'


def server_url_for_role(url):
    if not url or getattr(g, 'auth_role', None) == USER_ROLE_ADMIN:
        return url
    return MASKED_SERVER_URL


def _get_password_hasher():
    from argon2 import PasswordHasher

    return PasswordHasher()


def _get_db():
    from database import get_db

    return get_db()


# --- Module-level state set by init_app -------------------------------------

# Zero-arg callable returning the current JWT secret. ``init_app`` stores the
# getter here so the route handlers below can resolve the secret lazily
# (it's assigned by ``app.py`` only after ``init_db`` completes).
_jwt_secret_getter = None


def _jwt_secret():
    if _jwt_secret_getter is None:
        return None
    return _jwt_secret_getter()


# --- User CRUD --------------------------------------------------------------


def list_additional_users(username=None):
    """Return dicts ``{id, username, role, created_at, sso, disabled}`` for user rows.

    When ``username`` is provided, the query is scoped to that single row
    so non-admin callers never pull other accounts out of the database.
    Password hashes are never returned; ``sso`` says whether the row is an
    SSO account and ``disabled`` whether a local account is disabled.
    """
    db = _get_db()
    with db.cursor(cursor_factory=DictCursor) as cur:
        if username is None:
            cur.execute(
                "SELECT id, username, role, created_at, password_hash LIKE %s AS sso, disabled "
                "FROM audiomuse_users ORDER BY username ASC",
                (_SSO_HASH_PATTERN,),
            )
        else:
            cur.execute(
                "SELECT id, username, role, created_at, password_hash LIKE %s AS sso, disabled "
                "FROM audiomuse_users WHERE username = %s",
                (_SSO_HASH_PATTERN, username),
            )
        rows = cur.fetchall()
    out = []
    for row in rows:
        out.append(
            {
                'id': row['id'],
                'username': row['username'],
                'role': row['role'] or USER_ROLE_USER,
                'created_at': to_local_str(row['created_at']),
                'sso': bool(row['sso']),
                'disabled': bool(row['disabled']) if 'disabled' in row else False,
            }
        )
    return out


def count_admin_users():
    """Return the number of admin rows in ``audiomuse_users``."""
    db = _get_db()
    with db.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM audiomuse_users WHERE role = %s",
            (USER_ROLE_ADMIN,),
        )
        row = cur.fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def count_local_admin_users():
    db = _get_db()
    with db.cursor() as cur:
        cur.execute(
            'SELECT COUNT(*) FROM audiomuse_users '
            'WHERE role = %s AND password_hash NOT LIKE %s AND NOT disabled',
            (USER_ROLE_ADMIN, _SSO_HASH_PATTERN),
        )
        row = cur.fetchone()
    return int(row[0]) if row else 0


def get_additional_user_by_id(user_id):
    """Return ``{id, username, role, sso, disabled}`` for a given row id, or None."""
    try:
        user_id = int(user_id)
    except (TypeError, ValueError):
        return None
    db = _get_db()
    with db.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(
            "SELECT id, username, role, password_hash LIKE %s AS sso, disabled "
            "FROM audiomuse_users WHERE id = %s",
            (_SSO_HASH_PATTERN, user_id),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        'id': row['id'],
        'username': row['username'],
        'role': row['role'] or USER_ROLE_USER,
        'sso': bool(row['sso']),
        'disabled': bool(row['disabled']) if 'disabled' in row else False,
    }


def _password_stamp():
    """App-clock UTC timestamp for ``password_changed_at``, floored to the
    whole second so it compares exactly against integer JWT ``iat`` values.
    Stamped on every row that gets a (new) password hash - insert, upsert,
    and update - so tokens minted before the hash existed never validate,
    including tokens for a previously deleted user whose username was
    re-created.
    """
    return datetime.datetime.now(datetime.timezone.utc).replace(
        microsecond=0, tzinfo=None
    )


def create_additional_user(username, password, role=USER_ROLE_USER):
    """Create a new user. Returns ``(ok, error_message)``."""
    if not isinstance(username, str) or not username.strip():
        return False, "Username is required."
    if not isinstance(password, str) or not password:
        return False, "Password is required."
    normalized_role = _normalize_role(role)
    if normalized_role is None:
        return False, "Invalid role."
    username = username.strip()
    problem = _username_problem(username)
    if problem:
        return False, problem

    hasher = _get_password_hasher()
    try:
        password_hash = hasher.hash(password)
    except Exception:
        logger.exception(f"Failed to hash password for new user {username!r}")
        return False, "Failed to hash password."

    db = _get_db()
    with db.cursor() as cur:
        if _new_username_has_case_twin(cur, username):
            db.rollback()
            return False, USERNAME_CASE_TWIN_MESSAGE
        cur.execute(
            f"INSERT INTO audiomuse_users (username, password_hash, role, created_at, password_changed_at) "
            f"VALUES (%s, %s, %s, {UTC_NOW_SQL}, %s) "
            f"ON CONFLICT (username) DO NOTHING RETURNING id",
            (username, password_hash, normalized_role, _password_stamp()),
        )
        row = cur.fetchone()
    db.commit()
    if row is None:
        return False, "A user with that username already exists."
    return True, None


def _locked_admins(cur):
    # To avoid deadlocks when two admin changes race (delete, SSO demotion),
    # acquire the admin-group lock first in a stable order.
    cur.execute(
        "SELECT id, password_hash LIKE %s, disabled FROM audiomuse_users "
        "WHERE role = %s ORDER BY id FOR UPDATE",
        (_SSO_HASH_PATTERN, USER_ROLE_ADMIN),
    )
    return cur.fetchall()


def _oidc_revocation_key(issuer, client_id, marker, sid):
    identity = json.dumps([issuer, client_id, marker, sid], ensure_ascii=True)
    return hashlib.sha256(identity.encode('utf-8')).hexdigest()


def _oidc_sidless_key(issuer, client_id, marker):
    return _oidc_revocation_key(issuer, client_id, marker, None)


def _oidc_revocation_keys(session):
    issuer, client_id, marker, sid = (session[name] for name in ('issuer', 'client_id', 'marker', 'sid'))
    subject_keys = [_oidc_revocation_key(issuer, client_id, marker, '')]
    if not sid:
        subject_keys.append(_oidc_sidless_key(issuer, client_id, marker))
    session_keys = []
    if sid:
        session_keys = [
            _oidc_revocation_key(issuer, client_id, '', sid),
            _oidc_revocation_key(issuer, client_id, marker, sid),
        ]
    return subject_keys, session_keys


def _oidc_revocation_db_key(scope_key):
    import config as _cfg

    return _cfg.OIDC_REVOCATION_KEY_PREFIX + scope_key


def _oidc_session_revoked(cur, session, lock=False):
    subject_keys, session_keys = _oidc_revocation_keys(session)
    if lock:
        for key in sorted(subject_keys + session_keys):
            cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', (key,))
    subject_db_keys = [_oidc_revocation_db_key(key) for key in subject_keys]
    session_db_keys = [_oidc_revocation_db_key(key) for key in session_keys]
    cur.execute(
        'SELECT 1 FROM app_config '
        "WHERE updated_at + (%s * INTERVAL '1 second') > CURRENT_TIMESTAMP "
        'AND ((key = ANY(%s) AND value::bigint >= %s) OR key = ANY(%s)) LIMIT 1',
        (OIDC_REVOCATION_SECONDS, subject_db_keys, session['iat'], session_db_keys),
    )
    return cur.fetchone() is not None


def record_oidc_logout(issuer, client_id, subject, sid, issued_at):
    import config as _cfg

    marker = sso_password_marker(issuer, subject) if subject else ''
    keys = [_oidc_revocation_key(issuer, client_id, marker, sid or '')]
    if subject and sid:
        keys.append(_oidc_sidless_key(issuer, client_id, marker))
    db = _get_db()
    try:
        with db.cursor() as cur:
            for key in sorted(keys):
                cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', (key,))
            cur.execute(
                "DELETE FROM app_config WHERE key LIKE %s "
                "AND updated_at + (%s * INTERVAL '1 second') <= CURRENT_TIMESTAMP",
                (_cfg.OIDC_REVOCATION_KEY_PREFIX + '%', OIDC_REVOCATION_SECONDS),
            )
            for key in keys:
                cur.execute(
                    "INSERT INTO app_config (key, value, updated_at) VALUES (%s, %s, CURRENT_TIMESTAMP) "
                    "ON CONFLICT (key) DO UPDATE SET "
                    "value = GREATEST(app_config.value::bigint, EXCLUDED.value::bigint)::text, "
                    "updated_at = GREATEST(app_config.updated_at, EXCLUDED.updated_at)",
                    (_oidc_revocation_db_key(key), str(int(issued_at))),
                )
        db.commit()
    except Exception:
        db.rollback()
        raise


def sso_login_user(username, marker, want_admin, oidc_session=None):
    if not isinstance(username, str) or not username.strip() or _username_problem(username.strip()):
        return None, None, SSO_INVALID_USERNAME
    username = username.strip()
    role = USER_ROLE_ADMIN if want_admin else USER_ROLE_USER
    verified_at = oidc_session['iat'] if oidc_session is not None else None
    db = _get_db()
    try:
        with db.cursor() as cur:
            if oidc_session is not None and _oidc_session_revoked(cur, oidc_session, lock=True):
                db.rollback()
                return None, None, SSO_SESSION_REVOKED
            cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (marker,))
            cur.execute(
                "SELECT username, role, oidc_role_iat, id FROM audiomuse_users WHERE password_hash = %s ORDER BY id LIMIT 1",
                (marker,),
            )
            row = cur.fetchone()
            if row is None:
                if _new_username_has_case_twin(cur, username):
                    db.rollback()
                    return None, None, SSO_USERNAME_TAKEN
                cur.execute(
                    f"INSERT INTO audiomuse_users (username, password_hash, role, created_at, password_changed_at, oidc_role_iat) "  # nosec B608 - literal SQL; values are bound params
                    f"VALUES (%s, %s, %s, {UTC_NOW_SQL}, %s, %s) "
                    f"ON CONFLICT (username) DO NOTHING RETURNING id",
                    (username, marker, role, _password_stamp(), verified_at),
                )
                inserted = cur.fetchone()
                if inserted is None:
                    db.rollback()
                    return None, None, SSO_USERNAME_TAKEN
                user_id = inserted[0]
            else:
                username = row[0]
                current_role = _normalize_role(row[1]) or USER_ROLE_USER
                last_verified, user_id = row[2:]
                if (verified_at is not None and last_verified is not None and current_role != role
                        and (verified_at < last_verified or (verified_at == last_verified and want_admin))):
                    db.rollback()
                    return None, None, SSO_STALE_LOGIN
                if current_role != role:
                    if current_role == USER_ROLE_ADMIN and sum(
                        1 for _, _, disabled in _locked_admins(cur) if not disabled
                    ) <= 1:
                        db.rollback()
                        return None, None, SSO_LAST_ADMIN
                if current_role != role or verified_at is not None:
                    cur.execute(
                        "UPDATE audiomuse_users SET role = %s, oidc_role_iat = GREATEST(oidc_role_iat, %s) "
                        "WHERE id = %s AND password_hash = %s",
                        (role, verified_at, user_id, marker),
                    )
                    if cur.rowcount != 1:
                        db.rollback()
                        return None, None, SSO_RETRY
        db.commit()
        if oidc_session is not None:
            oidc_session['user_id'] = user_id
        return username, role, None
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        logger.exception(f"Failed to sign in SSO user {username!r}")
        return None, None, SSO_ERROR


def set_local_user_disabled(user_id, disabled):
    """Atomically disable or re-enable a local account.

    Returns ``(status, error)`` where ``status`` is one of:
    - ``"ok"``: the account state was updated (or already matched)
    - ``"not_found"``: no user with that id
    - ``"sso"``: the account is managed at the SSO provider
    - ``"last_admin"``: refused because it would leave no active admin
    - ``"invalid_id"`` / ``"invalid_disabled"``: bad input
    - ``"error"``: a database error occurred
    """
    try:
        user_id = int(user_id)
    except (TypeError, ValueError):
        return "invalid_id", "Invalid user id."
    if not isinstance(disabled, bool):
        return "invalid_disabled", "disabled must be true or false."
    db = _get_db()
    try:
        with db.cursor() as cur:
            admins = _locked_admins(cur)
            cur.execute(
                "SELECT role, password_hash LIKE %s, disabled FROM audiomuse_users "
                "WHERE id = %s FOR UPDATE",
                (_SSO_HASH_PATTERN, user_id),
            )
            row = cur.fetchone()
            if row is None:
                db.rollback()
                return "not_found", None
            target_role, target_sso, target_disabled = row
            if target_sso:
                db.rollback()
                return "sso", "SSO accounts are managed at the identity provider."
            if bool(target_disabled) == disabled:
                db.rollback()
                return "ok", None
            if disabled and target_role == USER_ROLE_ADMIN and sum(
                1 for _, _, admin_disabled in admins if not admin_disabled
            ) <= 1:
                db.rollback()
                return "last_admin", "At least one active administrator account must remain."
            if disabled:
                cur.execute(
                    "UPDATE audiomuse_users SET disabled = TRUE, password_changed_at = %s WHERE id = %s",
                    (_password_stamp(), user_id),
                )
            else:
                cur.execute(
                    "UPDATE audiomuse_users SET disabled = FALSE WHERE id = %s",
                    (user_id,),
                )
            updated = cur.rowcount
        db.commit()
        if not updated:
            return "not_found", None
        return "ok", None
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        logger.exception(f"Failed to update disabled state for user {user_id}")
        return "error", "Database error while updating user status."


def delete_additional_user_safe(user_id):
    """Atomically delete a user, refusing to delete the last admin.

    The row lookup, last-admin check, and delete all run in a single
    transaction that locks the affected rows with ``SELECT ... FOR UPDATE``,
    so concurrent admin deletions cannot race past the guard and end up
    with zero admins.

    Returns ``(status, error)`` where ``status`` is one of:
    - ``"deleted"``: the row was deleted (error is None)
    - ``"not_found"``: no user with that id
    - ``"last_admin"``: refused because it would remove the last admin
    - ``"invalid_id"``: the id was not an integer
    - ``"error"``: a database error occurred (error carries the message)
    """
    try:
        user_id = int(user_id)
    except (TypeError, ValueError):
        return "invalid_id", "Invalid user id."
    db = _get_db()
    try:
        with db.cursor() as cur:
            admins = _locked_admins(cur)
            cur.execute(
                "SELECT role, password_hash LIKE %s, disabled FROM audiomuse_users WHERE id = %s FOR UPDATE",
                (_SSO_HASH_PATTERN, user_id),
            )
            row = cur.fetchone()
            if row is None:
                db.rollback()
                return "not_found", None
            target_role, target_sso, target_disabled = row
            if target_role == USER_ROLE_ADMIN:
                remaining_active_admins = sum(
                    1 for _, _, admin_disabled in admins if not admin_disabled
                ) - (0 if target_disabled else 1)
                if remaining_active_admins <= 0:
                    db.rollback()
                    return "last_admin", None
                if not target_sso and not target_disabled and sum(
                    1 for _, sso, admin_disabled in admins
                    if not sso and not admin_disabled
                ) <= 1:
                    db.rollback()
                    return "last_admin", "At least one local administrator account must remain."
            cur.execute("DELETE FROM audiomuse_users WHERE id = %s", (user_id,))
            deleted = cur.rowcount
        db.commit()
        if not deleted:
            return "not_found", None
        return "deleted", None
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        logger.exception(f"Failed to atomically delete user {user_id}")
        return "error", "Database error while deleting user."


def update_additional_user_password(user_id, new_password):
    """Update a user's password and stamp ``password_changed_at`` so that
    session tokens issued before the change stop validating.
    Returns ``(ok, error_message)``.
    """
    try:
        user_id = int(user_id)
    except (TypeError, ValueError):
        return False, "Invalid user id."
    if not isinstance(new_password, str) or not new_password:
        return False, "Password is required."
    try:
        password_hash = _get_password_hasher().hash(new_password)
    except Exception:
        logger.exception(f"Failed to hash new password for user {user_id}")
        return False, "Failed to hash password."
    db = _get_db()
    with db.cursor() as cur:
        cur.execute(
            "UPDATE audiomuse_users SET password_hash = %s, password_changed_at = %s WHERE id = %s",
            (password_hash, _password_stamp(), user_id),
        )
        updated = cur.rowcount
    db.commit()
    if not updated:
        return False, "User not found."
    return True, None


_decoy_hashes = []


def _decoy_password_hash(hasher):
    if not _decoy_hashes:
        _decoy_hashes.append(hasher.hash(secrets.token_urlsafe(32)))
    return _decoy_hashes[0]


def verify_additional_user(username, password):
    """Verify credentials. Returns the role on success, otherwise None."""
    if not isinstance(username, str) or not isinstance(password, str):
        return None
    db = _get_db()
    with db.cursor() as cur:
        cur.execute(
            "SELECT password_hash, role, disabled FROM audiomuse_users WHERE username = %s",
            (username,),
        )
        row = cur.fetchone()
    if row is None:
        stored, role, disabled = None, None, False
    else:
        stored, role = row[0], row[1]
        disabled = bool(row[2]) if len(row) > 2 else False
    try:
        import argon2
    except ImportError:
        logger.exception("argon2 is not installed")
        return None
    usable = isinstance(stored, str) and bool(stored) and not _is_sso_hash(stored) and not disabled
    try:
        hasher = _get_password_hasher()
        if not usable:
            hasher.verify(_decoy_password_hash(hasher), password)
            return None
        hasher.verify(stored, password)
    except (argon2.exceptions.VerifyMismatchError, argon2.exceptions.VerificationError):
        return None
    except Exception:
        logger.exception("Unexpected error during password verification")
        return None
    return _normalize_role(role) or USER_ROLE_USER


def get_session_user(username):
    """Return internal account data for session validation, or None."""
    if not isinstance(username, str) or not username:
        return None
    db = _get_db()
    with db.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(
            "SELECT id, username, role, password_changed_at, disabled, "
            "CASE WHEN password_hash LIKE %s THEN password_hash END AS sso_marker "
            "FROM audiomuse_users WHERE username = %s",
            (_SSO_HASH_PATTERN, username),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        'id': row['id'],
        'username': row['username'],
        'role': _normalize_role(row['role']) or USER_ROLE_USER,
        'password_changed_at': row['password_changed_at'],
        'disabled': bool(row['disabled']) if 'disabled' in row else False,
        'sso': bool(row['sso_marker']),
        'sso_marker': row['sso_marker'],
    }


def _confirm_password_error(data):
    """Gate for sensitive user-management actions: the acting user must
    re-enter their own password as ``current_password``.

    Bearer-token (M2M) callers are exempt: the API token itself is the
    credential and there is no account password to confirm with.
    Returns an error message, or None when the action is confirmed.
    """
    if getattr(g, 'auth_method', None) == 'bearer':
        return None
    if getattr(g, 'auth_sso', False):
        return SSO_NO_PASSWORD_MESSAGE
    username = getattr(g, 'auth_user', None)
    password = data.get('current_password') if isinstance(data, dict) else None
    if (
        not isinstance(username, str)
        or not username
        or not isinstance(password, str)
        or not password
    ):
        return "Current password is required."
    if verify_additional_user(username, password) is None:
        return "Current password is incorrect."
    return None


def upsert_admin_user(username, password):
    """Create an admin row, or update the password and force admin role when
    the username already exists. Returns ``(ok, error_message)``.
    Used by the setup wizard for the install-time admin.
    """
    if not isinstance(username, str) or not username.strip():
        return False, "Username is required."
    if not isinstance(password, str) or not password:
        return False, "Password is required."
    username = username.strip()
    problem = _username_problem(username)
    if problem:
        return False, problem
    try:
        password_hash = _get_password_hasher().hash(password)
    except Exception:
        logger.exception(f"Failed to hash password for admin {username!r}")
        return False, "Failed to hash password."
    db = _get_db()
    with db.cursor() as cur:
        if _new_username_has_case_twin(cur, username):
            db.rollback()
            return False, USERNAME_CASE_TWIN_MESSAGE
        cur.execute(
            f"INSERT INTO audiomuse_users (username, password_hash, role, created_at, password_changed_at) "
            f"VALUES (%s, %s, %s, {UTC_NOW_SQL}, %s) "
            f"ON CONFLICT (username) DO UPDATE SET password_hash = EXCLUDED.password_hash, "
            f"role = 'admin', password_changed_at = EXCLUDED.password_changed_at",
            (username, password_hash, USER_ROLE_ADMIN, _password_stamp()),
        )
    db.commit()
    return True, None


def seed_admin_from_env():
    """One-time bridge for legacy installs.

    Bootstraps the first admin row in ``audiomuse_users`` when the table is
    empty and legacy admin credentials are present. Source precedence:

    1. ``audiomuse_users`` already has an admin -> no-op and purge stale
       legacy config too.
    2. Legacy ``AUDIOMUSE_USER`` / ``AUDIOMUSE_PASSWORD`` values in
       ``app_config`` -> seed from app_config and delete those rows.
    3. Legacy ``AUDIOMUSE_USER`` / ``AUDIOMUSE_PASSWORD`` environment vars ->
       seed from env.

    Idempotent: safe to call on every startup.
    """
    # 1. Users table already has an admin - clean up legacy config rows and bail.
    try:
        if count_admin_users() > 0:
            purge_legacy_admin_config()
            return False
    except Exception:
        logger.exception("seed_admin_from_env: failed to count admins")
        return False

    # 2. Fall back to legacy rows persisted in app_config.
    user, password, source = _read_legacy_admin_from_app_config()

    # 3. Fall back to real process environment variables.
    if not (user and password):
        user = os.environ.get('AUDIOMUSE_USER') or ''
        password = os.environ.get('AUDIOMUSE_PASSWORD') or ''
        source = 'env'

    if not (isinstance(user, str) and user.strip() and isinstance(password, str) and password):
        return False

    # Support legacy argon2 hashes stored in AUDIOMUSE_PASSWORD by inserting
    # them verbatim; otherwise hash the plaintext here.
    try:
        if isinstance(password, str) and password.startswith('$argon2'):
            password_hash = password
        else:
            password_hash = _get_password_hasher().hash(password)
    except Exception:
        logger.exception("seed_admin_from_env: failed to prepare password")
        return False
    db = _get_db()
    try:
        with db.cursor() as cur:
            cur.execute(
                f"INSERT INTO audiomuse_users (username, password_hash, role, created_at, password_changed_at) "
                f"VALUES (%s, %s, %s, {UTC_NOW_SQL}, %s) "
                f"ON CONFLICT (username) DO NOTHING",
                (user.strip(), password_hash, USER_ROLE_ADMIN, _password_stamp()),
            )
        db.commit()
        if source == 'app_config':
            safe_source = 'app_config'
        elif source == 'env':
            safe_source = 'env'
        else:
            safe_source = 'unknown'
        logger.info(
            "Seeded admin into audiomuse_users from %s.",
            safe_source,
        )
        # If we seeded from app_config, drop the legacy rows so subsequent
        # deletes of this admin from /users are not undone on next boot.
        if source == 'app_config':
            purge_legacy_admin_config()
        return True
    except Exception:
        db.rollback()
        logger.exception("seed_admin_from_env: insert failed")
        return False


def _read_legacy_admin_from_app_config():
    """Return ``(user, password, 'app_config')`` when legacy admin rows are
    present in ``app_config``, otherwise ``('', '', 'app_config')``.
    """
    db = _get_db()
    try:
        with db.cursor() as cur:
            cur.execute(
                "SELECT key, value FROM app_config "
                "WHERE key IN ('AUDIOMUSE_USER', 'AUDIOMUSE_PASSWORD')"
            )
            rows = cur.fetchall() or []
    except Exception:
        logger.exception(
            "_read_legacy_admin_from_app_config: lookup failed",
        )
        return '', '', 'app_config'
    values = {row[0]: row[1] for row in rows}
    return (
        values.get('AUDIOMUSE_USER', '') or '',
        values.get('AUDIOMUSE_PASSWORD', '') or '',
        'app_config',
    )


def purge_legacy_admin_config():
    """Remove any stale ``AUDIOMUSE_USER`` / ``AUDIOMUSE_PASSWORD`` rows from
    ``app_config``. Called once an admin exists in ``audiomuse_users`` so
    the users table remains the sole source of truth.
    """
    db = _get_db()
    try:
        with db.cursor() as cur:
            cur.execute(
                "DELETE FROM app_config WHERE key IN ('AUDIOMUSE_USER', 'AUDIOMUSE_PASSWORD')"
            )
            removed = cur.rowcount
        db.commit()
        if removed:
            logger.info(
                "Purged %d legacy AUDIOMUSE_USER/AUDIOMUSE_PASSWORD row(s) from app_config.",
                removed,
            )
        return removed
    except Exception:
        db.rollback()
        logger.exception("purge_legacy_admin_config failed")
        return 0


# --- Barrier helpers --------------------------------------------------------


def setup_status():
    from tasks.setup_manager import SetupManager
    import config as _cfg

    sm = SetupManager()

    if not sm._is_valid_server_config(_cfg):
        return True, None

    auth_enabled = getattr(_cfg, 'AUTH_ENABLED', True)
    if isinstance(auth_enabled, str):
        auth_enabled = auth_enabled.strip().lower() == 'true'
    if not auth_enabled:
        return False, None

    try:
        return count_admin_users() <= 0, None
    except Exception as exc:
        logger.exception(
            "Failed to count admin users while checking setup status"
        )
        return True, exc


def check_setup_needed():
    """Return True when the install still needs the setup wizard."""
    return setup_status()[0]


def _session_jti_revoked(jti):
    import config as _cfg

    db = None
    try:
        db = _get_db()
        with db.cursor() as cur:
            cur.execute(
                'SELECT 1 FROM app_config '
                "WHERE key = %s AND updated_at + (%s * INTERVAL '1 second') > CURRENT_TIMESTAMP",
                (_cfg.SESSION_REVOKED_KEY_PREFIX + jti, SESSION_REVOCATION_SECONDS),
            )
            return cur.fetchone() is not None
    except Exception:
        logger.exception('Failed to check session revocation')
        try:
            if db is not None:
                db.rollback()
        except Exception:
            pass
        return True


def _revoke_session_token(token):
    secret = _jwt_secret()
    if not token or not secret:
        return
    try:
        payload = pyjwt.decode(
            token, secret, algorithms=['HS256'],
            options={'require': ['jti'], 'verify_exp': False},
        )
    except pyjwt.InvalidTokenError:
        return
    jti = payload.get('jti')
    if not isinstance(jti, str) or not jti:
        return
    import config as _cfg

    db = None
    try:
        db = _get_db()
        with db.cursor() as cur:
            cur.execute(
                "DELETE FROM app_config WHERE key LIKE %s "
                "AND updated_at + (%s * INTERVAL '1 second') <= CURRENT_TIMESTAMP",
                (_cfg.SESSION_REVOKED_KEY_PREFIX + '%', SESSION_REVOCATION_SECONDS),
            )
            cur.execute(
                "INSERT INTO app_config (key, value, updated_at) VALUES (%s, %s, CURRENT_TIMESTAMP) "
                "ON CONFLICT (key) DO UPDATE SET updated_at = CURRENT_TIMESTAMP",
                (_cfg.SESSION_REVOKED_KEY_PREFIX + jti, '1'),
            )
        db.commit()
    except Exception:
        logger.exception('Failed to record session logout')
        try:
            if db is not None:
                db.rollback()
        except Exception:
            pass


def _session_from_token(token, jwt_secret):
    """Fully validate a session cookie: JWT signature/expiry, then the user
    row in the database. A session is only valid while its user still exists
    and the token was issued at or after the user's last password change, so
    deleting a user or changing a password revokes their live sessions.

    Returns ``(username, role, sso)`` from the database (authoritative over the
    token claims), or None. Fails closed on malformed claims and DB errors.
    """
    if not token or not jwt_secret:
        return None
    try:
        payload = pyjwt.decode(token, jwt_secret, algorithms=['HS256'],
                               options={'require': ['sub', 'iat', 'exp']})
    except pyjwt.InvalidTokenError:
        return None
    username = payload.get('sub')
    iat = payload.get('iat')
    if not isinstance(username, str) or not username or not isinstance(iat, (int, float)):
        return None
    try:
        row = get_session_user(username)
    except Exception:
        logger.exception("Failed to load session user for token validation")
        return None
    if row is None:
        return None
    if row.get('disabled'):
        return None
    jti = payload.get('jti')
    if isinstance(jti, str) and jti and _session_jti_revoked(jti):
        return None
    oidc_session = payload.get('oidc')
    if row.get('sso'):
        import config as _cfg

        # Older SSO cookies had no provider-session identity. Reauthenticate
        # them so a back-channel logout can unambiguously invalidate them.
        if not isinstance(oidc_session, dict) or not _cfg.OIDC_ENABLED:
            return None
        if (
            not isinstance(oidc_session.get('issuer'), str)
            or oidc_session['issuer'].rstrip('/') != oidc_issuer_from_input(_cfg.OIDC_ISSUER_URL).rstrip('/')
            or oidc_session.get('client_id') != _cfg.OIDC_CLIENT_ID
            or oidc_session.get('marker') != row.get('sso_marker')
            or not oidc_session.get('marker')
            or oidc_session.get('user_id') != row.get('id')
            or not isinstance(oidc_session.get('sid'), str)
            or not isinstance(oidc_session.get('iat'), int)
            or oidc_session.get('user_group') != (_cfg.OIDC_USER_GROUP or '').strip()
            or oidc_session.get('admin_group') != (_cfg.OIDC_ADMIN_GROUP or '').strip()
            or oidc_session.get('config_fingerprint') != oidc_config_fingerprint(jwt_secret)
        ):
            return None
        try:
            with _get_db().cursor() as cur:
                if _oidc_session_revoked(cur, oidc_session):
                    return None
        except Exception:
            logger.exception('Failed to check SSO session revocation')
            try:
                _get_db().rollback()
            except Exception:
                pass
            return None
    elif oidc_session is not None:
        return None
    changed_at = row['password_changed_at']
    if changed_at is not None:
        # Normalize a tz-aware stamp (hand-migrated TIMESTAMPTZ column) to
        # the naive-UTC convention our own DDL produces.
        if changed_at.tzinfo is not None:
            changed_at = changed_at.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        # A signed token can still carry an absurd iat (PyJWT only rejects
        # future values); fail closed instead of letting the conversion
        # error escape the auth barrier as a 500.
        try:
            issued_at = datetime.datetime.fromtimestamp(
                int(iat), datetime.timezone.utc
            ).replace(tzinfo=None)
        except (OverflowError, OSError, ValueError):
            return None
        if issued_at < changed_at:
            return None
    role = row['role']
    if row.get('sso') and payload.get('role') != USER_ROLE_ADMIN:
        # A session issued with ordinary-user privileges cannot gain admin
        # access simply because another browser signs in as the same user.
        role = USER_ROLE_USER
    return row['username'], role, bool(row.get('sso'))


def _issue_session_token(username, role, secret, *, oidc_session=None):
    now = datetime.datetime.now(datetime.timezone.utc)
    payload = {
        'sub': username,
        'role': role,
        'iat': now,
        'exp': now + datetime.timedelta(seconds=SESSION_SECONDS),
        'jti': secrets.token_hex(16),
    }
    if oidc_session is not None:
        payload['oidc'] = {'config_fingerprint': oidc_config_fingerprint(secret), **oidc_session}
    return pyjwt.encode(payload, secret, algorithm='HS256')


def _set_session_cookie(resp, token):
    resp.set_cookie(
        'audiomuse_jwt',
        token,
        path='/',
        httponly=True,
        samesite='Strict',
        # Secure when the original request was HTTPS, including via a reverse
        # proxy (X-Forwarded-Proto) even when ProxyFix is disabled.
        secure=_original_request_is_https(),
        max_age=SESSION_SECONDS,
    )


def check_auth_needed(jwt_secret):
    """Check if the current request requires authentication.

    Returns None when the request is authenticated or auth is disabled.
    Returns a Response (redirect or JSON 401) otherwise.
    Populates ``flask.g.auth_role``, ``flask.g.auth_user``,
    ``flask.g.auth_method`` ('session' or 'bearer') and ``flask.g.auth_sso``.
    """
    import config as _cfg

    # Default: when auth is disabled every request behaves as an admin.
    g.auth_role = 'admin'
    g.auth_user = None
    g.auth_method = None
    g.auth_sso = False

    if not _cfg.AUTH_ENABLED:
        return None

    # Check valid JWT cookie. Never attempt verification with an empty/None
    # secret: PyJWT validates HS256 tokens signed with an empty key (it only
    # warns), so a blank secret would let anyone forge an admin token. Fail
    # closed by treating a missing secret as "no valid session".
    session = _session_from_token(request.cookies.get('audiomuse_jwt'), jwt_secret)
    if session is not None:
        g.auth_user, g.auth_role, g.auth_sso = session
        g.auth_method = 'session'
        return None

    # Check valid Bearer token (M2M callers) - always admin-equivalent.
    # Use secrets.compare_digest to avoid leaking token contents via timing.
    auth_header = request.headers.get('Authorization', '')
    if (
        auth_header.startswith('Bearer ')
        and _cfg.API_TOKEN
        and secrets.compare_digest(auth_header[7:].encode('utf-8'), _cfg.API_TOKEN.encode('utf-8'))
    ):
        g.auth_role = 'admin'
        g.auth_user = None
        g.auth_method = 'bearer'
        return None

    # Not authenticated
    if request.path.startswith('/api/'):
        return json_error(ERR_UNAUTHORIZED, "Unauthorized")
    return redirect(url_for('login_page'))


# URL prefixes reserved for admin users. Normal users get a 403 (API) or a
# redirect to the dashboard (page requests).
# Note: /users and /api/users are intentionally NOT here. Any authenticated
# user can reach them; the per-request handlers enforce that non-admins
# only see and modify their own account.
_ADMIN_PATH_PREFIXES = (
    '/setup',
    _API_SETUP_PATH,
    '/cleaning',
    '/api/cleaning',
    '/cron',
    '/api/cron',
    '/backup',
    '/api/backup',
    '/provider-migration',
    '/api/migration',
    '/analysis',
    '/api/analysis',
    '/api/clustering',
    '/api/cancel',
    '/api/cancel_all',
    '/api/rebuild_map_cache',
    '/api/clap/cache/refresh',
    '/api/lyrics/cache/refresh',
    '/api/sem_grove/cache/refresh',
    '/api/plugins',
)

# Exact paths that are admin-only but must NOT gate their subtree. The plugin
# manager page lives at /plugins, while installed plugin pages live under
# /plugins/<id>/ and stay reachable by any authenticated user - except a
# plugin's own settings page, which is admin-only and gated by matched endpoint
# in check_admin_needed (its URL is plugin-defined, so it can't be a fixed path).
_ADMIN_EXACT_PATHS = (
    '/plugins',
)

# Paths the FIRST-RUN setup wizard needs while no admin account exists yet.
# The wizard is unauthenticated by definition, and /api/setup is already fully
# open in this window (it writes the media-server credentials and creates the
# first admin). The wizard configures its media servers through the registry
# API and polls the alignment task that adding one enqueues, so those endpoints
# are open in exactly the same window and are gated again - admin-only for
# every mutation - the moment setup completes.
_SETUP_ALLOWED_PREFIXES = (
    '/setup',
    _API_SETUP_PATH,
    '/api/servers',
    '/api/status',
    '/api/cancel',
)


def is_setup_allowed_path(path):
    """True when ``path`` is one the first-run wizard is allowed to reach."""
    if not path:
        return False
    for prefix in _SETUP_ALLOWED_PREFIXES:
        if path == prefix or path.startswith(prefix + '/'):
            return True
    return False


def is_admin_path(path):
    """Return True if ``path`` should only be accessible to admin users."""
    if not path:
        return False
    if path in _ADMIN_EXACT_PATHS:
        return True
    for prefix in _ADMIN_PATH_PREFIXES:
        if path == prefix or path.startswith(prefix + '/'):
            return True
    return False


def _is_plugin_settings_endpoint():
    """True when the matched endpoint is a plugin's own settings page.

    Installed plugin pages under ``/plugins/<id>/`` are reachable by any
    authenticated user, but a plugin's settings page is admin-only. It is
    matched by Flask endpoint rather than URL path because the settings URL is
    chosen by the plugin, not the core.
    """
    if not request.path.startswith('/plugins/'):
        return False
    endpoint = request.endpoint
    if not endpoint:
        return False
    try:
        from plugin.manager import plugin_manager
        return endpoint in plugin_manager.settings_endpoints()
    except Exception:
        return False


def check_admin_needed():
    """If the current request targets an admin-only path and the caller is
    not an admin, return an appropriate response. Otherwise return None.
    Must be called *after* ``check_auth_needed``.
    """
    import config as _cfg

    if not _cfg.AUTH_ENABLED:
        return None
    if not (is_admin_path(request.path) or _is_plugin_settings_endpoint()):
        return None
    role = getattr(g, 'auth_role', None)
    if role == 'admin':
        return None
    current_app.logger.warning(
        "Non-admin user denied access to admin path %r",
        request.path,
    )
    if request.path.startswith('/api/'):
        if request.path == _API_SETUP_PATH:
            return json_error(
                ERR_FORBIDDEN,
                "Error saving configuration: Non-admin user denied access to admin path. "
                "Please refresh the page and try again.",
            )
        return json_error(ERR_FORBIDDEN, "Forbidden")
    return redirect(url_for('dashboard_bp.dashboard_page'))


def auth_setup_barrier():
    """Single before_request guard: setup -> auth -> admin."""
    if request.path.startswith('/static/') or request.path in ('/api/health', OIDC_BACKCHANNEL_LOGOUT_PATH):
        return

    setup_needed, outage = setup_status()
    if setup_needed:
        if outage is not None and classify(outage, ERR_DB_QUERY) == ERR_DB_CONNECTION:
            if wants_json_error(request.path):
                return json_exception(
                    outage, ERR_DB_CONNECTION,
                    "The database is unavailable, so the request cannot be authorised. "
                    "Retry shortly.",
                )
            return current_app.response_class(
                "The database is unavailable. Check the container logs and retry shortly.",
                status=503, mimetype='text/plain',
            )
        # Handlers reached during first run (the media-server registry) read
        # this to know the wizard - not an authenticated admin - is the caller.
        g.setup_needed = True
        if is_setup_allowed_path(request.path):
            return
        if request.path.startswith('/api/'):
            current_app.logger.warning(
                "API access blocked because setup is still required: %r",
                request.path,
            )
            return json_error(ERR_FORBIDDEN, "Setup required")
        return redirect(url_for('setup_page'))

    if request.path in _AUTH_OPEN_PATHS:
        return
    auth_response = check_auth_needed(_jwt_secret())
    if auth_response:
        return auth_response

    admin_response = check_admin_needed()
    if admin_response:
        return admin_response


# --- JWT secret resolution --------------------------------------------------


def resolve_jwt_secret(setup_manager):
    """Return a usable JWT secret, generating and persisting one if needed.

    Reads ``config.JWT_SECRET`` first; when empty and auth is enabled,
    refreshes config (another worker may have saved one), then generates and
    stores a new random secret. Generation is gated on ``AUTH_ENABLED`` so a
    secret is never persisted on an auth-disabled deployment (the setup flow
    deletes JWT_SECRET when auth is turned off, and enabling auth forces a
    restart that re-runs this). Safe to call only after ``init_db``.
    """
    import config as _cfg

    secret = _cfg.JWT_SECRET
    if secret or not _cfg.AUTH_ENABLED:
        return secret
    _cfg.refresh_config()
    secret = _cfg.JWT_SECRET
    if secret:
        return secret
    secret = secrets.token_hex(32)
    setup_manager.save_config_values({'JWT_SECRET': secret})
    _cfg.JWT_SECRET = secret
    logger.warning(
        "JWT_SECRET was not set. A random secret has been generated and saved to the database. "
        "Set JWT_SECRET in your .env for full control."
    )
    return secret


# --- Auth routes ------------------------------------------------------------
# Routes are registered directly on the Flask app inside init_app() so their
# endpoint names stay unqualified (``login_page``, ``logout_endpoint``, ...)
# and match the names used by existing templates via ``url_for``.


def _sso_start_on_redirect_host(redirect_uri):
    redirect_uri = (redirect_uri or '').strip()
    if (not redirect_uri.endswith(OIDC_CALLBACK_PATH)
            or oidc_url_problem(redirect_uri, 'single sign-on redirect URL')
            or _url_host(redirect_uri) == _url_host(f'//{request.host}')):
        return None
    return redirect_uri.removesuffix(OIDC_CALLBACK_PATH) + OIDC_START_PATH


def render_login(login_error=None, sso_redirect=None, sso_retry=False):
    import config as _cfg

    return render_template(
        'login.html',
        title='Login - AudioMuse-AI',
        login_error=login_error,
        sso_redirect=sso_redirect,
        sso_retry=sso_retry,
        sso_start_url=_sso_start_on_redirect_host(_cfg.OIDC_REDIRECT_URI),
        oidc_enabled=bool(_cfg.AUTH_ENABLED and _cfg.OIDC_ENABLED),
        oidc_label=(_cfg.OIDC_BUTTON_LABEL or '').strip() or _cfg._OIDC_PROVIDER_DEFAULTS['OIDC_BUTTON_LABEL'],
    )


def login_page():
    """
    Login page.
    ---
    tags:
      - Auth
    summary: HTML login form. Redirects to the dashboard when already authenticated.
    responses:
      200:
        description: Login HTML rendered.
      302:
        description: Already authenticated or auth disabled - redirect to dashboard.
    """
    import config as _cfg

    if not _cfg.AUTH_ENABLED:
        return redirect(url_for('dashboard_bp.dashboard_page'))
    if _session_from_token(request.cookies.get('audiomuse_jwt'), _jwt_secret()) is not None:
        return redirect(url_for('dashboard_bp.dashboard_page'))
    return render_login()


def _url_host(value):
    try:
        return urlsplit(value).hostname
    except ValueError:
        return None


def _cross_site_browser_request():
    if request.headers.get('Sec-Fetch-Site') != 'cross-site':
        return False
    forwarded_hosts = request.headers.get('X-Forwarded-Host', '').split(',')
    own_hosts = {_url_host(f'//{host.strip()}') for host in (request.host, *forwarded_hosts)}
    page_hosts = {_url_host(request.headers.get(header, '')) for header in ('Origin', 'Referer')}
    return (own_hosts - {None}).isdisjoint(page_hosts)


def auth_endpoint():
    """
    Authenticate and issue a JWT session cookie.
    ---
    tags:
      - Auth
    summary: Validate credentials and set the `audiomuse_jwt` HttpOnly cookie (8h TTL).
    description: |
      Accepts JSON or form-urlencoded body. The `API_TOKEN` is never returned
      in the body. AJAX callers (with `X-Requested-With: XMLHttpRequest`) get
      a JSON response; browser form posts get a 302 redirect to the dashboard.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [user, password]
            properties:
              user:
                type: string
              password:
                type: string
        application/x-www-form-urlencoded:
          schema:
            type: object
            properties:
              user:
                type: string
              password:
                type: string
    responses:
      200:
        description: AJAX login succeeded; cookie set.
      302:
        description: Browser login succeeded; redirect to dashboard.
      401:
        description: Invalid credentials.
      404:
        description: Auth not configured (disabled or no admin user).
      500:
        description: Database error while validating.
    """
    import config as _cfg

    if _cross_site_browser_request():
        return json_error(ERR_FORBIDDEN, "Cross-site request refused", http_status=403)
    if not _cfg.AUTH_ENABLED:
        return json_error(ERR_NOT_FOUND, "Auth not configured")
    try:
        admin_count = count_admin_users()
    except Exception as e:
        current_app.logger.exception(
            'Failed to count admin users during authentication',
        )
        return json_exception(e, ERR_DB_QUERY)
    if admin_count <= 0:
        current_app.logger.warning(
            "Auth is enabled but no admin account is configured. "
            "Complete the setup wizard to create one."
        )
        return json_error(ERR_NOT_FOUND, "Auth not configured")

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = request.form.to_dict()
    if not isinstance(data, dict):
        data = {}

    user = data.get('user', '')
    password = data.get('password', '')
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'

    role = verify_additional_user(user, password) if user else None
    if role is None:
        current_app.logger.warning(f"Failed login attempt for user: {user!r}")
        if is_ajax:
            return json_error(ERR_UNAUTHORIZED, "Invalid credentials")
        return render_login(login_error='Invalid username or password.')

    secret = _jwt_secret()
    if not secret:
        # Refuse to mint a session signed with an empty key - such a token
        # would be trivially forgeable. This should never happen once
        # resolve_jwt_secret has run, so surface it as a server error.
        current_app.logger.error("Cannot issue session token: JWT secret is not configured.")
        return json_error(
            ERR_CONFIG_INVALID, "Server authentication is misconfigured.", http_status=500
        )

    token = _issue_session_token(user, role, secret)

    if is_ajax:
        resp = make_response(jsonify({"status": "ok"}), 200)
    else:
        resp = make_response(redirect(url_for('dashboard_bp.dashboard_page')))
    _set_session_cookie(resp, token)
    resp.delete_cookie(OIDC_FLOW_COOKIE, path='/', httponly=True, samesite='Lax',
                       secure=_original_request_is_https())
    return resp


def logout_endpoint():
    """
    Log out.
    ---
    tags:
      - Auth
    summary: Clear the JWT session cookie. AJAX gets 200, browser gets 302 to /login.
    responses:
      200:
        description: AJAX logout acknowledged.
      302:
        description: Browser logout - redirect to /login.
    """
    if _cross_site_browser_request():
        return json_error(ERR_FORBIDDEN, "Cross-site request refused", http_status=403)
    _revoke_session_token(request.cookies.get('audiomuse_jwt'))
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    if is_ajax:
        resp = make_response(jsonify({"status": "logged_out"}), 200)
    else:
        resp = make_response(redirect(url_for('login_page')))
    resp.delete_cookie('audiomuse_jwt', path='/', samesite='Strict')
    resp.delete_cookie(OIDC_FLOW_COOKIE, path='/', httponly=True, samesite='Lax',
                       secure=_original_request_is_https())
    return resp


# --- /api/users -------------------------------------------------------------
# Admins can list and manage every account. Non-admins can only see and
# modify their own row; the handlers below enforce that explicitly.


def list_users_endpoint():
    """
    List user accounts.
    ---
    tags:
      - Users
    summary: Return user accounts (admin sees all; non-admin sees only their own row).
    responses:
      200:
        description: User list with caller metadata.
        content:
          application/json:
            schema:
              type: object
              properties:
                users:
                  type: array
                  items:
                    type: object
                current_user:
                  type: string
                is_admin:
                  type: boolean
      404:
        description: Auth disabled.
      500:
        description: Database error.
    """
    import config as _cfg

    if not _cfg.AUTH_ENABLED:
        return json_error(ERR_NOT_FOUND, "Auth not configured")
    role = getattr(g, 'auth_role', None)
    current_username = getattr(g, 'auth_user', None)
    try:
        if role == 'admin':
            users = list_additional_users()
        else:
            # Scope the query to the caller so non-admins never receive
            # other users' rows from the database at all.
            users = list_additional_users(username=current_username) if current_username else []
    except Exception as e:
        current_app.logger.exception("Failed to list users")
        return json_exception(e, ERR_DB_QUERY)
    return jsonify(
        {
            "users": users,
            "current_user": current_username,
            "is_admin": role == 'admin',
        }
    )


def create_user_endpoint():
    """
    Create a user account.
    ---
    tags:
      - Users
    summary: Admin-only. Create a new user with role `user` or `admin`.
    description: |
      Session (cookie) callers must confirm the operation with their own
      password in `current_password`; bearer-token callers are exempt.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [username, password, current_password]
            properties:
              username:
                type: string
              password:
                type: string
              current_password:
                type: string
                description: The acting admin's own password. Required for session callers.
              role:
                type: string
                enum: [user, admin]
                default: user
    responses:
      201:
        description: User created.
      400:
        description: Invalid role / missing fields / missing or wrong current_password / username conflict.
      403:
        description: Caller is not an admin.
      404:
        description: Auth disabled.
    """
    import config as _cfg

    if not _cfg.AUTH_ENABLED:
        return json_error(ERR_NOT_FOUND, "Auth not configured")
    if getattr(g, 'auth_role', None) != 'admin':
        return json_error(ERR_FORBIDDEN, "Forbidden")
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    role = (data.get('role') or USER_ROLE_USER).strip().lower()
    if role not in (USER_ROLE_USER, USER_ROLE_ADMIN):
        return json_error(ERR_INVALID_REQUEST, "Role must be 'user' or 'admin'.")
    if not username or not password:
        return json_error(ERR_INVALID_REQUEST, "Username and password are required.")
    confirm_error = _confirm_password_error(data)
    if confirm_error:
        return json_error(ERR_INVALID_REQUEST, confirm_error)
    ok, err = create_additional_user(username, password, role=role)
    if not ok:
        return json_error(ERR_INVALID_REQUEST, err or "Failed to create user.")
    return jsonify({"status": "ok"}), 201


def delete_user_endpoint(user_id):
    """
    Delete a user account.
    ---
    tags:
      - Users
    summary: Admin-only. Refuses self-deletion and refuses to remove the last admin.
    description: |
      Deleting a user immediately invalidates that user's active sessions.
      Session (cookie) callers must confirm the operation with their own
      password in `current_password`; bearer-token callers are exempt.
    parameters:
      - name: user_id
        in: path
        required: true
        schema: { type: integer }
    requestBody:
      required: false
      content:
        application/json:
          schema:
            type: object
            properties:
              current_password:
                type: string
                description: The acting admin's own password. Required for session callers.
    responses:
      200:
        description: User deleted.
      400:
        description: Invalid id, missing/wrong current_password, or attempt to delete self / the last admin.
      403:
        description: Caller is not an admin.
      404:
        description: Auth disabled or user not found.
      500:
        description: Database error.
    """
    import config as _cfg

    if not _cfg.AUTH_ENABLED:
        return json_error(ERR_NOT_FOUND, "Auth not configured")
    if getattr(g, 'auth_role', None) != 'admin':
        return json_error(ERR_FORBIDDEN, "Forbidden")
    target = get_additional_user_by_id(user_id)
    if not target:
        return json_error(ERR_NOT_FOUND, "User not found.")
    current_username = getattr(g, 'auth_user', None)
    if current_username and target['username'] == current_username:
        return json_error(ERR_INVALID_REQUEST, "You cannot delete your own account.")
    confirm_error = _confirm_password_error(request.get_json(silent=True))
    if confirm_error:
        return json_error(ERR_INVALID_REQUEST, confirm_error)
    status, err = delete_additional_user_safe(user_id)
    if status == "deleted":
        return jsonify({"status": "ok"})
    if status == "not_found":
        return json_error(ERR_NOT_FOUND, "User not found.")
    if status == "last_admin":
        return json_error(ERR_INVALID_REQUEST, err or "At least one admin account must remain.")
    if status == "invalid_id":
        return json_error(ERR_INVALID_REQUEST, err or "Invalid user id.")
    # status == "error"
    return json_error(
        ERR_DB_QUERY, err or "Could not delete user; please try again.", http_status=500
    )


def set_user_disabled_endpoint(user_id):
    """
    Disable or re-enable a local user account.
    ---
    tags:
      - Users
    summary: Admin-only. Disable or enable a local account without a password confirmation.
    description: |
      SSO accounts are managed at the identity provider and are refused here.
      Disabling revokes the target's active sessions immediately; an admin
      cannot disable their own account or the last active administrator.
      `disabled` defaults to true when omitted.
    parameters:
      - name: user_id
        in: path
        required: true
        schema: { type: integer }
    requestBody:
      required: false
      content:
        application/json:
          schema:
            type: object
            properties:
              disabled:
                type: boolean
                default: true
    responses:
      200:
        description: Account state updated.
      400:
        description: Invalid input, SSO account, self-disable or last active admin.
      403:
        description: Caller is not an admin.
      404:
        description: Auth disabled or user not found.
      500:
        description: Database error.
    """
    import config as _cfg

    if not _cfg.AUTH_ENABLED:
        return json_error(ERR_NOT_FOUND, "Auth not configured")
    if getattr(g, 'auth_role', None) != 'admin':
        return json_error(ERR_FORBIDDEN, "Forbidden")
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    disabled = data.get('disabled', True)
    if not isinstance(disabled, bool):
        return json_error(ERR_INVALID_REQUEST, "disabled must be true or false.")
    target = get_additional_user_by_id(user_id)
    if not target:
        return json_error(ERR_NOT_FOUND, "User not found.")
    current_username = getattr(g, 'auth_user', None)
    if disabled and current_username and target['username'] == current_username:
        return json_error(ERR_INVALID_REQUEST, "You cannot disable your own account.")
    status, err = set_local_user_disabled(user_id, disabled)
    if status == "ok":
        return jsonify({"status": "ok", "disabled": disabled})
    if status == "not_found":
        return json_error(ERR_NOT_FOUND, "User not found.")
    if status in ("sso", "last_admin", "invalid_id", "invalid_disabled"):
        return json_error(ERR_INVALID_REQUEST, err or "Could not update user status.")
    return json_error(
        ERR_DB_QUERY, err or "Could not update user status; please try again.", http_status=500
    )


def update_user_password_endpoint(user_id):
    """
    Change a user's password.
    ---
    tags:
      - Users
    summary: Admin can change anyone's password; non-admin can only change their own.
    description: |
      Changing a password immediately invalidates the target user's active
      sessions. Session (cookie) callers must confirm the operation with
      their own password in `current_password` - both for self-service
      changes and for admins changing someone else's password; bearer-token
      callers are exempt. When users change their own password, the response
      sets a fresh session cookie so their current session stays valid.
    parameters:
      - name: user_id
        in: path
        required: true
        schema: { type: integer }
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [password, current_password]
            properties:
              password:
                type: string
              current_password:
                type: string
                description: The acting user's own password. Required for session callers.
    responses:
      200:
        description: Password updated.
      400:
        description: Validation error (missing password, missing/wrong current_password, etc.).
      403:
        description: Forbidden. Non-admins get this for any id other than their
          own row, including unknown ids, so they cannot probe which ids exist.
      404:
        description: Auth disabled or user not found.
    """
    import config as _cfg

    if not _cfg.AUTH_ENABLED:
        return json_error(ERR_NOT_FOUND, "Auth not configured")
    role = getattr(g, 'auth_role', None)
    current_username = getattr(g, 'auth_user', None)
    target = get_additional_user_by_id(user_id)
    if role != 'admin' and (target is None or target['username'] != current_username):
        return json_error(ERR_FORBIDDEN, "Forbidden")
    if not target:
        return json_error(ERR_NOT_FOUND, "User not found.")
    if target.get('sso'):
        return json_error(
            ERR_INVALID_REQUEST,
            "This account signs in with SSO and has no password here.",
        )
    data = request.get_json(silent=True) or {}
    new_password = data.get('password') or ''
    if not isinstance(new_password, str) or not new_password:
        return json_error(ERR_INVALID_REQUEST, "Password is required.")
    confirm_error = _confirm_password_error(data)
    if confirm_error:
        return json_error(ERR_INVALID_REQUEST, confirm_error)
    ok, err = update_additional_user_password(user_id, new_password)
    if not ok:
        return json_error(ERR_INVALID_REQUEST, err or "Failed to update password.")
    resp = jsonify({"status": "ok"})
    if current_username and target['username'] == current_username:
        secret = _jwt_secret()
        if secret:
            _set_session_cookie(
                resp, _issue_session_token(current_username, role or USER_ROLE_USER, secret)
            )
    return resp


# --- Flask registration -----------------------------------------------------


def init_app(app, setup_manager, jwt_secret_getter):
    """Wire the auth barrier and auth routes onto ``app``.

    ``jwt_secret_getter`` is a zero-arg callable returning the current JWT
    secret; this indirection lets ``app.py`` resolve the secret lazily after
    ``init_db`` without a hard dependency on the startup order.
    ``setup_manager`` is accepted for API symmetry with the rest of the app;
    the module does not currently need to keep a reference.
    """
    global _jwt_secret_getter
    _jwt_secret_getter = jwt_secret_getter

    app.before_request(auth_setup_barrier)
    app.add_url_rule('/login', endpoint='login_page', view_func=login_page, methods=['GET'])
    app.add_url_rule('/auth', endpoint='auth_endpoint', view_func=auth_endpoint, methods=['POST'])
    app.add_url_rule(
        '/logout', endpoint='logout_endpoint', view_func=logout_endpoint, methods=['POST']
    )
    app.add_url_rule(
        '/api/users', endpoint='list_users_endpoint', view_func=list_users_endpoint, methods=['GET']
    )
    app.add_url_rule(
        '/api/users',
        endpoint='create_user_endpoint',
        view_func=create_user_endpoint,
        methods=['POST'],
    )
    app.add_url_rule(
        '/api/users/<int:user_id>',
        endpoint='delete_user_endpoint',
        view_func=delete_user_endpoint,
        methods=['DELETE'],
    )
    app.add_url_rule(
        '/api/users/<int:user_id>/disabled',
        endpoint='set_user_disabled_endpoint',
        view_func=set_user_disabled_endpoint,
        methods=['PUT'],
    )
    app.add_url_rule(
        '/api/users/<int:user_id>/password',
        endpoint='update_user_password_endpoint',
        view_func=update_user_password_endpoint,
        methods=['PUT'],
    )

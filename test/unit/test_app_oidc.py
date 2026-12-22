# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the OIDC single sign-on flow in app_oidc.

Drives /auth/oidc/start and /auth/oidc/callback through a Flask test client
against an in-process fake provider (discovery, token, userinfo and JWKS
answered by mocks), with the account mapping in app_auth mocked.

Main Features:
* Full round trips with RS256 (JWKS) and HS256 (client secret) ID tokens,
  PKCE checked by the fake token endpoint, and the session cookie issued.
* Refusals: state, nonce, audience, issuer, expiry, algorithm confusion,
  missing or forged flow cookie, provider errors, userinfo subject mismatch.
* Claim handling: userinfo only when a claim is missing, admin group mapping,
  issuer trailing slash, redirect URL override and forwarded scheme.
"""

import base64
import contextlib
import hashlib
import hmac
import json
import os
import threading
import time
from urllib.parse import parse_qs, urlsplit

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from flask import Blueprint, Flask
from jwt.algorithms import RSAAlgorithm

import app_auth
import app_oidc
import config

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ISSUER = 'https://idp.example.test/application/o/audiomuse/'
CLIENT_ID = 'audiomuse-client'
CLIENT_SECRET = 'c' * 48
SECRET = 'j' * 64
_RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('ascii')


class _Resp:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class FakeProvider:
    def __init__(self):
        jwk = json.loads(RSAAlgorithm.to_jwk(_RSA_KEY.public_key()))
        jwk.update(kid='k1', alg='RS256', use='sig')
        self.jwks = {'keys': [jwk]}
        self.document = {
            'issuer': ISSUER,
            'authorization_endpoint': 'https://idp.example.test/application/o/authorize/',
            'token_endpoint': 'https://idp.example.test/application/o/token/',
            'userinfo_endpoint': 'https://idp.example.test/application/o/userinfo/',
            'jwks_uri': 'https://idp.example.test/application/o/audiomuse/jwks/',
        }
        self.claims = {'sub': 'subject-1', 'preferred_username': 'alice', 'groups': ['audiomuseai-users']}
        self.alg = 'RS256'
        self.raw_id_token = None
        self.userinfo = {'sub': 'subject-1'}
        self.token_requests = []
        self.tls_seen = []
        self.userinfo_calls = 0
        self.nonce = None
        self.challenge = None

    def id_token(self):
        now = int(time.time())
        payload = {'iss': ISSUER, 'aud': CLIENT_ID, 'nonce': self.nonce, 'iat': now, 'exp': now + 300}
        payload.update(self.claims)
        payload = {k: v for k, v in payload.items() if v is not None}
        if self.raw_id_token:
            return self.raw_id_token(payload)
        if self.alg == 'RS256':
            return pyjwt.encode(payload, _RSA_KEY, algorithm='RS256', headers={'kid': 'k1'})
        return pyjwt.encode(payload, CLIENT_SECRET, algorithm=self.alg)

    def get(self, url, headers=None, timeout=None, **kwargs):
        if url == ISSUER.rstrip('/') + '/.well-known/openid-configuration':
            return _Resp(200, self.document)
        if url == self.document['userinfo_endpoint']:
            self.userinfo_calls += 1
            assert headers['Authorization'] == 'Bearer at-1'
            return _Resp(200, self.userinfo)
        if url == self.document['jwks_uri']:
            return _Resp(200, self.jwks)
        raise AssertionError('unexpected GET ' + url)

    def request(self, method, url, settings, **kwargs):
        self.tls_seen.append(settings)
        return (self.get if method == 'GET' else self.post)(url, **kwargs)

    def post(self, url, data=None, auth=None, headers=None, timeout=None, **kwargs):
        assert url == self.document['token_endpoint']
        self.token_requests.append({'data': dict(data), 'auth': auth})
        verifier = data['code_verifier']
        assert _b64url(hashlib.sha256(verifier.encode('ascii')).digest()) == self.challenge, (
            'the token request must carry the PKCE verifier of the S256 challenge sent at start'
        )
        return _Resp(200, {'access_token': 'at-1', 'token_type': 'Bearer', 'id_token': self.id_token()})


@pytest.fixture
def provider(monkeypatch):
    fake = FakeProvider()
    app_oidc._discovery_cache.clear()
    app_oidc._discovery_failures.clear()
    app_oidc._jwks_clients.clear()
    monkeypatch.setattr(app_oidc, '_provider_request', fake.request)
    for name, value in {
        'AUTH_ENABLED': True,
        'OIDC_ENABLED': True,
        'OIDC_ISSUER_URL': ISSUER,
        'OIDC_CLIENT_ID': CLIENT_ID,
        'OIDC_CLIENT_SECRET': CLIENT_SECRET,
        'OIDC_SCOPES': 'profile email',
        'OIDC_USERNAME_CLAIM': 'preferred_username',
        'OIDC_GROUPS_CLAIM': 'groups',
        'OIDC_USER_GROUP': 'audiomuseai-users',
        'OIDC_ADMIN_GROUP': 'audiomuseai-admin',
        'OIDC_BUTTON_LABEL': 'Sign in with authentik',
        'OIDC_REDIRECT_URI': 'http://localhost/auth/oidc/callback',
        'OIDC_VERIFY_TLS': True,
        'OIDC_CA_CERT': '',
    }.items():
        monkeypatch.setattr(config, name, value)
    yield fake
    app_oidc._discovery_cache.clear()
    app_oidc._discovery_failures.clear()
    app_oidc._jwks_clients.clear()


@pytest.fixture
def logins(monkeypatch):
    calls = []
    outcome = {'refusal': None, 'stored_name': None, 'revocations': []}

    def fake_sso_login_user(username, marker, want_admin, oidc_session=None):
        calls.append((username, marker, want_admin))
        if outcome['refusal']:
            return None, None, outcome['refusal']
        oidc_session['user_id'] = 42
        return (outcome['stored_name'] or username), ('admin' if want_admin else 'user'), None

    monkeypatch.setattr(app_auth, 'sso_login_user', fake_sso_login_user)
    monkeypatch.setattr(app_auth, 'get_session_user', lambda username: {
        'id': 42, 'username': username, 'sso_marker': calls[-1][1],
    })
    monkeypatch.setattr(app_auth, 'record_oidc_logout', lambda *args: outcome['revocations'].append(args))
    return calls, outcome


@pytest.fixture
def app(monkeypatch):
    flask_app = Flask(__name__, template_folder=os.path.join(REPO, 'templates'))
    flask_app.add_url_rule('/login', 'login_page', app_auth.login_page)
    flask_app.add_url_rule('/auth', 'auth_endpoint', app_auth.auth_endpoint, methods=['POST'])
    dash = Blueprint('dashboard_bp', __name__)
    dash.add_url_rule('/dashboard', 'dashboard_page', lambda: 'dash')
    flask_app.register_blueprint(dash)
    app_oidc.init_app(flask_app)
    monkeypatch.setattr(app_auth, '_jwt_secret_getter', lambda: SECRET)
    return flask_app


def _start(client, provider, **kwargs):
    response = client.get('/auth/oidc/start', **kwargs)
    assert response.status_code == 302, response.get_data(as_text=True)
    target = urlsplit(response.headers['Location'])
    assert target.netloc == 'idp.example.test'
    query = {k: v[0] for k, v in parse_qs(target.query).items()}
    provider.nonce = query['nonce']
    provider.challenge = query['code_challenge']
    return response, query


def _callback(client, query, **params):
    args = {'code': 'code-1', 'state': query['state']}
    args.update(params)
    return client.get('/auth/oidc/callback', query_string=args)


def _session_payload(client):
    cookie = client.get_cookie('audiomuse_jwt')
    assert cookie is not None, 'a successful sign-on must set the session cookie'
    return pyjwt.decode(cookie.value, SECRET, algorithms=['HS256'])


class TestRoundTrip:
    @pytest.mark.parametrize('matches', [True, False])
    def test_access_token_hash_is_verified_before_using_userinfo(self, app, provider, logins, matches):
        provider.claims.pop('preferred_username')
        provider.userinfo['preferred_username'] = 'alice'
        access_token = b'at-1' if matches else b'different-token'
        provider.claims['at_hash'] = _b64url(hashlib.sha256(access_token).digest()[:16])
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert (client.get_cookie('audiomuse_jwt') is not None) is matches
        assert provider.userinfo_calls == int(matches)

    def test_rs256_login_sets_the_session_and_refreshes_to_the_dashboard(self, app, provider, logins):
        calls, _ = logins
        client = app.test_client()
        start, query = _start(client, provider)

        assert query['response_type'] == 'code'
        assert query['client_id'] == CLIENT_ID
        assert query['scope'] == 'openid profile email'
        assert query['code_challenge_method'] == 'S256'
        assert query['redirect_uri'] == 'http://localhost/auth/oidc/callback'
        flow_header = [h for h in start.headers.getlist('Set-Cookie') if h.startswith('audiomuse_oidc_flow=')]
        assert flow_header, 'the flow cookie must survive the cross-site redirect back from the provider'
        assert 'SameSite=Lax' in flow_header[0]
        assert 'HttpOnly' in flow_header[0]

        response = _callback(client, query)
        body = response.get_data(as_text=True)

        assert response.status_code == 200
        assert 'window.location.replace' in body
        assert '/dashboard' in body, (
            'the callback page must navigate same-site so the Strict session cookie is kept'
        )
        assert _session_payload(client)['sub'] == 'alice'
        assert client.get_cookie('audiomuse_oidc_flow') is None
        marker = app_auth.sso_password_marker(ISSUER, 'subject-1')
        assert calls == [('alice', marker, False)]
        token_request = provider.token_requests[0]
        assert token_request['auth'] == (CLIENT_ID, CLIENT_SECRET)
        assert token_request['data']['redirect_uri'] == query['redirect_uri']
        assert provider.userinfo_calls == 0

    def test_every_provider_call_of_a_login_uses_the_saved_tls_settings(self, app, provider, logins, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_VERIFY_TLS', False)
        monkeypatch.setattr(config, 'OIDC_CA_CERT', 'ignored while the check is off')
        provider.claims.pop('preferred_username')
        provider.userinfo['preferred_username'] = 'alice'
        client = app.test_client()
        _, query = _start(client, provider)
        assert _callback(client, query).status_code == 200
        assert provider.tls_seen == [(False, '')] * 4, 'discovery, token, JWKS and userinfo'

    def test_the_session_belongs_to_the_stored_account_when_the_provider_renames_it(self, app, provider, logins):
        calls, outcome = logins
        outcome['stored_name'] = 'alice-first-name'
        client = app.test_client()
        _, query = _start(client, provider)
        assert _callback(client, query).status_code == 200
        assert calls[0][0] == 'alice'
        assert _session_payload(client)['sub'] == 'alice-first-name'

    def test_hs256_id_token_is_verified_with_the_client_secret(self, app, provider, logins):
        provider.alg = 'HS256'
        client = app.test_client()
        _, query = _start(client, provider)
        response = _callback(client, query)
        assert 'window.location.replace' in response.get_data(as_text=True)
        assert _session_payload(client)['sub'] == 'alice'

    def test_admin_group_member_is_mapped_to_admin(self, app, provider, logins):
        calls, _ = logins
        provider.claims['groups'] = ['audiomuseai-admin']
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert calls[0][2] is True
        assert _session_payload(client)['role'] == 'admin'

    def test_blank_admin_group_refuses_login(self, app, provider, logins, monkeypatch):
        calls, _ = logins
        monkeypatch.setattr(config, 'OIDC_ADMIN_GROUP', '')
        provider.claims['groups'] = ['audiomuseai-admin']
        client = app.test_client()
        _, query = _start(client, provider)
        response = _callback(client, query)
        assert 'configure the User group and Admin group' in response.get_data(as_text=True)
        assert calls == []
        assert client.get_cookie('audiomuse_jwt') is None

    @pytest.mark.parametrize('groups', [[], ['authentik Admins'], ['unrelated'], ['audiomuseai-users-extra']])
    def test_only_the_two_configured_groups_can_sign_in(self, app, provider, logins, groups):
        calls, outcome = logins
        provider.claims['groups'] = groups
        client = app.test_client()
        _, query = _start(client, provider)
        response = _callback(client, query)
        assert 'not a member of an authorized AudioMuse-AI group' in response.get_data(as_text=True)
        assert calls == []
        assert client.get_cookie('audiomuse_jwt') is None
        assert outcome['revocations'][0][:4] == (ISSUER, CLIENT_ID, 'subject-1', '')

    @pytest.mark.parametrize('groups,role', [(['music-listeners'], 'user'), (['music-admins'], 'admin'),
                                             (['music-listeners', 'music-admins'], 'admin')])
    def test_custom_user_and_admin_group_names_are_enforced(self, app, provider, logins, monkeypatch, groups, role):
        monkeypatch.setattr(config, 'OIDC_USER_GROUP', 'music-listeners')
        monkeypatch.setattr(config, 'OIDC_ADMIN_GROUP', 'music-admins')
        provider.claims['groups'] = groups
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert _session_payload(client)['role'] == role

    def test_issuer_configured_without_trailing_slash_matches(self, app, provider, logins, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', ISSUER.rstrip('/'))
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert _session_payload(client)['sub'] == 'alice'

    def test_pasted_openid_configuration_url_works_as_issuer(self, app, provider, logins, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', ISSUER + '.well-known/openid-configuration')
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert _session_payload(client)['sub'] == 'alice'

    def test_only_one_signing_key_does_not_require_a_key_id(self, app, provider, logins):
        provider.jwks['keys'][0].pop('kid')
        provider.raw_id_token = lambda payload: pyjwt.encode(payload, _RSA_KEY, algorithm='RS256')
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert _session_payload(client)['sub'] == 'alice'

    def test_retired_signing_key_is_not_cached_beyond_the_jwks_lifetime(self, app, provider, logins, monkeypatch):
        monkeypatch.setattr(app_oidc, '_CACHE_SECONDS', 1)
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        jwks = app_oidc._jwks_client(provider.document)
        jwks.jwk_set_cache.put(None)
        jwks._last_attempt = None
        provider.jwks = {'keys': [dict(provider.jwks['keys'][0], kid='new-key')]}
        token = provider.id_token()
        with pytest.raises(app_oidc.OidcError):
            app_oidc._verification_key(provider.document, token, 'RS256')


class TestRefusals:
    def test_successful_local_login_cancels_pending_sso(self, app, provider, logins, monkeypatch):
        monkeypatch.setattr(app_auth, 'count_admin_users', lambda: 1)
        monkeypatch.setattr(app_auth, 'verify_additional_user', lambda username, password: 'admin')
        client = app.test_client()
        _, query = _start(client, provider)
        assert client.post('/auth', data={'user': 'local', 'password': 'password'}).status_code == 302
        assert client.get_cookie(app_oidc.FLOW_COOKIE) is None
        self._refused(_callback(client, query))
        assert provider.token_requests == []
        assert _session_payload(client)['sub'] == 'local'

    @pytest.mark.parametrize('key,value', [
        ('OIDC_GROUPS_CLAIM', 'other_groups'),
        ('OIDC_VERIFY_TLS', False),
        ('OIDC_CLIENT_SECRET', 'different-secret'),
    ])
    def test_security_configuration_change_invalidates_inflight_login(self, app, provider, logins, monkeypatch, key, value):
        client = app.test_client()
        _, query = _start(client, provider)
        monkeypatch.setattr(config, key, value)
        self._refused(_callback(client, query))
        assert provider.token_requests == []

    def test_changed_token_endpoint_invalidates_inflight_login(self, app, provider, logins):
        client = app.test_client()
        _, query = _start(client, provider)
        provider.document['token_endpoint'] += 'changed'
        self._refused(_callback(client, query))
        assert provider.token_requests == []

    def _refused(self, response):
        body = response.get_data(as_text=True)
        assert response.status_code == 200
        assert 'window.location.replace' not in body
        assert 'login-error' in body
        return body

    def test_state_mismatch(self, app, provider, logins):
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query, state='forged'))
        assert client.get_cookie('audiomuse_jwt') is None
        assert provider.token_requests == []

    def test_a_stale_callback_leaves_the_newer_sign_in_working(self, app, provider, logins):
        client = app.test_client()
        _, first = _start(client, provider)
        _, second = _start(client, provider)
        self._refused(_callback(client, first))
        assert client.get_cookie('audiomuse_oidc_flow') is not None, (
            'a callback for another attempt must not cancel the one in flight'
        )
        assert _callback(client, second).status_code == 200
        assert _session_payload(client)['sub'] == 'alice'

    def test_callback_without_a_flow_cookie(self, app, provider, logins):
        client = app.test_client()
        body = self._refused(client.get('/auth/oidc/callback?code=x&state=y'))
        assert 'expired' in body

    def test_expired_flow_cookie(self, app, provider, logins):
        client = app.test_client()
        _, query = _start(client, provider)
        now = int(time.time())
        stale = pyjwt.encode(
            {'state': query['state'], 'nonce': 'n', 'verifier': 'v', 'redirect_uri': 'r',
             'aud': 'audiomuse-oidc-flow', 'iat': now - 1200, 'exp': now - 600},
            SECRET, algorithm='HS256',
        )
        client.set_cookie('audiomuse_oidc_flow', stale)
        self._refused(_callback(client, query))
        assert provider.token_requests == []

    def test_session_token_is_not_accepted_as_a_flow_cookie(self, app, provider, logins):
        client = app.test_client()
        _, query = _start(client, provider)
        session = app_auth._issue_session_token('alice', 'admin', SECRET)
        client.set_cookie('audiomuse_oidc_flow', session)
        self._refused(_callback(client, query))

    def test_flow_cookie_is_not_accepted_as_a_session(self, app, provider, logins, monkeypatch):
        client = app.test_client()
        _start(client, provider)
        flow = client.get_cookie('audiomuse_oidc_flow').value
        monkeypatch.setattr(
            app_auth, 'get_session_user',
            lambda name: pytest.fail('a flow token must never reach the user lookup'),
        )
        assert app_auth._session_from_token(flow, SECRET) is None

    def test_provider_error_parameter(self, app, provider, logins):
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query, error='access_denied'))
        assert provider.token_requests == []

    def test_provider_error_text_cannot_forge_a_log_line(self, app, provider, logins, caplog):
        client = app.test_client()
        _, query = _start(client, provider)
        forged = "x\n[INFO]-[20-12-2099 00-00-00]-Single sign-on login for 'admin' as admin."
        with caplog.at_level('ERROR', logger='app_oidc'):
            self._refused(_callback(client, query, error='access_denied\r\nmore', error_description=forged + 'y' * 2000))
        logged = [str(record.exc_info[1]) for record in caplog.records if record.exc_info]
        assert logged
        assert all('\n' not in text for text in logged)
        assert all('\r' not in text for text in logged)
        assert all(len(text) < 900 for text in logged)
        assert provider.token_requests == []

    def test_a_crafted_flow_cookie_cannot_forge_a_log_line(self, app, provider, caplog):
        now = int(time.time())
        header = _b64url(json.dumps({
            'alg': 'HS256', 'typ': 'JWT', 'crit': ['x\n[INFO]-FORGED'],
        }).encode())
        payload = _b64url(json.dumps({
            'aud': app_oidc._FLOW_AUDIENCE, 'iat': now, 'exp': now + 600,
            'state': 's', 'nonce': 'n', 'verifier': 'v', 'redirect_uri': 'https://am.test/cb',
            'issuer': ISSUER, 'client_id': CLIENT_ID,
        }).encode())
        cookie = f'{header}.{payload}.AAAA'
        client = app.test_client()
        with caplog.at_level('ERROR', logger='app_oidc'):
            response = client.get(
                '/auth/oidc/callback?code=x&state=s',
                headers={'Cookie': f'{app_oidc.FLOW_COOKIE}={cookie}'},
            )
        assert response.status_code == 200
        assert 'login-error' in response.get_data(as_text=True)
        failures = [record.exc_info[1] for record in caplog.records if record.exc_info]
        assert failures
        assert all('\n' not in str(exc) for exc in failures)
        assert all('\r' not in str(exc) for exc in failures)
        assert all(exc.__cause__ is None for exc in failures)

    @pytest.mark.parametrize('claim,value', [
        ('nonce', 'other-nonce'),
        ('aud', 'another-client'),
        ('aud', [CLIENT_ID, 'another-client']),
        ('iss', 'https://evil.example.test/'),
        ('exp', 1000),
        ('azp', 'another-client'),
        ('sub', None),
    ])
    def test_bad_id_token_claims(self, app, provider, logins, claim, value):
        calls, _ = logins
        client = app.test_client()
        _, query = _start(client, provider)
        if claim == 'nonce':
            original = provider.id_token

            def wrong_nonce():
                provider.nonce = value
                return original()

            provider.id_token = wrong_nonce
        else:
            provider.claims[claim] = value
        self._refused(_callback(client, query))
        assert calls == []
        assert client.get_cookie('audiomuse_jwt') is None

    def test_changed_client_does_not_receive_a_code_for_the_old_client(self, app, provider, logins, monkeypatch):
        client = app.test_client()
        _, query = _start(client, provider)
        monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'new-client')
        self._refused(_callback(client, query))
        assert provider.token_requests == []

    def test_callback_issuer_mismatch_is_refused_before_token_exchange(self, app, provider, logins):
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query, iss='https://other.example.test'))
        assert provider.token_requests == []

    @pytest.mark.parametrize('endpoint', ['http://idp.example.test/token', 'https://user@idp.example.test/token',
                                         'https://idp.example.test/token#fragment'])
    def test_https_discovery_refuses_unsafe_endpoints(self, provider, endpoint):
        provider.document['token_endpoint'] = endpoint
        with pytest.raises(app_oidc.OidcError):
            app_oidc.discover(ISSUER)

    def test_discovery_cache_is_scoped_to_the_tls_settings(self, provider, monkeypatch):
        app_oidc.discover(ISSUER)
        monkeypatch.setattr(config, 'OIDC_VERIFY_TLS', False)
        app_oidc.discover(ISSUER)
        assert provider.tls_seen == [(True, ''), (False, '')]


    def test_id_token_algorithm_must_be_advertised_when_metadata_specifies_it(self, app, provider, logins):
        provider.document['id_token_signing_alg_values_supported'] = ['RS256']
        provider.alg = 'HS256'
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query))

    def test_hs256_without_a_client_secret(self, app, provider, logins, monkeypatch):
        provider.alg = 'HS256'
        client = app.test_client()
        _, query = _start(client, provider)
        monkeypatch.setattr(config, 'OIDC_CLIENT_SECRET', '')
        self._refused(_callback(client, query))

    def test_hs256_is_refused_when_the_provider_also_advertises_asymmetric_signing(self, app, provider, logins):
        provider.document['id_token_signing_alg_values_supported'] = ['RS256', 'HS256']
        provider.alg = 'HS256'
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query))

    def test_hs256_signed_with_the_public_key_is_refused(self, app, provider, logins):
        public_pem = _RSA_KEY.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )

        def forged(payload):
            header = _b64url(json.dumps({'alg': 'HS256', 'typ': 'JWT', 'kid': 'k1'}).encode())
            body = _b64url(json.dumps(payload).encode())
            signature = hmac.new(public_pem, f'{header}.{body}'.encode(), hashlib.sha256).digest()
            return f'{header}.{body}.{_b64url(signature)}'

        provider.raw_id_token = forged
        calls, _ = logins
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query))
        assert calls == []

    def test_unsigned_id_token_is_refused(self, app, provider, logins):
        provider.raw_id_token = lambda payload: pyjwt.encode(payload, None, algorithm='none')
        calls, _ = logins
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query))
        assert calls == []

    def test_discovery_issuer_mismatch(self, app, provider, logins):
        provider.document['issuer'] = 'https://other.example.test/'
        client = app.test_client()
        response = client.get('/auth/oidc/start')
        assert response.status_code == 200
        assert 'login-error' in response.get_data(as_text=True)

    def test_mapping_refusal_shows_its_message(self, app, provider, logins):
        _, outcome = logins
        outcome['refusal'] = app_auth.SSO_USERNAME_TAKEN
        client = app.test_client()
        _, query = _start(client, provider)
        body = self._refused(_callback(client, query))
        assert 'already belongs to another' in body
        assert client.get_cookie('audiomuse_jwt') is None

    def test_last_admin_demotion_refusal_revokes_the_previous_admin_session(self, app, provider, logins):
        _, outcome = logins
        outcome['refusal'] = app_auth.SSO_LAST_ADMIN
        client = app.test_client()
        _, query = _start(client, provider)
        self._refused(_callback(client, query))
        assert outcome['revocations'][0][:4] == (ISSUER, CLIENT_ID, 'subject-1', '')


class TestProviderCallLimits:
    def test_a_failed_discovery_is_not_retried_on_every_request(self, provider, monkeypatch):
        clock = [100.0]
        calls = []
        monkeypatch.setattr(app_oidc.time, 'monotonic', lambda: clock[0])

        def unavailable(*args, **kwargs):
            calls.append(args)
            return _Resp(500, {'error': 'down'})

        monkeypatch.setattr(app_oidc, '_provider_request', unavailable)
        with pytest.raises(app_oidc.OidcError) as first:
            app_oidc.discover(ISSUER)
        with pytest.raises(app_oidc.OidcError) as second:
            app_oidc.discover(ISSUER)
        assert len(calls) == 1
        assert first.value.retryable is True
        assert second.value.retryable is True
        clock[0] += app_oidc._DISCOVERY_FAILURE_SECONDS + 1
        with pytest.raises(app_oidc.OidcError):
            app_oidc.discover(ISSUER)
        assert len(calls) == 2

    def test_jwks_refreshes_are_throttled(self, provider, monkeypatch):
        clock = [100.0]
        calls = []
        monkeypatch.setattr(app_oidc.time, 'monotonic', lambda: clock[0])

        def signing_keys(*args, **kwargs):
            calls.append(args)
            return _Resp(200, provider.jwks)

        monkeypatch.setattr(app_oidc, '_provider_request', signing_keys)
        client = app_oidc._ProviderJwksClient(provider.document['jwks_uri'], (True, ''))
        assert client.fetch_data() == provider.jwks
        assert client.fetch_data() == provider.jwks
        with pytest.raises(pyjwt.PyJWKClientConnectionError):
            client.fetch_data()
        assert len(calls) == 2
        clock[0] += app_oidc._JWKS_REFRESH_SECONDS + 1
        assert client.fetch_data() == provider.jwks
        assert len(calls) == 3


class TestUserinfo:
    def test_missing_claims_are_read_from_userinfo(self, app, provider, logins):
        calls, _ = logins
        provider.claims.pop('preferred_username')
        provider.claims.pop('groups')
        provider.userinfo = {'sub': 'subject-1', 'preferred_username': 'bob', 'groups': ['audiomuseai-admin']}
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert provider.userinfo_calls == 1
        assert calls[0][0] == 'bob'
        assert calls[0][2] is True

    def test_signed_id_token_claims_win_over_userinfo(self, app, provider, logins):
        calls, _ = logins
        provider.claims.pop('preferred_username')
        provider.userinfo = {'sub': 'subject-1', 'preferred_username': 'bob', 'groups': ['audiomuseai-admin']}
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert calls[0][0] == 'bob'
        assert calls[0][2] is False

    def test_userinfo_subject_mismatch_is_refused(self, app, provider, logins):
        calls, _ = logins
        provider.claims.pop('preferred_username')
        provider.userinfo = {'sub': 'someone-else', 'preferred_username': 'mallory'}
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert calls == []

    def test_no_username_anywhere_is_refused(self, app, provider, logins):
        calls, _ = logins
        provider.claims.pop('preferred_username')
        client = app.test_client()
        _, query = _start(client, provider)
        body = _callback(client, query).get_data(as_text=True)
        assert 'usable username' in body
        assert calls == []

    @pytest.mark.parametrize(
        'username',
        ['x' * 129, 'ad\nmin', 'evil\u202egnp.exe', 'adm\u200bin', 'admin\ufeff', 'admin\u3164', 'admin\ufe0f'],
        ids=['too-long', 'newline', 'right-to-left-override', 'zero-width-space', 'bom', 'hangul-filler', 'variation-selector'],
    )
    def test_an_unusable_username_gets_the_username_message_not_the_generic_one(self, app, provider, monkeypatch, caplog, username):
        monkeypatch.setattr(app_auth, '_get_db', lambda: pytest.fail('an unusable username must not reach the database'))
        provider.claims['preferred_username'] = username
        client = app.test_client()
        _, query = _start(client, provider)
        with caplog.at_level('ERROR', logger='app_oidc'):
            body = _callback(client, query).get_data(as_text=True)
        assert 'usable username' in body
        assert app_oidc.GENERIC_LOGIN_ERROR not in body
        assert client.get_cookie('audiomuse_jwt') is None
        assert not any('Single sign-on login failed' in record.getMessage() for record in caplog.records)

    def test_missing_groups_claim_denies_login(self, app, provider, logins, caplog):
        calls, _ = logins
        provider.claims.pop('groups')
        client = app.test_client()
        _, query = _start(client, provider)
        with caplog.at_level('WARNING', logger='app_oidc'):
            response = _callback(client, query)
        assert provider.userinfo_calls == 1
        assert calls == []
        assert 'not a member of an authorized AudioMuse-AI group' in response.get_data(as_text=True)
        assert client.get_cookie('audiomuse_jwt') is None


def _logout_token(**overrides):
    claims = {
        'iss': ISSUER, 'aud': CLIENT_ID, 'iat': int(time.time()), 'jti': 'test-logout',
        'sub': 'subject-1', 'sid': 'provider-session',
        'events': {app_oidc._LOGOUT_EVENT: {}},
    }
    claims.update(overrides)
    claims = {key: value for key, value in claims.items() if value is not None}
    return pyjwt.encode(claims, _RSA_KEY, algorithm='RS256', headers={'kid': 'k1', 'typ': 'logout+jwt'})


class TestProviderCallLimit:
    def test_calls_over_the_limit_are_refused_immediately(self, monkeypatch):
        slots = threading.BoundedSemaphore(2)
        monkeypatch.setattr(app_oidc, '_provider_slots', slots)
        monkeypatch.setattr(app_oidc, 'validate_outbound_url', lambda url: (True, None))
        assert slots.acquire(blocking=False)
        assert slots.acquire(blocking=False)
        try:
            with pytest.raises(app_oidc.OidcError) as exc:
                app_oidc._provider_request('GET', ISSUER, (True, ''))
            assert exc.value.retryable is True
        finally:
            slots.release()
            slots.release()

    def test_a_failed_call_releases_its_slot(self, monkeypatch):
        slots = threading.BoundedSemaphore(2)
        monkeypatch.setattr(app_oidc, '_provider_slots', slots)
        monkeypatch.setattr(app_oidc, 'validate_outbound_url', lambda url: (True, None))

        class BrokenSession:
            def __init__(self, *args, **kwargs):
                raise RuntimeError('boom')

        monkeypatch.setattr(app_oidc.requests, 'Session', BrokenSession)
        with pytest.raises(RuntimeError):
            app_oidc._provider_request('GET', ISSUER, (True, ''))
        assert slots.acquire(blocking=False)
        assert slots.acquire(blocking=False)
        assert not slots.acquire(blocking=False)
        slots.release()
        slots.release()


@pytest.fixture
def slots(provider, monkeypatch):
    fresh = threading.BoundedSemaphore(2)
    monkeypatch.setattr(app_oidc, '_provider_slots', fresh)
    monkeypatch.setattr(app_oidc, '_provider_request', app_oidc._provider_slot()(provider.request))
    return fresh


@contextlib.contextmanager
def _all_slots_taken(slots):
    assert slots.acquire(blocking=False)
    assert slots.acquire(blocking=False)
    try:
        yield
    finally:
        slots.release()
        slots.release()


class TestSignInAcrossHttpAndHttps:
    @pytest.mark.parametrize('opened_with,callback,secure', [
        ('https', 'https://localhost/auth/oidc/callback', True),
        ('https', 'HTTPS://localhost/auth/oidc/callback', True),
        ('https', 'http://localhost/auth/oidc/callback', False),
        ('http', 'https://localhost/auth/oidc/callback', False),
        ('http', 'http://localhost/auth/oidc/callback', False),
    ])
    def test_the_sign_in_cookie_reaches_the_callback_address(
        self, app, provider, logins, monkeypatch, opened_with, callback, secure,
    ):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', callback)
        response, _query = _start(app.test_client(), provider, base_url=f'{opened_with}://localhost')
        cookie = next(c for c in response.headers.getlist('Set-Cookie') if c.startswith(app_oidc.FLOW_COOKIE))
        assert ('Secure' in cookie) is secure


class TestSignInWhileTheProviderIsBusy:
    def test_a_busy_refusal_is_not_remembered_as_a_provider_failure(self, provider, slots):
        with _all_slots_taken(slots), pytest.raises(app_oidc.OidcBusyError):
            app_oidc.discover(ISSUER)
        assert app_oidc.discover(ISSUER) == provider.document

    def test_a_busy_refusal_does_not_use_up_the_signing_key_refresh(self, provider, slots):
        client = app_oidc._ProviderJwksClient(provider.document['jwks_uri'], (True, ''))
        with _all_slots_taken(slots), pytest.raises(app_oidc.OidcBusyError):
            client.fetch_data()
        assert client.fetch_data() == provider.jwks

    @pytest.mark.parametrize('warm', [False, True])
    def test_threads_waiting_for_the_signing_keys_count_toward_the_limit(self, provider, slots, monkeypatch, warm):
        hanging, resume = threading.Event(), threading.Event()
        client = app_oidc._ProviderJwksClient(provider.document['jwks_uri'], (True, ''))
        if warm:
            assert client.get_signing_key('k1').key_id == 'k1'

        def hang(method, url, settings, **kwargs):
            hanging.set()
            assert resume.wait(60)
            return provider.request(method, url, settings, **kwargs)

        def unknown_key():
            with contextlib.suppress(pyjwt.PyJWKClientError):
                client.get_signing_key('unknown')

        monkeypatch.setattr(app_oidc, '_provider_request', hang)
        workers = [threading.Thread(target=unknown_key, daemon=True) for _ in range(2)]
        outcome = []

        def one_more():
            try:
                outcome.append(client.get_signing_key('k1').key_id)
            except app_oidc.OidcBusyError:
                outcome.append('busy')

        extra = threading.Thread(target=one_more, daemon=True)
        try:
            workers[0].start()
            assert hanging.wait(10)
            workers[1].start()
            deadline = time.monotonic() + 5
            while slots._value and time.monotonic() < deadline:
                time.sleep(0.01)
            extra.start()
            extra.join(5)
            assert outcome == ['k1' if warm else 'busy']
        finally:
            resume.set()
            for worker in workers:
                worker.join(10)
        assert slots._value == 2

    def test_a_busy_start_answers_a_page_that_retries(self, app, provider, slots):
        client = app.test_client()
        with _all_slots_taken(slots):
            response = client.get('/auth/oidc/start')
        body = response.get_data(as_text=True)
        assert response.status_code == 200
        assert '<meta http-equiv="refresh" content="1">' in body
        assert 'login-form' not in body
        _start(client, provider)

    def test_a_busy_callback_keeps_the_sign_in_and_the_retry_succeeds(self, app, provider, logins, slots):
        client = app.test_client()
        _, query = _start(client, provider)
        with _all_slots_taken(slots):
            busy = _callback(client, query)
        assert '<meta http-equiv="refresh" content="1">' in busy.get_data(as_text=True)
        assert provider.token_requests == []
        assert client.get_cookie(app_oidc.FLOW_COOKIE) is not None
        assert client.get_cookie('audiomuse_jwt') is None
        _callback(client, query)
        assert _session_payload(client)['sub'] == 'alice'

    def test_a_login_needs_only_one_slot_from_start_to_end(self, app, provider, logins, slots):
        client = app.test_client()
        _, query = _start(client, provider)
        assert slots.acquire(blocking=False)
        try:
            _callback(client, query)
        finally:
            slots.release()
        assert _session_payload(client)['sub'] == 'alice'
        assert slots._value == 2

    def test_a_failed_login_gives_its_slot_back(self, app, provider, logins, slots):
        client = app.test_client()
        _, query = _start(client, provider)
        provider.claims['groups'] = ['strangers']
        _callback(client, query)
        assert client.get_cookie('audiomuse_jwt') is None
        assert slots._value == 2

    def test_provider_logout_with_warm_caches_ignores_the_limit(self, app, provider, logins, slots):
        _, outcome = logins
        client = app.test_client()
        data = {'logout_token': _logout_token()}
        with _all_slots_taken(slots):
            assert client.post(app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH, data=data).status_code == 503
        assert outcome['revocations'] == []
        assert client.post(app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH, data=data).status_code == 200
        with _all_slots_taken(slots):
            assert client.post(app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH, data=data).status_code == 200


class TestBackchannelLogout:
    def test_sso_cookie_carries_the_provider_identity_and_session(self, app, provider, logins):
        provider.claims['sid'] = 'provider-session'
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        session = _session_payload(client)['oidc']
        assert session['sid'] == 'provider-session'
        assert session['marker'] == app_auth.sso_password_marker(ISSUER, 'subject-1')
        assert session['user_id'] == 42

    @pytest.mark.parametrize('subject,sid', [('subject-1', 'provider-session'), ('subject-1', None), (None, 'provider-session')])
    def test_verified_logout_is_recorded_without_a_browser_session(self, app, provider, logins, subject, sid):
        _, outcome = logins
        response = app.test_client().post(app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH,
                                          data={'logout_token': _logout_token(sub=subject, sid=sid)})
        assert response.status_code == 200
        assert outcome['revocations'][0][:4] == (ISSUER, CLIENT_ID, subject, sid)

    @pytest.mark.parametrize('overrides', [
        {'iss': 'https://other.example.test/'}, {'aud': 'other-client'}, {'jti': None},
        {'events': {}}, {'events': {app_oidc._LOGOUT_EVENT: []}}, {'nonce': 'forbidden'},
        {'sub': None, 'sid': None}, {'iat': 1},
    ])
    def test_invalid_logout_token_does_not_revoke_anything(self, app, provider, logins, overrides):
        _, outcome = logins
        response = app.test_client().post(app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH,
                                          data={'logout_token': _logout_token(**overrides)})
        assert response.status_code == 400
        assert outcome['revocations'] == []

    def test_an_id_token_cannot_be_used_as_a_logout_token(self, app, provider, logins):
        _, outcome = logins
        response = app.test_client().post(app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH,
                                          data={'logout_token': provider.id_token()})
        assert response.status_code == 400
        assert outcome['revocations'] == []

    def test_logout_storage_error_is_retryable(self, app, provider, logins, monkeypatch):
        def db_down(*args):
            raise RuntimeError('database unavailable')

        monkeypatch.setattr(app_auth, 'record_oidc_logout', db_down)
        response = app.test_client().post(app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH,
                                          data={'logout_token': _logout_token()})
        assert response.status_code == 503


class TestClientAuthAndUrls:
    def test_client_secret_post_when_basic_is_not_offered(self, app, provider, logins):
        provider.document['token_endpoint_auth_methods_supported'] = ['client_secret_post']
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        request = provider.token_requests[0]
        assert request['auth'] is None
        assert request['data']['client_id'] == CLIENT_ID
        assert request['data']['client_secret'] == CLIENT_SECRET

    def test_public_client_sends_only_its_id(self, app, provider, logins, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_CLIENT_SECRET', '')
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        request = provider.token_requests[0]
        assert request['auth'] is None
        assert request['data']['client_id'] == CLIENT_ID
        assert 'client_secret' not in request['data']

    def test_post_client_works_when_discovery_advertises_both_methods(self, app, provider, logins, monkeypatch):
        provider.document['token_endpoint_auth_methods_supported'] = ['client_secret_basic', 'client_secret_post']
        original_post = provider.post
        attempted_basic = []

        def post(url, data=None, auth=None, **kwargs):
            if auth:
                attempted_basic.append(auth)
                return _Resp(401, {'error': 'invalid_client'})
            return original_post(url, data=data, auth=auth, **kwargs)

        monkeypatch.setattr(provider, 'post', post)
        client = app.test_client()
        _, query = _start(client, provider)
        _callback(client, query)
        assert attempted_basic == [(CLIENT_ID, CLIENT_SECRET)]
        assert provider.token_requests[0]['data']['client_secret'] == CLIENT_SECRET
        assert _session_payload(client)['sub'] == 'alice'

    def test_redirect_override_is_sent_and_reused_at_the_token_endpoint(self, app, provider, logins, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', 'https://music.example.test/am/auth/oidc/callback')
        client = app.test_client()
        _, query = _start(client, provider)
        assert query['redirect_uri'] == 'https://music.example.test/am/auth/oidc/callback'
        _callback(client, query)
        assert provider.token_requests[0]['data']['redirect_uri'] == query['redirect_uri']

    def test_redirect_override_with_explicit_default_port_is_sent_verbatim(self, app, provider, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', 'https://music.example.test:443/auth/oidc/callback')
        client = app.test_client()
        _, query = _start(client, provider)
        assert query['redirect_uri'] == 'https://music.example.test:443/auth/oidc/callback'

    def test_invalid_redirect_override_is_refused_even_when_set_outside_the_wizard(self, app, provider, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', 'https://music.example.test/callback#fragment')
        response = app.test_client().get('/auth/oidc/start')
        assert response.status_code == 200
        assert 'redirect URL must not contain credentials or a fragment' in response.get_data(as_text=True)

    def test_missing_redirect_uri_is_refused_at_the_authorization_step(self, app, provider, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', '')
        response = app.test_client().get('/auth/oidc/start')
        assert response.status_code == 200
        assert 'redirect URL must be a full http:// or https:// URL' in response.get_data(as_text=True)


def _assert_private(response):
    assert response.headers.get('Cache-Control') == 'no-store'
    assert response.headers.get('Referrer-Policy') == 'no-referrer'


def _assert_login_failure_page(response):
    assert response.headers.get('Cache-Control') == 'no-store'
    assert response.headers.get('Referrer-Policy') == 'origin'


class TestPrivateHeaders:
    def test_success_page_is_never_cached_and_sends_no_referrer(self, app, provider, logins):
        client = app.test_client()
        start, query = _start(client, provider)
        _assert_private(start)
        response = _callback(client, query)
        assert 'window.location.replace' in response.get_data(as_text=True)
        _assert_private(response)

    def test_refused_page_keeps_the_login_form_usable_and_uncached(self, app, provider, logins):
        client = app.test_client()
        _, query = _start(client, provider)
        response = _callback(client, query, state='forged')
        assert 'login-error' in response.get_data(as_text=True)
        _assert_login_failure_page(response)

    def test_unreachable_provider_page_is_never_cached_and_keeps_the_form_usable(
        self, app, provider, logins, monkeypatch
    ):
        def unreachable(*args, **kwargs):
            raise RuntimeError('the provider is down')

        monkeypatch.setattr(app_oidc, 'discover', unreachable)
        response = app.test_client().get('/auth/oidc/start')
        assert response.status_code == 200
        _assert_login_failure_page(response)

    def test_switched_off_redirects_carry_the_headers_too(self, app, provider, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_ENABLED', False)
        client = app.test_client()
        for path in ('/auth/oidc/start', '/auth/oidc/callback?code=x&state=y'):
            response = client.get(path)
            assert response.status_code == 302
            _assert_private(response)

    def test_password_login_page_is_unchanged(self, app, provider):
        response = app.test_client().get('/login')
        assert 'Referrer-Policy' not in response.headers
        assert 'Cache-Control' not in response.headers

    def test_routes_keep_their_api_docs(self):
        assert 'Start a single sign-on login.' in app_oidc.oidc_start.__doc__
        assert 'Finish a single sign-on login.' in app_oidc.oidc_callback.__doc__


def _login_button(client, base_url):
    body = client.get('/login', base_url=base_url).get_data(as_text=True)
    return body.split('id="login-sso"', 1)[1].split('href="', 1)[1].split('"', 1)[0]


class TestLoginButtonAddress:
    @pytest.mark.parametrize('redirect_uri', [
        'http://music.example.test:8000/auth/oidc/callback',
        'https://music.example.test/auth/oidc/callback',
        'https://MUSIC.example.test:8443/audiomuse/auth/oidc/callback',
        '',
        'https://other.example.test/custom/callback',
        'https://other.example.test/auth/oidc/callback?tenant=1',
        'other.example.test/auth/oidc/callback',
        'ftp://other.example.test/auth/oidc/callback',
    ])
    def test_same_host_or_unusual_redirect_url_keeps_the_local_link(self, app, provider, monkeypatch, redirect_uri):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', redirect_uri)
        assert _login_button(app.test_client(), 'http://music.example.test:8000') == '/auth/oidc/start'

    @pytest.mark.parametrize('redirect_uri, expected', [
        ('https://music.example.test/auth/oidc/callback', 'https://music.example.test/auth/oidc/start'),
        (' https://music.example.test:8443/audiomuse/auth/oidc/callback ',
         'https://music.example.test:8443/audiomuse/auth/oidc/start'),
    ])
    def test_other_host_starts_on_the_redirect_host(self, app, provider, monkeypatch, redirect_uri, expected):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', redirect_uri)
        assert _login_button(app.test_client(), 'http://192.0.2.10:8000') == expected

    @pytest.mark.parametrize('follow_button', [True, False])
    def test_login_opened_on_another_address(self, app, provider, logins, monkeypatch, follow_button):
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', 'https://music.example.test/auth/oidc/callback')
        client = app.test_client()
        lan, public = 'http://192.0.2.10:8000', 'https://music.example.test'
        button = urlsplit(_login_button(client, lan))
        started_on = f'{button.scheme}://{button.netloc}' if follow_button else lan
        _, query = _start(client, provider, base_url=started_on)
        client.get('/auth/oidc/callback', base_url=public, query_string={'code': 'code-1', 'state': query['state']})
        signed_in = client.get_cookie('audiomuse_jwt', domain='music.example.test') is not None
        assert signed_in is follow_button


class TestSwitchedOff:
    @pytest.mark.parametrize('flag', ['AUTH_ENABLED', 'OIDC_ENABLED'])
    def test_routes_send_back_to_login(self, app, provider, monkeypatch, flag):
        monkeypatch.setattr(config, flag, False)
        client = app.test_client()
        for path in ('/auth/oidc/start', '/auth/oidc/callback?code=x&state=y'):
            response = client.get(path)
            assert response.status_code == 302
            assert response.headers['Location'].endswith('/login')

    def test_login_page_shows_the_button_only_when_enabled(self, app, provider, monkeypatch):
        client = app.test_client()
        body = client.get('/login').get_data(as_text=True)
        assert 'Sign in with authentik' in body
        assert '/auth/oidc/start' in body
        monkeypatch.setattr(config, 'OIDC_ENABLED', False)
        body = client.get('/login').get_data(as_text=True)
        assert '/auth/oidc/start' not in body
        assert 'id="login-form"' in body

    def test_blank_button_label_uses_the_default(self, app, provider, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_BUTTON_LABEL', '')
        assert 'Sign in with SSO' in app.test_client().get('/login').get_data(as_text=True)

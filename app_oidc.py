# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""OpenID Connect single sign-on: optional login through an external provider.

``app.py`` registers the routes here right after ``app_auth``, which owns
the users table, the session cookie and the barrier that leaves these routes
open. Nothing happens unless AUTH_ENABLED and OIDC_ENABLED are both on, and the
local password login always stays.

Main Features:
* ``/auth/oidc/start`` sends the browser to the provider with PKCE S256, a
  nonce and a state kept in a signed 10-minute SameSite=Lax cookie, so the
  flow needs no server-side storage and works on any worker.
* ``/auth/oidc/callback`` exchanges the code and verifies the ID token: RS, ES
  and PS keys come from the JWKS, HS keys from the client secret (authentik
  without a signing key), and the token's alg picks exactly one, so the two
  can never be confused. It reads userinfo only when a needed claim is missing,
  then permits only members of the configured user or admin group and maps
  their account through ``app_auth.sso_login_user``.
* ``/auth/oidc/backchannel-logout`` verifies provider-signed logout tokens and
  records revocations in PostgreSQL so all workers reject revoked sessions.
* Success sets the normal ``audiomuse_jwt`` cookie and answers a page that
  refreshes to the dashboard: a 302 at the end of the provider's cross-site
  redirect chain would not carry that SameSite=Strict cookie. Both routes answer
  ``Cache-Control: no-store`` and ``Referrer-Policy: no-referrer``, except that
  a rendered login failure page sends ``Referrer-Policy: origin`` so a browser
  form POST still carries its real Origin header instead of ``null``.
* Discovery documents and JWKS sets are cached in-process for an hour, with
  discovery cache entries separated by issuer and TLS settings.
* At most two threads work with the provider at once, so a hanging provider
  cannot block the whole app. A login holds one slot from start to end; when
  both are taken the browser gets a page that retries by itself, with the
  sign-in cookie and the unused code intact.
* Every call to the provider (discovery, token, userinfo, JWKS) follows one
  TLS rule: the system CAs by default; only the pasted OIDC_CA_CERT when set.
  A hostname mismatch is allowed only for an exact single-certificate pin.
  OIDC_VERIFY_TLS=False skips verification and logs a warning on every use.
* ``/api/setup/oidc/test`` backs the Setup Wizard's Test button; it sits under
  /api/setup, so the barrier keeps it admin-only like the rest of the wizard.
"""

import base64
import contextlib
import datetime
import functools
import hashlib
import logging
import math
import secrets
import socket
import ssl
import threading
import time
from urllib.parse import parse_qsl, quote_plus, urlencode, urlsplit, urlunsplit

import jwt as pyjwt
import requests
from cryptography.hazmat.primitives.asymmetric.ed448 import Ed448PublicKey
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import NewConnectionError, ConnectTimeoutError
from urllib3.util.connection import create_connection
from urllib3.util.ssl_match_hostname import match_hostname
from flask import jsonify, make_response, redirect, request, url_for

import app_auth
import config
from error.error_dictionary import ERR_CONFIG_INVALID, ERR_INVALID_REQUEST
from error.responses import json_error
from ssrf_guard import resolve_outbound_addresses, validate_outbound_url

logger = logging.getLogger(__name__)

SETUP_TEST_PATH = '/api/setup/oidc/test'
FLOW_COOKIE = app_auth.OIDC_FLOW_COOKIE
_FLOW_AUDIENCE = 'audiomuse-oidc-flow'
_FLOW_SECONDS = 600
_HTTP_TIMEOUT = (config.OIDC_HTTP_CONNECT_TIMEOUT, config.OIDC_HTTP_READ_TIMEOUT)
_HTTP_CONNECT_RETRIES = 2
_MAX_RESPONSE_BYTES = 1024 * 1024
_CACHE_SECONDS = 3600
_DISCOVERY_FAILURE_SECONDS = 30
_JWKS_REFRESH_SECONDS = 30
_JSON_ACCEPT = 'application/json'
_CLOCK_SKEW_SECONDS = 120
_LOGOUT_EVENT = 'http://schemas.openid.net/event/backchannel-logout'  # NOSONAR(S5332) - registered OIDC logout event URI, not a request
_HMAC_ALGORITHMS = ('HS256', 'HS384', 'HS512')
_ASYMMETRIC_ALGORITHMS = (
    'RS256', 'RS384', 'RS512',
    'ES256', 'ES384', 'ES512',
    'PS256', 'PS384', 'PS512',
    'EdDSA',
)
GENERIC_LOGIN_ERROR = 'Single sign-on failed. Try again, or sign in with your password.'
_SSO_REFUSAL_MESSAGES = {
    app_auth.SSO_USERNAME_TAKEN: (
        'This username already belongs to another AudioMuse-AI account, so single '
        'sign-on cannot use it. Ask your admin.'
    ),
    app_auth.SSO_LAST_ADMIN: (
        'Your provider no longer lists you as an admin, but you are the last admin. '
        'Sign in with a local admin account.'
    ),
    app_auth.SSO_INVALID_USERNAME: 'The provider did not send a usable username.',
    app_auth.SSO_SESSION_REVOKED: 'Your provider session was revoked. Please sign in again.',
    app_auth.SSO_STALE_LOGIN: 'Your provider permissions changed during sign-in. Please sign in again.',
}

_cache_lock = threading.Lock()
_discovery_cache = {}
_discovery_failures = {}
_jwks_clients = {}
_MAX_PROVIDER_CALLS = 2
_provider_slots = threading.BoundedSemaphore(_MAX_PROVIDER_CALLS)
_slot_holder = threading.local()


class OidcError(Exception):
    def __init__(self, reason, user_message=None, keep_flow=False, retryable=False):
        super().__init__(reason)
        self.user_message = user_message or GENERIC_LOGIN_ERROR
        self.keep_flow = keep_flow
        self.retryable = retryable


class OidcBusyError(OidcError):
    def __init__(self):
        super().__init__(
            'too many single sign-on requests are in flight',
            'Single sign-on is busy. Try again in a moment.',
            retryable=True,
        )


@contextlib.contextmanager
def _provider_slot():
    if getattr(_slot_holder, 'held', False):
        yield
        return
    if not _provider_slots.acquire(blocking=False):
        raise OidcBusyError()
    _slot_holder.held = True
    try:
        yield
    finally:
        _slot_holder.held = False
        _provider_slots.release()


def sso_enabled():
    return bool(config.AUTH_ENABLED and config.OIDC_ENABLED)


def _normalized_issuer(url):
    return (url or '').strip().rstrip('/') if isinstance(url, str) else ''


def _json_object(response, what, user_message=None):
    if response.status_code != 200:
        raise OidcError(
            f'{what} answered HTTP {response.status_code}', user_message,
            retryable=response.status_code >= 500 or response.status_code == 429,
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise OidcError(f'{what} did not answer JSON', user_message) from exc
    if not isinstance(data, dict):
        raise OidcError(f'{what} did not answer a JSON object', user_message)
    return data


class _GuardedConnection:
    def _new_conn(self):
        # A configured proxy resolves the destination itself. For direct
        # connections, use only validated numeric addresses so a second DNS
        # lookup cannot rebind the destination to a blocked address.
        if self.proxy:
            return super()._new_conn()
        addresses, reason = resolve_outbound_addresses(self._dns_host, self.port)
        if addresses is None:
            raise NewConnectionError(self, reason)
        last_error = None
        for _, _, _, _, address in addresses:
            try:
                return create_connection((address[0], self.port), self.timeout,
                                         source_address=self.source_address, socket_options=self.socket_options)
            except OSError as exc:
                last_error = exc
        if isinstance(last_error, socket.timeout):
            raise ConnectTimeoutError(self, 'Connection to the provider timed out') from last_error
        raise NewConnectionError(self, 'Could not connect to a validated provider address') from last_error


class _CheckProviderCertificate:
    def connect(self):
        super().connect()
        # OpenSSL verified the chain. For a single pasted certificate, allow
        # a hostname mismatch only if the server presented that exact cert.
        pin = getattr(self.ssl_context, 'oidc_pin', None)
        if pin is None:
            return
        try:
            if hashlib.sha256(self.sock.getpeercert(binary_form=True)).digest() != pin:
                hostname = self.server_hostname or self._tunnel_host or self.host
                match_hostname(self.sock.getpeercert(), hostname.rstrip('.').strip('[]'))
        except (ValueError, ssl.SSLError) as exc:
            self.close()
            raise ssl.SSLError('The provider certificate does not match the endpoint hostname or pinned certificate') from exc


class _ProviderHttpConnection(_GuardedConnection, HTTPConnection):
    pass


class _ProviderHttpsConnection(_CheckProviderCertificate, _GuardedConnection, HTTPSConnection):
    pass


class _ProviderHttpPool(HTTPConnectionPool):
    ConnectionCls = _ProviderHttpConnection


class _ProviderHttpsPool(HTTPSConnectionPool):
    ConnectionCls = _ProviderHttpsConnection


class _ProviderTlsAdapter(HTTPAdapter):
    def __init__(self, ssl_context):
        self._provider_context = ssl_context
        self._provider_verify = ssl_context is None or ssl_context.verify_mode != ssl.CERT_NONE
        super().__init__()

    def _pool_options(self):
        if self._provider_context is None:
            return {}
        options = {'ssl_context': self._provider_context}
        if not self._provider_context.check_hostname:
            options['assert_hostname'] = False  # NOSONAR(S5527) - single-cert pin or explicit verify-off; the leaf is checked in _CheckProviderCertificate
        return options

    def init_poolmanager(self, *args, **kwargs):
        kwargs.update(self._pool_options())
        super().init_poolmanager(*args, **kwargs)
        self._use_provider_pools(self.poolmanager)

    def _use_provider_pools(self, manager):
        pools = dict(manager.pool_classes_by_scheme)
        if pools['http'] is HTTPConnectionPool:
            pools['http'] = _ProviderHttpPool
        if pools['https'] is HTTPSConnectionPool:
            pools['https'] = _ProviderHttpsPool
        elif getattr(self._provider_context, 'oidc_pin', None) is not None:
            # Preserve a SOCKS proxy's transport implementation while adding
            # the same post-handshake certificate check to its connection.
            pool = pools['https']
            if not issubclass(pool.ConnectionCls, _CheckProviderCertificate):
                connection = type('_ProviderProxyConnection', (_CheckProviderCertificate, pool.ConnectionCls), {})
                pools['https'] = type('_ProviderProxyPool', (pool,), {'ConnectionCls': connection})
        manager.pool_classes_by_scheme = pools

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        proxy_kwargs.update(self._pool_options())
        manager = super().proxy_manager_for(proxy, **proxy_kwargs)
        self._use_provider_pools(manager)
        return manager

    def cert_verify(self, conn, url, verify, cert):
        if self._provider_context is None:
            return super().cert_verify(conn, url, verify, cert)
        super().cert_verify(conn, url, self._provider_verify, cert)
        conn.ca_certs = None
        conn.ca_cert_dir = None

    def send(self, request, **kwargs):
        if self._provider_context is not None:
            kwargs['verify'] = self._provider_verify
        return super().send(request, **kwargs)


def _verify_flag(value):
    if isinstance(value, str):
        return value.strip().lower() not in ('0', 'false', 'no', 'off')
    return value is not False


def tls_settings(values=None):
    values = values if isinstance(values, dict) else {}
    verify = values.get('OIDC_VERIFY_TLS')
    verify = _verify_flag(config.OIDC_VERIFY_TLS if verify in (None, '') else verify)
    certificate = values.get('OIDC_CA_CERT')
    certificate = str((config.OIDC_CA_CERT if certificate is None else certificate) or '').strip()
    return verify, certificate if verify else ''


def _tls_context(settings):
    verify, certificate = settings
    if not verify:
        logger.warning(
            'Single sign-on is NOT checking the HTTPS certificate of the provider '
            '(OIDC_VERIFY_TLS is False): anyone on the network path can pose as the provider '
            'and sign in as any user. Paste the provider certificate in OIDC_CA_CERT instead.'
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # NOSONAR(S5527) - verification is explicitly disabled below (OIDC_VERIFY_TLS=False)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.check_hostname = False  # NOSONAR(S5527) - verification is explicitly disabled below (OIDC_VERIFY_TLS=False)
        context.verify_mode = ssl.CERT_NONE  # NOSONAR(S4830) - explicit admin opt-out (OIDC_VERIFY_TLS=False), warning logged above
        return context
    if not certificate:
        return None
    try:
        return app_auth.pinned_certificate_context(certificate)
    except (ssl.SSLError, ValueError, TypeError) as exc:
        raise OidcError(
            f'OIDC_CA_CERT is not usable ({exc})', app_auth.PROVIDER_CERTIFICATE_HINT
        ) from exc


@_provider_slot()
def _provider_request(method, url, settings, **kwargs):
    problem = app_auth.oidc_url_problem(url, 'provider endpoint')
    if problem:
        raise OidcError(problem, problem)
    allowed, reason = validate_outbound_url(url)
    if not allowed:
        raise OidcError(
            f'the provider endpoint {url!r} cannot be used ({reason})',
            f'The provider endpoint cannot be used: {reason}.',
        )
    context = _tls_context(settings)
    with requests.Session() as session:
        # An ambient .netrc entry must not replace the UserInfo bearer token
        # or add unrelated credentials to public-client/discovery requests.
        session.auth = lambda prepared: prepared
        session.mount('http://', _ProviderTlsAdapter(None))
        session.mount('https://', _ProviderTlsAdapter(context))
        # A redirect can forward secrets (in particular a 307/308 token POST)
        # or downgrade TLS. Use the actual endpoints published in discovery.
        for attempt in range(_HTTP_CONNECT_RETRIES + 1):
            try:
                # codeql[py/full-ssrf]
                response = session.request(method, url, timeout=_HTTP_TIMEOUT, allow_redirects=False, stream=True, **kwargs)
                break
            except requests.exceptions.ConnectTimeout:
                if attempt == _HTTP_CONNECT_RETRIES:
                    raise
        try:
            declared = response.headers.get('Content-Length', '')
            if declared.isdigit() and int(declared) > _MAX_RESPONSE_BYTES:
                raise OidcError(
                    f'the provider response is larger than {_MAX_RESPONSE_BYTES} bytes',
                    'The provider sent a response that is too large.',
                )
            content = bytearray()
            for chunk in response.iter_content(65536):
                content.extend(chunk)
                if len(content) > _MAX_RESPONSE_BYTES:
                    raise OidcError(
                        f'the provider response is larger than {_MAX_RESPONSE_BYTES} bytes',
                        'The provider sent a response that is too large.',
                    )
            response._content = bytes(content)
            response._content_consumed = True
            return response
        finally:
            response.close()


def _fetch_discovery(key, issuer_url, settings):
    url = key + '/.well-known/openid-configuration'
    unusable = 'The provider did not answer a usable discovery document at this issuer URL.'
    document = _json_object(
        _provider_request('GET', url, settings, headers={'Accept': _JSON_ACCEPT}),
        f'The discovery document {url!r}',
        unusable,
    )
    discovered_issuer = document.get('issuer')
    if (not isinstance(discovered_issuer, str)
            or app_auth.oidc_url_problem(discovered_issuer, 'provider issuer', issuer=True)
            or _normalized_issuer(discovered_issuer) != key):
        raise OidcError(
            f"the discovery document names issuer {document.get('issuer')!r}, "
            f"not {issuer_url!r}",
            f"The provider's issuer is {document.get('issuer')!r}. Check the issuer URL. "
            "In authentik, use the application-specific issuer mode.",
        )
    for field in ('authorization_endpoint', 'token_endpoint', 'userinfo_endpoint', 'jwks_uri'):
        endpoint = document.get(field)
        if endpoint is None and field in ('userinfo_endpoint', 'jwks_uri'):
            continue
        if not isinstance(endpoint, str) or app_auth.oidc_url_problem(endpoint, field):
            raise OidcError(f'the discovery document has an invalid {field}', unusable)
        if urlsplit(key).scheme == 'https' and urlsplit(endpoint).scheme != 'https':
            raise OidcError(f'the discovery document has an insecure {field}',
                            'The HTTPS provider advertises an HTTP endpoint. Check its public URL and proxy settings.')
    response_types = document.get('response_types_supported')
    if response_types is not None and (not isinstance(response_types, list) or 'code' not in response_types):
        raise OidcError('the provider does not advertise an authorization code flow',
                        'Enable the authorization code flow at your provider.')
    pkce_methods = document.get('code_challenge_methods_supported')
    if pkce_methods is not None and (not isinstance(pkce_methods, list) or 'S256' not in pkce_methods):
        raise OidcError('the provider does not advertise PKCE S256', 'The provider must support PKCE (S256).')
    algorithms = document.get('id_token_signing_alg_values_supported')
    if algorithms is not None:
        if not isinstance(algorithms, list) or not any(
            alg in _HMAC_ALGORITHMS + _ASYMMETRIC_ALGORITHMS for alg in algorithms
        ):
            raise OidcError('the provider offers no supported ID token signature algorithm',
                            'Configure your provider to issue signed ID tokens (for example RS256).')
        if not document.get('jwks_uri') and not any(alg in _HMAC_ALGORITHMS for alg in algorithms):
            raise OidcError('the provider advertises asymmetric signatures without signing keys', unusable)
    return document


def _repeat_discovery_failure(failure):
    error_type, message, user_message, retryable = failure[1:]
    if issubclass(error_type, OidcError):
        return OidcError(message, user_message, retryable=retryable)
    try:
        return error_type(message)
    except Exception:
        return OidcError(message, retryable=retryable)


def discover(issuer_url, tls=None):
    issuer_from_input = app_auth.oidc_issuer_from_input(issuer_url)
    key = _normalized_issuer(issuer_from_input)
    if not key:
        raise OidcError('no issuer URL is configured', 'No single sign-on issuer URL is configured.')
    problem = app_auth.oidc_url_problem(issuer_from_input, 'single sign-on issuer URL', issuer=True)
    if problem:
        raise OidcError(problem, problem)
    if tls is not None:
        return _fetch_discovery(key, issuer_url, tls)
    settings = tls_settings()
    cache_key = (key, settings)
    now = time.monotonic()
    with _cache_lock:
        cached = _discovery_cache.get(cache_key)
        if cached and now - cached[0] < _CACHE_SECONDS:
            return cached[1]
        failed = _discovery_failures.get(cache_key)
        if failed and now - failed[0] < _DISCOVERY_FAILURE_SECONDS:
            raise _repeat_discovery_failure(failed)
    try:
        document = _fetch_discovery(key, issuer_url, settings)
    except OidcBusyError:
        raise
    except (OidcError, requests.RequestException) as exc:
        with _cache_lock:
            _discovery_failures[cache_key] = (
                time.monotonic(), type(exc), str(exc),
                getattr(exc, 'user_message', None), bool(getattr(exc, 'retryable', False)),
            )
        raise
    with _cache_lock:
        _discovery_cache[cache_key] = (now, document)
        _discovery_failures.pop(cache_key, None)
    return document


def oidc_callback_url():
    return (config.OIDC_REDIRECT_URI or '').strip()


def _scopes():
    scopes = (config.OIDC_SCOPES or '').split()
    if 'openid' not in scopes:
        scopes.insert(0, 'openid')
    return ' '.join(scopes)


def _with_query(url, params):
    parts = urlsplit(url)
    query = [(name, value) for name, value in parse_qsl(parts.query, keep_blank_values=True) if name not in params]
    query.extend(params.items())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def _b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('ascii')


def _encode_flow(values, secret):
    now = datetime.datetime.now(datetime.timezone.utc)
    payload = dict(values)
    payload.update(
        aud=_FLOW_AUDIENCE,
        iat=now,
        exp=now + datetime.timedelta(seconds=_FLOW_SECONDS),
    )
    return pyjwt.encode(payload, secret, algorithm='HS256')


def _decode_flow(token, secret):
    if not secret:
        raise OidcError('the server has no JWT secret to check the sign-in cookie')
    if not token:
        raise OidcError(
            'the sign-in cookie is missing: it lasts 10 minutes and needs cookies enabled',
            'Your single sign-on attempt expired. Please try again.',
        )
    try:
        flow = pyjwt.decode(token, secret, algorithms=['HS256'], audience=_FLOW_AUDIENCE,
                            options={'require': ['iat', 'exp', 'aud']})
    except pyjwt.InvalidTokenError as exc:
        raise OidcError(
            f'the sign-in cookie is invalid or expired ({str(exc)[:300]!r})',
            'Your single sign-on attempt expired. Please try again.',
        ) from None
    for field in ('state', 'nonce', 'verifier', 'redirect_uri', 'issuer', 'client_id',
                  'config_fingerprint', 'token_endpoint'):
        if not isinstance(flow.get(field), str) or not flow[field]:
            raise OidcError(f'the sign-in cookie has no {field}')
    return flow


def _flow_cookie_args():
    return {
        'path': '/',
        'httponly': True,
        'samesite': 'Lax',
        'secure': app_auth._original_request_is_https() and oidc_callback_url().lower().startswith('https:'),
    }


def _exchange_code(document, code, redirect_uri, verifier, provider_values=None):
    data = {
        'grant_type': 'authorization_code',
        'code': code,
        'redirect_uri': redirect_uri,
        'code_verifier': verifier,
    }
    auth = None
    provider_values = provider_values if provider_values is not None else app_auth.oidc_config_values()
    client_id = provider_values['OIDC_CLIENT_ID']
    client_secret = provider_values['OIDC_CLIENT_SECRET']
    settings = tls_settings(provider_values)
    methods = document.get('token_endpoint_auth_methods_supported')
    if methods is not None and not isinstance(methods, list):
        raise OidcError('the provider sent invalid token endpoint authentication methods')
    if not client_secret:
        data['client_id'] = client_id
    elif methods is None or 'client_secret_basic' in methods:
        auth = (quote_plus(client_id, safe=''), quote_plus(client_secret, safe=''))
    elif 'client_secret_post' in methods:
        data['client_id'] = client_id
        data['client_secret'] = client_secret
    else:
        raise OidcError('the provider offers no supported client secret authentication method',
                        'Configure client_secret_basic or client_secret_post at your provider.')

    def exchange():
        return _provider_request(
            'POST',
            document['token_endpoint'],
            settings,
            data=data,
            auth=auth,
            headers={'Accept': _JSON_ACCEPT},
        )

    response = exchange()
    # Discovery advertises server-wide capabilities. A particular confidential
    # client may be registered for POST even when Basic is also supported.
    if auth and methods and 'client_secret_post' in methods and response.status_code in (400, 401):
        try:
            error = response.json()
        except ValueError:
            error = None
        if isinstance(error, dict) and error.get('error') == 'invalid_client':
            auth = None
            data.update(client_id=client_id, client_secret=client_secret)
            response = exchange()
    tokens = _json_object(response, 'The token endpoint')
    if not isinstance(tokens.get('id_token'), str) or not tokens['id_token']:
        raise OidcError('the token endpoint returned no id_token: is the openid scope allowed?')
    return tokens


class _ProviderJwksClient(pyjwt.PyJWKClient):
    def __init__(self, uri, settings):
        super().__init__(uri, lifespan=_CACHE_SECONDS)
        self.settings = settings
        self._fetch_lock = threading.Lock()
        self._last_attempt = None
        self._last_refresh = None

    def get_signing_key(self, kid):
        if self.jwk_set_cache.get() is not None:
            key = self.match_kid(self.get_signing_keys(), kid)
            if key is not None:
                return key
        with _provider_slot():
            return super().get_signing_key(kid)

    @_provider_slot()
    def fetch_data(self):
        with self._fetch_lock:
            now = time.monotonic()
            cached = self.jwk_set_cache is not None and self.jwk_set_cache.get() is not None
            previous = self._last_refresh if cached else self._last_attempt
            if previous is not None and now - previous < _JWKS_REFRESH_SECONDS:
                raise pyjwt.PyJWKClientConnectionError(
                    'The provider signing keys were requested moments ago; try again shortly.'
                )
            self._last_attempt = now
            if cached:
                # Permit an immediate first refresh after a successful initial
                # fetch. Providers can rotate keys between login and logout.
                self._last_refresh = now
            try:
                data = _json_object(
                    _provider_request('GET', self.uri, self.settings, headers={'Accept': _JSON_ACCEPT}),
                    'The JWKS endpoint',
                )
            except requests.RequestException as exc:
                raise pyjwt.PyJWKClientConnectionError(f'Could not fetch the provider signing keys: {str(exc)!r}') from None
            except OidcError as exc:
                error_type = pyjwt.PyJWKClientConnectionError if exc.retryable else pyjwt.PyJWKClientError
                raise error_type(f'Could not fetch the provider signing keys: {str(exc)!r}') from None
            if self.jwk_set_cache is not None:
                self.jwk_set_cache.put(data)
            return data


def _jwks_client(document):
    jwks_uri = document.get('jwks_uri')
    if not isinstance(jwks_uri, str) or not jwks_uri:
        raise OidcError('the discovery document has no jwks_uri')
    settings = tls_settings()
    with _cache_lock:
        client = _jwks_clients.get((jwks_uri, settings))
        if client is None:
            # Only cache the JWKS set, with its expiration. The optional
            # per-key cache would keep retired keys indefinitely.
            client = _ProviderJwksClient(jwks_uri, settings)
            _jwks_clients[(jwks_uri, settings)] = client
    return client


def _verification_key(document, id_token, alg, header=None):
    if alg in _HMAC_ALGORITHMS:
        advertised = document.get('id_token_signing_alg_values_supported')
        if isinstance(advertised, list) and any(value in _ASYMMETRIC_ALGORITHMS for value in advertised):
            raise OidcError(f'the provider advertises asymmetric signing; {alg} tokens are refused')
        if not config.OIDC_CLIENT_SECRET:
            raise OidcError(f'the id_token is signed with {alg}, which needs the client secret')
        return config.OIDC_CLIENT_SECRET
    if alg not in _ASYMMETRIC_ALGORITHMS:
        raise OidcError(f'the id_token uses the unsupported algorithm {alg!r}')
    if not pyjwt.algorithms.has_crypto:
        raise OidcError(
            f'the id_token is signed with {alg}, which needs the cryptography package; '
            f'this image does not have it'
        )
    try:
        client = _jwks_client(document)
        if header is None:
            header = pyjwt.get_unverified_header(id_token)  # NOSONAR(S5659) - header is used only to select the JWKS key before verification
        kid = header.get('kid')
        if kid is None:
            # A key ID is optional when a provider publishes a single signing key.
            keys = [key for key in client.get_jwk_set().keys if key.public_key_use in (None, 'sig')]
            if len(keys) != 1:
                raise OidcError('the id_token has no key ID and the provider does not publish exactly one signing key')
            return keys[0].key
        if not isinstance(kid, str) or not kid:
            raise OidcError('the provider token has an invalid key ID')
        return client.get_signing_key(kid).key
    except pyjwt.PyJWKClientError as exc:
        raise OidcError(
            f'no JWKS key at {document.get("jwks_uri")!r} verifies the token ({str(exc)!r})',
            retryable=isinstance(exc, pyjwt.PyJWKClientConnectionError),
        ) from None


def _verify_provider_token(document, token, required_claims):
    try:
        header = pyjwt.get_unverified_header(token)  # NOSONAR(S5659) - reads the alg header only; the token is verified below with the JWKS key
        alg = header.get('alg')
    except pyjwt.InvalidTokenError as exc:
        raise OidcError(f'the id_token is malformed ({str(exc)[:300]!r})') from None
    advertised = document.get('id_token_signing_alg_values_supported')
    if advertised is not None and (not isinstance(advertised, list) or alg not in advertised):
        raise OidcError('the id_token signing algorithm is not advertised by the provider')
    key = _verification_key(document, token, alg, header=header)
    try:
        claims = pyjwt.decode(
            token,
            key,
            algorithms=[alg],
            audience=config.OIDC_CLIENT_ID,
            issuer=document['issuer'],
            leeway=_CLOCK_SKEW_SECONDS,
            options={'require': required_claims},
        )
    except pyjwt.InvalidTokenError as exc:
        raise OidcError(f'the id_token failed verification ({str(exc)[:300]!r})') from None
    audience = claims.get('aud')
    if isinstance(audience, list) and any(value != config.OIDC_CLIENT_ID for value in audience):
        raise OidcError('the id_token has an untrusted additional audience')
    if 'azp' in claims and claims['azp'] != config.OIDC_CLIENT_ID:
        raise OidcError(f"the id_token was issued to {claims['azp']!r}, not this client")
    issued = claims['iat']
    if type(issued) not in (int, float) or not math.isfinite(issued) or issued <= 0:
        raise OidcError('the provider token has an invalid issue time')
    if 'exp' in claims:
        expiry = claims['exp']
        if type(expiry) not in (int, float) or not math.isfinite(expiry) or expiry < issued:
            raise OidcError('the provider token has an invalid expiry time')
    return claims, alg, key


def _verify_at_hash(claims, access_token, alg, key):
    if not isinstance(access_token, str) or not access_token or not isinstance(claims['at_hash'], str):
        raise OidcError('the token response has an invalid access token hash')
    try:
        token_bytes = access_token.encode('ascii')
    except UnicodeEncodeError as exc:
        raise OidcError('the access token is malformed') from exc
    if alg == 'EdDSA':
        digest = (hashlib.shake_256(token_bytes).digest(114) if isinstance(key, Ed448PublicKey)
                  else hashlib.sha512(token_bytes).digest())
    else:
        digest = hashlib.new('sha' + alg[-3:], token_bytes).digest()
    if not secrets.compare_digest(_b64url(digest[:len(digest) // 2]).encode('ascii'),
                                  claims['at_hash'].encode('utf-8')):
        raise OidcError('the access token does not match the id_token hash')


def _verify_id_token(document, id_token, nonce, access_token=None):
    claims, alg, key = _verify_provider_token(document, id_token, ['exp', 'iat', 'iss', 'aud', 'sub'])
    if not isinstance(claims.get('nonce'), str) or not secrets.compare_digest(
        claims['nonce'].encode('utf-8'), nonce.encode('utf-8')
    ):
        raise OidcError('the id_token nonce does not match this sign-in')
    if not isinstance(claims.get('sub'), str) or not claims['sub']:
        raise OidcError('the id_token has no subject')
    if 'sid' in claims and (not isinstance(claims['sid'], str) or not claims['sid']):
        raise OidcError('the id_token has an invalid session identifier')
    if 'at_hash' in claims:
        _verify_at_hash(claims, access_token, alg, key)
    return claims


def _verify_logout_token(document, token):
    claims, _, _ = _verify_provider_token(document, token, ['iss', 'aud', 'iat', 'jti', 'events'])
    events = claims.get('events')
    if not isinstance(events, dict) or not isinstance(events.get(_LOGOUT_EVENT), dict) or 'nonce' in claims:
        raise OidcError('the token is not an OIDC back-channel logout token')
    for field in ('sub', 'sid', 'jti'):
        if field in claims and (not isinstance(claims[field], str) or not claims[field]):
            raise OidcError(f'the logout token has an invalid {field} claim')
    if not claims.get('sub') and not claims.get('sid'):
        raise OidcError('the logout token has neither a subject nor a session identifier')
    # Older events can no longer affect any currently valid local session.
    if time.time() - int(claims['iat']) > app_auth.OIDC_REVOCATION_SECONDS:
        raise OidcError('the logout token is too old')
    return claims


def _missing_claims(claims):
    missing = []
    if config.OIDC_USERNAME_CLAIM not in claims:
        missing.append(config.OIDC_USERNAME_CLAIM)
    if config.OIDC_GROUPS_CLAIM not in claims:
        missing.append(config.OIDC_GROUPS_CLAIM)
    return missing


def _with_userinfo(document, access_token, claims, settings=None):
    missing = _missing_claims(claims)
    endpoint = document.get('userinfo_endpoint')
    if not missing or not isinstance(endpoint, str) or not endpoint or not isinstance(access_token, str) or not access_token:
        return claims
    info = _json_object(
        _provider_request(
            'GET',
            endpoint,
            tls_settings() if settings is None else settings,
            headers={'Authorization': f'Bearer {access_token}', 'Accept': _JSON_ACCEPT},
        ),
        'The userinfo endpoint',
    )
    if info.get('sub') != claims['sub']:
        raise OidcError('the userinfo subject does not match the id_token subject')
    merged = dict(info)
    merged.update(claims)
    return merged


def _authorized_role(claims, user_group, admin_group):
    groups = claims.get(config.OIDC_GROUPS_CLAIM)
    if isinstance(groups, str):
        groups = [groups]
    if not isinstance(groups, list):
        return None
    if admin_group in groups:
        return app_auth.USER_ROLE_ADMIN
    if user_group in groups:
        return app_auth.USER_ROLE_USER
    return None


def _complete_login(secret):
    flow = _decode_flow(request.cookies.get(FLOW_COOKIE), secret)
    state = request.args.get('state') or ''
    if not secrets.compare_digest(state.encode('utf-8'), flow['state'].encode('utf-8')):
        raise OidcError('the state does not match this browser sign-in', keep_flow=True)
    fingerprint = flow['config_fingerprint']
    provider_values = app_auth.oidc_config_values()
    if fingerprint != app_auth.oidc_config_fingerprint(secret, provider_values):
        raise OidcError('the provider configuration changed during sign-in')
    error = request.args.get('error')
    if error:
        description = request.args.get('error_description') or ''
        raise OidcError(f'the provider refused the login: {error[:200]!r} {description[:500]!r}')
    code = request.args.get('code')
    if not code:
        raise OidcError('the provider sent no authorization code')
    with _provider_slot():
        return _finish_login(secret, flow, code, provider_values)


def _finish_login(secret, flow, code, provider_values):
    fingerprint = flow['config_fingerprint']
    document = discover(config.OIDC_ISSUER_URL)
    if (flow['issuer'] != document['issuer'] or flow['client_id'] != config.OIDC_CLIENT_ID
            or flow['token_endpoint'] != document['token_endpoint']
            or fingerprint != app_auth.oidc_config_fingerprint(secret)):
        raise OidcError('the provider configuration changed during sign-in')
    response_issuer = request.args.get('iss')
    has_response_issuer = response_issuer is not None or document.get('authorization_response_iss_parameter_supported') is True
    if has_response_issuer and response_issuer != flow['issuer']:
        raise OidcError('the authorization response names a different issuer')
    tokens = _exchange_code(document, code, flow['redirect_uri'], flow['verifier'], provider_values)
    if fingerprint != app_auth.oidc_config_fingerprint(secret):
        raise OidcError('the provider configuration changed during sign-in')
    claims = _verify_id_token(document, tokens['id_token'], flow['nonce'], tokens.get('access_token'))
    user_group = (config.OIDC_USER_GROUP or '').strip()
    admin_group = (config.OIDC_ADMIN_GROUP or '').strip()
    if not user_group or not admin_group or user_group == admin_group:
        raise OidcError('two distinct OIDC access groups must be configured',
                        'Ask your administrator to configure the User group and Admin group in the Setup Wizard.')
    marker = app_auth.sso_password_marker(document['issuer'], claims['sub'])
    oidc_session = {
        'issuer': document['issuer'], 'client_id': config.OIDC_CLIENT_ID,
        'marker': marker, 'sid': claims.get('sid', ''), 'iat': int(claims['iat']),
        'user_group': user_group, 'admin_group': admin_group,
        'config_fingerprint': fingerprint,
    }
    claims = _with_userinfo(document, tokens.get('access_token'), claims, tls_settings(provider_values))
    if fingerprint != app_auth.oidc_config_fingerprint(secret):
        raise OidcError('the provider configuration changed during sign-in')
    role = _authorized_role(claims, user_group, admin_group)
    if role is None:
        # A newly verified identity without either allowed group must also
        # lose its existing sessions. Never provision an unauthorized user.
        app_auth.record_oidc_logout(document['issuer'], config.OIDC_CLIENT_ID, claims['sub'], '', oidc_session['iat'])
        raise OidcError(f'the provider did not send either allowed group in {config.OIDC_GROUPS_CLAIM!r}',
                        'You are not a member of an authorized AudioMuse-AI group. Ask your administrator.')
    username = claims.get(config.OIDC_USERNAME_CLAIM)
    if not isinstance(username, str) or not username.strip():
        raise OidcError(
            f'the provider sent no {config.OIDC_USERNAME_CLAIM!r} claim',
            _SSO_REFUSAL_MESSAGES[app_auth.SSO_INVALID_USERNAME],
        )
    username = username.strip()
    account, role, refusal = app_auth.sso_login_user(
        username, marker, role == app_auth.USER_ROLE_ADMIN, oidc_session=oidc_session,
    )
    if refusal:
        if refusal == app_auth.SSO_LAST_ADMIN:
            # The last-admin guard keeps the setup barrier closed, but it
            # must never let a user whose provider removed admin membership
            # keep using previously issued admin sessions.
            app_auth.record_oidc_logout(document['issuer'], config.OIDC_CLIENT_ID, claims['sub'], '', oidc_session['iat'])
        raise OidcError(
            f'the account mapping for {username!r} was refused ({refusal})',
            _SSO_REFUSAL_MESSAGES.get(refusal),
        )
    return account, role, oidc_session


def _login_failure(message, keep_flow=False):
    response = make_response(app_auth.render_login(login_error=message))
    response.headers['Referrer-Policy'] = 'origin'
    if not keep_flow:
        response.delete_cookie(FLOW_COOKIE, **_flow_cookie_args())
    return response


def _busy_page():
    logger.warning('Single sign-on is busy: the browser retries in a moment')
    return make_response(app_auth.render_login(sso_retry=True))


def _private_page(view):
    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        response = make_response(view(*args, **kwargs))
        response.headers['Cache-Control'] = 'no-store'
        if 'Referrer-Policy' not in response.headers:
            response.headers['Referrer-Policy'] = 'no-referrer'
        return response

    return wrapper


@_private_page
def oidc_start():
    """
    Start a single sign-on login.
    ---
    tags:
      - Auth
    summary: Redirect the browser to the configured OpenID Connect provider.
    description: |
      Only active when authentication and single sign-on are both enabled.
      Sets a short-lived signed cookie holding the state, nonce and PKCE
      verifier of this attempt.
    responses:
      302:
        description: Redirect to the provider, or to /login when single sign-on is off.
      200:
        description: Login page with an error when the provider cannot be reached, or a page that retries by itself when single sign-on is busy.
    """
    if not sso_enabled():
        return redirect(url_for('login_page'))
    try:
        secret = app_auth._jwt_secret()
        if not secret:
            raise OidcError('the server has no JWT secret to sign the sign-in cookie')
        fingerprint = app_auth.oidc_config_fingerprint(secret)
        document = discover(config.OIDC_ISSUER_URL)
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        redirect_uri = oidc_callback_url()
        problem = app_auth.oidc_url_problem(redirect_uri, 'single sign-on redirect URL')
        if problem:
            raise OidcError(problem, problem)
        target = _with_query(
            document['authorization_endpoint'],
            {
                'response_type': 'code',
                'client_id': config.OIDC_CLIENT_ID,
                'redirect_uri': redirect_uri,
                'scope': _scopes(),
                'state': state,
                'nonce': nonce,
                'code_challenge': _b64url(hashlib.sha256(verifier.encode('ascii')).digest()),
                'code_challenge_method': 'S256',
            },
        )
        flow = _encode_flow(
            {'state': state, 'nonce': nonce, 'verifier': verifier, 'redirect_uri': redirect_uri,
             'issuer': document['issuer'], 'client_id': config.OIDC_CLIENT_ID,
             'config_fingerprint': fingerprint, 'token_endpoint': document['token_endpoint']},
            secret,
        )
        if fingerprint != app_auth.oidc_config_fingerprint(secret):
            raise OidcError('the provider configuration changed during sign-in')
    except OidcBusyError:
        return _busy_page()
    except OidcError as exc:
        logger.exception('Single sign-on could not start')
        return _login_failure(exc.user_message)
    except Exception:
        logger.exception('Single sign-on could not start')
        return _login_failure(GENERIC_LOGIN_ERROR)
    response = make_response(redirect(target))
    response.set_cookie(FLOW_COOKIE, flow, max_age=_FLOW_SECONDS, **_flow_cookie_args())
    return response


@_private_page
def oidc_callback():
    """
    Finish a single sign-on login.
    ---
    tags:
      - Auth
    summary: Provider redirect target; verifies the login and sets the session cookie.
    description: |
      Exchanges the authorization code, verifies the ID token, then signs the
      user in only if the provider lists them in either configured group,
      creating the account on the first login. Admin-group membership grants
      admin access. A username that
      belongs to a local account or to another provider identity is refused.
    parameters:
      - name: code
        in: query
        schema: { type: string }
      - name: state
        in: query
        schema: { type: string }
      - name: error
        in: query
        schema: { type: string }
    responses:
      200:
        description: A page that moves to the dashboard, the login page with an error, or a page that retries by itself when single sign-on is busy.
      302:
        description: Redirect to /login when single sign-on is off.
    """
    if not sso_enabled():
        return redirect(url_for('login_page'))
    secret = app_auth._jwt_secret()
    try:
        username, role, oidc_session = _complete_login(secret)
    except OidcBusyError:
        return _busy_page()
    except OidcError as exc:
        logger.exception('Single sign-on login refused')
        return _login_failure(exc.user_message, exc.keep_flow)
    except Exception:
        logger.exception('Single sign-on login failed')
        return _login_failure(GENERIC_LOGIN_ERROR)
    logger.info('Single sign-on login for %r as %s.', username, role)
    response = make_response(
        app_auth.render_login(sso_redirect=url_for('dashboard_bp.dashboard_page'))
    )
    app_auth._set_session_cookie(response, app_auth._issue_session_token(
        username, role, secret, oidc_session=oidc_session,
    ))
    response.delete_cookie(FLOW_COOKIE, **_flow_cookie_args())
    return response


@_private_page
def oidc_backchannel_logout():
    """
    Accept an OpenID Connect provider's back-channel logout notification.
    ---
    tags:
      - Auth
    summary: Verify a signed logout token and revoke the corresponding SSO sessions.
    requestBody:
      required: true
      content:
        application/x-www-form-urlencoded:
          schema:
            type: object
            required: [logout_token]
            properties:
              logout_token: { type: string }
    responses:
      200:
        description: The provider session is revoked (including repeated notifications).
      400:
        description: Invalid logout token.
      404:
        description: Single sign-on is disabled.
      503:
        description: Provider or session storage temporarily unavailable.
    """
    if not sso_enabled():
        return '', 404
    tokens = request.form.getlist('logout_token')
    if len(tokens) != 1 or not tokens[0] or len(tokens[0]) > 65536:
        return '', 400
    try:
        document = discover(config.OIDC_ISSUER_URL)
        claims = _verify_logout_token(document, tokens[0])
    except OidcError as exc:
        if exc.retryable:
            logger.warning('Single sign-on could not verify provider logout: %s', exc)
            return '', 503
        logger.warning('Single sign-on rejected an invalid back-channel logout token')
        return '', 400
    except (pyjwt.PyJWTError, ValueError, TypeError, OverflowError):
        logger.warning('Single sign-on rejected an invalid back-channel logout token')
        return '', 400
    except requests.RequestException:
        logger.exception('Single sign-on could not reach the provider to verify logout')
        return '', 503
    try:
        app_auth.record_oidc_logout(document['issuer'], config.OIDC_CLIENT_ID,
                                    claims.get('sub'), claims.get('sid'), int(claims['iat']))
    except Exception:
        logger.exception('Single sign-on could not record provider logout')
        return '', 503
    return '', 200


def setup_oidc_test_api():
    """
    Test a single sign-on provider.
    ---
    tags:
      - Setup
    summary: Fetch the provider's OpenID Connect discovery document for the in-flight issuer URL.
    description: |
      Uses `config.OIDC_ISSUER_URL`, `config.OIDC_VERIFY_TLS` and
      `config.OIDC_CA_CERT` from the body when present, otherwise the stored
      values. Saves nothing and never touches the discovery cache.
    requestBody:
      required: false
      content:
        application/json:
          schema:
            type: object
            properties:
              config:
                type: object
                properties:
                  OIDC_ISSUER_URL:
                    type: string
                  OIDC_VERIFY_TLS:
                    type: string
                  OIDC_CA_CERT:
                    type: string
    responses:
      200:
        description: Discovery document found and consistent.
      400:
        description: Missing or malformed issuer URL or certificate, unreachable or untrusted provider, or a bad discovery document.
    """
    data = request.get_json(silent=True) or {}
    values = data.get('config') if isinstance(data, dict) else None
    if not isinstance(values, dict):
        values = {}
    issuer = str(values.get('OIDC_ISSUER_URL', config.OIDC_ISSUER_URL) or '').strip()
    problem = app_auth.oidc_url_problem(issuer, 'single sign-on issuer URL', issuer=True) if issuer else (
        'Enter the issuer URL of your provider first.'
    )
    tls = tls_settings(values)
    certificate = str(values.get('OIDC_CA_CERT', config.OIDC_CA_CERT) or '').strip()
    if not problem and certificate:
        problem = app_auth.provider_certificate_problem(certificate)
    if problem:
        return json_error(ERR_INVALID_REQUEST, problem)
    try:
        document = discover(issuer, tls=tls)
    except OidcError as exc:
        logger.exception('Single sign-on provider test failed')
        return json_error(ERR_CONFIG_INVALID, exc.user_message, http_status=400)
    except requests.exceptions.SSLError:
        logger.exception(  # NOSONAR(S5145) - issuer already validated (no whitespace/control chars) and logged with %r
            'Single sign-on provider test could not trust the certificate of %r', issuer
        )
        return json_error(
            ERR_CONFIG_INVALID,
            'The HTTPS certificate of the provider is not trusted. When it is self-signed or '
            'from your own CA, paste it in Advanced provider settings > Provider certificate (PEM).',
            http_status=400,
        )
    except requests.RequestException:
        logger.exception(  # NOSONAR(S5145) - issuer already validated (no whitespace/control chars) and logged with %r
            'Single sign-on provider test could not reach %r', issuer
        )
        return json_error(
            ERR_CONFIG_INVALID,
            'Could not reach the provider at this issuer URL. The server log has the reason.',
            http_status=400,
        )
    return jsonify({'status': 'ok', 'issuer': document['issuer']})


def init_app(app):
    app.add_url_rule(
        app_auth.OIDC_START_PATH, endpoint='oidc_start', view_func=oidc_start, methods=['GET']
    )
    app.add_url_rule(
        app_auth.OIDC_CALLBACK_PATH,
        endpoint='oidc_callback',
        view_func=oidc_callback,
        methods=['GET'],
    )
    app.add_url_rule(
        app_auth.OIDC_BACKCHANNEL_LOGOUT_PATH,
        endpoint='oidc_backchannel_logout',
        view_func=oidc_backchannel_logout,
        methods=['POST'],
    )
    app.add_url_rule(
        SETUP_TEST_PATH,
        endpoint='setup_oidc_test_api',
        view_func=setup_oidc_test_api,
        methods=['POST'],
    )

# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the TLS rule of the single sign-on provider calls in app_oidc.

Every test talks real TLS to a provider served on 127.0.0.1 by a local HTTPS
server, with certificates generated here, so the certificate checks run in
OpenSSL exactly as they do against a self-hosted provider reached by its IP.

Main Features:
* Default rule: a self-signed provider is refused.
* A pasted certificate is trusted even on an IP it does not name, a different
  one is refused, and a private CA or the bare server certificate both work.
* The switch that turns the check off accepts any certificate and warns.
* Discovery, token, userinfo and the JWKS download all follow the same rule,
  also through an HTTPS proxy from the environment, and a CA bundle from the
  environment never widens a pasted certificate.
* The wizard Test endpoint uses the unsaved certificate fields.
"""

import datetime
import http.server
import json
import logging
import select
import socket
import socketserver
import ssl
import threading

import jwt as pyjwt
import pytest
import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from flask import Flask
from jwt.algorithms import ECAlgorithm

import app_auth
import app_oidc
import config

_KEY = ec.generate_private_key(ec.SECP256R1())
_JWKS = {'keys': [dict(json.loads(ECAlgorithm.to_jwk(_KEY.public_key())), kid='k1', use='sig')]}


def _certificate(common_name, key, signer=None, ca=False):
    now = datetime.datetime.now(datetime.timezone.utc)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    issuer_cert, issuer_key = signer if signer else (None, key)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer_cert.subject if issuer_cert else subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
    )
    if not ca:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName(common_name)]), critical=False
        )
    return builder.sign(issuer_key, hashes.SHA256())


def _pem(cert):
    return cert.public_bytes(serialization.Encoding.PEM).decode('ascii')


def _self_signed(common_name):
    key = ec.generate_private_key(ec.SECP256R1())
    return _certificate(common_name, key), key


class _ProviderHandler(http.server.BaseHTTPRequestHandler):
    def _answer(self, payload):
        body = json.dumps(payload).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        base = self.server.base
        self.server.paths.append(self.path)
        if self.path == '/.well-known/openid-configuration':
            return self._answer({
                'issuer': base,
                'authorization_endpoint': base + '/authorize',
                'token_endpoint': base + '/token',
                'userinfo_endpoint': base + '/userinfo',
                'jwks_uri': base + '/jwks',
            })
        if self.path == '/jwks':
            return self._answer(_JWKS)
        if self.path == '/redirect-jwks':
            self.send_response(307)
            self.send_header('Location', base + '/jwks')
            self.end_headers()
            return
        if self.path == '/userinfo':
            return self._answer({'sub': 'subject-1', 'preferred_username': 'alice'})
        self.send_error(404)

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length') or 0))
        self.server.paths.append(self.path)
        if self.path == '/token':
            return self._answer({'access_token': 'at-1', 'id_token': 'h.p.s'})
        if self.path == '/redirect-token':
            self.send_response(307)
            self.send_header('Location', self.server.base + '/token')
            self.end_headers()
            return
        self.send_error(404)

    def log_message(self, *args):
        pass


class _ProviderServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


class _ConnectProxyHandler(socketserver.BaseRequestHandler):
    def handle(self):
        head = b''
        while b'\r\n\r\n' not in head:
            chunk = self.request.recv(4096)
            if not chunk:
                return
            head += chunk
        target = head.split(b'\r\n', 1)[0].split(b' ')[1].decode('ascii')
        self.server.targets.append(target)
        host, port = target.rsplit(':', 1)
        upstream = socket.create_connection((host, int(port)))
        self.request.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
        try:
            while True:
                readable, _, _ = select.select([self.request, upstream], [], [], 5)
                if not readable:
                    return
                for sock in readable:
                    chunk = sock.recv(65536)
                    if not chunk:
                        return
                    (upstream if sock is self.request else self.request).sendall(chunk)
        finally:
            upstream.close()


class _ConnectProxy(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in (
        'HTTPS_PROXY', 'https_proxy', 'ALL_PROXY', 'all_proxy', 'NO_PROXY', 'no_proxy',
        'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, 'OIDC_VERIFY_TLS', True)
    monkeypatch.setattr(config, 'OIDC_CA_CERT', '')
    monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'audiomuse-client')
    monkeypatch.setattr(config, 'OIDC_CLIENT_SECRET', 'client-secret')
    monkeypatch.setattr(config, 'OIDC_USERNAME_CLAIM', 'preferred_username')
    monkeypatch.setattr(config, 'OIDC_ADMIN_GROUP', '')
    monkeypatch.setattr(config, 'OIDC_ISSUER_URL', '')
    app_oidc._discovery_cache.clear()
    app_oidc._jwks_clients.clear()
    yield
    app_oidc._discovery_cache.clear()
    app_oidc._jwks_clients.clear()


@pytest.fixture
def serve(tmp_path):
    servers = []

    def start(cert, key, chain=()):
        cert_file = tmp_path / f'server{len(servers)}.pem'
        key_file = tmp_path / f'server{len(servers)}.key'
        cert_file.write_text(_pem(cert) + ''.join(_pem(c) for c in chain), encoding='ascii')
        key_file.write_bytes(key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(str(cert_file), str(key_file))
        server = _ProviderServer(('127.0.0.1', 0), _ProviderHandler)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        server.base = f'https://127.0.0.1:{server.server_address[1]}'
        server.paths = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def homelab(serve):
    cert, key = _self_signed('idp.homelab.test')
    return serve(cert, key), _pem(cert)


class TestSettings:
    @pytest.mark.parametrize('values,expected', [
        ({}, (True, '')),
        ({'OIDC_VERIFY_TLS': 'false'}, (False, '')),
        ({'OIDC_VERIFY_TLS': 'False', 'OIDC_CA_CERT': 'pem'}, (False, '')),
        ({'OIDC_VERIFY_TLS': 'true', 'OIDC_CA_CERT': '  pem \n'}, (True, 'pem')),
        ({'OIDC_VERIFY_TLS': ''}, (True, '')),
        ({'OIDC_VERIFY_TLS': None}, (True, '')),
        ({'OIDC_VERIFY_TLS': 'not-a-flag'}, (True, '')),
        ({'OIDC_VERIFY_TLS': False}, (False, '')),
    ])
    def test_the_check_stays_on_unless_it_is_clearly_turned_off(self, values, expected):
        assert app_oidc.tls_settings(values) == expected

    def test_missing_wizard_values_fall_back_to_the_saved_ones(self, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_CA_CERT', 'saved-pem')
        assert app_oidc.tls_settings({'OIDC_ISSUER_URL': 'x'}) == (True, 'saved-pem')
        assert app_oidc.tls_settings({'OIDC_CA_CERT': ''}) == (True, ''), (
            'a field the admin cleared must not fall back to the saved certificate'
        )
        monkeypatch.setattr(config, 'OIDC_VERIFY_TLS', False)
        assert app_oidc.tls_settings() == (False, '')

    def test_a_pasted_certificate_is_checked_before_use(self):
        cert, _ = _self_signed('idp.homelab.test')
        assert app_auth.provider_certificate_problem(_pem(cert)) is None
        assert app_auth.provider_certificate_problem('\r\n' + _pem(cert).replace('\n', '\r\n')) is None
        assert 'PEM' in app_auth.provider_certificate_problem('not a certificate')
        assert 'PEM' in app_auth.provider_certificate_problem(
            '-----BEGIN CERTIFICATE-----\nnot base64\n-----END CERTIFICATE-----\n'
        )
        assert 'PEM' in app_auth.provider_certificate_problem('caf' + chr(0xE9))
        key_pem = _KEY.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode('ascii')
        assert 'private key' in app_auth.provider_certificate_problem(_pem(cert) + key_pem), (
            'a pasted key must never be saved: the field is not a secret and is shown again'
        )


class TestProviderOnAnIp:
    def test_a_self_signed_provider_is_refused_by_default(self, homelab):
        server, _ = homelab
        with pytest.raises(requests.exceptions.SSLError):
            app_oidc.discover(server.base, tls=(True, ''))

    def test_the_pasted_certificate_is_trusted_on_an_ip_it_does_not_name(self, homelab):
        server, pem = homelab
        document = app_oidc.discover(server.base, tls=(True, pem))
        assert document['issuer'] == server.base

    def test_another_certificate_is_refused(self, homelab):
        server, _ = homelab
        other, _ = _self_signed('idp.homelab.test')
        with pytest.raises(requests.exceptions.SSLError):
            app_oidc.discover(server.base, tls=(True, _pem(other)))

    def test_a_private_ca_or_only_the_server_certificate_can_be_pasted(self, serve):
        ca_key = ec.generate_private_key(ec.SECP256R1())
        ca = _certificate('Homelab CA', ca_key, ca=True)
        leaf_key = ec.generate_private_key(ec.SECP256R1())
        leaf = _certificate('idp.homelab.test', leaf_key, signer=(ca, ca_key))
        server = serve(leaf, leaf_key)
        assert app_oidc.discover(server.base, tls=(True, _pem(ca)))['issuer'] == server.base
        if getattr(ssl, 'VERIFY_X509_PARTIAL_CHAIN', 0):
            assert app_oidc.discover(server.base, tls=(True, _pem(leaf)))['issuer'] == server.base

    def test_turning_the_check_off_accepts_any_certificate_and_warns(self, homelab, caplog):
        server, _ = homelab
        with caplog.at_level(logging.WARNING, logger='app_oidc'):
            document = app_oidc.discover(server.base, tls=(False, ''))
        assert document['issuer'] == server.base
        assert any('NOT checking the HTTPS certificate' in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize('url', [
        'http://169.254.169.254/latest/meta-data/',
        'http://0.0.0.0/',
    ])
    def test_link_local_and_unspecified_targets_are_refused_before_a_request(self, url):
        with pytest.raises(app_oidc.OidcError) as raised:
            app_oidc._provider_request('GET', url, (True, ''))
        assert 'cannot be used' in raised.value.user_message

    def test_a_hostname_resolving_to_link_local_is_refused_before_a_request(self, monkeypatch):
        monkeypatch.setattr(
            'ssrf_guard.socket.getaddrinfo',
            lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('169.254.169.254', 80))],
        )
        with pytest.raises(app_oidc.OidcError):
            app_oidc._provider_request('GET', 'http://metadata.test/latest', (True, ''))

    def test_a_ca_bundle_from_the_environment_never_widens_a_pasted_certificate(
        self, serve, tmp_path, monkeypatch
    ):
        env_ca_key = ec.generate_private_key(ec.SECP256R1())
        env_ca = _certificate('Environment CA', env_ca_key, ca=True)
        leaf_key = ec.generate_private_key(ec.SECP256R1())
        leaf = _certificate('somewhere.else.test', leaf_key, signer=(env_ca, env_ca_key))
        server = serve(leaf, leaf_key)
        assert app_oidc.discover(server.base, tls=(True, _pem(env_ca)))['issuer'] == server.base, (
            'precondition: a context holding the environment CA would accept this server'
        )
        bundle = tmp_path / 'bundle.pem'
        bundle.write_text(_pem(env_ca), encoding='ascii')
        monkeypatch.setenv('REQUESTS_CA_BUNDLE', str(bundle))
        monkeypatch.setenv('CURL_CA_BUNDLE', str(bundle))
        pinned, _ = _self_signed('idp.homelab.test')
        with pytest.raises(requests.exceptions.SSLError):
            app_oidc.discover(server.base, tls=(True, _pem(pinned)))


class TestEveryProviderCall:
    def test_redirects_do_not_forward_credentials_or_signing_key_requests(self, homelab, monkeypatch):
        server, pem = homelab
        monkeypatch.setattr(config, 'OIDC_CA_CERT', pem)
        document = app_oidc.discover(server.base)
        document = dict(document, token_endpoint=server.base + '/redirect-token',
                        jwks_uri=server.base + '/redirect-jwks')
        with pytest.raises(app_oidc.OidcError):
            app_oidc._exchange_code(document, 'code-1', 'https://am.test/cb', 'verifier')
        with pytest.raises(pyjwt.PyJWKClientError):
            app_oidc._jwks_client(document).fetch_data()
        assert server.paths == ['/.well-known/openid-configuration', '/redirect-token', '/redirect-jwks']

    def test_token_userinfo_and_jwks_use_the_saved_certificate(self, homelab, monkeypatch):
        server, pem = homelab
        monkeypatch.setattr(config, 'OIDC_CA_CERT', pem)
        document = app_oidc.discover(server.base)
        tokens = app_oidc._exchange_code(document, 'code-1', 'https://am.test/cb', 'verifier')
        claims = app_oidc._with_userinfo(document, tokens['access_token'], {'sub': 'subject-1'})
        jwks = app_oidc._jwks_client(document).fetch_data()
        assert tokens['id_token'] == 'h.p.s'
        assert claims['preferred_username'] == 'alice'
        assert jwks == _JWKS
        assert server.paths == ['/.well-known/openid-configuration', '/token', '/userinfo', '/jwks']

    def test_a_discovered_link_local_endpoint_is_refused_before_a_request(self, homelab, monkeypatch):
        server, pem = homelab
        monkeypatch.setattr(config, 'OIDC_CA_CERT', pem)
        document = dict(app_oidc.discover(server.base), token_endpoint='http://169.254.169.254/token')
        with pytest.raises(app_oidc.OidcError) as raised:
            app_oidc._exchange_code(document, 'code-1', 'https://am.test/cb', 'verifier')
        assert 'cannot be used' in raised.value.user_message

    def test_token_userinfo_and_jwks_are_refused_without_it(self, homelab):
        server, pem = homelab
        document = app_oidc.discover(server.base, tls=(True, pem))
        with pytest.raises(requests.exceptions.SSLError):
            app_oidc._exchange_code(document, 'code-1', 'https://am.test/cb', 'verifier')
        with pytest.raises(requests.exceptions.SSLError):
            app_oidc._with_userinfo(document, 'at-1', {'sub': 'subject-1'})
        with pytest.raises(pyjwt.PyJWKClientError):
            app_oidc._jwks_client(document).fetch_data()
        assert server.paths == ['/.well-known/openid-configuration']

    def test_an_unusable_saved_certificate_fails_with_the_curated_message(self, homelab, monkeypatch):
        server, _ = homelab
        monkeypatch.setattr(config, 'OIDC_CA_CERT', 'not a certificate')
        with pytest.raises(app_oidc.OidcError) as raised:
            app_oidc.discover(server.base)
        assert raised.value.user_message == app_auth.PROVIDER_CERTIFICATE_HINT
        assert server.paths == []

    def test_a_proxy_from_the_environment_keeps_the_pinned_certificate(self, homelab, monkeypatch):
        server, pem = homelab
        proxy = _ConnectProxy(('127.0.0.1', 0), _ConnectProxyHandler)
        proxy.targets = []
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv('HTTPS_PROXY', f'http://127.0.0.1:{proxy.server_address[1]}')
            monkeypatch.setenv('https_proxy', f'http://127.0.0.1:{proxy.server_address[1]}')
            assert app_oidc.discover(server.base, tls=(True, pem))['issuer'] == server.base
            other, _ = _self_signed('idp.homelab.test')
            with pytest.raises(requests.exceptions.SSLError):
                app_oidc.discover(server.base, tls=(True, _pem(other)))
        finally:
            proxy.shutdown()
            proxy.server_close()
        assert len(proxy.targets) == 2 and set(proxy.targets) == {server.base[len('https://'):]}


class TestWizardTest:
    def _probe(self, values):
        with Flask(__name__).test_request_context(
            app_oidc.SETUP_TEST_PATH, method='POST', json={'config': values}
        ):
            response = app_oidc.setup_oidc_test_api()
        if isinstance(response, tuple):
            return response[1], response[0].get_json()
        return response.status_code, response.get_json()

    def test_the_unsaved_certificate_is_used(self, homelab):
        server, pem = homelab
        status, body = self._probe({'OIDC_ISSUER_URL': server.base, 'OIDC_CA_CERT': pem, 'OIDC_VERIFY_TLS': 'true'})
        assert (status, body) == (200, {'status': 'ok', 'issuer': server.base})
        assert app_oidc._discovery_cache == {}, 'unsaved TLS settings must never feed the login cache'

    def test_an_untrusted_certificate_gets_its_own_message(self, homelab):
        server, _ = homelab
        status, body = self._probe({'OIDC_ISSUER_URL': server.base, 'OIDC_CA_CERT': '', 'OIDC_VERIFY_TLS': 'true'})
        assert status == 400
        assert 'not trusted' in body['error'] and 'paste it' in body['error']

    def test_a_link_local_issuer_is_refused_before_a_request(self):
        status, body = self._probe({
            'OIDC_ISSUER_URL': 'http://169.254.169.254/latest/meta-data/',
            'OIDC_VERIFY_TLS': 'true',
        })
        assert status == 400
        assert 'cannot be used' in body['error']

    def test_the_unsaved_switch_is_used(self, homelab):
        server, _ = homelab
        status, _ = self._probe({'OIDC_ISSUER_URL': server.base, 'OIDC_VERIFY_TLS': 'false'})
        assert status == 200

    @pytest.mark.parametrize('certificate,fragment', [
        ('not a certificate', 'PEM'),
        ('-----BEGIN PRIVATE KEY-----\nMIIB\n-----END PRIVATE KEY-----\n', 'private key'),
    ])
    def test_a_bad_certificate_is_refused_without_a_request(self, homelab, certificate, fragment):
        server, _ = homelab
        status, body = self._probe({'OIDC_ISSUER_URL': server.base, 'OIDC_CA_CERT': certificate})
        assert status == 400 and fragment in body['error']
        assert server.paths == []

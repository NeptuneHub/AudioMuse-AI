# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""HTTPS trust of the lyrics API calls when the system certificates are missing.

A native build looks for the system certificates at a path of the build machine
(issue #1093). These tests point OpenSSL at a missing path and talk to a real
local HTTPS server whose certificate is known only to the certifi bundle.

Main Features:
* The wizard Verify route and the analysis fetch both reach the HTTPS server
* The system certificates stay trusted and verification is never switched off
* A failed analysis fetch is a warning without the API key; a 404 stays quiet
"""

import http.server
import json
import logging
import ssl
import threading

import certifi
import pytest

import app_setup
import config
import ssrf_guard
import tls_listener
from lyrics import lyrics_transcriber

LYRICS = 'la la la la la la la la la la'
API_KEY = 'not-a-real-key'


class _LyricsHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({'plainLyrics': LYRICS}).encode()
        self.send_response(404 if self.path.startswith('/missing') else 200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope='module')
def server_certificate(tmp_path_factory):
    return tls_listener.ensure_certificate(str(tmp_path_factory.mktemp('tls')))


@pytest.fixture
def https_server(server_certificate):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(*server_certificate)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _LyricsHandler)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'https://127.0.0.1:{server.server_address[1]}'
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.fixture
def no_system_certificates(monkeypatch, tmp_path):
    monkeypatch.setenv('SSL_CERT_FILE', str(tmp_path / 'missing.pem'))
    monkeypatch.setenv('SSL_CERT_DIR', str(tmp_path / 'missing'))


@pytest.fixture
def bundle_trusts_server(monkeypatch, server_certificate):
    monkeypatch.setattr(certifi, 'where', lambda: server_certificate[0])


def _fetch(monkeypatch, url):
    monkeypatch.setattr(config, 'LYRICS_API_1_URL_TEMPLATE', url)
    monkeypatch.setattr(config, 'LYRICS_API_1_ARTIST_PARAM', 'artist_name')
    monkeypatch.setattr(config, 'LYRICS_API_1_TITLE_PARAM', 'track_name')
    monkeypatch.setattr(config, 'LYRICS_API_1_LYRICS_FIELD', 'plainLyrics')
    monkeypatch.setattr(config, 'LYRICS_API_1_APIKEY_PARAM', 'apikey')
    monkeypatch.setattr(config, 'LYRICS_API_1_APIKEY_VALUE', API_KEY)
    return lyrics_transcriber._fetch_from_configured_api(1, 'artist', 'title', 10)


def _verify(url):
    with app_setup.app.test_request_context(
        '/api/setup/lyrics-api/analyze',
        method='POST',
        json={'example_url': f'{url}/api/get?artist_name=artist&track_name=title'},
    ):
        return app_setup.app.make_response(app_setup.setup_lyrics_api_analyze()).get_json()


def test_the_bundle_is_trusted_when_the_system_certificates_are_missing(no_system_certificates):
    expected = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    expected.load_verify_locations(cafile=certifi.where())
    trusted = ssrf_guard.outbound_tls_context().get_ca_certs(binary_form=True)
    assert set(expected.get_ca_certs(binary_form=True)) <= set(trusted)
    assert trusted


def test_the_system_certificates_stay_trusted(monkeypatch, server_certificate, https_server):
    monkeypatch.setenv('SSL_CERT_FILE', server_certificate[0])
    assert _fetch(monkeypatch, f'{https_server}/api/get') == LYRICS


def test_verification_is_never_switched_off():
    context = ssrf_guard.outbound_tls_context()
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_the_wizard_verify_works_without_system_certificates(
    no_system_certificates, bundle_trusts_server, https_server
):
    body = _verify(https_server)
    assert body['error'] is None
    assert body['json_obj'] == {'plainLyrics': LYRICS}


def test_the_analysis_fetch_works_without_system_certificates(
    monkeypatch, no_system_certificates, bundle_trusts_server, https_server
):
    assert _fetch(monkeypatch, f'{https_server}/api/get') == LYRICS


def test_an_untrusted_certificate_is_refused_with_a_warning(
    monkeypatch, caplog, no_system_certificates, https_server
):
    with caplog.at_level(logging.DEBUG, logger=lyrics_transcriber.logger.name):
        assert _fetch(monkeypatch, f'{https_server}/api/get') is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any('CERTIFICATE_VERIFY_FAILED' in message for message in warnings)
    assert API_KEY not in caplog.text


def test_a_url_the_client_rejects_is_a_warning_without_the_api_key(monkeypatch, caplog):
    with caplog.at_level(logging.DEBUG, logger=lyrics_transcriber.logger.name):
        assert _fetch(monkeypatch, 'https://127.0.0.1:9/a path') is None
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert API_KEY not in caplog.text


def test_a_song_the_api_does_not_have_is_not_a_warning(
    monkeypatch, caplog, no_system_certificates, bundle_trusts_server, https_server
):
    with caplog.at_level(logging.DEBUG, logger=lyrics_transcriber.logger.name):
        assert _fetch(monkeypatch, f'{https_server}/missing') is None
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]

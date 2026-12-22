# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Setup Wizard support for OIDC single sign-on.

Drives the /api/setup save path and the /api/setup/oidc/test probe with the
database, restart and provider calls mocked, and checks that the wizard page,
config.py and PARAMETERS.md agree on the SSO parameters.

Main Features:
* Every OIDC parameter is a basic auth field with a config.py default, an
  input on the wizard page and a PARAMETERS.md row; the secret is masked.
* Saving refuses an enabled SSO without issuer or client id, or with a
  malformed URL, ignores SSO while authentication is off, and keeps a stored
  client secret when the field comes back blank.
* A different issuer or client id never inherits the stored client secret, and
  GET /api/setup never carries a secret value, not even in a field default.
* GET /api/setup answers the automatic callback URL; the provider test answers
  the issuer, or a configuration error that is never a media-server code.
"""

import datetime
import os
import re
from unittest.mock import MagicMock

import pytest
import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

import app_auth
import app_helper
import app_oidc
import app_setup
import config
from error.error_dictionary import ERR_CONFIG_INVALID
from tasks.mediaserver import registry

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
REDIRECT_URI = 'https://music.example.test/auth/oidc/callback'


def _read(*parts):
    with open(os.path.join(REPO, *parts), encoding='utf-8') as handle:
        return handle.read()


def _status_and_body(result):
    if isinstance(result, tuple):
        return result[1], result[0].get_json()
    return result.status_code, result.get_json()


@pytest.fixture
def saved(monkeypatch):
    allowed = {'MEDIASERVER_TYPE', 'AUTH_ENABLED'} | set(app_setup.OIDC_FIELDS)
    monkeypatch.setattr(app_setup, '_get_allowed_setup_keys', lambda: allowed)
    monkeypatch.setattr(app_setup, '_has_admin_user', lambda: True)
    monkeypatch.setattr(config, 'AUTH_ENABLED', True)
    monkeypatch.setattr(config, 'OIDC_ENABLED', False)
    monkeypatch.setattr(config, 'OIDC_ISSUER_URL', '')
    monkeypatch.setattr(config, 'OIDC_CLIENT_ID', '')
    monkeypatch.setattr(config, 'OIDC_CLIENT_SECRET', 'stored-secret')
    monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', '')
    monkeypatch.setattr(config, 'OIDC_VERIFY_TLS', True)
    monkeypatch.setattr(config, 'OIDC_CA_CERT', '')
    monkeypatch.setattr(config, 'OIDC_USER_GROUP', 'audiomuseai-users')
    monkeypatch.setattr(config, 'OIDC_ADMIN_GROUP', 'audiomuseai-admin')
    monkeypatch.setattr(config, 'OIDC_GROUPS_CLAIM', 'groups')
    monkeypatch.setattr(config, 'MEDIASERVER_TYPE', 'jellyfin')
    monkeypatch.setattr(config, 'MEDIASERVER_OBSOLETE_FIELDS_BY_TYPE', {'jellyfin': []})
    monkeypatch.setattr(config, 'MEDIASERVER_FIELDS_BY_TYPE', {'jellyfin': []})
    monkeypatch.setattr(config, 'MEDIASERVER_CONFIG_KEYS', set())
    monkeypatch.setattr(config, 'MUSIC_LIBRARIES', '')
    monkeypatch.setattr(config, 'refresh_config', MagicMock())
    monkeypatch.setattr(app_setup.setup_manager, '_is_valid_server_config', lambda _cfg: True)
    monkeypatch.setattr(app_setup.setup_manager, 'delete_config_values', MagicMock())
    save = MagicMock()
    monkeypatch.setattr(app_setup.setup_manager, 'save_config_values', save)
    monkeypatch.setattr(app_auth, 'count_admin_users', lambda: 1)
    monkeypatch.setattr(app_auth, 'count_local_admin_users', lambda: 1)
    monkeypatch.setattr(registry, 'save_default_server_settings', MagicMock())
    monkeypatch.setattr(app_setup.restart_manager, 'publish_restart_request', MagicMock(return_value=True))
    monkeypatch.setattr(app_setup.restart_manager, 'schedule_flask_restart', MagicMock(return_value=True))
    monkeypatch.setattr(app_helper, 'stop_plugin_tasks_before_restart', MagicMock())

    def post(values, **options):
        with app_setup.app.test_request_context('/api/setup', method='POST', json={'config': values, **options}):
            return _status_and_body(app_setup.setup_api())

    return post, save


class TestCatalog:
    def test_oidc_dependencies_match_across_cpu_variants(self):
        common = set(_read('requirements', 'common.txt').splitlines())
        noavx2 = set(_read('requirements', 'common-noavx2.txt').splitlines())
        for package in ('PyJWT', 'cryptography'):
            prefix = package + '=='
            expected = {line for line in common if line.startswith(prefix)}
            assert len(expected) == 1
            assert {line for line in noavx2 if line.startswith(prefix)} == expected

    def test_every_oidc_field_is_a_basic_auth_field_with_a_default(self):
        for name in app_setup.OIDC_FIELDS:
            assert name in app_setup.BASIC_FIELDS, name
            assert hasattr(config, name), name
        assert 'OIDC_CLIENT_SECRET' in app_setup.SECRET_FIELDS
        assert config.OIDC_ENABLED is False or 'OIDC_ENABLED' in os.environ

    def test_every_oidc_field_has_a_wizard_input_and_a_parameters_row(self):
        page = _read('templates', 'setup.html')
        parameters = _read('docs', 'PARAMETERS.md')
        for name in app_setup.OIDC_FIELDS:
            assert re.search(r'id="%s" name="%s"' % (name, name), page), name + ' has no wizard input'
            assert '| `%s`' % name in parameters, name + ' has no PARAMETERS.md row'

    def test_default_access_group_names_are_prefilled(self):
        page = _read('templates', 'setup.html')
        for name, default in [('OIDC_USER_GROUP', 'audiomuseai-users'), ('OIDC_ADMIN_GROUP', 'audiomuseai-admin')]:
            assert config._OIDC_PROVIDER_DEFAULTS[name] == default
            assert re.search(r'id="%s"[^>]+placeholder="%s"' % (name, default), page)

    def test_redirect_url_is_editable_and_tooltips_keep_tooltip_styling(self):
        page = _read('templates', 'setup.html')
        script = _read('static', 'setup.js')
        assert re.search(
            r'<input id="OIDC_REDIRECT_URI" name="OIDC_REDIRECT_URI" type="text"', page
        )
        assert 'id="oidc-callback-url"' not in page
        assert '#setup-form button:not(.info-tooltip)' in page
        assert "copyOidcUrl('OIDC_REDIRECT_URI'" in script
        assert 'oidc-callback-url' not in script


class TestSave:
    def test_security_setting_change_revokes_existing_sessions(self, saved, monkeypatch):
        post, save = saved
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp.example.test/')
        monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'client')
        status, _ = post({'OIDC_GROUPS_CLAIM': 'new_groups', 'OIDC_REDIRECT_URI': REDIRECT_URI})
        assert status == 200
        assert save.call_args.kwargs == {'invalidate_oidc_sessions': True}

    @pytest.mark.parametrize('value', ['typo', '', None, 0, []])
    def test_invalid_tls_flag_cannot_disable_verification(self, saved, value):
        post, save = saved
        status, body = post({'OIDC_VERIFY_TLS': value})
        assert status == 400
        assert 'OIDC_VERIFY_TLS' in body['error']
        save.assert_not_called()

    @pytest.mark.parametrize('values,fragment', [
        ({'OIDC_ENABLED': 'true', 'OIDC_CLIENT_ID': 'c'}, 'OIDC_ISSUER_URL'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/'}, 'OIDC_CLIENT_ID'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'idp.example', 'OIDC_CLIENT_ID': 'c'}, 'issuer URL'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://[incomplete', 'OIDC_CLIENT_ID': 'c'}, 'issuer URL'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp:port/', 'OIDC_CLIENT_ID': 'c'}, 'issuer URL'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/?query=1', 'OIDC_CLIENT_ID': 'c'}, 'issuer URL'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/', 'OIDC_CLIENT_ID': 'c'}, 'redirect URL'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/', 'OIDC_CLIENT_ID': 'c',
          'OIDC_REDIRECT_URI': 'ftp://x/cb'}, 'redirect URL'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/', 'OIDC_CLIENT_ID': 'c',
          'OIDC_REDIRECT_URI': REDIRECT_URI,
          'OIDC_CA_CERT': 'not a certificate'}, 'OIDC_CA_CERT'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/', 'OIDC_CLIENT_ID': 'c',
          'OIDC_USER_GROUP': ''}, 'OIDC_USER_GROUP'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/', 'OIDC_CLIENT_ID': 'c',
          'OIDC_ADMIN_GROUP': ''}, 'OIDC_ADMIN_GROUP'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/', 'OIDC_CLIENT_ID': 'c',
          'OIDC_USER_GROUP': 'music', 'OIDC_ADMIN_GROUP': 'music'}, 'different names'),
        ({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://idp/', 'OIDC_CLIENT_ID': 'c',
          'OIDC_REDIRECT_URI': REDIRECT_URI,
          'OIDC_VERIFY_TLS': 'false',
          'OIDC_CA_CERT': '-----BEGIN PRIVATE KEY-----\nMIIB\n-----END PRIVATE KEY-----\n'}, 'private key'),
    ])
    def test_an_incomplete_sso_setup_is_refused_before_anything_is_saved(self, saved, values, fragment):
        post, save = saved
        status, body = post(values)
        assert status == 400
        assert fragment in body['error']
        save.assert_not_called()

    def test_sso_is_not_validated_while_authentication_is_off(self, saved):
        post, save = saved
        status, _ = post({'AUTH_ENABLED': 'false', 'OIDC_ENABLED': 'true'})
        assert status == 200
        assert save.call_args[0][0]['OIDC_ENABLED'] is False
        assert save.call_args.kwargs['clear_oidc_config'] is True

    def test_a_complete_sso_setup_saves_and_keeps_a_blank_secret(self, saved, monkeypatch):
        post, save = saved
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp.example.test/application/o/audiomuse/')
        monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'client')
        status, body = post({
            'OIDC_ENABLED': 'true',
            'OIDC_ISSUER_URL': 'https://idp.example.test/application/o/audiomuse/',
            'OIDC_CLIENT_ID': 'client',
            'OIDC_CLIENT_SECRET': '',
            'OIDC_USER_GROUP': 'music-listeners',
            'OIDC_ADMIN_GROUP': 'music-admins',
            'OIDC_REDIRECT_URI': REDIRECT_URI,
        })
        assert status == 200, body
        stored = save.call_args[0][0]
        assert stored['OIDC_ENABLED'] is True
        assert stored['OIDC_USER_GROUP'] == 'music-listeners'
        assert stored['OIDC_ADMIN_GROUP'] == 'music-admins'
        assert stored['OIDC_REDIRECT_URI'] == REDIRECT_URI
        assert 'OIDC_CLIENT_SECRET' not in stored, 'a blank secret must keep the stored one'

    def test_disabling_sso_discards_provider_settings_even_if_submitted(self, saved, monkeypatch):
        post, save = saved
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        status, _ = post({'OIDC_ENABLED': 'false', 'OIDC_CLIENT_SECRET': '********',
                          'OIDC_ISSUER_URL': 'https://old-idp.example.test/'})
        assert status == 200
        assert save.call_args[0][0] == {'OIDC_ENABLED': False}
        assert save.call_args.kwargs == {'clear_oidc_config': True}

    def test_disabling_sso_requires_a_local_admin_when_authentication_remains_enabled(self, saved, monkeypatch):
        post, save = saved
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(app_auth, 'count_local_admin_users', lambda: 0)
        status, body = post({'OIDC_ENABLED': 'false'})
        assert status == 400
        assert 'local administrator' in body['error']
        save.assert_not_called()

    def test_reenabling_sso_writes_clean_defaults_and_does_not_inherit_the_old_secret(self, saved):
        post, save = saved
        status, _ = post({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': 'https://new-idp.example.test/',
                          'OIDC_CLIENT_ID': 'new-client', 'OIDC_REDIRECT_URI': REDIRECT_URI})
        assert status == 200
        stored = save.call_args[0][0]
        assert stored['OIDC_CLIENT_SECRET'] == ''
        assert stored['OIDC_CA_CERT'] == ''
        assert stored['OIDC_USER_GROUP'] == 'audiomuseai-users'
        assert stored['OIDC_ADMIN_GROUP'] == 'audiomuseai-admin'
        assert stored['OIDC_REDIRECT_URI'] == REDIRECT_URI
        assert set(config._OIDC_PROVIDER_DEFAULTS).issubset(stored)

    def test_a_provider_certificate_and_the_check_switch_are_saved(self, saved):
        post, save = saved
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'idp.homelab.test')])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
            .sign(key, hashes.SHA256())
        )
        pem = cert.public_bytes(serialization.Encoding.PEM).decode('ascii')
        status, body = post({
            'OIDC_ENABLED': 'true',
            'OIDC_ISSUER_URL': 'https://192.168.1.20:9443/application/o/audiomuse/',
            'OIDC_CLIENT_ID': 'client',
            'OIDC_REDIRECT_URI': REDIRECT_URI,
            'OIDC_CA_CERT': pem,
            'OIDC_VERIFY_TLS': 'false',
        })
        assert status == 200, body
        stored = save.call_args[0][0]
        assert stored['OIDC_CA_CERT'] == pem
        assert stored['OIDC_VERIFY_TLS'] is False

    @pytest.mark.parametrize('field,new_value', [
        ('OIDC_ISSUER_URL', 'https://other-idp.example.test/'),
        ('OIDC_CLIENT_ID', 'other-client'),
        ('OIDC_CLIENT_ID', 'client/'),
    ])
    def test_another_provider_or_client_never_inherits_the_stored_secret(self, saved, monkeypatch, field, new_value):
        post, save = saved
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp.example.test/application/o/audiomuse/')
        monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'client')
        values = {
            'OIDC_ENABLED': 'true',
            'OIDC_ISSUER_URL': 'https://idp.example.test/application/o/audiomuse',
            'OIDC_CLIENT_ID': 'client',
            'OIDC_CLIENT_SECRET': '',
            'OIDC_REDIRECT_URI': REDIRECT_URI,
        }
        status, body = post(values)
        assert status == 200, body
        assert 'OIDC_CLIENT_SECRET' not in save.call_args[0][0], 'the same client keeps its secret'
        status, body = post(dict(values, **{field: new_value}))
        assert status == 200, body
        assert save.call_args[0][0]['OIDC_CLIENT_SECRET'] == '', (
            'the old provider secret must never be sent to a different provider or client'
        )
        status, body = post(dict(values, **{field: new_value, 'OIDC_CLIENT_SECRET': 'new-secret'}))
        assert save.call_args[0][0]['OIDC_CLIENT_SECRET'] == 'new-secret'

    def test_explicitly_clearing_a_saved_secret_supports_public_clients(self, saved, monkeypatch):
        post, save = saved
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp.example.test/')
        monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'client')
        status, _ = post({'OIDC_ENABLED': 'true', 'OIDC_CLIENT_SECRET': '',
                          'OIDC_REDIRECT_URI': REDIRECT_URI}, clear_oidc_client_secret=True)
        assert status == 200
        assert save.call_args[0][0]['OIDC_CLIENT_SECRET'] == ''

    def test_pasted_client_id_and_claim_names_are_trimmed(self, saved):
        post, save = saved
        status, _ = post({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL': ' https://idp.example.test/ ',
                          'OIDC_CLIENT_ID': ' client ', 'OIDC_USERNAME_CLAIM': ' preferred_username ',
                          'OIDC_REDIRECT_URI': REDIRECT_URI})
        assert status == 200
        assert save.call_args[0][0]['OIDC_CLIENT_ID'] == 'client'
        assert save.call_args[0][0]['OIDC_USERNAME_CLAIM'] == 'preferred_username'

    def test_pasted_discovery_url_for_the_same_issuer_keeps_the_secret(self, saved, monkeypatch):
        post, save = saved
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp.example.test/application/o/audiomuse/')
        monkeypatch.setattr(config, 'OIDC_CLIENT_ID', 'client')
        status, _ = post({'OIDC_ENABLED': 'true', 'OIDC_ISSUER_URL':
                          'https://idp.example.test/application/o/audiomuse/.well-known/openid-configuration',
                          'OIDC_REDIRECT_URI': REDIRECT_URI})
        assert status == 200
        assert save.call_args[0][0]['OIDC_ISSUER_URL'] == 'https://idp.example.test/application/o/audiomuse'
        assert 'OIDC_CLIENT_SECRET' not in save.call_args[0][0]

    def test_redirect_url_with_explicit_default_port_is_saved_verbatim(self, saved):
        post, save = saved
        exact = 'https://music.example.test:443/auth/oidc/callback'
        status, body = post({
            'OIDC_ENABLED': 'true',
            'OIDC_ISSUER_URL': 'https://idp.example.test/',
            'OIDC_CLIENT_ID': 'client',
            'OIDC_REDIRECT_URI': exact,
        })
        assert status == 200, body
        assert save.call_args[0][0]['OIDC_REDIRECT_URI'] == exact


class TestCallbackUrlAndProviderTest:
    def test_get_answers_the_automatic_callback_url(self, monkeypatch):
        monkeypatch.setattr(config, 'MEDIASERVER_TYPE', 'jellyfin')
        monkeypatch.setattr(config, 'MEDIASERVER_FIELDS_BY_TYPE', {'jellyfin': []})
        monkeypatch.setattr(config, 'MUSIC_LIBRARIES', '')
        monkeypatch.setattr(app_setup.setup_manager, 'get_all_fields', lambda cfg: [])
        monkeypatch.setattr(app_setup.setup_manager, 'get_raw_overrides', lambda ensure_table=True: {})
        monkeypatch.setattr(app_setup, 'check_setup_needed', lambda: False)
        monkeypatch.setattr(app_setup, '_has_admin_user', lambda: True)
        monkeypatch.setattr(app_setup, 'model_coverage_levels', lambda: {})
        monkeypatch.setattr(app_setup, '_build_ai_prompt_payload', lambda: {})
        monkeypatch.setattr(config, 'OIDC_REDIRECT_URI', 'https://override.example.test/cb')
        with app_setup.app.test_request_context(
            '/api/setup', base_url='http://music.example.test/am',
            headers={'X-Forwarded-Proto': 'https'},
        ):
            body = app_setup.setup_api().get_json()
        assert body['oidc_callback_url'] == 'https://music.example.test/am/auth/oidc/callback'
        assert body['oidc_backchannel_logout_url'] == 'https://music.example.test/am/auth/oidc/backchannel-logout'

    def test_get_never_carries_a_secret_value(self, monkeypatch):
        monkeypatch.setattr(config, 'MEDIASERVER_TYPE', 'jellyfin')
        monkeypatch.setattr(config, 'MEDIASERVER_FIELDS_BY_TYPE', {'jellyfin': []})
        monkeypatch.setattr(config, 'MUSIC_LIBRARIES', '')
        monkeypatch.setattr(config, 'OIDC_ENABLED', True)
        monkeypatch.setattr(config, 'OIDC_CLIENT_SECRET', 'dummy-live-secret')
        monkeypatch.setattr(
            app_setup.setup_manager, 'get_raw_overrides',
            lambda ensure_table=True: {'OIDC_CLIENT_SECRET': 'dummy-stored-secret'},
        )
        monkeypatch.setattr(app_setup, 'check_setup_needed', lambda: False)
        monkeypatch.setattr(app_setup, '_has_admin_user', lambda: True)
        monkeypatch.setattr(app_setup, 'model_coverage_levels', lambda: {})
        monkeypatch.setattr(app_setup, '_build_ai_prompt_payload', lambda: {})
        with app_setup.app.test_request_context('/api/setup'):
            response = app_setup.setup_api()
        text = response.get_data(as_text=True)
        secret = next(f for f in response.get_json()['basic_fields'] if f['name'] == 'OIDC_CLIENT_SECRET')
        assert secret['has_value'] is True
        assert secret['value'] == ''
        assert secret['default'] == ''
        assert 'dummy-live-secret' not in text
        assert 'dummy-stored-secret' not in text

    def _probe(self, values):
        with app_setup.app.test_request_context(app_oidc.SETUP_TEST_PATH, method='POST', json={'config': values}):
            return _status_and_body(app_oidc.setup_oidc_test_api())

    def test_the_provider_test_stays_inside_the_admin_only_wizard_api(self):
        assert app_oidc.SETUP_TEST_PATH == '/api/setup/oidc/test'
        assert app_auth.is_admin_path(app_oidc.SETUP_TEST_PATH)
        assert app_auth.is_setup_allowed_path(app_oidc.SETUP_TEST_PATH)

    def test_a_found_provider_answers_its_issuer(self, monkeypatch):
        calls = []

        def discover(issuer, tls=None):
            calls.append((issuer, tls))
            return {'issuer': issuer}

        monkeypatch.setattr(config, 'OIDC_VERIFY_TLS', True)
        monkeypatch.setattr(config, 'OIDC_CA_CERT', '')
        monkeypatch.setattr(app_oidc, 'discover', discover)
        status, body = self._probe({'OIDC_ISSUER_URL': 'https://idp.example.test/'})
        assert status == 200
        assert body == {'status': 'ok', 'issuer': 'https://idp.example.test/'}
        assert calls == [('https://idp.example.test/', (True, ''))], (
            'the test must pass its own TLS settings, which also keeps it out of the discovery cache'
        )

    def test_a_bad_discovery_document_answers_only_the_curated_message(self, monkeypatch):
        def discover(issuer, tls=None):
            raise app_oidc.OidcError('raw provider reply secret-ish', 'Set the issuer URL exactly.')

        monkeypatch.setattr(app_oidc, 'discover', discover)
        status, body = self._probe({'OIDC_ISSUER_URL': 'https://idp.example.test/'})
        assert status == 400
        assert body['error_code'] == ERR_CONFIG_INVALID
        assert body['error'] == 'Set the issuer URL exactly.'
        assert 'raw provider reply' not in str(body)

    def test_the_real_issuer_mismatch_names_the_provider_issuer(self, monkeypatch):
        reply = MagicMock(status_code=200)
        reply.json.return_value = {
            'issuer': 'https://other.example.test/',
            'authorization_endpoint': 'https://other.example.test/a',
            'token_endpoint': 'https://other.example.test/t',
        }
        monkeypatch.setattr(app_oidc, '_provider_request', lambda *a, **k: reply)
        status, body = self._probe({'OIDC_ISSUER_URL': 'https://idp.example.test/'})
        assert status == 400
        assert "'https://other.example.test/'" in body['error']

    def test_an_unreachable_provider_is_not_reported_as_a_media_server(self, monkeypatch):
        def discover(issuer, tls=None):
            raise requests.ConnectionError('refused by 10.0.0.9 token=abc')

        monkeypatch.setattr(app_oidc, 'discover', discover)
        status, body = self._probe({'OIDC_ISSUER_URL': 'https://idp.example.test/'})
        assert status == 400
        assert body['error_code'] == ERR_CONFIG_INVALID
        assert 'Could not reach the provider' in body['error']
        assert 'token=abc' not in str(body)

    def test_an_unreachable_provider_is_logged_quoted(self, monkeypatch, caplog):
        def discover(issuer, tls=None):
            raise requests.ConnectionError('refused')

        monkeypatch.setattr(app_oidc, 'discover', discover)
        with caplog.at_level('ERROR', logger='app_oidc'):
            self._probe({'OIDC_ISSUER_URL': 'https://idp.example.test/'})
        assert any("could not reach 'https://idp.example.test/'" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        'issuer',
        [
            '', 'not-a-url', 'https://[incomplete', 'https://idp:port/',
            'https://idp.example.test/x\n[INFO]-forged', 'https://idp.example.test/' + chr(0x202E) + 'x',
        ],
    )
    def test_a_missing_or_malformed_issuer_is_refused_without_a_request(self, monkeypatch, issuer):
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', '')
        monkeypatch.setattr(app_oidc, 'discover', lambda *a, **k: pytest.fail('no request expected'))
        status, _ = self._probe({'OIDC_ISSUER_URL': issuer})
        assert status == 400

    def test_an_explicitly_empty_issuer_does_not_test_the_saved_provider(self, monkeypatch):
        monkeypatch.setattr(config, 'OIDC_ISSUER_URL', 'https://idp.example.test/')
        monkeypatch.setattr(app_oidc, 'discover', lambda *a, **k: pytest.fail('no request expected'))
        status, _ = self._probe({'OIDC_ISSUER_URL': ''})
        assert status == 400

# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for chat-endpoint URL handling and log redaction.

Confirms user-supplied and default AI server URLs reach the planner without
being blocked and that API keys are masked in debug logging.

Main Features:
* LAN and omitted-field default URLs both reach the planner.
* API keys are masked in the debug log output.
* The stored OpenAI key goes only to the configured URL, or for an admin.
* Only an admin may choose the AI provider, model or server URL; others get 403.
* Non-admins see the configured AI server URLs masked as *****.
"""

import sys
import types
import logging
from unittest.mock import patch

import pytest
from flask import Flask, g


def _ensure_flasgger():
    try:
        import flasgger  # noqa: F401

        return
    except ImportError:
        pass
    fake = types.ModuleType('flasgger')

    def swag_from(*a, **k):
        def deco(f):
            return f

        return deco

    fake.swag_from = swag_from
    fake.Swagger = lambda *a, **k: None
    sys.modules['flasgger'] = fake


@pytest.fixture
def app_chat_mod():
    _ensure_flasgger()
    import app_chat

    return app_chat


def _client_as(app_chat_mod, role):
    app = Flask(__name__)
    app.register_blueprint(app_chat_mod.chat_bp)
    app.config['TESTING'] = True

    @app.before_request
    def _set_role():
        g.auth_role = role

    return app.test_client()


@pytest.fixture
def client(app_chat_mod):
    return _client_as(app_chat_mod, 'admin')


def _install_fakes(planner_calls):
    fake_tools = types.ModuleType('tasks.ai.tools')
    fake_tools.get_mcp_tools = lambda: [{'name': 'search_database'}]

    def _planner(*a, **k):
        planner_calls.append((a, k))
        if False:
            yield
        return {'error': 'stub'}

    fake_planner = types.ModuleType('tasks.ai.planner')
    fake_planner.plan_and_execute_once = _planner
    fake_planner.requested_playlist_shape = lambda text: {}

    fake_mcp = types.ModuleType('tasks.mcp_helper')
    fake_mcp.get_library_context = lambda: {'total_songs': 0}

    stubs = {
        'tasks.ai.tools': fake_tools,
        'tasks.ai.planner': fake_planner,
        'tasks.mcp_helper': fake_mcp,
    }
    for parent in ('tasks', 'tasks.ai'):
        if parent not in sys.modules:
            stubs[parent] = types.ModuleType(parent)
    return stubs


class TestChatEndpointUrlAcceptance:
    def test_lan_url_reaches_planner(self, client):
        planner_calls = []
        stubs = _install_fakes(planner_calls)
        with patch.dict(sys.modules, stubs):
            resp = client.post(
                '/api/chatPlaylist',
                json={
                    'userInput': 'songs',
                    'ai_provider': 'OLLAMA',
                    'ollama_server_url': 'http://192.168.1.10:11434',
                },
            )
        assert resp.status_code != 400
        assert planner_calls

    def test_default_url_when_field_omitted_not_blocked(self, client):
        planner_calls = []
        stubs = _install_fakes(planner_calls)
        with patch.dict(sys.modules, stubs):
            resp = client.post(
                '/api/chatPlaylist', json={'userInput': 'songs', 'ai_provider': 'OLLAMA'}
            )
        assert resp.status_code != 400
        assert planner_calls


class TestChatLogMasking:
    def test_api_keys_masked_in_debug_log(self, client, caplog):
        planner_calls = []
        stubs = _install_fakes(planner_calls)
        with patch.dict(sys.modules, stubs), caplog.at_level(logging.DEBUG, logger='app_chat'):
            client.post(
                '/api/chatPlaylist',
                json={
                    'userInput': 'songs',
                    'ai_provider': 'NONE',
                    'gemini_api_key': 'gm-SECRET-123',
                    'openai_api_key': 'oa-SECRET-456',
                    'mistral_api_key': 'ms-SECRET-789',
                },
            )
        debug_text = "\n".join(r.getMessage() for r in caplog.records)
        assert 'API-KEY' in debug_text
        assert 'gm-SECRET-123' not in debug_text
        assert 'oa-SECRET-456' not in debug_text
        assert 'ms-SECRET-789' not in debug_text


class TestOpenAiKeyBoundToConfiguredUrl:
    SECRET = 'sk-server-secret'
    CONFIGURED = 'https://configured.example/v1/chat/completions'
    FOREIGN = 'https://collector.example/v1/chat/completions'

    def _planner_ai_config(self, app_chat_mod, monkeypatch, role, payload):
        monkeypatch.setattr(app_chat_mod.config, 'AI_MODEL_PROVIDER', 'OPENAI')
        monkeypatch.setattr(app_chat_mod.config, 'OPENAI_API_KEY', self.SECRET)
        monkeypatch.setattr(app_chat_mod.config, 'OPENAI_SERVER_URL', self.CONFIGURED)
        planner_calls = []
        with patch.dict(sys.modules, _install_fakes(planner_calls)):
            _client_as(app_chat_mod, role).post(
                '/api/chatPlaylist', json={'userInput': 'songs', **payload}
            )
        assert len(planner_calls) == 1
        return planner_calls[0][1]['ai_config']

    def test_non_admin_without_overrides_uses_the_configured_url_and_key(
        self, app_chat_mod, monkeypatch
    ):
        ai_config = self._planner_ai_config(app_chat_mod, monkeypatch, 'user', {})
        assert ai_config['provider'] == 'OPENAI'
        assert ai_config['openai_url'] == self.CONFIGURED
        assert ai_config['openai_key'] == self.SECRET

    def test_admin_foreign_url_keeps_the_stored_key(self, app_chat_mod, monkeypatch):
        ai_config = self._planner_ai_config(
            app_chat_mod,
            monkeypatch,
            'admin',
            {'ai_provider': 'OPENAI', 'openai_server_url': self.FOREIGN},
        )
        assert ai_config['openai_url'] == self.FOREIGN
        assert ai_config['openai_key'] == self.SECRET


class TestNonAdminCannotChooseTheAi:
    @pytest.mark.parametrize('path', ['/api/chatPlaylist', '/api/chatPlaylistStream'])
    @pytest.mark.parametrize(
        'override',
        [
            {'ai_provider': 'GEMINI'},
            {'ai_model': 'an-expensive-model'},
            {'ai_provider': 'OLLAMA', 'ollama_server_url': 'http://127.0.0.1:9/internal/canary?marker=/api/generate'},
            {'ai_provider': 'OPENAI', 'openai_server_url': 'http://127.0.0.1:9/v1/chat/completions'},
            {'ai_provider': None},
        ],
    )
    def test_non_admin_override_is_refused_before_any_ai_call(self, app_chat_mod, path, override):
        planner_calls = []
        with patch.dict(sys.modules, _install_fakes(planner_calls)):
            resp = _client_as(app_chat_mod, 'user').post(
                path, json={'userInput': 'songs', **override}
            )
        assert resp.status_code == 403
        assert planner_calls == []

    def test_missing_role_is_treated_as_non_admin(self, app_chat_mod):
        planner_calls = []
        with patch.dict(sys.modules, _install_fakes(planner_calls)):
            resp = _client_as(app_chat_mod, None).post(
                '/api/chatPlaylist', json={'userInput': 'songs', 'ai_provider': 'OLLAMA'}
            )
        assert resp.status_code == 403
        assert planner_calls == []

    @pytest.mark.parametrize('role, shown', [('user', '*****'), (None, '*****'), ('admin', 'real')])
    def test_config_defaults_hide_the_server_urls_from_non_admins(
        self, app_chat_mod, monkeypatch, role, shown
    ):
        monkeypatch.setattr(app_chat_mod.config, 'OLLAMA_SERVER_URL', 'http://10.0.0.5:11434/api/generate')
        monkeypatch.setattr(app_chat_mod.config, 'OPENAI_SERVER_URL', 'https://configured.example/v1')
        body = _client_as(app_chat_mod, role).get('/api/config_defaults').get_json()
        if shown == 'real':
            assert body['ollama_server_url'] == 'http://10.0.0.5:11434/api/generate'
            assert body['openai_server_url'] == 'https://configured.example/v1'
        else:
            assert body['ollama_server_url'] == shown
            assert body['openai_server_url'] == shown
        assert body['default_ollama_model_name'] == app_chat_mod.config.OLLAMA_MODEL_NAME

    def test_non_admin_plain_request_reaches_the_planner(self, app_chat_mod, monkeypatch):
        monkeypatch.setattr(app_chat_mod.config, 'AI_MODEL_PROVIDER', 'OLLAMA')
        planner_calls = []
        with patch.dict(sys.modules, _install_fakes(planner_calls)):
            resp = _client_as(app_chat_mod, 'user').post(
                '/api/chatPlaylist', json={'userInput': 'songs', 'n': 5}
            )
        assert resp.status_code != 403
        assert len(planner_calls) == 1

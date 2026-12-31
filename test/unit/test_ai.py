# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the AI provider layer and playlist-name helpers.

Mocks the HTTP and SDK calls to exercise tasks.ai name cleaning and the
OpenAI-compatible, Ollama, Gemini, and Mistral text-generation providers.

Main Features:
* Playlist-name sanitizing, unicode normalization, and think-tag stripping.
* Streaming chunk assembly, rate-limit backoff, and parameter fallbacks.
* URL-based OpenAI-vs-Ollama format detection and API-error handling.
* Every Ollama request goes to /api/generate, whichever URL is saved.
* The request form of the chat: the shape each provider gets, asking again without it when a server refuses
  it, the 400 retry ladder of the OpenAI protocol, and what Gemini and Mistral really send.
* A login written in the server URL never reaches the log, and the request still uses it.
"""

import contextlib
import os
import sys
import types
import importlib.util
from unittest.mock import MagicMock as _MagicMock


_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def _ensure_namespace_pkg(name: str, sub_path: str) -> None:
    if name in sys.modules:
        return
    pkg = types.ModuleType(name)
    pkg.__path__ = [os.path.join(_REPO_ROOT, sub_path)]
    sys.modules[name] = pkg


def _load_submodule(name: str, relpath: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(_REPO_ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_httpx_stub():
    if 'httpx' in sys.modules:
        return
    try:
        import httpx  # noqa: F401

        return
    except ImportError:
        pass
    httpx_mod = types.ModuleType('httpx')

    class _ReadTimeout(Exception):
        pass

    class _TimeoutException(Exception):
        pass

    class _Client:
        def __init__(self, **kw):
            self.kwargs = kw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            raise NotImplementedError("stub")

    httpx_mod.ReadTimeout = _ReadTimeout
    httpx_mod.TimeoutException = _TimeoutException
    httpx_mod.Client = _Client
    sys.modules['httpx'] = httpx_mod


def _ensure_google_genai_stub():
    try:
        import google.genai  # noqa: F401

        return
    except (ImportError, ModuleNotFoundError):
        pass
    if 'google' not in sys.modules:
        google_mod = types.ModuleType('google')
        google_mod.__path__ = []
        sys.modules['google'] = google_mod
    from unittest.mock import MagicMock as _mock

    genai_mod = types.ModuleType('google.genai')
    genai_mod.Client = _mock
    genai_types = types.ModuleType('google.genai.types')
    genai_types.GenerateContentConfig = _mock
    genai_mod.types = genai_types
    sys.modules['google.genai'] = genai_mod
    sys.modules['google.genai.types'] = genai_types


def _ensure_mistralai_stub():
    if 'mistralai' in sys.modules:
        return
    try:
        import mistralai  # noqa: F401

        return
    except (ImportError, ModuleNotFoundError):
        pass
    mod = types.ModuleType('mistralai')
    mod.Mistral = _MagicMock  # type: ignore[attr-defined]
    sys.modules['mistralai'] = mod


_ensure_namespace_pkg('tasks', 'tasks')
_ensure_namespace_pkg('tasks.ai', 'tasks/ai')
_ensure_namespace_pkg('tasks.ai.providers', 'tasks/ai/providers')
_ensure_httpx_stub()
_ensure_google_genai_stub()
_ensure_mistralai_stub()
for _name, _relpath in (
    ('tasks.ai.prompts', 'tasks/ai/prompts.py'),
    ('tasks.ai.providers.openai', 'tasks/ai/providers/openai.py'),
    ('tasks.ai.providers.gemini', 'tasks/ai/providers/gemini.py'),
    ('tasks.ai.providers.mistral', 'tasks/ai/providers/mistral.py'),
    ('tasks.ai.api', 'tasks/ai/api.py'),
):
    _load_submodule(_name, _relpath)


from unittest.mock import Mock, patch
import pytest
import requests
import json
import httpx
import tasks.ai.providers.openai as ai_openai
import tasks.ai.providers.gemini as ai_gemini
import tasks.ai.providers.mistral as ai_mistral
from tasks.ai.api import clean_playlist_name, fill_form, get_ai_playlist_name, get_ai_playlist_title
from tasks.ai.providers.openai import generate_text as get_openai_compatible_playlist_name
from tasks.ai.providers.gemini import EMPTY_RESPONSE_RETRIES
from tasks.ai.providers.gemini import generate_text as get_gemini_playlist_name
from tasks.ai.providers.mistral import generate_text as get_mistral_playlist_name
from tasks.ai.prompts import playlist_concept_prompt_template


@pytest.fixture(autouse=True)
def _reset_reasoning_cache():
    ai_openai._MODELS_REJECTING_REASONING.clear()
    ai_openai._MODELS_REJECTING_SHAPE.clear()
    ai_openai._MODEL_ENTRIES.clear()
    with patch.object(
        ai_openai.requests, 'get', side_effect=requests.exceptions.ConnectionError('blocked')
    ):
        yield
    ai_openai._MODELS_REJECTING_REASONING.clear()
    ai_openai._MODELS_REJECTING_SHAPE.clear()
    ai_openai._MODEL_ENTRIES.clear()


class TestCleanPlaylistName:
    def test_basic_ascii_name(self):
        name = "Rock Classics"
        assert clean_playlist_name(name) == "Rock Classics"

    def test_removes_special_characters(self):
        name = "Rock★Classics★"
        result = clean_playlist_name(name)
        assert "★" not in result
        assert result == "RockClassics"

    def test_preserves_allowed_punctuation(self):
        name = "Rock & Roll - 80's Hits! (Best)"
        result = clean_playlist_name(name)
        assert result == "Rock & Roll - 80's Hits! (Best)"

    def test_removes_trailing_number_parentheses(self):
        name = "My Playlist (2)"
        result = clean_playlist_name(name)
        assert result == "My Playlist"

    def test_strips_the_automatic_suffix_even_on_chunked_names(self):
        assert clean_playlist_name("Pop Love_automatic") == "Pop Love"
        assert clean_playlist_name("Pop Love_automatic (2)") == "Pop Love"
        assert (
            clean_playlist_name("Rock_Pop_Medium_Happy_automatic (1)")
            == "Rock Pop Medium Happy"
        )

    def test_handles_non_string_input(self):
        assert clean_playlist_name(None) == ""
        assert clean_playlist_name(123) == ""
        assert clean_playlist_name([]) == ""

    def test_normalizes_unicode(self):
        name = "Café"
        result = clean_playlist_name(name)
        assert isinstance(result, str)
        assert "Caf" in result

    def test_collapses_multiple_spaces(self):
        name = "Rock    Classics"
        result = clean_playlist_name(name)
        assert result == "Rock Classics"

    def test_strips_leading_trailing_whitespace(self):
        name = "  Rock Classics  "
        result = clean_playlist_name(name)
        assert result == "Rock Classics"

    def test_fixes_text_encoding(self):
        mojibake = b'Rock \xe2\x80\x99n Roll'.decode('cp1252')

        assert clean_playlist_name(mojibake) == "Rock 'n Roll"


class TestGetOpenAICompatiblePlaylistName:
    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_openai_format_success(self, mock_sleep, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()

        chunks = [
            b'data: {"choices":[{"delta":{"content":"Sunset"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" Vibes"}}]}\n',
            b'data: {"choices":[{"finish_reason":"stop"}]}\n',
        ]
        mock_response.iter_lines.return_value = chunks
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="gpt-4",
            full_prompt="Create a playlist name",
            api_key="test-key",
        )

        assert result == "Sunset Vibes"
        assert mock_sleep.called

    @patch('tasks.ai.providers.openai.requests.post')
    def test_ollama_format_success(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()

        chunks = [
            b'{"response":"Morning","done":false}\n',
            b'{"response":" Calm","done":false}\n',
            b'{"response":"","done":true}\n',
        ]
        mock_response.iter_lines.return_value = chunks
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="http://localhost:11434/api/generate",
            model_name="deepseek-r1:1.5b",
            full_prompt="Create a playlist name",
            api_key="no-key-needed",
        )

        assert result == "Morning Calm"

    @patch('tasks.ai.providers.openai.requests.post')
    def test_handles_think_tags(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()

        chunks = [b'{"response":"<think>reasoning here</think>Final Name","done":true}\n']
        mock_response.iter_lines.return_value = chunks
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="http://localhost:11434/api/generate",
            model_name="model",
            full_prompt="test",
            api_key="no-key-needed",
        )

        assert result == "Final Name"
        assert "<think>" not in result

    @patch('tasks.ai.providers.openai.requests.post')
    def test_handles_api_error(self, mock_post):
        mock_post.side_effect = requests.exceptions.RequestException("Connection failed")

        result = get_openai_compatible_playlist_name(
            server_url="http://invalid", model_name="model", full_prompt="test", api_key="key"
        )

        assert "Error" in result
        assert "unavailable" in result

    @patch('tasks.ai.providers.openai.requests.post')
    def test_handles_invalid_json(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()

        chunks = [b'invalid json\n', b'{"response":"Valid","done":true}\n']
        mock_response.iter_lines.return_value = chunks
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="http://localhost:11434/api/generate",
            model_name="model",
            full_prompt="test",
            api_key="no-key-needed",
        )

        assert result == "Valid"

    @patch('tasks.ai.providers.openai.requests.post')
    def test_openrouter_headers(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Test"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        ]
        mock_post.return_value = mock_response

        get_openai_compatible_playlist_name(
            server_url="https://openrouter.ai/api/v1/chat/completions",
            model_name="openai/gpt-4",
            full_prompt="test",
            api_key="test-key",
        )

        call_args = mock_post.call_args
        headers = call_args[1]['headers']
        assert "HTTP-Referer" in headers
        assert "X-Title" in headers

    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_combined_content_and_finish_reason_chunk(self, mock_sleep, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Quiet Storm"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="https://openrouter.ai/api/v1/chat/completions",
            model_name="openai/gpt-4o-mini",
            full_prompt="prompt",
            api_key="test-key",
        )

        assert result == "Quiet Storm"
        assert mock_sleep.call_count == 1

    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_content_split_across_chunks_with_final_combined_chunk(self, mock_sleep, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Quiet "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Storm"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="https://openrouter.ai/api/v1/chat/completions",
            model_name="openai/gpt-4o-mini",
            full_prompt="prompt",
            api_key="test-key",
        )

        assert result == "Quiet Storm"
        assert mock_sleep.call_count == 1

    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_authenticated_ollama_url_uses_ollama_format(self, mock_sleep, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.iter_lines.return_value = [
            b'{"response":"Quiet","done":false}\n',
            b'{"response":" Storm","done":false}\n',
            b'{"response":"","done":true}\n',
        ]
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="http://ollama-proxy.example.com:11434/api/generate",
            model_name="llama3.1:8b",
            full_prompt="prompt",
            api_key="real-bearer-token",
        )

        assert result == "Quiet Storm"
        sent_body = json.loads(mock_post.call_args[1]['data'])
        assert 'prompt' in sent_body
        assert 'messages' not in sent_body

    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_openai_format_detected_from_url_when_global_is_ollama(self, mock_sleep, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.iter_lines.return_value = [
            b':' + b' OPENROUTER PROCESSING\n',
            b'data: {"choices":[{"index":0,"finish_reason":null,"text":"Late"}]}\n',
            b'data: {"choices":[{"index":0,"finish_reason":null,"text":" Night Blues"}]}\n',
            b'data: {"choices":[{"index":0,"finish_reason":"stop","text":""}]}\n',
            b'data: [DONE]\n',
        ]
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="https://openrouter.ai/api/v1/chat/completions",
            model_name="anthropic/claude-sonnet-4.6",
            full_prompt="prompt",
            api_key="sk-or-v1-test",
        )

        assert result == "Late Night Blues"
        sent_body = json.loads(mock_post.call_args[1]['data'])
        assert 'messages' in sent_body
        assert 'prompt' not in sent_body

    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_rate_limit_retry_with_exponential_backoff(self, mock_sleep, mock_post):
        mock_response_429 = Mock()
        mock_response_429.status_code = 429
        mock_response_429.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_429
        )

        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.raise_for_status = Mock()
        mock_response_success.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Success"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        ]

        mock_post.side_effect = [mock_response_429, mock_response_success]

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="gpt-4",
            full_prompt="test",
            api_key="test-key",
        )

        assert result == "Success"
        assert mock_sleep.call_count >= 2
        sleep_calls = [call[0][0] for call in mock_sleep.call_args_list]
        assert 5 in sleep_calls

    @patch('tasks.ai.providers.openai.os.environ.get')
    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_aggressive_fallback_on_unsupported_parameter(self, mock_sleep, mock_post, mock_env):
        mock_env.return_value = "0"

        mock_response_400 = Mock()
        mock_response_400.status_code = 400
        error_response = {
            'error': {
                'message': "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
                'type': 'invalid_request_error',
                'param': 'max_tokens',
                'code': 'unsupported_parameter',
            }
        }
        mock_response_400.json.return_value = error_response
        mock_response_400.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400
        )

        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.raise_for_status = Mock()
        mock_response_success.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Fallback Success"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        ]

        mock_post.side_effect = [mock_response_400, mock_response_success]

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="gpt-4o-mini",
            full_prompt="test",
            api_key="test-key",
        )

        assert result == "Fallback Success"
        assert mock_post.call_count == 2

        second_call_data = json.loads(mock_post.call_args_list[1][1]['data'])
        assert 'temperature' not in second_call_data
        assert 'max_tokens' not in second_call_data
        assert second_call_data.get('max_completion_tokens') == 8000

    @patch('tasks.ai.providers.openai.os.environ.get')
    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_ultra_minimal_fallback_after_aggressive_fails(self, mock_sleep, mock_post, mock_env):
        mock_env.return_value = "0"

        mock_response_400_1 = Mock()
        mock_response_400_1.status_code = 400
        error_response_1 = {
            'error': {
                'message': "Unsupported value: 'temperature' does not support 0.7 with this model. Only the default (1) value is supported.",
                'type': 'invalid_request_error',
                'param': 'temperature',
                'code': 'unsupported_value',
            }
        }
        mock_response_400_1.json.return_value = error_response_1
        mock_response_400_1.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400_1
        )

        mock_response_400_2 = Mock()
        mock_response_400_2.status_code = 400
        error_response_2 = {
            'error': {
                'message': "Unsupported parameter: 'max_completion_tokens' is not supported with this model.",
                'type': 'invalid_request_error',
                'param': 'max_completion_tokens',
                'code': 'unsupported_parameter',
            }
        }
        mock_response_400_2.json.return_value = error_response_2
        mock_response_400_2.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400_2
        )

        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.raise_for_status = Mock()
        mock_response_success.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Ultra Minimal"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        ]

        mock_post.side_effect = [mock_response_400_1, mock_response_400_2, mock_response_success]

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="gpt-4o-mini",
            full_prompt="test",
            api_key="test-key",
        )

        assert result == "Ultra Minimal"
        assert mock_post.call_count == 3

        third_call_data = json.loads(mock_post.call_args_list[2][1]['data'])
        assert 'temperature' not in third_call_data
        assert 'max_tokens' not in third_call_data
        assert 'max_completion_tokens' not in third_call_data

    @patch('tasks.ai.providers.openai.os.environ.get')
    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_rate_limit_then_parameter_error(self, mock_sleep, mock_post, mock_env):
        mock_env.return_value = "0"

        mock_response_429 = Mock()
        mock_response_429.status_code = 429
        mock_response_429.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_429
        )

        mock_response_400 = Mock()
        mock_response_400.status_code = 400
        error_response = {
            'error': {
                'message': "Unsupported parameter: 'temperature' is not supported with this model.",
                'type': 'invalid_request_error',
                'param': 'temperature',
                'code': 'unsupported_parameter',
            }
        }
        mock_response_400.json.return_value = error_response
        mock_response_400.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400
        )

        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.raise_for_status = Mock()
        mock_response_success.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Combined Success"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        ]

        mock_post.side_effect = [mock_response_429, mock_response_400, mock_response_success]

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="gpt-4o-mini",
            full_prompt="test",
            api_key="test-key",
        )

        assert result == "Combined Success"
        assert mock_post.call_count == 3

        sleep_calls = [call[0][0] for call in mock_sleep.call_args_list if call[0][0] >= 5]
        assert len(sleep_calls) >= 1

    @patch('tasks.ai.providers.openai.os.environ.get')
    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_unsupported_parameter_code_walks_the_same_two_step_fallback(self, mock_sleep, mock_post, mock_env):
        mock_env.return_value = "0"

        mock_response_400_1 = Mock()
        mock_response_400_1.status_code = 400
        error_response_1 = {
            'error': {
                'message': "Unsupported parameter: 'temperature' is not supported with this model.",
                'type': 'invalid_request_error',
                'param': 'temperature',
                'code': 'unsupported_parameter',
            }
        }
        mock_response_400_1.json.return_value = error_response_1
        mock_response_400_1.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400_1
        )

        mock_response_400_2 = Mock()
        mock_response_400_2.status_code = 400
        error_response_2 = {
            'error': {
                'message': "Unsupported parameter: 'max_completion_tokens' is not supported with this model.",
                'type': 'invalid_request_error',
                'param': 'max_completion_tokens',
                'code': 'unsupported_parameter',
            }
        }
        mock_response_400_2.json.return_value = error_response_2
        mock_response_400_2.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400_2
        )

        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.raise_for_status = Mock()
        mock_response_success.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Final Success"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        ]

        mock_post.side_effect = [mock_response_400_1, mock_response_400_2, mock_response_success]

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="model",
            full_prompt="test",
            api_key="test-key",
        )

        assert result == "Final Success"
        assert mock_post.call_count == 3

        final_call_data = json.loads(mock_post.call_args_list[2][1]['data'])
        assert 'temperature' not in final_call_data
        assert 'max_tokens' not in final_call_data
        assert 'max_completion_tokens' not in final_call_data

    @patch('tasks.ai.providers.openai.os.environ.get')
    @patch('tasks.ai.providers.openai.requests.post')
    def test_ultra_minimal_fallback_requires_proper_error_code(self, mock_post, mock_env):
        mock_env.return_value = "0"

        mock_response_400_1 = Mock()
        mock_response_400_1.status_code = 400
        error_response_1 = {
            'error': {
                'message': "Unsupported parameter: 'temperature' is not supported with this model.",
                'type': 'invalid_request_error',
                'param': 'temperature',
                'code': 'unsupported_parameter',
            }
        }
        mock_response_400_1.json.return_value = error_response_1
        mock_response_400_1.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400_1
        )

        mock_response_400_2 = Mock()
        mock_response_400_2.status_code = 400
        error_response_2 = {
            'error': {
                'message': 'Invalid parameter: max_completion_tokens',
                'type': 'invalid_request_error',
                'param': 'max_completion_tokens',
                'code': 'invalid_parameter',
            }
        }
        mock_response_400_2.json.return_value = error_response_2
        mock_response_400_2.text = 'Invalid parameter'
        mock_response_400_2.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400_2
        )

        mock_post.side_effect = [mock_response_400_1, mock_response_400_2]

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="model",
            full_prompt="test",
            api_key="test-key",
        )

        assert "Error" in result
        assert mock_post.call_count == 2

    @patch('tasks.ai.providers.openai.os.environ.get')
    @patch('tasks.ai.providers.openai.requests.post')
    @patch('tasks.ai.providers.openai.time.sleep')
    def test_reasoning_effort_dropped_on_null_code_400(self, mock_sleep, mock_post, mock_env):
        mock_env.side_effect = (
            lambda key, default=None: "0" if key == "OPENAI_API_CALL_DELAY_SECONDS" else default
        )

        mock_response_400 = Mock()
        mock_response_400.status_code = 400
        mock_response_400.json.return_value = {
            'error': {
                'message': 'Unrecognized request argument supplied: reasoning_effort',
                'type': 'invalid_request_error',
                'param': None,
                'code': None,
            }
        }
        mock_response_400.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response_400
        )

        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.raise_for_status = Mock()
        mock_response_success.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"OK Playlist"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        ]

        mock_post.side_effect = [mock_response_400, mock_response_success]

        result = get_openai_compatible_playlist_name(
            server_url="https://api.openai.com/v1/chat/completions",
            model_name="gpt-4o-mini",
            full_prompt="test",
            api_key="test-key",
        )

        assert result == "OK Playlist"
        assert mock_post.call_count == 2
        first_call_data = json.loads(mock_post.call_args_list[0][1]['data'])
        assert first_call_data.get('reasoning_effort') == 'none'
        second_call_data = json.loads(mock_post.call_args_list[1][1]['data'])
        assert 'reasoning_effort' not in second_call_data
        assert 'temperature' in second_call_data
        assert second_call_data.get('max_tokens') == 8000


_SHAPE = {'type': 'object', 'properties': {'english': {'type': 'string', 'maxLength': 200}}}
_FILLED = '{"english": "calm songs"}'
_FORM_REPLY = {'choices': [{'message': {'content': _FILLED}}]}
_SHAPE_REFUSED = {'error': {'message': 'This response_format type is unavailable now'}}


@contextlib.contextmanager
def _ai_server(status_for, reply, refusal=None):
    sent = []

    def handle(_transport, request):
        sent.append(json.loads(request.read()))
        status = status_for(sent[-1])
        body = reply if status == 200 else refusal or {'error': {}}
        return httpx.Response(status, json=body, request=request)

    with patch.object(httpx.HTTPTransport, 'handle_request', handle):
        yield sent


def _fill_form_against(status_for, model='some-model', refusal=None, log=None):
    with _ai_server(status_for, _FORM_REPLY, refusal) as sent:
        result = ai_openai.fill_form(
            'http://x/v1/chat/completions', model, 'k', 'prompt', _SHAPE, [] if log is None else log
        )
    return result, sent


@pytest.mark.skipif(not hasattr(httpx, 'HTTPTransport'), reason='needs the real httpx')
class TestOpenAIFormRequests:
    @pytest.mark.parametrize('status_for, ok, requests_sent', [
        (lambda b: 200, True, 1),
        (lambda b: 400 if 'reasoning_effort' in b else 200, True, 2),
        (lambda b: 400 if 'max_tokens' in b or 'temperature' in b else 200, True, 3),
        (lambda b: 400 if 'max_tokens' in b or 'max_completion_tokens' in b else 200, True, 4),
        (lambda b: 400 if {'max_tokens', 'temperature', 'reasoning_effort'} & set(b) else 200, True, 5),
        (lambda b: 400 if 'response_format' in b else 200, True, 6),
        (lambda b: 400, False, 6),
        (lambda b: 500, False, 1),
    ], ids=['accepted', 'no-reasoning-effort', 'newer-gpt', 'no-token-limit', 'newer-gpt-that-must-reason',
            'silent-about-the-shape', 'always-400', 'server-error-not-retried'])
    def test_retry_ladder(self, status_for, ok, requests_sent):
        result, sent = _fill_form_against(status_for)
        assert result == ({'answer': _FILLED} if ok else {'error': 'AI service is currently unavailable.'})
        assert len(sent) == requests_sent
        assert all('response_format' in body for body in sent[:5])

    def test_the_shape_goes_out_as_a_strict_json_schema(self):
        _, sent = _fill_form_against(lambda b: 200)
        assert sent[0]['response_format'] == {
            'type': 'json_schema', 'json_schema': {'name': 'request_form', 'strict': True, 'schema': _SHAPE},
        }
        assert sent[0]['messages'] == [{'role': 'user', 'content': 'prompt'}]
        assert 'tools' not in sent[0] and sent[0]['max_tokens'] == 1536

    def test_newer_gpt_gets_max_completion_tokens_without_temperature(self):
        _, sent = _fill_form_against(lambda b: 400 if 'max_tokens' in b or 'temperature' in b else 200)
        assert sent[-1]['max_completion_tokens'] == 1536 and sent[-1]['reasoning_effort'] == 'none'
        assert 'temperature' not in sent[-1] and 'max_tokens' not in sent[-1]

    @pytest.mark.parametrize('status', [400, 422, 500, 501])
    def test_a_refused_shape_is_left_out_and_remembered(self, status):
        log = []
        for requests_sent in (2, 1):
            result, sent = _fill_form_against(
                lambda b: status if 'response_format' in b else 200, refusal=_SHAPE_REFUSED, log=log
            )
            assert result == {'answer': _FILLED}
            assert len(sent) == requests_sent and 'response_format' not in sent[-1]
        assert sum('asking without it' in line for line in log) == 1

    @pytest.mark.parametrize('accepted', [{'type': 'disabled'}, 'none', None])
    def test_deepseek_is_asked_not_to_think_in_each_known_way(self, accepted):
        _, sent = _fill_form_against(
            lambda b: 200 if b.get('thinking') == accepted and 'thinking_mode' not in b else 400, model='deepseek-x'
        )
        assert [body.get('thinking') for body in sent][:2] == [{'type': 'disabled'}, 'none'][:len(sent)]
        assert not any('reasoning_effort' in body for body in sent)


@pytest.mark.skipif(not hasattr(httpx, 'HTTPTransport'), reason='needs the real httpx')
class TestOtherProvidersFormRequests:
    def test_ollama_gets_the_shape_as_format(self):
        with _ai_server(lambda b: 200, {'response': _FILLED}) as sent:
            result = ai_openai.fill_form_ollama('http://h:11434/api/chat', 'm', 'prompt', _SHAPE, [])
        assert result == {'answer': _FILLED}
        assert sent[0]['format'] == _SHAPE and sent[0]['prompt'] == 'prompt'
        assert sent[0]['think'] is False and sent[0]['stream'] is False and 'tools' not in sent[0]
        assert sent[0]['options']['temperature'] == 0.2 and sent[0]['options']['num_predict'] == 1536

    @pytest.mark.parametrize('status', [400, 500])
    def test_ollama_is_asked_again_without_a_refused_shape(self, status):
        with _ai_server(lambda b: status if 'format' in b else 200, {'response': _FILLED}) as sent:
            result = ai_openai.fill_form_ollama('http://h:11434', 'm', 'prompt', _SHAPE, [])
        assert result == {'answer': _FILLED} and len(sent) == 2

    def test_a_slow_server_is_told_with_the_setting_to_change(self):
        with patch.object(httpx.HTTPTransport, 'handle_request', side_effect=httpx.ReadTimeout('slow')):
            result = ai_openai.fill_form_ollama('http://h:11434', 'm', 'prompt', _SHAPE, [])
        assert 'AI_REQUEST_TIMEOUT_SECONDS' in result['error']

    def test_a_model_the_server_does_not_have_is_named(self):
        with _ai_server(lambda b: 404, {}) as sent:
            by_ollama = ai_openai.fill_form_ollama('http://h:11434', 'some-typo:9b', 'prompt', _SHAPE, [])
        by_openai, sent_to_openai = _fill_form_against(lambda b: 404, model='some-typo:9b')
        assert by_ollama == by_openai and len(sent) == len(sent_to_openai) == 1
        assert "model name 'some-typo:9b'" in by_ollama['error'] and '404' in by_ollama['error']

    @pytest.mark.skipif(not hasattr(ai_gemini, 'fill_form') or not hasattr(sys.modules.get('google.genai'), '__file__'),
                        reason='needs the real google-genai')
    @pytest.mark.parametrize('refused', [False, True])
    def test_gemini_sends_the_shape_and_asks_again_when_it_is_refused(self, refused):
        reply = {'candidates': [{'content': {'role': 'model', 'parts': [{'text': _FILLED}]}}]}
        refusal = {'error': {'code': 400, 'message': 'too many states', 'status': 'INVALID_ARGUMENT'}}

        def status_for(body):
            return 400 if refused and 'responseJsonSchema' in body['generationConfig'] else 200

        with _ai_server(status_for, reply, refusal) as sent:
            result = ai_gemini.fill_form('key', 'gemini-x', 'prompt', _SHAPE, [])
        assert result == {'answer': _FILLED} and len(sent) == 1 + refused
        assert sent[0]['generationConfig']['responseJsonSchema'] == _SHAPE
        assert sent[-1]['generationConfig']['responseMimeType'] == 'application/json'

    @pytest.mark.skipif(not hasattr(sys.modules['mistralai'], '__file__'), reason='needs the real mistralai')
    @pytest.mark.parametrize('refused', [False, True])
    def test_mistral_sends_the_shape_and_asks_again_when_it_is_refused(self, refused):
        reply = {
            'id': 'x', 'object': 'chat.completion', 'model': 'm', 'created': 1,
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': _FILLED}}],
        }
        with _ai_server(lambda b: 400 if refused and 'response_format' in b else 200, reply) as sent:
            result = ai_mistral.fill_form('key', 'ministral-x', 'prompt', _SHAPE, [])
        assert result == {'answer': _FILLED} and len(sent) == 1 + refused
        forced = sent[0]['response_format']
        assert forced['type'] == 'json_schema' and forced['json_schema']['strict'] is True
        assert forced['json_schema']['schema'] == _SHAPE

    @pytest.mark.parametrize('module, name', [(ai_gemini, 'Gemini'), (ai_mistral, 'Mistral')])
    def test_a_missing_key_is_told_before_any_request(self, module, name):
        assert module.fill_form('', 'm', 'prompt', _SHAPE, []) == {'error': f'Valid {name} API key required'}

    def test_only_ollama_gets_the_text_lengths(self):
        settings = {
            'provider': 'OLLAMA', 'ollama_url': 'http://h:11434/api/generate', 'ollama_model': 'm',
            'openai_url': 'http://x/v1/chat/completions', 'openai_model': 'm', 'openai_key': 'k',
        }
        with _ai_server(lambda b: 200, {'response': _FILLED, **_FORM_REPLY}) as sent:
            assert fill_form('prompt', _SHAPE, settings) == {'answer': _FILLED}
            assert fill_form('prompt', _SHAPE, {**settings, 'provider': 'OPENAI'}) == {'answer': _FILLED}
        assert sent[0]['format'] == _SHAPE
        assert sent[1]['response_format']['json_schema']['schema'] == {
            'type': 'object', 'properties': {'english': {'type': 'string'}},
        }


_CHAT_URL = 'https://provider.example/api/v1/chat/completions'
_MUST_REASON = {
    'id': 'm/must-reason',
    'reasoning': {'mandatory': True, 'supported_efforts': ['max', 'high', 'low']},
    'supported_parameters': ['tools', 'reasoning'],
}


def _model_list(*entries):
    response = Mock()
    response.json.return_value = {'data': [{'id': 'm/other'}, *entries]}
    return patch.object(ai_openai.requests, 'get', return_value=response)


def _name_against(*replies, url=_CHAT_URL, model='m/must-reason', **kwargs):
    responses = []
    for reply in replies:
        response = Mock()
        if isinstance(reply, dict):
            response.status_code = 400
            response.json.return_value = {'error': reply}
            response.raise_for_status.side_effect = requests.exceptions.HTTPError(response=response)
        else:
            response.status_code = 200
            response.iter_lines.return_value = [reply]
        responses.append(response)
    with patch.object(ai_openai.requests, 'post', side_effect=responses) as post:
        result = get_openai_compatible_playlist_name(
            url, model, 'prompt', 'test-key', skip_delay=True, **kwargs
        )
    return result, [json.loads(call[1]['data']) for call in post.call_args_list]


_NAMED = b'data: {"choices":[{"delta":{"content":"OK Playlist"},"finish_reason":"stop"}]}'


class TestProviderModelList:
    @pytest.mark.parametrize('efforts, expected', [
        (['xhigh', 'high', 'medium', 'low', 'minimal'], 'minimal'),
        (['max', 'high', 'low'], 'low'),
        (['high', 'xhigh', 'medium'], 'medium'),
    ])
    def test_mandatory_reasoning_starts_at_the_lowest_supported_effort(self, efforts, expected):
        entry = {'id': 'm/must-reason', 'reasoning': {'mandatory': True, 'supported_efforts': efforts}}
        with _model_list(entry):
            result, sent = _name_against(_NAMED)
        assert result == 'OK Playlist'
        assert [body['reasoning_effort'] for body in sent] == [expected]

    @pytest.mark.parametrize('reasoning', [
        {'mandatory': True},
        {'mandatory': True, 'supported_efforts': None},
        {'mandatory': True, 'supported_efforts': 'low'},
        {'mandatory': True, 'supported_efforts': ['turbo']},
    ])
    def test_mandatory_reasoning_without_known_efforts_sends_no_effort(self, reasoning):
        with _model_list({'id': 'm/must-reason', 'reasoning': reasoning}):
            _, sent = _name_against(_NAMED)
        assert len(sent) == 1 and 'reasoning_effort' not in sent[0]

    @pytest.mark.parametrize('asked, sent_limit', [(None, 8000), (8, 8000), (9000, 9000)])
    def test_mandatory_reasoning_never_gets_a_small_token_limit(self, asked, sent_limit):
        with _model_list(_MUST_REASON):
            _, sent = _name_against(_NAMED, max_tokens=asked)
        assert sent[0]['max_tokens'] == sent_limit

    @pytest.mark.parametrize('entry', [
        {'id': 'm/must-reason', 'reasoning': {'mandatory': False, 'supported_efforts': ['high', 'none']}},
        {'id': 'm/must-reason', 'reasoning': {'supported_efforts': ['low', 'medium', 'high']}},
        {'id': 'm/must-reason', 'reasoning': None},
        {'id': 'm/must-reason', 'reasoning': ['mandatory']},
        {'id': 'm/must-reason'},
        {'id': 'm/not-this-one', 'reasoning': {'mandatory': True, 'supported_efforts': ['low']}},
    ], ids=['optional', 'efforts-without-mandatory', 'null', 'wrong-type', 'no-info', 'not-listed'])
    def test_anything_but_mandatory_keeps_the_default_request(self, entry):
        with _model_list(entry):
            _, sent = _name_against(_NAMED, max_tokens=8)
        assert sent[0]['reasoning_effort'] == 'none' and sent[0]['max_tokens'] == 8

    @pytest.mark.parametrize('body', [None, 7, 'text', {'data': 7}, {'data': None}, {}, [None, 'x']])
    def test_unexpected_list_format_keeps_the_default_request(self, body):
        response = Mock()
        response.json.return_value = body
        with patch.object(ai_openai.requests, 'get', return_value=response):
            result, sent = _name_against(_NAMED)
        assert result == 'OK Playlist' and sent[0]['reasoning_effort'] == 'none'

    def test_deepseek_keeps_its_own_request(self):
        entry = dict(_MUST_REASON, id='deepseek/r1')
        with _model_list(entry):
            _, sent = _name_against(_NAMED, model='deepseek/r1', max_tokens=8)
        assert sent[0]['reasoning_effort'] == 'low' and sent[0]['max_tokens'] == 8

    def test_list_is_read_once_from_the_configured_server_with_its_key(self):
        with _model_list(_MUST_REASON) as get:
            _name_against(_NAMED)
            _name_against(_NAMED, url=_CHAT_URL + '/')
        get.assert_called_once()
        assert get.call_args[0][0] == 'https://provider.example/api/v1/models'
        assert get.call_args[1]['headers']['Authorization'] == 'Bearer test-key'
        assert get.call_args[1]['timeout'] == 5

    def test_failed_lookup_never_logs_a_password_from_the_url(self, caplog):
        password = 'hidden-word'
        base = f'https://user:{password}@provider.example/api/v1'
        refused = requests.Response()
        refused.status_code, refused.url = 401, base + '/models'
        with patch.object(ai_openai.requests, 'get', return_value=refused):
            _, sent = _name_against(_NAMED, url=base + '/chat/completions')
        assert sent[0]['reasoning_effort'] == 'none'
        assert 'HTTP 401' in caplog.text
        assert password not in caplog.text

    def test_failed_lookup_waits_before_asking_again(self):
        with patch.object(ai_openai.time, 'monotonic') as clock:
            clock.return_value = 1000.0
            _, sent = _name_against(_NAMED)
            assert sent[0]['reasoning_effort'] == 'none'
            with _model_list(_MUST_REASON) as get:
                clock.return_value = 1059.0
                _, sent = _name_against(_NAMED)
                assert sent[0]['reasoning_effort'] == 'none' and not get.called
                clock.return_value = 1061.0
                _, sent = _name_against(_NAMED)
                assert sent[0]['reasoning_effort'] == 'low' and get.call_count == 1

    @pytest.mark.parametrize('url', [
        'http://localhost:11434/api/generate',
        'http://localhost:11434/api/chat',
        'https://provider.example/v1/completions',
    ])
    def test_other_urls_are_never_asked(self, url):
        with _model_list(_MUST_REASON) as get:
            assert ai_openai._model_entry(url, 'm/must-reason', {}) == {}
        assert not get.called

    def test_mandatory_reasoning_error_recovers_when_the_list_is_down(self):
        refused = {
            'message': 'Reasoning is mandatory for this endpoint and cannot be disabled.',
            'code': 400,
            'metadata': {'provider_name': None},
        }
        result, sent = _name_against(refused, _NAMED)
        assert result == 'OK Playlist'
        assert sent[0]['reasoning_effort'] == 'none' and 'reasoning_effort' not in sent[1]
        _, sent = _name_against(_NAMED)
        assert len(sent) == 1 and 'reasoning_effort' not in sent[0]


@pytest.mark.skipif(not hasattr(httpx, 'MockTransport'), reason='needs the real httpx')
class TestProviderModelListForForms:
    def test_mandatory_reasoning_is_right_at_the_first_request(self):
        with _model_list(_MUST_REASON):
            result, sent = _fill_form_against(lambda b: 200, model='m/must-reason')
        assert result == {'answer': _FILLED} and len(sent) == 1
        assert sent[0]['reasoning_effort'] == 'low' and sent[0]['max_tokens'] == 8000

    def test_retries_keep_the_effort_and_limit_of_the_model(self):
        with _model_list(_MUST_REASON):
            _, sent = _fill_form_against(lambda b: 400 if 'max_tokens' in b else 200, model='m/must-reason')
        assert sent[-1]['reasoning_effort'] == 'low' and sent[-1]['max_completion_tokens'] == 8000

    def test_no_information_keeps_the_default_request(self):
        _, sent = _fill_form_against(lambda b: 200)
        assert sent[0]['reasoning_effort'] == 'none' and sent[0]['max_tokens'] == 1536


@pytest.mark.skipif(not hasattr(httpx, 'MockTransport'), reason='needs the real httpx')
class TestUrlPasswordStaysOutOfTheLog:
    @pytest.mark.parametrize('password', ['hidden-word', 'hidden-word@2', 'hidden-word%2F2'])
    @pytest.mark.parametrize('kind, path', [
        ('name', '/v1/chat/completions'), ('name', '/api/generate'),
        ('form', '/v1/chat/completions'), ('form', '/api/chat'), ('form', '/api/generate'),
    ])
    @pytest.mark.parametrize('status', [401, 200])
    def test_every_call_hides_it_and_still_sends_it(self, caplog, kind, path, password, status):
        url = f'http://user:{password}@ai.example{path}'
        sent, real_client = [], httpx.Client

        def handler(request):
            sent.append(str(request.url))
            return httpx.Response(status, json={})

        def post(target, **kwargs):
            sent.append(target)
            reply = requests.Response()
            reply.status_code, reply.url, reply._content = status, target, b'{}'
            return reply

        def client(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        with caplog.at_level('DEBUG'), patch.object(ai_openai.time, 'sleep'), \
                patch.object(httpx, 'Client', client), patch.object(ai_openai.requests, 'post', post):
            if kind == 'name':
                ai_openai.generate_text(url, 'm/plain', 'prompt', 'k', skip_delay=True)
            elif path.startswith('/v1'):
                ai_openai.fill_form(url, 'm/plain', 'k', 'prompt', _SHAPE, [])
            else:
                ai_openai.fill_form_ollama(url, 'm/plain', 'prompt', _SHAPE, [])
        assert sent and all('hidden-word' in target for target in sent)
        assert 'http://***@ai.example' in caplog.text
        assert 'hidden-word' not in caplog.text
        assert status == 200 or 'Traceback' in caplog.text

    @pytest.mark.parametrize('provider, path', [('OLLAMA', '/wrong'), ('OPENAI', '/api/generate')])
    def test_a_wrong_path_message_hides_it(self, caplog, provider, path):
        password = 'hidden-word'
        name = provider.lower()
        settings = {
            'provider': provider, f'{name}_url': f'http://user:{password}@ai.example{path}',
            f'{name}_model': 'm/plain', f'{name}_key': 'k',
        }
        with caplog.at_level('INFO'):
            assert get_ai_playlist_title('Name it.', [], settings) is None
        error = fill_form('prompt', _SHAPE, settings)['error']
        for text in (caplog.text, error):
            assert f"'http://***@ai.example{path}'" in text
            assert password not in text

    @pytest.mark.parametrize('text, shown', [
        ('see https://host/a and me@example.org', 'see https://host/a and me@example.org'),
        ('http://192.168.1.2:11434/api/generate', 'http://192.168.1.2:11434/api/generate'),
        ('{"a":"https://host/a","b":"https://u:p@host/b"}', '{"a":"https://host/a","b":"https://***@host/b"}'),
        ('https://u:p/q@host/v1', 'https://***@host/v1'),
        ('(gemini-api)', '(gemini-api)'),
    ])
    def test_only_the_login_part_is_replaced(self, text, shown):
        assert ai_openai.hide_url_password(text) == shown


class TestGetOllamaPlaylistName:
    @patch('tasks.ai.providers.openai.requests.post')
    def test_calls_with_ollama_format_url(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.iter_lines.return_value = [b'{"response":"Test Playlist","done":true}']
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="http://localhost:11434/api/generate",
            model_name="deepseek-r1:1.5b",
            full_prompt="test prompt",
            api_key="no-key-needed",
        )

        assert result == "Test Playlist"

    @patch('tasks.ai.providers.openai.requests.post')
    def test_chat_endpoint_url_is_sent_to_the_generate_endpoint(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.iter_lines.return_value = [b'{"response":"Test Playlist","done":true}']
        mock_post.return_value = mock_response

        result = get_openai_compatible_playlist_name(
            server_url="http://localhost:11434/API/Chat",
            model_name="model-a",
            full_prompt="test prompt",
            api_key="no-key-needed",
        )

        assert result == "Test Playlist"
        assert mock_post.call_args[0][0] == "http://localhost:11434/api/generate"
        assert json.loads(mock_post.call_args[1]['data'])['prompt'] == "test prompt"

    @pytest.mark.parametrize('saved', ['http://h:11434/api/chat', 'http://h:11434/api/generate', 'http://h:11434/'])
    def test_every_saved_url_becomes_the_generate_endpoint(self, saved):
        assert ai_openai._ollama_generate_url(saved) == 'http://h:11434/api/generate'


class TestGetGeminiPlaylistName:
    @patch('google.genai.Client')
    @patch('tasks.ai.providers.gemini.time.sleep')
    def test_successful_gemini_call(self, mock_sleep, mock_client_class):
        mock_response = Mock()
        mock_response.text = "Chill Vibes"

        mock_models = Mock()
        mock_models.generate_content.return_value = mock_response

        mock_client = Mock()
        mock_client.models = mock_models
        mock_client_class.return_value = mock_client

        result = get_gemini_playlist_name(
            api_key="valid-key", model_name="gemini-2.5-pro", full_prompt="Create a name"
        )

        assert result == "Chill Vibes"
        mock_client_class.assert_called_once_with(api_key="valid-key")
        assert mock_sleep.called

    def test_rejects_empty_api_key(self):
        result = get_gemini_playlist_name(
            api_key="", model_name="gemini-2.5-pro", full_prompt="test"
        )

        assert "Error" in result
        assert "missing" in result

    def test_rejects_placeholder_api_key(self):
        result = get_gemini_playlist_name(
            api_key="YOUR-GEMINI-API-KEY-HERE", model_name="gemini-2.5-pro", full_prompt="test"
        )

        assert "Error" in result

    @patch('google.genai.Client')
    @patch('tasks.ai.providers.gemini.time.sleep')
    def test_handles_gemini_api_error(self, mock_sleep, mock_client_class):
        mock_models = Mock()
        mock_models.generate_content.side_effect = Exception("API Error")

        mock_client = Mock()
        mock_client.models = mock_models
        mock_client_class.return_value = mock_client

        result = get_gemini_playlist_name(
            api_key="valid-key", model_name="gemini-2.5-pro", full_prompt="test"
        )

        assert "Error" in result
        assert "unavailable" in result

    @patch('google.genai.Client')
    @patch('tasks.ai.providers.gemini.time.sleep')
    def test_strips_the_trailing_newline_the_naming_validator_rejects(
        self, mock_sleep, mock_client_class
    ):
        mock_response = Mock()
        mock_response.text = "Serene\n"

        mock_models = Mock()
        mock_models.generate_content.return_value = mock_response

        mock_client = Mock()
        mock_client.models = mock_models
        mock_client_class.return_value = mock_client

        result = get_gemini_playlist_name(
            api_key="valid-key", model_name="gemini-2.5-pro", full_prompt="test"
        )

        assert result == "Serene"

    @patch('google.genai.Client')
    @patch('tasks.ai.providers.gemini.time.sleep')
    def test_retries_when_a_thinking_model_returns_no_text(
        self, mock_sleep, mock_client_class
    ):
        empty_response = Mock()
        empty_response.text = ""
        good_response = Mock()
        good_response.text = "Serene"

        mock_models = Mock()
        mock_models.generate_content.side_effect = [empty_response, good_response]

        mock_client = Mock()
        mock_client.models = mock_models
        mock_client_class.return_value = mock_client

        result = get_gemini_playlist_name(
            api_key="valid-key", model_name="gemini-2.5-pro", full_prompt="test"
        )

        assert result == "Serene"
        assert mock_models.generate_content.call_count == 2

    @patch('google.genai.Client')
    @patch('tasks.ai.providers.gemini.time.sleep')
    def test_reports_no_content_only_after_every_retry_is_spent(
        self, mock_sleep, mock_client_class
    ):
        empty_response = Mock()
        empty_response.text = None

        mock_models = Mock()
        mock_models.generate_content.return_value = empty_response

        mock_client = Mock()
        mock_client.models = mock_models
        mock_client_class.return_value = mock_client

        result = get_gemini_playlist_name(
            api_key="valid-key", model_name="gemini-2.5-pro", full_prompt="test"
        )

        assert "Error" in result
        assert mock_models.generate_content.call_count == EMPTY_RESPONSE_RETRIES


class TestGetMistralPlaylistName:
    @patch('mistralai.Mistral')
    @patch('tasks.ai.providers.mistral.time.sleep')
    def test_successful_mistral_call(self, mock_sleep, mock_mistral_class):
        mock_message = Mock()
        mock_message.content = "Electronic Dreams"

        mock_choice = Mock()
        mock_choice.message = mock_message

        mock_response = Mock()
        mock_response.choices = [mock_choice]

        mock_chat = Mock()
        mock_chat.complete.return_value = mock_response

        mock_client = Mock()
        mock_client.chat = mock_chat
        mock_mistral_class.return_value = mock_client

        result = get_mistral_playlist_name(
            api_key="valid-key", model_name="ministral-3b-latest", full_prompt="Create a name"
        )

        assert result == "Electronic Dreams"
        assert mock_sleep.called

    def test_rejects_empty_api_key(self):
        result = get_mistral_playlist_name(
            api_key="", model_name="ministral-3b-latest", full_prompt="test"
        )

        assert "Error" in result
        assert "missing" in result

    def test_rejects_placeholder_api_key(self):
        result = get_mistral_playlist_name(
            api_key="YOUR-MISTRAL-API-KEY-HERE",
            model_name="ministral-3b-latest",
            full_prompt="test",
        )

        assert "Error" in result

    @patch('mistralai.Mistral')
    @patch('tasks.ai.providers.mistral.time.sleep')
    def test_strips_the_trailing_newline_the_naming_validator_rejects(
        self, mock_sleep, mock_mistral_class
    ):
        mock_message = Mock()
        mock_message.content = "Serene\n"

        mock_choice = Mock()
        mock_choice.message = mock_message

        mock_response = Mock()
        mock_response.choices = [mock_choice]

        mock_chat = Mock()
        mock_chat.complete.return_value = mock_response

        mock_client = Mock()
        mock_client.chat = mock_chat
        mock_mistral_class.return_value = mock_client

        result = get_mistral_playlist_name(
            api_key="valid-key", model_name="ministral-3b-latest", full_prompt="test"
        )

        assert result == "Serene"


class TestGetAIPlaylistName:
    @staticmethod
    def _ai_config(provider="OLLAMA", **extra):
        cfg = {"provider": provider}
        if provider == "OLLAMA" and not extra:
            extra = {
                "ollama_url": "http://localhost:11434/api/generate",
                "ollama_model": "model",
            }
        cfg.update(extra)
        return cfg

    @patch('tasks.ai.api.generate_text')
    def test_naming_call_sends_no_token_cap_so_gemini_thinking_models_can_answer(
        self, mock_generate
    ):
        mock_generate.return_value = "Bittersweet"

        result = get_ai_playlist_name(
            "Indie",
            "contrast",
            "melancholic lyrics contrasted with upbeat music",
            self._ai_config(),
        )

        assert result == "Bittersweet Indie"
        _prompt, config = mock_generate.call_args.args
        assert config["provider"] == "OLLAMA"
        assert mock_generate.call_args.kwargs == {"temperature": 0.7}

    @patch('tasks.ai.api.generate_text')
    def test_contrast_rejects_rhetorical_terms_until_it_gets_an_emotion(
        self, mock_generate
    ):
        mock_generate.side_effect = ["Juxtaposition", "Irony", "Bittersweet"]

        result = get_ai_playlist_name(
            "Rock",
            "contrast",
            "melancholic lyrics contrasted with upbeat music",
            self._ai_config(),
        )

        assert result == "Bittersweet Rock"
        assert mock_generate.call_count == 3

    @patch('tasks.ai.api.generate_text')
    def test_contrast_rejects_one_sided_or_rhetorical_results(self, mock_generate):
        mock_generate.side_effect = ["Jubilance", "Contradiction", "Nostalgia"]

        result = get_ai_playlist_name(
            "Pop",
            "contrast",
            "melancholic lyrics contrasted with upbeat music",
            self._ai_config(),
        )

        assert result == "Nostalgia Pop"
        assert mock_generate.call_count == 3

    @patch('tasks.ai.api.generate_text')
    def test_trailing_punctuation_is_stripped_from_the_concept(self, mock_generate):
        mock_generate.return_value = "Bittersweet."

        result = get_ai_playlist_name(
            "Rock",
            "contrast",
            "melancholic lyrics contrasted with upbeat music",
            self._ai_config(),
        )

        assert result == "Bittersweet Rock"
        assert mock_generate.call_count == 1

    @patch('tasks.ai.api.generate_text')
    def test_contrast_rejects_dissonance_as_a_rhetorical_term(self, mock_generate):
        mock_generate.side_effect = ["Dissonance", "Bittersweet"]

        result = get_ai_playlist_name(
            "Rock",
            "contrast",
            "melancholic lyrics contrasted with upbeat music",
            self._ai_config(),
        )

        assert result == "Bittersweet Rock"
        assert mock_generate.call_count == 2

    @patch('tasks.ai.api.generate_text')
    def test_a_title_that_spells_a_genre_name_is_rejected(self, mock_generate):
        mock_generate.side_effect = ["Heavy", "Angry"]

        result = get_ai_playlist_name(
            "Metal",
            "mood",
            "angry, restless lyrics; intense, forceful music",
            self._ai_config(),
        )

        assert result == "Angry Metal"
        assert mock_generate.call_count == 2

    @patch('tasks.ai.api.generate_text')
    def test_a_plural_variant_of_a_taken_concept_is_rejected(self, mock_generate):
        mock_generate.side_effect = ["Memories", "Nostalgia"]

        result = get_ai_playlist_name(
            "Indie",
            "theme",
            "lyrics looking back on memories",
            self._ai_config(),
            avoid_names=["Jazz Memory"],
        )

        assert result == "Indie Nostalgia"
        assert mock_generate.call_count == 2

    @patch('tasks.ai.api.generate_text')
    def test_strips_an_accidentally_repeated_genre_before_composition(self, mock_generate):
        mock_generate.return_value = "Indie Heartbreak"

        result = get_ai_playlist_name(
            "Indie", "theme", "romantic melancholic lyrics", self._ai_config()
        )

        assert result == "Indie Heartbreak"
        assert mock_generate.call_count == 1

    @patch('tasks.ai.api.generate_text')
    def test_rejects_generic_container_words(self, mock_generate):
        mock_generate.return_value = "Bittersweet Indie Mix"

        result = get_ai_playlist_name(
            "Indie", "theme", "melancholic solitary lyrics", self._ai_config()
        )

        assert result is None

    @patch('tasks.ai.api.generate_text')
    def test_retries_redundant_human_filler_and_combined_moods(
        self, mock_generate
    ):
        mock_generate.side_effect = ["Human Struggle", "Sad & Calm", "Sad"]

        result = get_ai_playlist_name(
            "Acoustic", "mood", "melancholic lyrics", self._ai_config()
        )

        assert result == "Sad Acoustic"
        assert mock_generate.call_count == 3

    @patch('tasks.ai.api.generate_text')
    def test_function_is_composed_after_the_genre(self, mock_generate):
        mock_generate.return_value = "Dance"

        result = get_ai_playlist_name(
            "Electronic", "function", "energetic danceable music", self._ai_config()
        )

        assert result == "Electronic Dance"

    @patch('tasks.ai.api.generate_text')
    def test_mood_is_composed_before_the_genre(self, mock_generate):
        mock_generate.return_value = "Happy"

        assert get_ai_playlist_name(
            "Jazz", "mood", "upbeat joyful music", self._ai_config()
        ) == "Happy Jazz"

    @patch('tasks.ai.api.generate_text')
    def test_theme_is_composed_after_the_genre(self, mock_generate):
        mock_generate.return_value = "Heartache"

        assert get_ai_playlist_name(
            "R&B", "theme", "romantic lyrics about sadness", self._ai_config()
        ) == "R&B Heartache"

    @patch('tasks.ai.api.generate_text')
    def test_relationship_is_composed_after_genre(self, mock_generate):
        mock_generate.return_value = "Heartbreak"

        assert get_ai_playlist_name(
            "Soul",
            "relationship",
            "melancholic lyrics; romantic lyrics",
            self._ai_config(),
        ) == "Soul Heartbreak"

    @patch('tasks.ai.api.generate_text')
    def test_multiline_alternatives_yield_the_first_valid_concept(self, mock_generate):
        mock_generate.return_value = "Melancholy Folk\nCalm Folk"

        result = get_ai_playlist_name(
            "Folk", "mood", "melancholic peaceful lyrics", self._ai_config()
        )

        assert result == "Melancholy Folk"
        assert mock_generate.call_count == 1

    @patch('tasks.ai.api.generate_text')
    def test_function_retries_gerunds_until_it_gets_a_category_noun(self, mock_generate):
        mock_generate.side_effect = [
            "Dancing",
            "Clubbing",
            "Dance",
        ]

        result = get_ai_playlist_name(
            "Electronic", "function", "energetic danceable music", self._ai_config()
        )

        assert result == "Electronic Dance"
        assert mock_generate.call_count == 3
        retry_prompt = mock_generate.call_args.args[0]
        assert "Already rejected: Dancing, Clubbing" in retry_prompt

    @patch('tasks.ai.api.generate_text')
    def test_function_rejects_a_redundant_descriptive_phrase(self, mock_generate):
        mock_generate.side_effect = ["Workout Energy", "Workout"]

        result = get_ai_playlist_name(
            "Electronic", "function", "energetic danceable music", self._ai_config()
        )

        assert result == "Electronic Workout"
        assert mock_generate.call_count == 2

    @patch('tasks.ai.api.generate_text')
    def test_function_rejects_a_bare_verb(self, mock_generate):
        mock_generate.side_effect = ["Relax", "Relaxation"]

        result = get_ai_playlist_name(
            "Jazz", "function", "calm relaxed instrumental listening", self._ai_config()
        )

        assert result == "Jazz Relaxation"

    @patch('tasks.ai.api.generate_text')
    def test_function_rejects_a_copied_sound_descriptor(self, mock_generate):
        mock_generate.side_effect = ["Energy", "Workout"]

        result = get_ai_playlist_name(
            "Electronic", "function", "energetic danceable music", self._ai_config()
        )

        assert result == "Electronic Workout"

    @patch('tasks.ai.api.generate_text')
    def test_function_rejects_a_vague_movement_label(self, mock_generate):
        mock_generate.side_effect = ["Movement", "Celebration"]

        result = get_ai_playlist_name(
            "Hip-Hop", "function", "upbeat dance-focused music", self._ai_config()
        )

        assert result == "Hip-Hop Celebration"

    @patch('tasks.ai.api.generate_text')
    def test_function_rejects_words_that_read_badly_after_the_genre(
        self, mock_generate
    ):
        mock_generate.side_effect = ["Work", "Friends", "Rest", "Relaxation"]

        result = get_ai_playlist_name(
            "House", "function", "energetic danceable music", self._ai_config()
        )

        assert result is None
        assert mock_generate.call_count == 3

    @patch('tasks.ai.api.generate_text')
    def test_function_rejects_people_and_exercise_as_playlist_purposes(
        self, mock_generate
    ):
        mock_generate.side_effect = ["People", "Exercise", "Party"]

        result = get_ai_playlist_name(
            "Pop", "function", "upbeat dance-focused music", self._ai_config()
        )

        assert result == "Pop Party"
        assert mock_generate.call_count == 3

    @patch('tasks.ai.api.generate_text')
    def test_instrumental_title_must_end_with_instrumentals(self, mock_generate):
        mock_generate.side_effect = [
            "Background",
            "Relaxation",
        ]

        result = get_ai_playlist_name(
            "Ambient",
            "function",
            "calm relaxed instrumental listening",
            self._ai_config(),
            instrumental=True,
        )

        assert result == "Ambient Relaxation Instrumentals"

    @patch('tasks.ai.api.generate_text')
    def test_instrumental_concept_cannot_duplicate_the_generated_suffix(
        self, mock_generate
    ):
        mock_generate.side_effect = ["Happy Instrumentals", "Happy"]

        result = get_ai_playlist_name(
            "Jazz",
            "mood",
            "upbeat joyful instrumental music",
            self._ai_config(),
            instrumental=True,
        )

        assert result == "Happy Jazz Instrumentals"
        assert mock_generate.call_count == 2

    @patch('tasks.ai.api.generate_text')
    def test_theme_word_ending_in_ing_is_not_rejected_as_a_gerund(self, mock_generate):
        mock_generate.return_value = "Longing"

        assert get_ai_playlist_name(
            "Acoustic", "theme", "solitary lyrics about longing", self._ai_config()
        ) == "Acoustic Longing"

    @patch('tasks.ai.api.generate_text')
    def test_taken_name_is_rejected_case_insensitively(self, mock_generate):
        mock_generate.side_effect = ["Dance", "Party"]

        result = get_ai_playlist_name(
            "Electronic",
            "function",
            "joyful dance-focused music",
            self._ai_config(),
            avoid_names=["Electronic Dance"],
        )

        assert result == "Electronic Party"

    @patch('tasks.ai.api.generate_text')
    def test_taken_automatic_playlist_concept_is_rejected(self, mock_generate):
        mock_generate.side_effect = ["Heartbreak", "Healing"]

        result = get_ai_playlist_name(
            "Pop",
            "relationship",
            "romantic lyrics with a melancholic emotional tone",
            self._ai_config(),
            avoid_names=["Pop Heartbreak_automatic"],
        )

        assert result == "Pop Healing"

    @patch('tasks.ai.api.generate_text')
    def test_reuses_neither_a_concept_nor_only_its_genre_variant(
        self, mock_generate
    ):
        mock_generate.side_effect = ["Dance Party", "Party"]

        result = get_ai_playlist_name(
            "Hip-Hop",
            "function",
            "upbeat dance-focused music",
            self._ai_config(),
            avoid_names=["Electronic Dance"],
        )

        assert result == "Hip-Hop Party"

    @patch('tasks.ai.api.generate_text')
    def test_mood_and_theme_reject_descriptive_phrases(self, mock_generate):
        mock_generate.side_effect = ["Sad Reflections", "Sad"]

        result = get_ai_playlist_name(
            "Acoustic", "mood", "melancholic somber music", self._ai_config()
        )

        assert result == "Sad Acoustic"

    @patch('tasks.ai.api.generate_text')
    def test_mood_rejects_an_invented_subgenre(self, mock_generate):
        mock_generate.side_effect = ["Swing Jazz", "Happy Jazz"]

        result = get_ai_playlist_name(
            "Jazz", "mood", "upbeat joyful instrumental music", self._ai_config()
        )

        assert result == "Happy Jazz"

    def test_prompt_is_compact_and_contains_no_song_list_placeholder(self):
        assert len(playlist_concept_prompt_template) < 500
        assert "{genre}" in playlist_concept_prompt_template
        assert "{evidence}" in playlist_concept_prompt_template
        assert "{dimension_rule}" in playlist_concept_prompt_template
        assert "{avoid_rule}" in playlist_concept_prompt_template
        assert "Allowed titles" not in playlist_concept_prompt_template
        assert "song_list_sample" not in playlist_concept_prompt_template
        assert "Examples:" not in playlist_concept_prompt_template
        assert "Use one ordinary word" in playlist_concept_prompt_template

    @patch('tasks.ai.api.generate_text')
    def test_trailing_newline_from_the_provider_still_names_the_playlist(
        self, mock_generate
    ):
        mock_generate.return_value = "Serene\n"

        result = get_ai_playlist_name(
            "Ambient", "mood", "peaceful, emotionally still lyrics", self._ai_config()
        )

        assert result == "Serene Ambient"
        assert mock_generate.call_count == 1

    @patch('tasks.ai.api.generate_text')
    def test_candidate_list_keeps_the_first_word_that_passes(self, mock_generate):
        mock_generate.return_value = "vibes, mix, Serene, Calm"

        result = get_ai_playlist_name(
            "Ambient", "mood", "peaceful, emotionally still lyrics", self._ai_config()
        )

        assert result == "Serene Ambient"
        assert mock_generate.call_count == 1

    @patch('tasks.ai.api.generate_text')
    def test_candidate_list_survives_numbering_and_a_lead_in(self, mock_generate):
        mock_generate.return_value = "Here are 10 words: 1. mix, 2. Serene, 3. Calm"

        assert get_ai_playlist_name(
            "Ambient", "mood", "peaceful, emotionally still lyrics", self._ai_config()
        ) == "Serene Ambient"

    @patch('tasks.ai.api.generate_text')
    def test_provider_error_is_retried_instead_of_aborting_naming(self, mock_generate):
        mock_generate.side_effect = [
            "Error: Gemini returned no content.",
            "Serene",
        ]

        result = get_ai_playlist_name(
            "Ambient", "mood", "peaceful, emotionally still lyrics", self._ai_config()
        )

        assert result == "Serene Ambient"
        assert mock_generate.call_count == 2

    @patch('tasks.ai.api.generate_text')
    def test_disabled_provider_stops_naming_without_retrying(self, mock_generate):
        mock_generate.return_value = "AI Naming Skipped"

        result = get_ai_playlist_name(
            "Ambient", "mood", "peaceful, emotionally still lyrics", self._ai_config()
        )

        assert result is None
        assert mock_generate.call_count == 1

    @patch('tasks.ai.api.generate_text')
    def test_stem_collision_is_dropped_only_after_every_attempt_is_spent(
        self, mock_generate
    ):
        mock_generate.return_value = "Memories"

        result = get_ai_playlist_name(
            "Classic Rock",
            "theme",
            "lyrics looking back on memories",
            self._ai_config(),
            avoid_names=["Folk Memory"],
        )

        assert result == "Classic Rock Memories"

    @patch('tasks.ai.api.generate_text')
    def test_naming_sends_no_output_token_cap_on_any_attempt(self, mock_generate):
        mock_generate.side_effect = ["Juxtaposition", "Irony", "Bittersweet"]

        result = get_ai_playlist_name(
            "Rock",
            "contrast",
            "melancholic lyrics contrasted with upbeat music",
            self._ai_config(),
        )

        assert result == "Bittersweet Rock"
        assert mock_generate.call_count == 3
        for call in mock_generate.call_args_list:
            assert "max_tokens" not in call.kwargs

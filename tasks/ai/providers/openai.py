# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""OpenAI-compatible client (OpenAI, OpenRouter, Ollama) for the playlist AI.

The HTTP backend dispatched from ``tasks.ai.api`` for every non-SDK provider.
generate_text streams SSE completions; fill_form and fill_form_ollama ask for one
JSON answer held to a schema and return its text.

Main Features:
* Detects Ollama vs OpenAI shape from the URL, adds OpenRouter referer headers, and strips <think>/[/INST] reasoning tags from streamed output; an Ollama /api/chat URL is mapped to its /api/generate sibling.
* Asks the provider's own /models list once per model: when it marks reasoning as mandatory, sends the lowest supported effort and a larger token limit; no information keeps the default request.
* Robust 400 fallbacks: retries without reasoning_effort (caching rejecting models), swaps max_tokens->max_completion_tokens, and cycles DeepSeek thinking-off forms; all failures return a generic error, never a traceback, and only a 404 names the model and the address to check.
* A server that cannot force the schema gets the same prompt without it; the refusal is remembered per model.
* A login written in the server URL is logged as ``***``, in messages, tracebacks and httpx's own request line; the request itself is unchanged.
"""

import json
import logging
import math
import os
import re
import time
from typing import Dict, Iterator, List, Optional, Tuple

import httpx
import requests

import config

logger = logging.getLogger(__name__)

THINK_END_TAG = "</think>"

_OLLAMA_GENERATE_PATH = "/api/generate"
_OLLAMA_CHAT_PATH = "/api/chat"
_CHAT_COMPLETIONS_PATH = "/chat/completions"

_DEFAULT_OUTPUT_TOKENS = 8000
_REASONING_EFFORTS_LOWEST_FIRST = ("minimal", "low", "medium", "high", "xhigh", "max")
_DEEPSEEK_THINKING_OFF_FORMS = (
    {"thinking": {"type": "disabled"}},
    {"thinking": "none"},
    {"thinking_mode": "non_think"},
    {},
)
_MODEL_LOOKUP_TIMEOUT_SECONDS = 5
_MODEL_LOOKUP_RETRY_SECONDS = 60

_MODELS_REJECTING_REASONING = set()
_MODELS_REJECTING_SHAPE = set()
_MODEL_ENTRIES = {}

_URL_LOGIN_RE = re.compile(r"://(?:(?!://)\S)*@")
_SHAPE_REFUSED_CODES = (400, 422, 500, 501)
_SHAPE_REFUSED_RE = re.compile(r"response[ _]format|schema|grammar|structured", re.IGNORECASE)


def hide_url_password(text: str) -> str:
    return _URL_LOGIN_RE.sub("://***@", text)


class _HideUrlPassword(logging.Filter):
    def filter(self, record):
        message = record.getMessage()
        hidden = hide_url_password(message)
        if hidden != message:
            record.msg, record.args = hidden, None
        if record.exc_info and not record.exc_text:
            record.exc_text = hide_url_password(
                logging.Formatter().formatException(record.exc_info)
            )
        return True


for _url_logger in (logger, logging.getLogger("httpx")):
    _url_logger.addFilter(_HideUrlPassword())


def _is_ollama_format_url(server_url: str) -> bool:
    s = server_url.lower()
    return _OLLAMA_GENERATE_PATH in s or _OLLAMA_CHAT_PATH in s


def _ollama_generate_url(ollama_url: str) -> str:
    if not _is_ollama_format_url(ollama_url):
        return ollama_url.rstrip("/") + _OLLAMA_GENERATE_PATH
    return re.sub(
        re.escape(_OLLAMA_CHAT_PATH), _OLLAMA_GENERATE_PATH, ollama_url, flags=re.IGNORECASE
    )


def _build_openai_headers(api_key: str, server_url: str) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key != "no-key-needed":
        headers["Authorization"] = f"Bearer {api_key}"
    if "openrouter" in server_url.lower():
        headers["HTTP-Referer"] = "https://github.com/NeptuneHub/AudioMuse-AI"
        headers["X-Title"] = "AudioMuse-AI"
    return headers


def _model_entry(server_url: str, model_name: str, headers: Dict[str, str]) -> Dict:
    chat_url = server_url.strip().rstrip("/")
    if not chat_url.lower().endswith(_CHAT_COMPLETIONS_PATH):
        return {}
    key = (chat_url, model_name)
    entry, valid_until = _MODEL_ENTRIES.get(key, ({}, 0.0))
    if time.monotonic() < valid_until:
        return entry

    models_url = chat_url[: -len(_CHAT_COMPLETIONS_PATH)] + "/models"
    entry, lifetime = {}, _MODEL_LOOKUP_RETRY_SECONDS
    try:
        response = requests.get(
            models_url, headers=headers, timeout=_MODEL_LOOKUP_TIMEOUT_SECONDS
        )
        if not response.ok:
            raise requests.HTTPError(f"HTTP {response.status_code}")
        body = response.json()
        models = body.get("data") if isinstance(body, dict) else body
        for model in models or []:
            if isinstance(model, dict) and model.get("id") == model_name:
                entry = model
                break
        lifetime = math.inf
    except Exception:
        logger.warning(
            "Could not read the model list of the AI provider; sending the default AI request",
            exc_info=True,
        )
    _MODEL_ENTRIES[key] = (entry, time.monotonic() + lifetime)
    return entry


def _reasoning_request(entry: Dict, out_tokens: int) -> Tuple[Optional[str], int]:
    reasoning = entry.get("reasoning")
    if not isinstance(reasoning, dict) or reasoning.get("mandatory") is not True:
        return "none", out_tokens
    supported = reasoning.get("supported_efforts")
    if not isinstance(supported, list):
        supported = []
    effort = next((e for e in _REASONING_EFFORTS_LOWEST_FIRST if e in supported), None)
    return effort, max(out_tokens, _DEFAULT_OUTPUT_TOKENS)


def generate_text(
    server_url: str,
    model_name: str,
    full_prompt: str,
    api_key: str = "no-key-needed",
    *,
    skip_delay: bool = False,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> str:
    is_ollama_format = _is_ollama_format_url(server_url)
    is_openai_format = not is_ollama_format
    provider_label = "Ollama" if is_ollama_format else "OpenAI/OpenRouter"
    if is_ollama_format:
        server_url = _ollama_generate_url(server_url)

    headers = _build_openai_headers(api_key, server_url)

    temp = 0.7 if temperature is None else float(temperature)
    out_tokens = _DEFAULT_OUTPUT_TOKENS if max_tokens is None else int(max_tokens)

    is_deepseek = "deepseek" in (model_name or "").lower()

    if is_openai_format:
        effort = "low"
        if not is_deepseek:
            effort, out_tokens = _reasoning_request(
                _model_entry(server_url, model_name, headers), out_tokens
            )
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": full_prompt}],
            "stream": True,
            "temperature": temp,
            "max_tokens": out_tokens,
        }
        if effort and model_name not in _MODELS_REJECTING_REASONING:
            payload["reasoning_effort"] = effort
    else:
        payload = {
            "model": model_name,
            "prompt": full_prompt,
            "stream": True,
            "options": {"num_predict": out_tokens, "temperature": temp},
            "think": False,
        }

    max_retries = 3
    base_delay = 5
    tried_aggressive_fallback = False
    tried_ultra_minimal_fallback = False

    for attempt in range(max_retries + 1):
        try:
            if is_openai_format and attempt == 0 and not skip_delay:
                openai_call_delay = int(os.environ.get("OPENAI_API_CALL_DELAY_SECONDS", "7"))
                if openai_call_delay > 0:
                    logger.debug(
                        "Waiting for %ss before OpenAI/OpenRouter API call to respect rate limits.",
                        openai_call_delay,
                    )
                    time.sleep(openai_call_delay)

            logger.debug(
                "Starting API call for model '%s' at '%s' (format: %s). Attempt %d/%d",
                model_name,
                server_url,
                "OpenAI" if is_openai_format else "Ollama",
                attempt + 1,
                max_retries + 1,
            )

            response = requests.post(
                server_url, headers=headers, data=json.dumps(payload), stream=True, timeout=960
            )
            response.raise_for_status()
            full_raw_response_content = ""
            raw_sse_lines = []

            for line in response.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8", errors="ignore").strip()
                raw_sse_lines.append(line_str)
                if line_str.startswith(":"):
                    continue
                if line_str.startswith("data: "):
                    line_str = line_str[6:]
                    if line_str == "[DONE]":
                        break
                try:
                    chunk = json.loads(line_str)
                    if is_openai_format:
                        if "choices" in chunk and len(chunk["choices"]) > 0:
                            choice = chunk["choices"][0]
                            delta = choice.get("delta")
                            if isinstance(delta, dict):
                                content = delta.get("content")
                                if content is not None:
                                    full_raw_response_content += content
                            elif "text" in choice:
                                text = choice.get("text")
                                if text is not None:
                                    full_raw_response_content += text
                            finish_reason = choice.get("finish_reason")
                            if finish_reason == "length":
                                logger.warning("Response truncated due to max_tokens limit")
                                break
                            elif finish_reason in ("stop", "tool_calls", "content_filter", "error"):
                                break
                    else:
                        if "response" in chunk:
                            full_raw_response_content += chunk["response"]
                        if chunk.get("done"):
                            break
                except json.JSONDecodeError:
                    logger.debug("Could not decode JSON line from stream: %s", line_str)
                    continue

            thought_enders = [THINK_END_TAG, "[/INST]", "[/THOUGHT]"]
            extracted_text = full_raw_response_content.strip()
            for end_tag in thought_enders:
                if end_tag in extracted_text:
                    extracted_text = extracted_text.split(end_tag, 1)[-1].strip()

            if extracted_text:
                logger.info(
                    "%s API returned non-empty content (length=%d chars).",
                    provider_label,
                    len(extracted_text),
                )
                return extracted_text
            logger.warning(
                "%s returned empty content (raw response length: %d chars).",
                provider_label,
                len(full_raw_response_content),
            )
            logger.debug(
                "Raw SSE stream metadata: %d lines received; preview suppressed to avoid sensitive data logging.",
                len(raw_sse_lines),
            )
            if attempt < max_retries:
                sleep_time = base_delay * (2**attempt)
                logger.info("Retrying in %s seconds due to empty content...", sleep_time)
                time.sleep(sleep_time)
                continue
            return "Error: AI returned empty content after retries."

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                logger.warning(
                    "Rate limit exceeded (429). Attempt %d/%d", attempt + 1, max_retries + 1
                )
                if attempt < max_retries:
                    sleep_time = base_delay * (2**attempt)
                    logger.info("Retrying in %s seconds...", sleep_time)
                    time.sleep(sleep_time)
                    continue

            if e.response.status_code == 400 and is_openai_format:
                try:
                    error_body = e.response.json()
                    error_obj = error_body.get("error", {})
                    if not isinstance(error_obj, dict):
                        error_obj = {}
                    error_code = error_obj.get("code", "") or ""
                    error_param = error_obj.get("param", "") or ""
                    error_message = (error_obj.get("message", "") or "").lower()
                    if "reasoning_effort" in payload and (
                        error_param == "reasoning_effort" or "reasoning" in error_message
                    ):
                        logger.info("reasoning_effort rejected (400); retrying without it")
                        payload.pop("reasoning_effort", None)
                        _MODELS_REJECTING_REASONING.add(model_name)
                        continue
                    if error_code in ("unsupported_parameter", "unsupported_value"):
                        if not tried_aggressive_fallback:
                            logger.info(
                                "Unsupported parameter detected (code: %s), switching to max_completion_tokens and removing temperature",
                                error_code,
                            )
                            payload.pop("temperature", None)
                            payload.pop("max_tokens", None)
                            payload.pop("reasoning_effort", None)
                            payload["max_completion_tokens"] = out_tokens
                            tried_aggressive_fallback = True
                            continue
                        elif not tried_ultra_minimal_fallback:
                            logger.info(
                                "Still failing with max_completion_tokens (code: %s), removing it (ultra-minimal mode)",
                                error_code,
                            )
                            payload.pop("max_completion_tokens", None)
                            tried_ultra_minimal_fallback = True
                            continue
                except (json.JSONDecodeError, KeyError, AttributeError):
                    pass

            try:
                error_detail = e.response.text
                logger.exception(
                    "Error calling OpenAI-compatible API. Response body: %s",
                    error_detail,
                )
            except Exception:
                logger.exception("Error calling OpenAI-compatible API")
            return "Error: AI service is currently unavailable."

        except requests.exceptions.RequestException:
            logger.exception("Error calling OpenAI-compatible API")
            return "Error: AI service is currently unavailable."
        except Exception:
            logger.exception(
                "An unexpected error occurred in ai_api_openai.generate_text"
            )
            return "Error: AI service is currently unavailable."

    return "Error: Max retries exceeded."


def _form_answer(ask, model_name: str, log_messages: List[str]) -> Dict:
    timeout = config.AI_REQUEST_TIMEOUT_SECONDS
    log_messages.append(f"Using timeout: {timeout} seconds for the AI request")
    try:
        with httpx.Client(timeout=timeout) as client:
            return {"answer": ask(client) or ""}
    except httpx.TimeoutException:
        logger.warning("The AI request timed out after %s seconds", timeout, exc_info=True)
        return {
            "error": f"Request timed out after {timeout} seconds. Increase AI_REQUEST_TIMEOUT_SECONDS for slower hardware or larger models."
        }
    except Exception as problem:
        logger.exception("Error asking the AI to fill in the form")
        if isinstance(problem, httpx.HTTPStatusError) and problem.response.status_code == 404:
            return {
                "error": f"The AI server answered 'not found' (404). Check the model name '{model_name}' and the server address."
            }
        return {"error": "AI service is currently unavailable."}


def _form_requests(
    model_name: str, prompt: str, effort: Optional[str], out_tokens: int
) -> Iterator[Dict]:
    base = {"model": model_name, "messages": [{"role": "user", "content": prompt}]}
    usual = {**base, "temperature": 0, "max_tokens": out_tokens}
    if "deepseek" in model_name.lower():
        yield from ({**usual, **thinking_off} for thinking_off in _DEEPSEEK_THINKING_OFF_FORMS)
        return
    reasoning = {"reasoning_effort": effort} if effort else {}
    if reasoning and model_name not in _MODELS_REJECTING_REASONING:
        yield {**usual, **reasoning}
        _MODELS_REJECTING_REASONING.add(model_name)
    yield usual
    yield {**base, **reasoning, "max_completion_tokens": out_tokens}
    yield {**base, **reasoning}
    if reasoning:
        yield base


def fill_form(
    server_url: str,
    model_name: str,
    api_key: str,
    prompt: str,
    shape: Dict,
    log_messages: List[str],
) -> Dict:
    headers = _build_openai_headers(api_key, server_url)
    entry = {} if "deepseek" in model_name.lower() else _model_entry(server_url, model_name, headers)
    effort, out_tokens = _reasoning_request(entry, config.AI_TOOLCALL_NUM_PREDICT)
    forced = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "request_form", "strict": True, "schema": shape},
        }
    }

    def ask(client):
        shaped = {} if model_name in _MODELS_REJECTING_SHAPE else forced
        for payload in _form_requests(model_name, prompt, effort, out_tokens):
            response = client.post(server_url, headers=headers, json={**payload, **shaped})
            if (
                shaped
                and response.status_code in _SHAPE_REFUSED_CODES
                and _SHAPE_REFUSED_RE.search(response.text)
            ):
                log_messages.append("The AI server cannot force the shape of the form; asking without it")
                _MODELS_REJECTING_SHAPE.add(model_name)
                shaped = {}
                response = client.post(server_url, headers=headers, json=payload)
            if response.status_code != 400:
                break
            log_messages.append("The AI server refused the request (400); asking with fewer settings")
        if shaped and response.status_code == 400:
            response = client.post(server_url, headers=headers, json=payload)
        response.raise_for_status()
        choices = response.json().get("choices") or [{}]
        return (choices[0].get("message") or {}).get("content")

    return _form_answer(ask, model_name, log_messages)


def fill_form_ollama(
    ollama_url: str, model_name: str, prompt: str, shape: Dict, log_messages: List[str]
) -> Dict:
    generate_url = _ollama_generate_url(ollama_url)
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": config.AI_TOOLCALL_TEMPERATURE,
            "top_p": config.AI_TOOLCALL_TOP_P,
            "top_k": config.AI_TOOLCALL_TOP_K,
            "min_p": config.AI_TOOLCALL_MIN_P,
            "num_predict": config.AI_TOOLCALL_NUM_PREDICT,
        },
    }

    def ask(client):
        response = client.post(generate_url, json={**payload, "format": shape})
        if response.status_code in (400, 500):
            log_messages.append("Ollama cannot force the shape of the form; asking without it")
            response = client.post(generate_url, json=payload)
        response.raise_for_status()
        return response.json().get("response")

    return _form_answer(ask, model_name, log_messages)

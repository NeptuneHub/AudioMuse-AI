# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Mistral client for the playlist AI.

One of the per-provider backends dispatched from ``tasks.ai.api``, using the
mistralai SDK. Exposes generate_text and fill_form, which asks for one JSON
answer held to a schema and returns its text.

Main Features:
* fill_form asks once more without the schema when Mistral refuses it.
* Probes for the mistralai SDK at import (is_available) since the package has been quarantined on PyPI; when missing, every call returns a clear "pick another provider" message instead of raising.
* Honors a pre-call delay (env MISTRAL_API_CALL_DELAY_SECONDS, default 7s) and config.AI_REQUEST_TIMEOUT_SECONDS; errors collapse to a generic unavailable message, never a traceback.
"""

import logging
import os
import time
from typing import Dict, List, Optional

import config

logger = logging.getLogger(__name__)

try:
    import mistralai as _mistralai_probe  # noqa: F401

    _MISTRAL_AVAILABLE = True
    _MISTRAL_IMPORT_ERROR = None
except ImportError as _exc:
    _MISTRAL_AVAILABLE = False
    _MISTRAL_IMPORT_ERROR = str(_exc)

_MISTRAL_UNAVAILABLE_MSG = (
    "Error: mistralai SDK is not installed. The package is currently "
    "quarantined on PyPI - pick a different AI provider (Gemini / OpenAI / "
    "Ollama) until the SDK is reinstallable."
)


def is_available() -> bool:
    return _MISTRAL_AVAILABLE


def generate_text(
    api_key: str,
    model_name: str,
    full_prompt: str,
    *,
    skip_delay: bool = False,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> str:
    if not _MISTRAL_AVAILABLE:
        logger.error(
            "Mistral provider selected but SDK is not installed: %s", _MISTRAL_IMPORT_ERROR
        )
        return _MISTRAL_UNAVAILABLE_MSG
    if not api_key or api_key == "YOUR-MISTRAL-API-KEY-HERE":
        return "Error: Mistral API key is missing or empty. Please provide a valid API key."

    try:
        from mistralai import Mistral

        if not skip_delay:
            mistral_call_delay = int(os.environ.get("MISTRAL_API_CALL_DELAY_SECONDS", "7"))
            if mistral_call_delay > 0:
                logger.debug(
                    "Waiting for %ss before mistral API call to respect rate limits.",
                    mistral_call_delay,
                )
                time.sleep(mistral_call_delay)

        client = Mistral(api_key=api_key)
        logger.debug("Starting API call for model '%s'.", model_name)

        complete_kwargs = {
            "model": model_name,
            "temperature": 0.9 if temperature is None else float(temperature),
            "timeout_ms": config.AI_REQUEST_TIMEOUT_SECONDS * 1000,
            "messages": [{"role": "user", "content": full_prompt}],
        }
        if max_tokens is not None:
            complete_kwargs["max_tokens"] = int(max_tokens)
        response = client.chat.complete(**complete_kwargs)

        if response and response.choices[0].message.content:
            extracted_text = response.choices[0].message.content.strip()
            logger.info("Mistral API returned: '%s'", extracted_text)
            return extracted_text
        logger.warning("Mistral returned no content. Raw response: %s", response)
        return "Error: mistral returned no content."

    except Exception:
        logger.exception("Error calling Mistral API")
        return "Error: AI service is currently unavailable."


def fill_form(
    api_key: str, model_name: str, prompt: str, shape: Dict, log_messages: List[str]
) -> Dict:
    if not _MISTRAL_AVAILABLE:
        logger.error(
            "Mistral provider selected but SDK is not installed: %s", _MISTRAL_IMPORT_ERROR
        )
        return {"error": _MISTRAL_UNAVAILABLE_MSG}
    if not api_key or api_key == "YOUR-MISTRAL-API-KEY-HERE":
        return {"error": "Valid Mistral API key required"}
    request = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": config.AI_TOOLCALL_NUM_PREDICT,
        "timeout_ms": config.AI_REQUEST_TIMEOUT_SECONDS * 1000,
    }
    forced = {
        "type": "json_schema",
        "json_schema": {"name": "request_form", "schema_definition": shape, "strict": True},
    }
    try:
        from mistralai import Mistral

        client = Mistral(api_key=api_key)
        try:
            response = client.chat.complete(**request, response_format=forced)
        except Exception as refused:
            if getattr(refused, "status_code", None) not in (400, 422):
                raise
            logger.warning("Mistral refused the shape of the form; asking without it", exc_info=True)
            log_messages.append("Mistral refused the shape of the form; asking without it")
            response = client.chat.complete(**request)
        return {"answer": response.choices[0].message.content or ""}
    except Exception:
        logger.exception("Error asking Mistral to fill in the form")
        return {"error": "Mistral service is currently unavailable."}

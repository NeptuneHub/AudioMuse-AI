# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Google Gemini client for the playlist AI.

One of the per-provider backends dispatched from ``tasks.ai.api``, using the
google-genai SDK. Exposes generate_text for plain naming/brainstorm calls and
fill_form for one JSON answer held to a schema, returned as text.

Main Features:
* fill_form asks once more without the schema when Gemini refuses it as too large.
* generate_text strips the returned text and retries an empty response, which thinking models produce when the token budget goes to thought parts.
* Applies an optional pre-call delay (env GEMINI_API_CALL_DELAY_SECONDS, default 7s) for rate limits; on any SDK error returns a generic "AI service unavailable" string, never a traceback.
"""

import logging
import os
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

EMPTY_RESPONSE_RETRIES = 3


def generate_text(
    api_key: str,
    model_name: str,
    full_prompt: str,
    *,
    skip_delay: bool = False,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> str:
    if not api_key or api_key == "YOUR-GEMINI-API-KEY-HERE":
        return "Error: Gemini API key is missing or empty. Please provide a valid API key."

    try:
        import google.genai as genai

        temp = 0.9 if temperature is None else float(temperature)
        cfg_kwargs = {"temperature": temp}
        if max_tokens is not None:
            cfg_kwargs["max_output_tokens"] = int(max_tokens)

        client = None
        for attempt in range(EMPTY_RESPONSE_RETRIES):
            if not skip_delay:
                gemini_call_delay = int(os.environ.get("GEMINI_API_CALL_DELAY_SECONDS", "7"))
                if gemini_call_delay > 0:
                    logger.debug(
                        "Waiting for %ss before Gemini API call to respect rate limits.",
                        gemini_call_delay,
                    )
                    time.sleep(gemini_call_delay)

            if client is None:
                client = genai.Client(api_key=api_key)
            logger.debug("Starting API call for model '%s'.", model_name)

            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=genai.types.GenerateContentConfig(**cfg_kwargs),
            )

            extracted_text = (getattr(response, "text", None) or "").strip()
            if extracted_text:
                logger.info("Gemini API returned: '%s'", extracted_text)
                return extracted_text
            logger.warning(
                "Gemini returned no content (attempt %d/%d).",
                attempt + 1,
                EMPTY_RESPONSE_RETRIES,
            )

        return "Error: Gemini returned no content."

    except Exception:
        logger.exception("Error calling Gemini API")
        return "Error: AI service is currently unavailable."


def fill_form(
    api_key: str, model_name: str, prompt: str, shape: Dict, log_messages: List[str]
) -> Dict:
    if not api_key or api_key == "YOUR-GEMINI-API-KEY-HERE":
        return {"error": "Valid Gemini API key required"}
    settings = {"response_mime_type": "application/json", "temperature": 0}
    try:
        import google.genai as genai

        client = genai.Client(api_key=api_key)

        def ask(**shaped):
            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai.types.GenerateContentConfig(**settings, **shaped),
            )

        try:
            response = ask(response_json_schema=shape)
        except Exception as refused:
            if getattr(refused, "code", None) != 400:
                raise
            logger.warning("Gemini refused the shape of the form; asking without it", exc_info=True)
            log_messages.append("Gemini refused the shape of the form; asking without it")
            response = ask()
        return {"answer": getattr(response, "text", None) or ""}
    except Exception:
        logger.exception("Error asking Gemini to fill in the form")
        return {"error": "Gemini service is currently unavailable."}

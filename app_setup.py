# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""First-run setup wizard routes, registered on the shared Flask ``app``.

Attaches the ``/setup`` page and ``/api/setup*`` endpoints directly to the app
from ``flask_app`` (no blueprint), persisting configuration through
``tasks.setup_manager`` and triggering a config reload / restart via
``restart_manager``.

Main Features:
* Reads and saves the wizard config (basic server + auth fields plus advanced
  and lyrics-API fields), masking secrets and treating a blank secret as
  "keep the stored value" except where blank has its own meaning.
* Validates enum fields against fixed option sets, tests the media-server
  connection, and lists provider libraries so the wizard can populate itself.
* Hands the Machine Learning Models section, on every open, the band (0 to 4)
  of the library each model's index can find right now: two indexed counts plus
  one directory-header read per index, never an index load, and never a number.
"""

import math
import re
import types
import requests
from flask import request, jsonify, render_template, make_response
import config
from flask_app import app
from tasks.setup_manager import setup_manager
from tasks import instrumental_manager, naming_preview
from tasks.ai import prompts as ai_prompts
from app_auth import (
    check_setup_needed,
    oidc_issuer_from_input,
    oidc_url_problem,
    oidc_auto_callback_url,
    oidc_auto_backchannel_logout_url,
    provider_certificate_problem,
)
from ssrf_guard import validate_outbound_url
import restart_manager
import tasks.mediaserver as mediaserver
from error import error_manager
from error.error_manager import AudioMuseError
from error.error_dictionary import (
    ERR_CONFIG_MEDIASERVER_CREDENTIALS,
    ERR_DB_QUERY,
    ERR_INVALID_REQUEST,
    ERR_MEDIASERVER_AUTH,
    ERR_MEDIASERVER_TEST_FAILED,
    ERR_MEDIASERVER_UNREACHABLE,
    ERR_NAMING_PREVIEW_FAILED,
    ERR_TASK_ENQUEUE_FAILED,
    ERR_TASK_IN_PROGRESS,
    UNKNOWN_ERROR_CODE,
)
from error.responses import json_error, json_exception

BASIC_SERVER_FIELDS = ["MEDIASERVER_TYPE"] + [
    field for fields in config.MEDIASERVER_FIELDS_BY_TYPE.values() for field in fields
]

# Plex account-linking (plex.tv/link) proxy. plex.tv's PIN endpoints send no
# CORS headers, so the browser can't call them directly; these constants back
# the two /api/setup/plex/pin routes that proxy the request server-side.
PLEX_PIN_API_BASE = "https://plex.tv/api/v2/pins"
PLEX_PIN_PRODUCT = "AudioMuse-AI"
# (connect, read) rather than a single 30s figure: the browser polls the GET
# route every ~1.5s, and gunicorn here runs a single worker with a handful of
# threads (see deployment/supervisord.conf), so a slow/unreachable plex.tv
# must give up its thread quickly or it starves every other request in the app.
PLEX_PIN_TIMEOUT = (10, 25)


def _plex_pin_headers(client_id):
    return {
        "Accept": "application/json",
        "X-Plex-Product": PLEX_PIN_PRODUCT,
        "X-Plex-Version": str(config.APP_VERSION or ""),
        "X-Plex-Client-Identifier": client_id,
        "X-Plex-Device-Name": PLEX_PIN_PRODUCT,
    }


OIDC_FIELDS = [
    "OIDC_ENABLED",
    "OIDC_ISSUER_URL",
    "OIDC_CLIENT_ID",
    "OIDC_CLIENT_SECRET",
    "OIDC_SCOPES",
    "OIDC_USERNAME_CLAIM",
    "OIDC_GROUPS_CLAIM",
    "OIDC_USER_GROUP",
    "OIDC_ADMIN_GROUP",
    "OIDC_BUTTON_LABEL",
    "OIDC_REDIRECT_URI",
    "OIDC_VERIFY_TLS",
    "OIDC_CA_CERT",
]
AUTH_FIELDS = [
    "AUTH_ENABLED", "AUDIOMUSE_USER", "AUDIOMUSE_PASSWORD", "API_TOKEN", "JWT_SECRET",
] + OIDC_FIELDS
SECRET_FIELDS = {
    "AUDIOMUSE_PASSWORD",
    "API_TOKEN",
    "OIDC_CLIENT_SECRET",
    "JELLYFIN_TOKEN",
    "EMBY_TOKEN",
    "NAVIDROME_PASSWORD",
    "NAVIDROME_API_KEY",
    "PLEX_TOKEN",
    "JWT_SECRET",
    "LYRICS_API_1_APIKEY_VALUE",
    "LYRICS_API_2_APIKEY_VALUE",
}
SECRET_PLACEHOLDER = '********'
# Secrets whose own blank-handling lives elsewhere: AUDIOMUSE_PASSWORD goes
# through the admin-user path, JWT_SECRET blank means "auto-generate". Every
# other secret treats a blank submission as "keep the stored value".
BLANK_KEEP_EXCLUDED_SECRETS = {"AUDIOMUSE_PASSWORD", "JWT_SECRET"}
BASIC_FIELDS = set(BASIC_SERVER_FIELDS + AUTH_FIELDS)

LYRICS_API_CONFIG_FIELDS = [
    'LYRICS_API_1_URL_TEMPLATE',
    'LYRICS_API_1_ARTIST_PARAM',
    'LYRICS_API_1_TITLE_PARAM',
    'LYRICS_API_1_LYRICS_FIELD',
    'LYRICS_API_1_APIKEY_PARAM',
    'LYRICS_API_1_APIKEY_VALUE',
    'LYRICS_API_1_TIMEOUT',
    'LYRICS_API_2_URL_TEMPLATE',
    'LYRICS_API_2_ARTIST_PARAM',
    'LYRICS_API_2_TITLE_PARAM',
    'LYRICS_API_2_LYRICS_FIELD',
    'LYRICS_API_2_APIKEY_PARAM',
    'LYRICS_API_2_APIKEY_VALUE',
    'LYRICS_API_2_TIMEOUT',
]

AI_PROMPT_CONFIG_FIELDS = [
    'AI_NAMING_PROMPT_MODE',
    'AI_NAMING_TITLE_PROMPT',
]
AI_TITLE_PROMPT_MAX_CHARS = 20000
AI_PROMPT_EXAMPLE_SONGS = (
    ('', 'Song 1', 'Artist A'),
    ('', 'Song 2', 'Artist B'),
    ('', 'Song 3', 'Artist C'),
)

# Advanced fields whose value must be one of a fixed set. The wizard renders
# these as <select> dropdowns and the save path normalizes the value to the
# canonical casing so legacy free-text entries (e.g. "DBSCAN") are cleaned up.
ENUM_FIELD_OPTIONS = {
    'AI_MODEL_PROVIDER': ['NONE', 'OLLAMA', 'OPENAI', 'GEMINI', 'MISTRAL'],
    'CLUSTER_ALGORITHM': ['kmeans', 'dbscan', 'gmm', 'spectral'],
    'AI_NAMING_PROMPT_MODE': ['concept', 'title'],
    'INSTRUMENTAL_FILTER_DEFAULT': list(instrumental_manager.MODES),
    'PATH_DISTANCE_METRIC': ['angular', 'euclidean'],
    'IVF_METRIC': ['angular', 'euclidean', 'dot'],
}

HIDDEN_ADVANCED_FIELDS = {
    # Internal vocabularies and derived/runtime state that are not settings at
    # all. They are already in SETUP_BOOTSTRAP_EXCLUDED_KEYS or recomputed on
    # every import, so editing them in the wizard changes nothing while making
    # the advanced list look like they are tunable.
    'QUEUE_BLOCKING_TASK_TYPES',
    'CLAP_SAE_ALPHA_STEPS',
    'MEDIASERVER_CONFIG_KEYS',
    'APP_CONFIG_RUNTIME_KEYS',
    'OIDC_REVOCATION_KEY_PREFIX',
    'SESSION_REVOKED_KEY_PREFIX',
    'APP_CONFIG_RUNTIME_KEY_PREFIXES',
    'QUEUE_CONTROL_ACTION_WINDOW_SECONDS',
    'DB_OVERRIDES_LOADED',
    'DB_DEFAULT_SERVER_PROJECTED',
    # Filesystem locations of bundled data and installed code. They follow the
    # build layout (bundle root, APP_DATA_DIR) and pointing them elsewhere from
    # the browser only breaks the install, so they are never user-editable.
    'GENRE_SUBGENRE_FILE',
    'PLUGINS_DIR',
    'EMBEDDING_MODEL_PATH',
    'PREDICTION_MODEL_PATH',
    'CLAP_AUDIO_MODEL_PATH',
    'CLAP_TEXT_MODEL_PATH',
    'CLAP_SAE_ENCODER_PATH',
    'CLAP_SAE_MODEL_PATH',
    'CLAP_SAE_CONCEPTS_PATH',
    'BEAT_THIS_MODEL_PATH',
    'DURATION_TOLERANCE_SECONDS',
    'FPCALC_BINARY',
    'CHROMAPRINT_MAX_ALIGN_OFFSET',
    'CHROMAPRINT_MIN_OVERLAP',
    'AI_BRAINSTORM_GENRE_SCORE_THRESHOLD',
    'AI_BRAINSTORM_LYRIC_THEMES_MAX',
    'AI_BRAINSTORM_POOL_FLOOR',
    'AI_BRAINSTORM_RELAX_YEAR_PAD',
    'AI_BRAINSTORM_SEED_ARTISTS_MAX',
    'AI_BRAINSTORM_SIMILAR_ARTISTS_PER_SEED',
    'AI_BRAINSTORM_SOUND_DESCRIPTIONS_MAX',
    'AI_BRAINSTORM_USE_ARTIST_SEEDS',
    'AI_FALLBACK_GENRES',
    'AI_NAMING_CANDIDATES',
    'AI_NAMING_MAX_ATTEMPTS',
    'AUDIOMUSE_CONTROL_HOST',
    'AUDIOMUSE_CONTROL_PORT',
    'AUDIOMUSE_CONTROL_SOCKET',
    'AUDIOMUSE_PLATFORM',
    'DATABASE_URL',
    'DATABASE_TYPE',
    'POSTGRES_USER',
    'POSTGRES_PASSWORD',
    'POSTGRES_HOST',
    'POSTGRES_PORT',
    'POSTGRES_DB',
    'MEDIASERVER_FIELDS_BY_TYPE',
    'MEDIASERVER_OBSOLETE_FIELDS_BY_TYPE',
    'MEDIASERVER_CRED_KEY_BY_FIELD',
    'SETUP_BOOTSTRAP_EXCLUDED_KEYS',
    # Per-endpoint result-count defaults. Each search page renders one of them into
    # its count input's value= attribute, so they ARE the UI's starting number, and
    # they are also the fallback for a direct API call that sends no count. Hidden
    # here and excluded in SETUP_BOOTSTRAP_EXCLUDED_KEYS so they stay env-only: see
    # the comment there for why half-hiding one would strand it beyond any reach.
    'SIMILARITY_DEFAULT_N_RESULTS',
    'ARTIST_SIMILARITY_DEFAULT_N_RESULTS',
    'CLAP_SEARCH_DEFAULT_LIMIT',
    'RECORDING_SEARCH_DEFAULT_N_RESULTS',
    'RECORDING_SEARCH_RECORD_SECONDS',
    'RECORDING_SEARCH_MAX_CLIP_SECONDS',
    'RECORDING_SEARCH_MAX_UPLOAD_MB',
    'RECORDING_SEARCH_TARGET_LEVEL_DB',
    'RECORDING_SEARCH_WARMUP_DURATION',
    'FLASK_BUILTIN_HTTPS',
    'FLASK_HTTPS_CERT_DIR',
    'NEURAL_FINGERPRINT_MODEL_PATH',
    'NEURAL_FINGERPRINT_CODEBOOK_PATH',
    'NEURAL_FINGERPRINT_NPROBE',
    'NEURAL_FINGERPRINT_TRAIN_ROWS',
    'NEURAL_FINGERPRINT_RETRAIN_GROWTH',
    'NEURAL_FINGERPRINT_MIN_SCORE',
    'NEURAL_FINGERPRINT_MIN_LEAD',
    'NEURAL_FINGERPRINT_INDEX_STRIDE',
    'NEURAL_FINGERPRINT_QUERY_THREADS',
    'NEURAL_FINGERPRINT_CACHE_MB',
    'LYRICS_AXES_DEFAULT_LIMIT',
    'LYRICS_TEXT_DEFAULT_LIMIT',
    'SEM_GROVE_DEFAULT_LIMIT',
    'MOOD_LABELS',
    'APP_VERSION',
    'TEMP_DIR',
    'APP_DATA_DIR',
    'COREML_MODEL_CACHE_DIR',
    'CLAP_AUDIO_FMAX',
    'CLAP_AUDIO_FMIN',
    'CLAP_AUDIO_HOP_LENGTH',
    'CLAP_AUDIO_MEL_TRANSPOSE',
    'CLAP_AUDIO_N_FFT',
    'CLAP_AUDIO_N_MELS',
    'CLAP_CATEGORY_WEIGHTS',
    'CLAP_CATEGORY_WEIGHTS_DEFAULT',
    'CLAP_EMBEDDING_DIMENSION',
    'CLAP_OTHER_FEATURES_CACHE_DIR',
    'CLAP_OTHER_FEATURES_CACHE_FILE',
    'EMBEDDING_DIMENSION',
    'INDEX_NAME',
    'IVF_DISK_CACHE_DIR',
    'IVF_QUERY_PARALLEL_MIN_VECTORS',
    'LYRICS_WHISPER_MODEL_DIR',
    'MINIBATCH_KMEANS_PROCESSING_BATCH_SIZE',
    'OTHER_FEATURE_PREDOMINANCE_THRESHOLD_FOR_PURITY',
    'PROBE_TOP_PLAYED_LIMIT',
    'MIGRATION_MAX_COLLISION_DETAILS',
    'MIGRATION_UNMATCHED_ALBUMS_PAYLOAD_LIMIT',
    'VOICE_VOCAB',
    'MOOD_CENTROIDS_FILE',
    'OTHER_FEATURE_LABELS',
    'STRATIFIED_GENRES',
    'TASK_STATUS_FAIL',
    'TASK_STATUS_FAILURE',
    'TASK_STATUS_LIVE',
    'TASK_STATUS_NEW',
    'TASK_STATUS_PENDING',
    'TASK_STATUS_PROGRESS',
    'TASK_STATUS_REVOKED',
    'TASK_STATUS_RUNNING',
    'TASK_STATUS_STARTED',
    'TASK_STATUS_SUCCESS',
    'TASK_STATUS_TERMINAL',
    'TEMPO_MAX_BPM',
    'TEMPO_MIN_BPM',
    'USE_MINIBATCH_KMEANS',
    'JWT_SECRET',
    'HEADERS',
    'LYRICS_DEFAULT_SAMPLE_RATE',
    'LYRICS_DEFAULT_SEGMENT_DURATION',
    'LYRICS_DEFAULT_TOPIC_EMBEDDING_CACHE_DIR',
    'LYRICS_DEFAULT_TOPIC_EMBEDDING_MODEL',
    'LYRICS_EMBEDDING_DIMENSION',
    'LYRICS_GTE_MAX_TOKENS',
    'LYRICS_INSTRUMENTAL_AXIS_FILL',
    'LYRICS_INSTRUMENTAL_EMBEDDING',
    'LYRICS_MAX_SONGS_TO_ANALYZE',
    'LYRICS_MODEL_DIR',
    'LYRICS_SUPPORTED_AUDIO_EXTENSIONS',
    'LYRICS_VAD_MIN_SILENCE_MS',
    'LYRICS_VAD_MIN_SPEECH_MS',
    'LYRICS_VAD_NEG_THRESHOLD',
    'LYRICS_VAD_RETRY_FLOOR',
    'LYRICS_VAD_SPEECH_PAD_MS',
    'LYRICS_VAD_THRESHOLD',
    # Undocumented internals / quality gates that leaked into the wizard
    'RADIUS_INSTRUMENTATION',
    'ENERGY_MIN',
    'ENERGY_MAX',
    'CLAP_TOP_QUERIES_COUNT',
    'CLAP_TEXT_SEARCH_WARMUP_DURATION',
    'ALCHEMY_PLAYLIST_MAX_SONGS',
    'ALCHEMY_PLAYLIST_MAX_CENTROIDS',
    'ALCHEMY_MAX_ANCHOR_POINTS',
    'ALCHEMY_ANCHOR_MAX_STORED_POINTS',
    'ALCHEMY_SUBTRACT_DISTANCE_ANGULAR',
    'ALCHEMY_SUBTRACT_DISTANCE_EUCLIDEAN',
    # Worker / queue / batch-orchestration infra knobs (operator-level)
    'QUEUE_POLL_INTERVAL_SECONDS',
    'QUEUE_MAX_ATTEMPTS',
    'QUEUE_MAX_JOBS',
    'QUEUE_MAX_JOBS_HIGH',
    'QUEUE_ORPHAN_SCAN_SECONDS',
    'QUEUE_ORPHAN_GRACE_SECONDS',
    'QUEUE_RETENTION_SCAN_SECONDS',
    'QUEUE_KEEPALIVE_IDLE_SECONDS',
    'QUEUE_KEEPALIVE_INTERVAL_SECONDS',
    'QUEUE_KEEPALIVE_COUNT',
    'QUEUE_KILL_GRACE_SECONDS',
    'QUEUE_SECRET_KWARGS',
    'QUEUE_SHARED_CACHE_MAX_BYTES',
    'QUEUE_RECONNECT_DELAY_SECONDS',
    'QUEUE_INLINE_STALE_SECONDS',
    'QUEUE_CONTROL_ADVISORY_TIMEOUT_SECONDS',
    'QUEUE_CONTROL_POLL_INTERVAL_SECONDS',
    'QUEUE_WEDGED_MAIN_TASK_MINUTES',
    'QUEUE_WEDGED_ESCALATE_FACTOR',
    'QUEUE_RETRY_BASE_SECONDS',
    'QUEUE_RETRY_MAX_SECONDS',
    'QUEUE_CANCEL_CHECK_SECONDS',
    'CHROMAPRINT_INHERIT_BATCH_SIZE',
    'CONTROL_IPC_TIMEOUT_SECONDS',
    'AUDIO_MUSE_LISTENER_ID',
    'SUPERVISORCTL_CMD',
    'SUPERVISOR_CONF',
    'DISABLE_FLASK_RESTART',
    'FLASK_BIND_PORT',
    'FLASK_LOCAL_URL',
    'FLASK_READY_TIMEOUT_SECONDS',
    'QUEUE_CONTROL_TIMEOUT_SECONDS',
    'QUEUE_MAX_ERRORS_KEPT',
    'MAX_QUEUED_ANALYSIS_JOBS',
    'REBUILD_INDEX_BATCH_SIZE',
    'AUDIO_LOAD_TIMEOUT',
    'ITERATIONS_PER_BATCH_JOB',
    'MAX_CONCURRENT_BATCH_JOBS',
    'CLUSTERING_MAX_FAILED_BATCHES',
    # Pathfinding internals
    'PATH_AVG_JUMP_SAMPLE_SIZE',
    'PATH_CANDIDATES_PER_STEP',
    'PATH_LCORE_MULTIPLIER',
    # The clustering naming style and its title prompt are edited in the dedicated
    # AI Prompt section, so they are kept out of the generic advanced list.
    'AI_NAMING_PROMPT_MODE',
    'AI_NAMING_TITLE_PROMPT',
    # Lyrics API config fields are handled by the dedicated /api/setup/lyrics-api routes
    'LYRICS_API_1_URL_TEMPLATE',
    'LYRICS_API_1_ARTIST_PARAM',
    'LYRICS_API_1_TITLE_PARAM',
    'LYRICS_API_1_LYRICS_FIELD',
    'LYRICS_API_1_APIKEY_PARAM',
    'LYRICS_API_1_APIKEY_VALUE',
    'LYRICS_API_1_TIMEOUT',
    'LYRICS_API_2_URL_TEMPLATE',
    'LYRICS_API_2_ARTIST_PARAM',
    'LYRICS_API_2_TITLE_PARAM',
    'LYRICS_API_2_LYRICS_FIELD',
    'LYRICS_API_2_APIKEY_PARAM',
    'LYRICS_API_2_APIKEY_VALUE',
    'LYRICS_API_2_TIMEOUT',
}

TEST_CONFIG_KEYS = set(BASIC_SERVER_FIELDS + ['MUSIC_LIBRARIES'])


def _normalize_config_value(key, value):
    if isinstance(value, str) and hasattr(config, key):
        if key in OIDC_FIELDS and key not in ('OIDC_CLIENT_SECRET', 'OIDC_CA_CERT'):
            value = value.strip()
        if key == 'OIDC_ISSUER_URL':
            value = oidc_issuer_from_input(value)
        default_value = getattr(config, key)
        if isinstance(default_value, bool):
            normalized = value.strip().lower()
            if normalized in ('1', 'true', 'yes', 'on'):
                return True
            if normalized in ('0', 'false', 'no', 'off'):
                return False
        if key in ENUM_FIELD_OPTIONS:
            stripped = value.strip()
            for option in ENUM_FIELD_OPTIONS[key]:
                if stripped.lower() == option.lower():
                    return option
            return stripped
    return value


def _merge_test_config(filtered_values):
    test_config = {}
    for key in TEST_CONFIG_KEYS:
        if key in filtered_values:
            value = filtered_values[key]
            if (key in SECRET_FIELDS or key.endswith('_API_KEY')) and value == SECRET_PLACEHOLDER:
                test_config[key] = getattr(config, key, '')
            else:
                test_config[key] = _normalize_config_value(key, value)
        else:
            test_config[key] = getattr(config, key, '')
    if 'MEDIASERVER_TYPE' in test_config and isinstance(test_config['MEDIASERVER_TYPE'], str):
        test_config['MEDIASERVER_TYPE'] = test_config['MEDIASERVER_TYPE'].lower()
    return test_config


def _normalize_navidrome_auth_mode(auth_mode):
    mode = (auth_mode or '').strip().lower()
    if mode in ('apikey', 'password'):
        return mode
    return ''


def _apply_navidrome_auth_mode_to_mapping(values, auth_mode):
    if not isinstance(values, dict):
        return
    if (values.get('MEDIASERVER_TYPE') or '').strip().lower() != 'navidrome':
        return
    mode = _normalize_navidrome_auth_mode(auth_mode)
    if mode == 'apikey':
        values['NAVIDROME_USER'] = ''
        values['NAVIDROME_PASSWORD'] = ''
    elif mode == 'password':
        values['NAVIDROME_API_KEY'] = ''


def _apply_navidrome_auth_mode_to_creds(creds, auth_mode):
    if not isinstance(creds, dict):
        return
    mode = _normalize_navidrome_auth_mode(auth_mode)
    if mode == 'apikey':
        creds['user'] = ''
        creds['password'] = ''
    elif mode == 'password':
        creds['api_key'] = ''


def _patch_config_for_test(test_config):
    original_config = {}
    for key, value in test_config.items():
        original_config[key] = getattr(config, key, None)
        setattr(config, key, value)
    return original_config


def _restore_config(original_config):
    for key, value in original_config.items():
        setattr(config, key, value)


def _test_media_server_connection(filtered_values, navidrome_auth_mode=''):
    test_config = _merge_test_config(filtered_values)
    _apply_navidrome_auth_mode_to_mapping(test_config, navidrome_auth_mode)
    original_config = _patch_config_for_test(test_config)
    try:
        media_type = test_config.get('MEDIASERVER_TYPE', 'jellyfin')
        result = mediaserver.test_connection() or {}
        if not result.get('ok'):
            app.logger.warning(
                'Media server connection test failed for %s: %s', media_type, result.get('error')
            )
            raise AudioMuseError(
                ERR_MEDIASERVER_AUTH if result.get('auth_failed') else ERR_MEDIASERVER_TEST_FAILED
            )
        return {
            'type': media_type,
            'probe_count': result.get('sample_count') or 0,
        }
    except AudioMuseError:
        raise
    except ValueError as exc:
        raise AudioMuseError(
            ERR_CONFIG_MEDIASERVER_CREDENTIALS, cause=exc
        ) from exc
    except Exception as exc:
        raise AudioMuseError(
            error_manager.classify(exc, ERR_MEDIASERVER_TEST_FAILED), cause=exc
        ) from exc
    finally:
        _restore_config(original_config)


def _list_provider_libraries(filtered_values, navidrome_auth_mode=''):
    test_config = _merge_test_config(filtered_values)
    _apply_navidrome_auth_mode_to_mapping(test_config, navidrome_auth_mode)
    original_config = _patch_config_for_test(test_config)
    try:
        media_type = (test_config.get('MEDIASERVER_TYPE') or '').strip().lower() or 'jellyfin'
        return mediaserver.list_libraries(provider_type=media_type)
    finally:
        _restore_config(original_config)


def should_show_advanced(name):
    if name in HIDDEN_ADVANCED_FIELDS:
        return False
    if name.startswith('POSTGRES_'):
        return False
    if re.match(r'.*_STATS$', name):
        return False
    if re.match(r'.*_PATH$', name):
        return False
    return True


def _build_ai_prompt_payload():
    return {
        'mode': ai_prompts.normalize_naming_mode(config.AI_NAMING_PROMPT_MODE),
        'title_prompt': config.AI_NAMING_TITLE_PROMPT,
        'title_prompt_default': config._AI_NAMING_TITLE_PROMPT_DEFAULT,
        'max_songs': config.MAX_SONGS_IN_AI_PROMPT,
        'example_song_block': ai_prompts.title_prompt_song_block(
            AI_PROMPT_EXAMPLE_SONGS, config.MAX_SONGS_IN_AI_PROMPT
        ),
        'preview_max_songs': naming_preview.PREVIEW_MAX_SONGS,
    }


def _ai_title_prompt_problem(text):
    if not isinstance(text, str) or not text.strip():
        return 'The title prompt cannot be empty. Use Reset to default to restore it.'
    if len(text) > AI_TITLE_PROMPT_MAX_CHARS:
        return 'The title prompt is too long (max %d characters).' % AI_TITLE_PROMPT_MAX_CHARS
    return None


def _validate_ai_prompt_values(filtered_values):
    if 'AI_NAMING_PROMPT_MODE' in filtered_values:
        mode = str(filtered_values['AI_NAMING_PROMPT_MODE'] or '').strip().lower()
        if mode not in ai_prompts.NAMING_MODES:
            return 'The playlist naming style must be concept or title.'
        filtered_values['AI_NAMING_PROMPT_MODE'] = mode
    if 'AI_NAMING_TITLE_PROMPT' in filtered_values:
        text = filtered_values['AI_NAMING_TITLE_PROMPT']
        if isinstance(text, str):
            text = text.replace('\r\n', '\n')
            filtered_values['AI_NAMING_TITLE_PROMPT'] = text
        mode = filtered_values.get('AI_NAMING_PROMPT_MODE', config.AI_NAMING_PROMPT_MODE)
        if mode == 'concept' and not (text or '').strip():
            filtered_values.pop('AI_NAMING_TITLE_PROMPT')
            return None
        return _ai_title_prompt_problem(text)
    return None


def _song_demo_seconds_problem(filtered_values):
    from tasks.demo_manager import MIN_SECONDS

    if 'SONG_DEMO_SECONDS' not in filtered_values:
        return None
    try:
        seconds = float(filtered_values['SONG_DEMO_SECONDS'])
    except (TypeError, ValueError):
        seconds = math.nan
    if math.isfinite(seconds) and seconds >= MIN_SECONDS:
        return None
    return 'The song demo length (SONG_DEMO_SECONDS) must be a number of at least %g seconds.' % MIN_SECONDS


def _oidc_client_changed(values):
    for key in ('OIDC_ISSUER_URL', 'OIDC_CLIENT_ID'):
        if key not in values:
            continue
        stored = str(getattr(config, key, '') or '').strip()
        incoming = str(values[key] or '').strip()
        if key == 'OIDC_ISSUER_URL':
            stored = oidc_issuer_from_input(stored).rstrip('/')
            incoming = oidc_issuer_from_input(incoming).rstrip('/')
        if incoming != stored and stored:
            return True
    return False


def _oidc_problem(simulated, auth_will_be_enabled):
    enabled = simulated.OIDC_ENABLED
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() == 'true'
    if not (auth_will_be_enabled and enabled):
        return None
    issuer = str(simulated.OIDC_ISSUER_URL or '').strip()
    if not issuer:
        return 'Single sign-on needs the issuer URL of your provider (OIDC_ISSUER_URL).'
    if not str(simulated.OIDC_CLIENT_ID or '').strip():
        return 'Single sign-on needs the client ID registered at your provider (OIDC_CLIENT_ID).'
    if not str(simulated.OIDC_USERNAME_CLAIM or '').strip():
        return 'Single sign-on needs the claim that holds the username (OIDC_USERNAME_CLAIM).'
    if not str(simulated.OIDC_GROUPS_CLAIM or '').strip():
        return 'Single sign-on needs the groups claim (OIDC_GROUPS_CLAIM).'
    user_group = str(simulated.OIDC_USER_GROUP or '').strip()
    admin_group = str(simulated.OIDC_ADMIN_GROUP or '').strip()
    if not user_group or not admin_group:
        return 'Single sign-on needs both a User group (OIDC_USER_GROUP) and an Admin group (OIDC_ADMIN_GROUP).'
    if user_group == admin_group:
        return 'The single sign-on User group and Admin group must have different names.'
    problem = oidc_url_problem(issuer, 'single sign-on issuer URL', issuer=True)
    if problem:
        return problem
    redirect_uri = str(simulated.OIDC_REDIRECT_URI or '').strip()
    if not redirect_uri:
        return 'Single sign-on needs the redirect URL to register at your provider (OIDC_REDIRECT_URI).'
    problem = oidc_url_problem(redirect_uri, 'single sign-on redirect URL')
    if problem:
        return problem
    certificate = str(simulated.OIDC_CA_CERT or '').strip()
    if certificate:
        return provider_certificate_problem(certificate)
    return None


def _get_allowed_setup_keys():
    allowed_keys = set()
    for f in setup_manager.get_all_fields(config):
        if f['name'] in BASIC_FIELDS or should_show_advanced(f['name']):
            allowed_keys.add(f['name'])
    # Always allow the lyrics API config fields (hidden from advanced section
    # but still user-editable via the dedicated Lyrics API section).
    allowed_keys.update(LYRICS_API_CONFIG_FIELDS)
    allowed_keys.update(AI_PROMPT_CONFIG_FIELDS)
    return allowed_keys


MODEL_COVERAGE_BANDS = (0.2, 0.6, 0.8, 0.95)
MODEL_COVERAGE_MODELS = ('musicnn', 'clap', 'lyrics', 'neural-fingerprint')


def model_coverage_level(indexed, eligible):
    if not indexed or not eligible:
        return 0
    ratio = indexed / eligible
    return 1 + sum(1 for edge in MODEL_COVERAGE_BANDS if ratio >= edge)


def model_coverage_levels():
    from database import get_db
    from tasks.model_coverage import model_coverage_pairs

    try:
        db = get_db()
    except Exception:
        app.logger.exception('Model coverage could not open the database for the setup wizard')
        return {}
    try:
        pairs = model_coverage_pairs(db)
        # Preserve the wizard's unloaded-neural empty band; the client API
        # retains None so unknown coverage is not reported as known zero.
        count, total = pairs['neural-fingerprint']
        pairs['neural-fingerprint'] = (count or 0, total)
    except Exception:
        app.logger.exception('Model coverage could not be read for the setup wizard')
        try:
            db.rollback()
        except Exception:
            app.logger.exception('Model coverage rollback failed for the setup wizard')
        return {}
    return {
        model: model_coverage_level(*pairs[model])
        for model in MODEL_COVERAGE_MODELS
        if pairs[model][0] is not None
    }


def _has_admin_user():
    try:
        from app_auth import count_admin_users

        return count_admin_users() > 0
    except Exception as exc:
        app.logger.error(
            'Failed to determine whether an admin exists during setup page render: %s',
            exc,
            exc_info=True,
        )
        return False


@app.route('/setup')
def setup_page():
    """
    Setup wizard UI page.
    ---
    tags:
      - Setup
    summary: HTML setup wizard for first-time configuration (server, lyrics, AI provider, etc.).
    responses:
      200:
        description: HTML page rendered.
    """
    from config import LYRICS_ENABLED

    return render_template(
        'setup.html',
        title='AudioMuse-AI - Setup Wizard',
        active='setup',
        lyrics_enabled=LYRICS_ENABLED,
    )


@app.route('/api/setup', methods=['GET', 'POST'])
def setup_api():
    """
    Setup wizard API.
    ---
    tags:
      - Setup
    summary: GET returns the configurable field catalog; POST persists wizard values to the DB.
    description: |
      The GET response separates fields into `basic` and `advanced` lists,
      hides values for inactive media-server types, and masks any field whose
      name is in SECRET_FIELDS or ends with `_API_KEY`. `model_coverage` maps
      each model to the band (0 to 4) of the library its index can find right
      now, computed on every request; it never carries a count.

      The POST body should contain `{key: value}` pairs for the keys returned
      by GET. Empty strings on secret fields keep the previously stored value;
      use `clear_oidc_client_secret: true` at the top level to explicitly
      remove a saved OIDC client secret when switching to a public client.
    requestBody:
      required: false
      content:
        application/json:
          schema:
            type: object
            additionalProperties: true
    responses:
      200:
        description: Field catalog (GET) or save acknowledgement (POST).
        content:
          application/json:
            schema:
              type: object
      400:
        description: Validation error in submitted values.
      500:
        description: Database error while loading or saving config.
    """
    if request.method == 'GET':
        all_fields = setup_manager.get_all_fields(config)
        # Determine which media server fields belong to non-active types
        # so their values are hidden from the UI.
        active_server_type = config.MEDIASERVER_TYPE.strip().lower()
        inactive_server_fields = set()
        for stype, sfields in config.MEDIASERVER_FIELDS_BY_TYPE.items():
            if stype != active_server_type:
                inactive_server_fields.update(sfields)

        basic_fields = []
        advanced_fields = []
        for f in all_fields:
            if f['name'] in SECRET_FIELDS or f['name'].endswith('_API_KEY'):
                f['secret'] = True
                f['has_value'] = bool(f.get('value')) and f['name'] not in inactive_server_fields
                f['value'] = ''
                f['default'] = ''
            else:
                f['secret'] = False
                f['has_value'] = bool(f.get('overridden', False))

            # Blank out values for non-active server fields
            if f['name'] in inactive_server_fields:
                f['value'] = ''
                f['has_value'] = False
                f['overridden'] = False

            if f['name'] in ENUM_FIELD_OPTIONS:
                f['options'] = list(ENUM_FIELD_OPTIONS[f['name']])

            if f['name'] in BASIC_FIELDS:
                basic_fields.append(f)
            elif f['name'] == 'MUSIC_LIBRARIES':
                # Rendered as a checkbox list next to the provider section,
                # not as a free-text advanced field.
                continue
            elif should_show_advanced(f['name']):
                advanced_fields.append(f)

        music_libraries_value = config.MUSIC_LIBRARIES or ''

        # Build lyrics API field dict: {name: {value, has_value, secret}}
        lyrics_api_raw = setup_manager.get_raw_overrides(ensure_table=False)
        lyrics_api_data = {}
        for fname in LYRICS_API_CONFIG_FIELDS:
            raw_val = lyrics_api_raw.get(fname) or str(getattr(config, fname, '') or '')
            is_secret = fname in SECRET_FIELDS
            if is_secret:
                lyrics_api_data[fname] = {'has_value': bool(raw_val), 'value': '', 'secret': True}
            else:
                lyrics_api_data[fname] = {
                    'has_value': bool(raw_val),
                    'value': raw_val,
                    'secret': False,
                }

        return jsonify(
            {
                'basic_fields': basic_fields,
                'advanced_fields': advanced_fields,
                'music_libraries': music_libraries_value,
                'lyrics_api_fields': lyrics_api_data,
                'ai_prompt_fields': _build_ai_prompt_payload(),
                'setup_saved': not check_setup_needed(),
                'has_admin_user': _has_admin_user(),
                'model_coverage': model_coverage_levels(),
                'oidc_callback_url': oidc_auto_callback_url(),
                'oidc_backchannel_logout_url': oidc_auto_backchannel_logout_url(),
            }
        )

    data = request.get_json(silent=True) or {}
    config_values = data.get('config')
    if not isinstance(config_values, dict):
        return json_error(ERR_INVALID_REQUEST, 'Missing config data')

    allowed_setup_keys = _get_allowed_setup_keys()
    filtered_values = {}
    for key, value in config_values.items():
        if not isinstance(key, str) or not key.isupper() or key not in allowed_setup_keys:
            continue
        filtered_values[key] = _normalize_config_value(key, value)

    for key in ('AUTH_ENABLED', 'OIDC_ENABLED', 'OIDC_VERIFY_TLS'):
        if key in filtered_values and not isinstance(filtered_values[key], bool):
            return json_error(ERR_INVALID_REQUEST, f'{key} must be true or false.')
    for key in config._OIDC_PROVIDER_DEFAULTS:
        if key != 'OIDC_VERIFY_TLS' and key in filtered_values and not isinstance(filtered_values[key], str):
            return json_error(ERR_INVALID_REQUEST, f'{key} must be a string.')

    is_test_connection = bool(data.get('test_connection', False))
    navidrome_auth_mode = _normalize_navidrome_auth_mode(data.get('navidrome_auth_mode'))
    clear_oidc_secret = data.get('clear_oidc_client_secret') is True and 'OIDC_CLIENT_SECRET' in allowed_setup_keys
    if not filtered_values and not is_test_connection and not clear_oidc_secret:
        return json_error(ERR_INVALID_REQUEST, 'No valid configuration values were provided')

    if not is_test_connection:
        if filtered_values.get('OIDC_ENABLED') is False or filtered_values.get('AUTH_ENABLED') is False:
            # Disabling the feature must discard even values submitted by an
            # older wizard which still contains the previous credentials.
            for key in config._OIDC_PROVIDER_DEFAULTS:
                filtered_values.pop(key, None)
            filtered_values['OIDC_ENABLED'] = False
            clear_oidc_secret = False
        for key, value in filtered_values.items():
            if (key in SECRET_FIELDS or key.endswith('_API_KEY')) and value == SECRET_PLACEHOLDER:
                return json_error(
                    ERR_INVALID_REQUEST,
                    'Placeholder secret values are not accepted on save. '
                    'Enter the real secret or leave the field blank.',
                )

        # A blank secret means "keep the stored value" so re-saving the wizard
        # (e.g. to add an API token) never wipes an already-configured
        # password/token. Drop blanks before they reach the DB.
        for key in list(filtered_values.keys()):
            if key in BLANK_KEEP_EXCLUDED_SECRETS:
                continue
            if key in SECRET_FIELDS or key.endswith('_API_KEY'):
                value = filtered_values[key]
                if value is None or (isinstance(value, str) and not value.strip()):
                    del filtered_values[key]
        if 'OIDC_CLIENT_SECRET' not in filtered_values and _oidc_client_changed(filtered_values):
            filtered_values['OIDC_CLIENT_SECRET'] = ''
        if clear_oidc_secret:
            if filtered_values.get('OIDC_CLIENT_SECRET'):
                return json_error(ERR_INVALID_REQUEST, 'Choose either a new client secret or remove the saved secret.')
            filtered_values['OIDC_CLIENT_SECRET'] = ''
        if filtered_values.get('OIDC_ENABLED') is True and not config.OIDC_ENABLED:
            # Save the complete fresh provider configuration when enabling.
            # Otherwise deleted keys could be re-seeded from old environment
            # values when the process reloads with SSO enabled.
            for key, default in config._OIDC_PROVIDER_DEFAULTS.items():
                filtered_values.setdefault(key, default)

        prompt_problem = _validate_ai_prompt_values(filtered_values)
        if prompt_problem:
            return json_error(ERR_INVALID_REQUEST, prompt_problem)

        demo_problem = _song_demo_seconds_problem(filtered_values)
        if demo_problem:
            return json_error(ERR_INVALID_REQUEST, demo_problem)

        # The Instrumental switch default is used on every page and schedule, so a typo never reaches the DB.
        vocal_default = filtered_values.get('INSTRUMENTAL_FILTER_DEFAULT', instrumental_manager.MIXED)
        if vocal_default not in instrumental_manager.MODES:
            return json_error(
                ERR_INVALID_REQUEST,
                'INSTRUMENTAL_FILTER_DEFAULT must be mixed, instrumental_only or vocals_only.',
            )

        # Validate any Lyrics API URL templates before persisting them.
        for slot in (1, 2):
            url_key = f'LYRICS_API_{slot}_URL_TEMPLATE'
            if url_key in filtered_values:
                url_val = str(filtered_values[url_key] or '').strip()
                if url_val:
                    is_safe, reason = validate_outbound_url(url_val)
                    if not is_safe:
                        return json_error(
                            ERR_INVALID_REQUEST,
                            f'Lyrics API slot {slot} URL is not allowed: {reason}',
                        )

    try:
        if is_test_connection:
            result = _test_media_server_connection(filtered_values, navidrome_auth_mode)
            return jsonify(
                {
                    'status': 'ok',
                    'test_connection': True,
                    'media_server': result['type'],
                    'probe_count': result['probe_count'],
                }
            ), 200

        new_server_type = filtered_values.get('MEDIASERVER_TYPE', config.MEDIASERVER_TYPE)
        if isinstance(new_server_type, str):
            new_server_type = new_server_type.strip().lower()
        obsolete_fields = config.MEDIASERVER_OBSOLETE_FIELDS_BY_TYPE.get(new_server_type, [])

        auth_val = filtered_values.get('AUTH_ENABLED')
        auth_being_disabled = auth_val is False or (
            isinstance(auth_val, str) and auth_val.strip().lower() in ('false', '0', 'no', 'off')
        )

        # The setup form collects the install-time admin via AUDIOMUSE_USER /
        # AUDIOMUSE_PASSWORD, but we store admins in audiomuse_users, not in
        # app_config. Pop them so they are never written to app_config.
        new_admin_user = filtered_values.pop('AUDIOMUSE_USER', None)
        new_admin_password = filtered_values.pop('AUDIOMUSE_PASSWORD', None)
        if isinstance(new_admin_user, str):
            new_admin_user = new_admin_user.strip()
        if new_admin_password == SECRET_PLACEHOLDER:
            new_admin_password = None

        # Once an admin exists in audiomuse_users, the setup wizard is no
        # longer allowed to touch admin credentials - users must be managed
        # from the Users page. Silently drop any admin fields the form
        # submitted; they were hidden in the UI but defense-in-depth.
        if _has_admin_user():
            new_admin_user = None
            new_admin_password = None

        # --- Pre-validate: simulate the post-save config state BEFORE touching the DB ---
        simulated = types.SimpleNamespace()
        for _name in vars(config):
            if _name.isupper() and not _name.startswith('_'):
                setattr(simulated, _name, getattr(config, _name))
        for key in obsolete_fields:
            setattr(simulated, key, '')
        for key, value in filtered_values.items():
            setattr(simulated, key, value)
        if new_server_type == 'navidrome' and navidrome_auth_mode == 'apikey':
            simulated.NAVIDROME_USER = ''
            simulated.NAVIDROME_PASSWORD = ''
        elif new_server_type == 'navidrome' and navidrome_auth_mode == 'password':
            simulated.NAVIDROME_API_KEY = ''

        if not setup_manager._is_valid_server_config(simulated):
            return json_error(
                ERR_INVALID_REQUEST, 'Cannot save: media server configuration is incomplete.'
            )

        # If auth will remain enabled we need an admin after the save. That
        # admin must either already exist in audiomuse_users or be provided
        # via the form (new_admin_user + new_admin_password).
        from app_auth import count_admin_users, count_local_admin_users, upsert_admin_user
        from database import get_db

        auth_will_be_enabled = not auth_being_disabled
        if isinstance(simulated.AUTH_ENABLED, str):
            auth_will_be_enabled = simulated.AUTH_ENABLED.strip().lower() == 'true'
        else:
            auth_will_be_enabled = bool(simulated.AUTH_ENABLED)
        oidc_problem = _oidc_problem(simulated, auth_will_be_enabled)
        if oidc_problem:
            return json_error(ERR_INVALID_REQUEST, oidc_problem)
        oidc_will_be_enabled = auth_will_be_enabled and (
            simulated.OIDC_ENABLED is True or str(simulated.OIDC_ENABLED).strip().lower() == 'true'
        )
        clear_oidc_config = not oidc_will_be_enabled and (
            not auth_will_be_enabled or any(key in filtered_values for key in OIDC_FIELDS)
        )
        if auth_will_be_enabled:
            try:
                existing_admins = count_admin_users()
                if clear_oidc_config and config.OIDC_ENABLED and count_local_admin_users() <= 0:
                    return json_error(
                        ERR_INVALID_REQUEST,
                        'Create an active local administrator account before disabling single sign-on.',
                    )
            except Exception as exc:
                app.logger.exception('Failed to count admin users during setup save')
                return json_exception(exc, ERR_DB_QUERY)
            provided_admin = bool(new_admin_user and new_admin_password)
            if existing_admins <= 0 and not provided_admin:
                return json_error(
                    ERR_INVALID_REQUEST,
                    'Cannot save: auth is enabled but no admin account was provided.',
                )

        # Validation passed - apply changes to the database
        if obsolete_fields:
            setup_manager.delete_config_values(obsolete_fields)
        if auth_being_disabled:
            setup_manager.delete_config_values(['API_TOKEN', 'JWT_SECRET'])
            # Wipe all user accounts so disabling auth fully resets user
            # state. Re-enabling auth requires re-creating them.
            try:
                db = get_db()
                with db.cursor() as cur:
                    cur.execute("DELETE FROM audiomuse_users")
                db.commit()
            except Exception as exc:
                app.logger.error(
                    'Failed to clear audiomuse_users on auth disable: %s', exc, exc_info=True
                )
        elif new_admin_user and new_admin_password:
            try:
                if count_admin_users() > 0:
                    return json_error(
                        ERR_INVALID_REQUEST, 'Cannot save: an admin account already exists.'
                    )
            except Exception as exc:
                app.logger.error(
                    'Unable to verify existing admin accounts before setup save: %s',
                    exc,
                    exc_info=True,
                )
                return json_exception(
                    exc,
                    ERR_DB_QUERY,
                    'Unable to verify existing admin accounts. '
                    'Check the server log and try again later.',
                )
            ok, err = upsert_admin_user(new_admin_user, new_admin_password)
            if not ok:
                return json_error(ERR_INVALID_REQUEST, err or 'Failed to save admin account.')

        # Media-server settings go to the music_servers registry, their ONLY
        # persistent home; everything else still lands in app_config. The
        # simulated post-save state (registry projection semantics) is what got
        # validated above, so the split cannot diverge from it.
        media_values = {
            key: value for key, value in filtered_values.items()
            if key in config.MEDIASERVER_CONFIG_KEYS
        }
        if media_values or new_server_type:
            from tasks.mediaserver import registry as ms_registry

            default_creds = {}
            for field in config.MEDIASERVER_FIELDS_BY_TYPE.get(new_server_type, []):
                cred_key = config.MEDIASERVER_CRED_KEY_BY_FIELD.get(field)
                if cred_key:
                    default_creds[cred_key] = str(
                        media_values.get(field, getattr(config, field, '') or '')
                    )
            if new_server_type == 'navidrome':
                _apply_navidrome_auth_mode_to_creds(default_creds, navidrome_auth_mode)
            ms_registry.save_default_server_settings(
                new_server_type,
                default_creds,
                music_libraries=media_values.get(
                    'MUSIC_LIBRARIES', config.MUSIC_LIBRARIES or ''
                ),
            )

        if clear_oidc_config:
            setup_manager.save_config_values(filtered_values, clear_oidc_config=True)
        elif oidc_will_be_enabled and (
            not config.OIDC_ENABLED or any(
                key in filtered_values and filtered_values[key] != getattr(config, key)
                for key in config._OIDC_PROVIDER_DEFAULTS if key != 'OIDC_BUTTON_LABEL'
            )
        ):
            setup_manager.save_config_values(filtered_values, invalidate_oidc_sessions=True)
        else:
            setup_manager.save_config_values(filtered_values)
        config.refresh_config()

        # The configuration is already durable at this point.  A publish return
        # value is therefore not a rollback signal, but it must not be ignored:
        # returning an ordinary success while workers still use the old provider
        # settings is unsafe and makes the operator believe the setup is complete.
        # Flask is restarted below either way so this process reloads its own
        # configuration; the response clearly distinguishes a fully applied save
        # from a durable save which still needs worker recovery.
        from app_helper import stop_plugin_tasks_before_restart

        stop_plugin_tasks_before_restart()
        try:
            worker_restart_acknowledged = bool(
                restart_manager.publish_restart_request(
                    timeout_seconds=restart_manager.CONTROL_ACK_ADVISORY_TIMEOUT_SECONDS
                )
            )
        except Exception:
            worker_restart_acknowledged = False
            app.logger.exception(
                'Configuration was saved, but requesting the worker restart failed'
            )
    except AudioMuseError as ae:
        return json_exception(ae, ae.code)
    except Exception as exc:
        app.logger.error('Setup save failed: %s', exc, exc_info=True)
        if is_test_connection:
            return json_exception(
                exc, UNKNOWN_ERROR_CODE,
                'Unable to get top player song. Check the server log for details.',
            )
        return json_exception(
            exc, UNKNOWN_ERROR_CODE,
            'Unable to save configuration. Check the server log for details.',
        )

    try:
        # The timer is delayed, so arming it now still lets this response leave
        # the process before the local Flask service is restarted.
        flask_restart_scheduled = bool(restart_manager.schedule_flask_restart())
    except Exception:
        flask_restart_scheduled = False
        app.logger.exception(
            'Configuration was saved, but scheduling the Flask restart failed'
        )

    # schedule_flask_restart() returns False ONLY for deliberate opt-outs
    # (DISABLE_FLASK_RESTART, or SERVICE_TYPE != flask); a genuine failure raises and
    # is caught above. Treating those opt-outs as an incomplete restart made a fully
    # successful save answer 503 forever on those deployments.
    restart_complete = worker_restart_acknowledged
    response_payload = {
        'status': 'ok' if restart_complete else 'partial',
        'saved_keys': list(filtered_values.keys()),
        'restart_requested': True,
        'worker_restart_acknowledged': worker_restart_acknowledged,
        'flask_restart_scheduled': flask_restart_scheduled,
    }
    # The configuration is already durable and the Flask restart timer is already
    # armed. Answering 503 made setup.js take its error branch, so it never ran the
    # redirect countdown - and gunicorn then restarted underneath the page anyway.
    if not restart_complete:
        # The listener only acks AFTER it has synchronously restarted the whole
        # worker fleet, which routinely outlasts this short advisory budget. A
        # "not confirmed" here therefore usually means the restart is still IN
        # PROGRESS, not that it failed - the text must not prescribe a manual
        # restart, which would bounce the fleet a second time for no reason.
        response_payload['warning'] = (
            'Configuration was saved. The workers are restarting now; this can '
            'take a little while. If tasks stay unavailable, check the service '
            'logs or restart AudioMuse.'
        )
    response = make_response(jsonify(response_payload), 200)

    if config.AUTH_ENABLED:
        response.delete_cookie('audiomuse_jwt', samesite='Strict', path='/')
    return response


@app.route('/api/setup/providers/libraries', methods=['POST'])
def setup_provider_libraries_api():
    """
    List a media-server provider's libraries.
    ---
    tags:
      - Setup
    summary: Probe the configured media server with the in-flight form values and list its libraries.
    description: |
      Uses the in-flight form values (same shape as the test-connection
      endpoint) so the wizard can populate the library checkbox list as soon
      as the user has typed credentials. Secret placeholders (`********`)
      fall back to the currently stored value.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            properties:
              config:
                type: object
                additionalProperties: true
                description: Subset of UPPERCASE setup keys (server URL, token, etc.).
    responses:
      200:
        description: Library list (or `unsupported=true` for media servers that don't expose libraries).
        content:
          application/json:
            schema:
              type: object
              properties:
                libraries:
                  type: array
                  items:
                    type: object
                unsupported:
                  type: boolean
      400:
        description: Missing config payload.
      500:
        description: Provider probe failed.
    """
    data = request.get_json(silent=True) or {}
    config_values = data.get('config') or {}
    if not isinstance(config_values, dict):
        return json_error(ERR_INVALID_REQUEST, 'Missing config data')

    navidrome_auth_mode = _normalize_navidrome_auth_mode(data.get('navidrome_auth_mode'))
    allowed_setup_keys = _get_allowed_setup_keys()
    filtered_values = {}
    for key, value in config_values.items():
        if not isinstance(key, str) or not key.isupper() or key not in allowed_setup_keys:
            continue
        filtered_values[key] = _normalize_config_value(key, value)

    try:
        result = _list_provider_libraries(filtered_values, navidrome_auth_mode)
    except Exception as exc:
        app.logger.error('setup_provider_libraries_api failed: %s', exc, exc_info=True)
        return json_exception(
            exc, UNKNOWN_ERROR_CODE,
            'Unable to list libraries. Check the server log for details.',
        )

    return jsonify(
        {
            'libraries': result.get('libraries', []),
            'unsupported': bool(result.get('unsupported', False)),
        }
    ), 200


@app.route('/api/setup/plex/pin', methods=['POST'])
def setup_plex_pin_create():
    """
    Start Plex account linking (plex.tv/link).
    ---
    tags:
      - Setup
    summary: Create a Plex PIN so the user can link their account and auto-fill the token.
    description: |
      Proxies ``POST https://plex.tv/api/v2/pins`` (plex.tv sends no CORS
      headers, so the browser cannot call it directly). Returns the short
      ``code`` the user types at plex.tv/link and the ``id`` used to poll for
      the resulting token. The browser supplies a stable
      ``X-Plex-Client-Identifier`` as ``client_id``; the same value must be
      used when polling.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [client_id]
            properties:
              client_id:
                type: string
    responses:
      200:
        description: PIN created.
        content:
          application/json:
            schema:
              type: object
              properties:
                id:
                  type: integer
                code:
                  type: string
      400:
        description: Missing client_id.
      502:
        description: Could not reach plex.tv.
    """
    data = request.get_json(silent=True) or {}
    client_id = str(data.get('client_id') or '').strip()
    if not client_id:
        return json_error(ERR_INVALID_REQUEST, 'client_id is required')

    try:
        resp = requests.post(
            PLEX_PIN_API_BASE,
            headers=_plex_pin_headers(client_id),
            data={'strong': 'false'},
            timeout=PLEX_PIN_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        app.logger.exception('Plex PIN creation failed')
        return json_exception(
            exc, ERR_MEDIASERVER_UNREACHABLE,
            'Unable to reach Plex to start linking. Check the server log.',
        )

    pin_id = payload.get('id')
    code = payload.get('code')
    if not pin_id or not code:
        return json_error(ERR_MEDIASERVER_UNREACHABLE, 'Plex did not return a linking code.')
    return jsonify({'id': pin_id, 'code': code}), 200


@app.route('/api/setup/plex/pin/<pin_id>', methods=['GET'])
def setup_plex_pin_poll(pin_id):
    """
    Poll a Plex PIN for the linked account token.
    ---
    tags:
      - Setup
    summary: Check whether the user has finished linking at plex.tv/link and return the token.
    description: |
      Proxies ``GET https://plex.tv/api/v2/pins/<id>`` using the same
      ``client_id`` (``X-Plex-Client-Identifier``) that created the PIN.
      ``token`` is ``null`` until the user has entered the code and accepted.
    parameters:
      - in: path
        name: pin_id
        required: true
        schema:
          type: integer
      - in: query
        name: client_id
        required: true
        schema:
          type: string
    responses:
      200:
        description: Link status; ``token`` is null until linking completes.
        content:
          application/json:
            schema:
              type: object
              properties:
                token:
                  type: string
                  nullable: true
      400:
        description: Missing client_id or non-numeric PIN id.
      502:
        description: Could not reach plex.tv.
    """
    client_id = str(request.args.get('client_id') or '').strip()
    if not client_id:
        return json_error(ERR_INVALID_REQUEST, 'client_id is required')
    # PIN ids are numeric; reject anything else so it can't alter the plex.tv path.
    if not str(pin_id).isdigit():
        return json_error(ERR_INVALID_REQUEST, 'Invalid PIN id')

    try:
        resp = requests.get(
            f'{PLEX_PIN_API_BASE}/{pin_id}',
            headers=_plex_pin_headers(client_id),
            timeout=PLEX_PIN_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        app.logger.exception('Plex PIN poll failed')
        return json_exception(
            exc, ERR_MEDIASERVER_UNREACHABLE, 'Unable to reach Plex while checking link status.'
        )

    # The browser polls this URL repeatedly; no-store stops it serving a stale
    # "token is still null" response from cache once linking completes.
    poll_response = jsonify({'token': payload.get('authToken')})
    poll_response.headers['Cache-Control'] = 'no-store'
    return poll_response, 200


@app.route('/api/setup/ai-prompt/preview', methods=['GET', 'POST'])
def setup_ai_prompt_preview():
    if request.method == 'GET':
        try:
            return jsonify(naming_preview.preview_status()), 200
        except Exception as exc:
            app.logger.exception('Could not read the playlist naming preview status')
            return json_exception(
                exc,
                ERR_NAMING_PREVIEW_FAILED,
                'Could not read the preview. Check the container logs.',
            )
    data = request.get_json(silent=True) or {}
    mode = ai_prompts.normalize_naming_mode(data.get('mode'))
    instructions = None
    if mode == 'title':
        instructions = data.get('instructions')
        if isinstance(instructions, str):
            instructions = instructions.replace('\r\n', '\n')
        problem = _ai_title_prompt_problem(instructions)
        if problem:
            return json_error(ERR_INVALID_REQUEST, problem)
    if (config.AI_MODEL_PROVIDER or 'NONE').upper() == 'NONE':
        return json_error(
            ERR_INVALID_REQUEST,
            'No AI provider is configured. '
            'Select one under AI Provider & Playlist Naming and save first.',
        )
    try:
        task_id, refusal = naming_preview.start_preview(mode, instructions)
    except Exception as exc:
        app.logger.exception('Could not queue the playlist naming preview')
        return json_exception(
            exc, ERR_TASK_ENQUEUE_FAILED, 'Could not start the preview. Check the container logs.'
        )
    if not task_id:
        return json_error(
            ERR_TASK_IN_PROGRESS,
            refusal,
            preview_running=refusal == naming_preview.PREVIEW_RUNNING_MESSAGE,
        )
    return jsonify({'status': 'running', 'task_id': task_id, 'message': naming_preview.PREVIEW_WAITING_MESSAGE,
                    'titles': [], 'done': 0, 'total': 0}), 202


@app.route('/api/setup/lyrics-api/analyze', methods=['POST'])
def setup_lyrics_api_analyze():
    """
    Probe a third-party lyrics API URL.
    ---
    tags:
      - Setup
    summary: Call a sample lyrics-API URL, detect its query params, and return the JSON response so the wizard can map fields.
    description: |
      SSRF-guarded: only `http`/`https` URLs targeting public hosts are
      allowed. The endpoint returns auto-detected guesses for the artist,
      title, and api-key parameter names plus the parsed response body so
      the user can pick the lyrics field.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [example_url]
            properties:
              example_url:
                type: string
                example: "https://api.example.com/lyrics?artist=Artist+A&track=Song+1"
    responses:
      200:
        description: Parsed sample response and detected parameter roles.
        content:
          application/json:
            schema:
              type: object
              properties:
                params:
                  type: object
                guesses:
                  type: object
                  properties:
                    artist_param:
                      type: string
                    title_param:
                      type: string
                    apikey_param:
                      type: string
                    lyrics_field:
                      type: string
                json_obj:
                  type: object
                raw_json:
                  type: string
                error:
                  type: string
      400:
        description: Missing/invalid URL or SSRF guard rejected the destination.
      500:
        description: Network error or non-JSON response.
    """
    import urllib.parse
    import urllib.request
    import json as _json
    import ssl

    data = request.get_json(silent=True) or {}
    example_url = str(data.get('example_url') or '').strip()
    if not example_url:
        return json_error(ERR_INVALID_REQUEST, 'example_url is required')

    # Validate scheme and destination safety (SSRF guard)
    is_safe_url, unsafe_reason = validate_outbound_url(example_url)
    if not is_safe_url:
        return json_error(ERR_INVALID_REQUEST, unsafe_reason)

    # Parse query params
    try:
        parsed = urllib.parse.urlparse(example_url)
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        flat_params = {k: v[0] if len(v) == 1 else ','.join(v) for k, v in qs.items()}
    except Exception:
        return json_error(ERR_INVALID_REQUEST, 'Invalid URL')

    # Auto-detect likely roles for each query param
    _ARTIST = {'artist', 'artist_name', 'artistname', 'ar', 'singer', 'performer', 'band'}
    _TITLE = {
        'track',
        'track_name',
        'trackname',
        'title',
        'song',
        'song_name',
        't',
        'name',
        's',
        'q',
    }
    _APIKEY = {
        'apikey',
        'api_key',
        'key',
        'token',
        'access_token',
        'api_token',
        'usertoken',
        'user_token',
    }
    guesses = {
        'artist_param': None,
        'title_param': None,
        'apikey_param': None,
        'lyrics_field': None,
        'path_roles': {},
    }
    for pname in flat_params:
        plow = pname.lower().replace('-', '_')
        if plow in _ARTIST and not guesses['artist_param']:
            guesses['artist_param'] = pname
        elif plow in _TITLE and not guesses['title_param']:
            guesses['title_param'] = pname
        elif plow in _APIKEY and not guesses['apikey_param']:
            guesses['apikey_param'] = pname

    # Detect dynamic path segments for path-based APIs. We surface every non-empty path segment
    # except obvious API-prefix or verb tokens (e.g. ``api``, ``v1``, ``get``, ``search``,
    # ``lyrics``) so short artist/title segments without spaces are still presented for role
    # assignment in the wizard. If the query string already provides both artist and title, we
    # don't need any path roles at all and drop the segments entirely to avoid confusing the
    # user with stray dropdowns.
    _PATH_PREFIX_RE = re.compile(r'^(?:api|v\d+|api[-_]?v\d+)$', re.IGNORECASE)
    _PATH_VERBS = {
        'get',
        'search',
        'lookup',
        'find',
        'fetch',
        'query',
        'lyrics',
        'lyric',
        'song',
        'songs',
        'track',
        'tracks',
        'artist',
        'artists',
        'album',
        'albums',
        'public',
        'rest',
    }
    path_parts = [p for p in parsed.path.split('/') if p]
    path_segments = []
    if not (guesses['artist_param'] and guesses['title_param']):
        for idx, part in enumerate(path_parts):
            decoded = urllib.parse.unquote_plus(part)
            if _PATH_PREFIX_RE.match(decoded):
                continue
            if decoded.lower() in _PATH_VERBS:
                continue
            path_segments.append({'index': idx, 'value': decoded})

    # For path-based APIs without artist/title query params, the convention is
    # ``/.../<artist>/<title>`` -- guess the last two surfaced segments accordingly.
    if not guesses['artist_param'] and not guesses['title_param'] and len(path_segments) >= 2:
        guesses['path_roles'][path_segments[-2]['index']] = 'artist'
        guesses['path_roles'][path_segments[-1]['index']] = 'title'
    elif not guesses['title_param'] and not guesses['artist_param'] and len(path_segments) == 1:
        guesses['path_roles'][path_segments[-1]['index']] = 'title'

    # Call the URL
    http_error = None
    raw_text = None
    json_obj = None
    elapsed_ms = None
    try:
        req = urllib.request.Request(example_url, headers={'Accept': 'application/json'})
        try:
            ctx = ssl.create_default_context()
        except Exception:
            ctx = None
        import time as _time

        _t0 = _time.monotonic()
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
            raw_bytes = resp.read(512 * 1024)
        elapsed_ms = (_time.monotonic() - _t0) * 1000
        raw_text = raw_bytes.decode('utf-8', errors='replace')
    except Exception:
        app.logger.exception("Lyrics API analyze request failed")
        http_error = 'request_failed'

    if raw_text:
        try:
            json_obj = _json.loads(raw_text)
        except Exception:
            pass

    # Auto-detect lyrics field by common names + string length heuristic
    _LYRICS_NAMES = {
        'lyrics',
        'plainlyrics',
        'syncedlyrics',
        'lyric',
        'lyricbody',
        'text',
        'words',
        'content',
        'translation',
    }
    if isinstance(json_obj, dict):

        def _find_lyrics(obj, prefix=''):
            if guesses['lyrics_field'] or not isinstance(obj, dict):
                return
            for k, v in obj.items():
                path = (prefix + '.' + k) if prefix else k
                if (
                    k.lower().replace('_', '').replace('-', '') in _LYRICS_NAMES
                    and isinstance(v, str)
                    and len(v) > 20
                ):
                    guesses['lyrics_field'] = path
                    return
                elif isinstance(v, dict):
                    _find_lyrics(v, path)

        _find_lyrics(json_obj)

    display_raw = (raw_text or '')[:16384] + ('...' if raw_text and len(raw_text) > 16384 else '')
    return jsonify(
        {
            'params': flat_params,
            'path_segments': path_segments,
            'guesses': guesses,
            'json_obj': json_obj,
            'raw_json': display_raw,
            'elapsed_ms': round(elapsed_ms) if elapsed_ms is not None else None,
            'error': 'Failed to fetch or parse the API response.' if http_error else None,
        }
    ), 200

# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Single source of truth for environment-variable-driven configuration.

Reads every tunable from ``os.environ`` at import time and exposes it as a
module-level constant with a baked-in default, so other modules import the
resolved value instead of re-reading the environment or re-specifying defaults.

Main Features:
* Centralizes app/media-server/database/task-queue and index defaults in one place.
* Keeps the section and per-parameter comments that document each setting.
* At import, ``_apply_db_overrides`` layers persisted setup-wizard values from the
  DB over the env defaults (skipping Postgres/admin/precomputed keys).
"""

import os
import sys
import tempfile

# --- Task Status Constants ---
# A task starts, runs, and ends. Five values, one vocabulary, no others.
TASK_STATUS_NEW = 'NEW'
TASK_STATUS_RUNNING = 'RUNNING'
TASK_STATUS_SUCCESS = 'SUCCESS'
TASK_STATUS_FAIL = 'FAIL'
TASK_STATUS_REVOKED = 'REVOKED'

# Deprecated spellings kept as aliases so plugin/api.py re-exports and any
# third-party plugin comparing against them keep working. They are the SAME
# values, not extra states.
TASK_STATUS_PENDING = TASK_STATUS_NEW
TASK_STATUS_STARTED = TASK_STATUS_RUNNING
TASK_STATUS_PROGRESS = TASK_STATUS_RUNNING
TASK_STATUS_FAILURE = TASK_STATUS_FAIL

TASK_STATUS_TERMINAL = (TASK_STATUS_SUCCESS, TASK_STATUS_FAIL, TASK_STATUS_REVOKED)
TASK_STATUS_LIVE = (TASK_STATUS_NEW, TASK_STATUS_RUNNING)

# --- Queue Guard ---
# Every task type that enqueues catalogue work and must never run in parallel
# with any other member of this set. The centralized queue guard checks this
# for the cron scheduler and the manual start endpoints alike.
QUEUE_BLOCKING_TASK_TYPES = (
    'main_analysis', 'main_clustering', 'cleaning', 'provider_migration',
)

# --- Media Server Type ---
MEDIASERVER_TYPE = os.environ.get("MEDIASERVER_TYPE", "jellyfin").lower() # Possible values: jellyfin, navidrome, lyrion, emby, plex

# --- Jellyfin and DB Constants (Read from Environment Variables first) ---

# JELLYFIN_USER_ID and JELLYFIN_TOKEN come from a Kubernetes Secret
JELLYFIN_URL = os.environ.get("JELLYFIN_URL", "") # Replace with your default URL
JELLYFIN_USER_ID = os.environ.get("JELLYFIN_USER_ID", "")  # Replace with a suitable default or handle missing case
JELLYFIN_TOKEN = os.environ.get("JELLYFIN_TOKEN", "")  # Replace with a suitable default or handle missing case

# EMBY_USER_ID and JELLYFIN_TOKEN come from a Kubernetes Secret
EMBY_URL = os.environ.get("EMBY_URL", "") # Replace with your default URL
EMBY_USER_ID = os.environ.get("EMBY_USER_ID", "")  # Replace with a suitable default or handle missing case
EMBY_TOKEN = os.environ.get("EMBY_TOKEN", "")  # Replace with a suitable default or handle missing case


# NEW: Allow specifying music libraries/folders for analysis across all media servers.
# Comma-separated list of library/folder names or paths. If empty, all music libraries/folders are scanned.
# For Lyrion: Use folder paths like "/music/myfolder"
# For Jellyfin/Navidrome: Use library/folder names
MUSIC_LIBRARIES = os.environ.get("MUSIC_LIBRARIES", "")
# Maximum number of items to fetch during the connection probe.
# Set to 0 to scan all top-played items, or a small positive integer to keep the probe fast.
PROBE_TOP_PLAYED_LIMIT = int(os.environ.get("PROBE_TOP_PLAYED_LIMIT", "1"))
# Hard cap on the number of unmatched albums returned to the migration
# wizard's step-4 review list. Real libraries can produce thousands of
# unmatched groups (e.g. wrong path format) and the page becomes unusable
# beyond a couple hundred entries. The full count is still surfaced as a
# warning so the user knows the list is truncated.
MIGRATION_UNMATCHED_ALBUMS_PAYLOAD_LIMIT = max(1, int(os.environ.get("MIGRATION_UNMATCHED_ALBUMS_PAYLOAD_LIMIT", "200")))
# Hard cap on the per-collision detail rows persisted into migration_session.state.
# collision_details is display-only (it tells the user which albums to re-match),
# so storing one entry per collision would let this single JSONB field grow with
# the library and eventually breach PG's ~1 GB field cap on a heavily-duplicated
# collection. The true total is preserved separately as collision_details_total.
MIGRATION_MAX_COLLISION_DETAILS = int(os.environ.get("MIGRATION_MAX_COLLISION_DETAILS", "1000"))
TEMP_DIR = os.environ.get("TEMP_DIR", "/app/temp_audio")


def jellyfin_auth_header(token):
    # Jellyfin 12.0 disables the legacy X-Emby-Token header by default; the
    # Authorization: MediaBrowser scheme works on every supported version.
    return {"Authorization": f'MediaBrowser Token="{token}"'} if token else {}


def _compute_headers():
    if MEDIASERVER_TYPE == "jellyfin":
        return jellyfin_auth_header(JELLYFIN_TOKEN)
    if MEDIASERVER_TYPE == "emby":
        return {"X-Emby-Token": EMBY_TOKEN}
    return {}

HEADERS = _compute_headers()

# --- Navidrome (OpenSubsonic API) Constants ---
# These are used only if MEDIASERVER_TYPE is "navidrome".
NAVIDROME_URL = os.environ.get("NAVIDROME_URL", "")
NAVIDROME_USER = os.environ.get("NAVIDROME_USER", "")
NAVIDROME_PASSWORD = os.environ.get("NAVIDROME_PASSWORD", "") # Use the password directly
# OpenSubsonic apiKey (https://opensubsonic.netlify.app/docs/extensions/apikeyauth/).
# Wizard treats this as mutually exclusive with username/password.
NAVIDROME_API_KEY = os.environ.get("NAVIDROME_API_KEY", "")

# --- Lyrion (LMS) Constants ---
# These are used only if MEDIASERVER_TYPE is "lyrion".
LYRION_URL = os.environ.get("LYRION_URL", "")

# --- Plex Constants ---
# These are used only if MEDIASERVER_TYPE is "plex".
PLEX_URL = os.environ.get("PLEX_URL", "") # e.g. http://your-plex-server:32400
PLEX_TOKEN = os.environ.get("PLEX_TOKEN", "") # X-Plex-Token for the Plex server

MEDIASERVER_FIELDS_BY_TYPE = {
    'jellyfin': ['JELLYFIN_URL', 'JELLYFIN_USER_ID', 'JELLYFIN_TOKEN'],
    'navidrome': ['NAVIDROME_URL', 'NAVIDROME_USER', 'NAVIDROME_PASSWORD', 'NAVIDROME_API_KEY'],
    'lyrion': ['LYRION_URL'],
    'emby': ['EMBY_URL', 'EMBY_USER_ID', 'EMBY_TOKEN'],
    'plex': ['PLEX_URL', 'PLEX_TOKEN'],
}

MEDIASERVER_OBSOLETE_FIELDS_BY_TYPE = {
    media_type: [
        field
        for other_type, fields in MEDIASERVER_FIELDS_BY_TYPE.items()
        if other_type != media_type
        for field in fields
    ]
    for media_type in MEDIASERVER_FIELDS_BY_TYPE
}

# Maps each media-server config field to the key its provider backend reads out
# of the per-server ``user_creds`` dict. Lets the multi-server registry build a
# creds dict for the default server straight from these config globals, and lets
# secondary servers store creds under the exact keys the backends expect. Note
# navidrome/lyrion use 'user'/'password' while jellyfin/emby use 'user_id'/'token'.
MEDIASERVER_CRED_KEY_BY_FIELD = {
    'JELLYFIN_URL': 'url', 'JELLYFIN_USER_ID': 'user_id', 'JELLYFIN_TOKEN': 'token',
    'EMBY_URL': 'url', 'EMBY_USER_ID': 'user_id', 'EMBY_TOKEN': 'token',
    'NAVIDROME_URL': 'url', 'NAVIDROME_USER': 'user', 'NAVIDROME_PASSWORD': 'password',
    'NAVIDROME_API_KEY': 'api_key',
    'LYRION_URL': 'url',
    'PLEX_URL': 'url', 'PLEX_TOKEN': 'token',
}

# The ONLY persistent home of these settings is the music_servers registry
# (default row). They are never written to app_config: init_db migrates any
# legacy app_config rows into the registry once and deletes them, the setup
# wizard saves them to the registry, and _apply_db_overrides projects the
# registry's default row onto these module globals at import/refresh so every
# legacy read keeps working. Env vars only matter as first-boot seed material.
MEDIASERVER_CONFIG_KEYS = frozenset(
    {'MEDIASERVER_TYPE', 'MUSIC_LIBRARIES'} | set(MEDIASERVER_CRED_KEY_BY_FIELD)
)

# The content fingerprint is the catalogue standard, not an option: the canonical
# item_id IS the 200-bit sign signature of each track's MusiCNN embedding, encoded
# as a scheme-versioned fp_2<50hex> id (54 chars, similarity-preserving so
# near-identical audio matches within a few bits), minted at analyze time with zero
# extra downloads or binaries. The leading scheme digit is what lets a future
# widening self-migrate at startup. Legacy rows are relabelled once at Flask startup
# from their stored embeddings. Each media server's own track id (including the
# single/default server) is kept in the track_server_map table and translated back
# on output.
# There are deliberately no feature flags for this behaviour.

# app_config also hosts this small set of live application state keys. They are
# not config overrides and must not appear in the setup UI, but startup pruning
# must retain them while their consumers still exist.
APP_CONFIG_RUNTIME_KEYS = {
    'PLUGIN_REPOS',
    'PLUGIN_CATALOG_CACHE',
    # Global Cancel counter (database.GLOBAL_CANCEL_EPOCH_KEY): the migration
    # planner compares it before and after its claim lock. A live counter, not a
    # setting, so the startup prune must keep the row.
    'global_cancel_epoch',
}

OIDC_REVOCATION_KEY_PREFIX = 'oidc-revocation:'
SESSION_REVOKED_KEY_PREFIX = 'session-revoked:'
APP_CONFIG_RUNTIME_KEY_PREFIXES = (OIDC_REVOCATION_KEY_PREFIX, SESSION_REVOKED_KEY_PREFIX)

SETUP_BOOTSTRAP_EXCLUDED_KEYS = {
    'DATABASE_URL',
    'POSTGRES_USER',
    'POSTGRES_PASSWORD',
    'POSTGRES_HOST',
    'POSTGRES_PORT',
    'POSTGRES_DB',
    'MEDIASERVER_FIELDS_BY_TYPE',
    'MEDIASERVER_OBSOLETE_FIELDS_BY_TYPE',
    'MEDIASERVER_CRED_KEY_BY_FIELD',
    'MEDIASERVER_CONFIG_KEYS',
    'APP_VERSION',
    'APP_CONFIG_RUNTIME_KEYS',
    'OIDC_REVOCATION_KEY_PREFIX',
    'SESSION_REVOKED_KEY_PREFIX',
    'APP_CONFIG_RUNTIME_KEY_PREFIXES',
    # Admin identity lives in audiomuse_users only. Never mirror it into
    # app_config - stale rows there cause deleted admins to resurrect.
    'AUDIOMUSE_USER',
    'AUDIOMUSE_PASSWORD',
    # Computed numpy/precomputed constants - persisting them through
    # setup_manager would stringify the ndarray ("[1. 0. 0. ...]") and
    # corrupt the value on reload (cast_value can't reverse str(ndarray)).
    'LYRICS_INSTRUMENTAL_EMBEDDING',
    'LYRICS_INSTRUMENTAL_AXIS_FILL',
    # Catalogue-identity correctness constant, NOT a user preference: it must
    # always track the code default so a tightened rule reaches every install.
    # Excluded so it is never written to app_config, never overrides from the DB,
    # and any stale row from an older version is pruned on the next boot.
    'DURATION_TOLERANCE_SECONDS',
    # Derived from CONTROL_IPC_TIMEOUT_SECONDS, not chosen: it must always track
    # the action budget it exists to cover. A row persisted from an older version
    # would pin the reclaim stand-down while the action budget moved underneath it,
    # which is the deliberate-restart-charges-an-attempt bug all over again.
    'QUEUE_CONTROL_ACTION_WINDOW_SECONDS',
    # The floor below is a correctness bound, not a preference: it was raised after
    # a native restore reported failure because the control socket gave up while the
    # supervisor was still legitimately stopping three workers. max() applies it at
    # import, so a persisted app_config row would replace the floored value with a
    # smaller one and re-open that incident. Excluded so the floor always wins.
    'CONTROL_IPC_TIMEOUT_SECONDS',
    # Filesystem locations resolved from the RUNNING build, not chosen. Each is
    # computed at import from the bundle root (_bundle_data_root, which is
    # sys._MEIPASS on a frozen build) or from APP_DATA_DIR / the system temp dir,
    # so the correct value differs per container, per install and per launch.
    # Persisting one process's answer pins every other process to a path that
    # may not exist there, and the wizard hides them precisely because there is
    # no value an operator could usefully type. Excluded so they are never
    # written, never override, and any row an older version left is pruned.
    'MOOD_CENTROIDS_FILE',
    'GENRE_SUBGENRE_FILE',
    'PLUGINS_DIR',
    'IVF_DISK_CACHE_DIR',
    # Locations the native launchers hand every child through the environment
    # (native-build/native_common/child_env.py) from the install of THIS launch:
    # the bundled model files, the application data and temp directories and the
    # embedded database kind. A container reads the same keys from the image
    # layout. Persisting one launch's answer would pin an old install directory
    # after the application is moved or upgraded, with no wizard field to fix it.
    'APP_DATA_DIR',
    'COREML_MODEL_CACHE_DIR',
    'DATABASE_TYPE',
    'TEMP_DIR',
    'EMBEDDING_MODEL_PATH',
    'PREDICTION_MODEL_PATH',
    'CLAP_AUDIO_MODEL_PATH',
    'CLAP_TEXT_MODEL_PATH',
    'CLAP_SAE_ENCODER_PATH',
    'CLAP_SAE_MODEL_PATH',
    'CLAP_SAE_CONCEPTS_PATH',
    'BEAT_THIS_MODEL_PATH',
    'LYRICS_MODEL_DIR',
    'LYRICS_STUDENT_MODEL_DIR',
    'LYRICS_DEFAULT_TOPIC_EMBEDDING_CACHE_DIR',
    'CLAP_OTHER_FEATURES_CACHE_DIR',
    'CLAP_OTHER_FEATURES_CACHE_FILE',
    'FPCALC_BINARY',
    # The queue guard's task-type set is a correctness constant like the two
    # above it: a stale row from an older version would let a task type that has
    # since become blocking run in parallel with a catalogue job.
    'QUEUE_BLOCKING_TASK_TYPES',
    # The steering strengths the refine control offers are a correctness constant
    # too, not a preference: _snap_weight rounds every incoming weight to the
    # NEAREST of them, so a stale row silently rewrites what an API caller asked
    # for. An instance carrying an older row snapped a requested x10 back to x5,
    # halving a strength the caller had asked for and making the refinement look
    # ignored. Excluded so the shipped list always wins and any older row is
    # pruned.
    'CLAP_SAE_ALPHA_STEPS',
    # Import-time facts about THIS process, not settings. They are reassigned at
    # the end of _apply_db_overrides anyway, so a row only ever added junk.
    'DB_OVERRIDES_LOADED',
    'DB_DEFAULT_SERVER_PROJECTED',
    # Per-container process plumbing, NOT install-wide preferences. app_config is
    # shared by every container, so persisting one container's value forces it on
    # all of them at the next boot. AUDIO_MUSE_LISTENER_ID is the worst case: it
    # exists precisely to tell two worker containers on ONE host apart, so a
    # database-wide value collapses their acknowledgement rows onto a single
    # identity while pg_stat_activity still counts two LISTEN connections, and
    # every restart or stop handshake then times out reporting failure.
    'AUDIO_MUSE_LISTENER_ID',
    'SUPERVISORCTL_CMD',
    'SUPERVISOR_CONF',
    'DISABLE_FLASK_RESTART',
    'AUDIOMUSE_PLATFORM',
    'AUDIOMUSE_CONTROL_SOCKET',
    'AUDIOMUSE_CONTROL_HOST',
    'AUDIOMUSE_CONTROL_PORT',
    'ALCHEMY_ANCHOR_MAX_STORED_POINTS',
    # Per-endpoint result-count defaults. These DO reach the UI: each search page
    # renders one of them into its count input's value= attribute, so they are the
    # number the box starts on as well as the fallback for a direct API caller that
    # sends no count. They are deliberately env-only all the same. The wizard hides
    # them (HIDDEN_ADVANCED_FIELDS), and hiding alone would still mirror them into
    # app_config on the first boot, where a hidden row that overrides from the DB is
    # a value no operator could ever change again - not in the wizard, and not by the
    # environment variable the DB row outranks. Excluding them keeps them env-driven
    # and prunes any row an older boot left behind. To make one of these operator-
    # tunable instead, drop it from BOTH this set and HIDDEN_ADVANCED_FIELDS, the way
    # HYPERBOLIC_DEFAULT_LIMIT / ALCHEMY_DEFAULT_N_RESULTS / SONIC_FINGERPRINT_NEIGHBORS
    # / PATH_DEFAULT_LENGTH are handled.
    'SIMILARITY_DEFAULT_N_RESULTS',
    'ARTIST_SIMILARITY_DEFAULT_N_RESULTS',
    'CLAP_SEARCH_DEFAULT_LIMIT',
    'LYRICS_AXES_DEFAULT_LIMIT',
    'LYRICS_TEXT_DEFAULT_LIMIT',
    'SEM_GROVE_DEFAULT_LIMIT',
    # Search by Recording: the page's own knobs, env-only like the defaults above.
    'RECORDING_SEARCH_DEFAULT_N_RESULTS',
    'RECORDING_SEARCH_RECORD_SECONDS',
    'RECORDING_SEARCH_MAX_CLIP_SECONDS',
    'RECORDING_SEARCH_MAX_UPLOAD_MB',
    'RECORDING_SEARCH_TARGET_LEVEL_DB',
    'RECORDING_SEARCH_WARMUP_DURATION',
    # Built-in HTTPS is process-level plumbing, set from the environment like the
    # HTTP bind, never from the wizard.
    'FLASK_BUILTIN_HTTPS',
    'FLASK_HTTPS_CERT_DIR',
    # The neural fingerprint model is a file shipped with the image, not a setting.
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
}

# --- General Constants (Read from Environment Variables where applicable) ---
APP_VERSION = "v3.9.0"
MAX_DISTANCE = float(os.environ.get("MAX_DISTANCE", "0.5"))
MAX_SONGS_PER_CLUSTER = int(os.environ.get("MAX_SONGS_PER_CLUSTER", "0"))
MAX_SONGS_PER_ARTIST = int(os.getenv("MAX_SONGS_PER_ARTIST", "3")) # Max songs per artist in similarity results and clustering
# New: Default behavior for eliminating duplicates in similarity search. If param not passed to API, this is the default.
SIMILARITY_ELIMINATE_DUPLICATES_DEFAULT = os.environ.get("SIMILARITY_ELIMINATE_DUPLICATES_DEFAULT", "True").lower() == 'true'
# Default behavior for radius similarity mode. Can be toggled via environment variable.
SIMILARITY_RADIUS_DEFAULT = os.environ.get("SIMILARITY_RADIUS_DEFAULT", "True").lower() == 'true'
# Where every page's Instrumental switch starts, and the mode of the scheduled
# Sonic Fingerprint: mixed, instrumental_only or vocals_only.
# API calls without vocal_mode stay Mixed and each radio keeps its own mode.
INSTRUMENTAL_FILTER_DEFAULT = os.environ.get("INSTRUMENTAL_FILTER_DEFAULT", "mixed").strip().lower()
# Default result count when the similarity APIs are called without an explicit
# count. Each mirrors the value its page ships in its own input box.
SIMILARITY_DEFAULT_N_RESULTS = int(os.environ.get("SIMILARITY_DEFAULT_N_RESULTS", "50"))
ARTIST_SIMILARITY_DEFAULT_N_RESULTS = int(os.environ.get("ARTIST_SIMILARITY_DEFAULT_N_RESULTS", "10"))
# Optional radius-walk bucket-skip instrumentation (hidden debug flag, not a wizard param)
RADIUS_INSTRUMENTATION = os.environ.get("RADIUS_INSTRUMENTATION", "False").lower() == 'true'
NUM_RECENT_ALBUMS = int(os.getenv("NUM_RECENT_ALBUMS", "0")) # Convert to int
TOP_N_CLUSTERING_PLAYLIST = int(
    os.environ.get(
        "TOP_N_CLUSTERING_PLAYLIST",
        os.environ.get("MIN_CLUSTERING_TOP", os.environ.get("TOP_N_PLAYLISTS", "10")),
    )
)  # Exact final cap. MIN_CLUSTERING_TOP/TOP_N_PLAYLISTS are legacy env fallbacks.
MIN_PLAYLIST_SIZE_FOR_TOP_N = int(os.environ.get("MIN_PLAYLIST_SIZE_FOR_TOP_N", "20")) # Min songs for a playlist to be considered in the first pass of Top-N selection.
PLAYLIST_NAME_HISTORY_ROUNDS = int(os.environ.get("PLAYLIST_NAME_HISTORY_ROUNDS", "2")) # AI naming avoids playlist names from this many previous clustering rounds (per server).

# --- Algorithm Choose Constants (Read from Environment Variables) ---
CLUSTER_ALGORITHM = os.environ.get("CLUSTER_ALGORITHM", "kmeans") # accepted dbscan, kmeans, gmm, or spectral
AI_MODEL_PROVIDER = os.environ.get("AI_MODEL_PROVIDER", "NONE").upper() # Accepted: OLLAMA, OPENAI, GEMINI, MISTRAL, NONE
ENABLE_CLUSTERING_EMBEDDINGS = os.environ.get("ENABLE_CLUSTERING_EMBEDDINGS", "True").lower() == "true"

# --- GPU Acceleration for Clustering (Optional, requires NVIDIA GPU and RAPIDS cuML) ---
USE_GPU_CLUSTERING = os.environ.get("USE_GPU_CLUSTERING", "False").lower() == "true"

# --- Clustering Cleanup Behavior ---
# When True (default), existing '_automatic' playlists are deleted before new clusters are created.
# Set to False to preserve old automatic playlists when running clustering.
CLUSTERING_CLEANING = os.environ.get("CLUSTERING_CLEANING", "True").lower() == "true"

# When True, AI playlist naming also avoids names used in previous clustering runs
# (playlist_name_history + existing playlists on the server).
# Default False: only names created within the current run are avoided.
CLUSTER_NAMING_AI_HISTORY = os.environ.get("CLUSTER_NAMING_AI_HISTORY", "False").lower() == "true"

# --- DBSCAN Only Constants (Ranges for Evolutionary Approach) ---
# Default ranges for DBSCAN parameters
DBSCAN_EPS_MIN = float(os.getenv("DBSCAN_EPS_MIN", "0.1"))
DBSCAN_EPS_MAX = float(os.getenv("DBSCAN_EPS_MAX", "0.5"))
DBSCAN_MIN_SAMPLES_MIN = int(os.getenv("DBSCAN_MIN_SAMPLES_MIN", "5"))
DBSCAN_MIN_SAMPLES_MAX = int(os.getenv("DBSCAN_MIN_SAMPLES_MAX", "20"))


# --- KMEANS Only Constants (Ranges for Evolutionary Approach) ---
# Default ranges for KMeans parameters
NUM_CLUSTERS_MIN = int(os.getenv("NUM_CLUSTERS_MIN", "40"))
NUM_CLUSTERS_MAX = int(os.getenv("NUM_CLUSTERS_MAX", "100"))
# New for MiniBatchKMeans
USE_MINIBATCH_KMEANS = os.environ.get("USE_MINIBATCH_KMEANS", "False").lower() == "true" # Enable MiniBatchKMeans
MINIBATCH_KMEANS_PROCESSING_BATCH_SIZE = int(os.getenv("MINIBATCH_KMEANS_PROCESSING_BATCH_SIZE", "1000")) # Internal batch size for MiniBatchKMeans partial_fit

# --- GMM Only Constants (Ranges for Evolutionary Approach) ---
# Default ranges for GMM parameters
GMM_N_COMPONENTS_MIN = int(os.getenv("GMM_N_COMPONENTS_MIN", "40"))
GMM_N_COMPONENTS_MAX = int(os.getenv("GMM_N_COMPONENTS_MAX", "100"))
GMM_COVARIANCE_TYPE = os.environ.get("GMM_COVARIANCE_TYPE", "diag") # 'full', 'tied', 'diag', 'spherical'; diag is orders of magnitude faster on high-dim embeddings and statistically sounder at this scale

# --- SpectralClustering Only Constants (Ranges for Evolutionary Approach) ---
SPECTRAL_N_CLUSTERS_MIN = int(os.getenv("SPECTRAL_N_CLUSTERS_MIN", "40"))
SPECTRAL_N_CLUSTERS_MAX = int(os.getenv("SPECTRAL_N_CLUSTERS_MAX", "100"))
SPECTRAL_N_NEIGHBORS = int(os.getenv("SPECTRAL_N_NEIGHBORS", "20"))

# --- PCA Constants (Ranges for Evolutionary Approach) ---
# Default ranges for PCA components
PCA_COMPONENTS_MIN = int(os.getenv("PCA_COMPONENTS_MIN", "0")) # 0 to disable PCA
PCA_COMPONENTS_MAX = int(os.getenv("PCA_COMPONENTS_MAX", "199")) # Max components for PCA 8 for score vector, 199 for embedding

# --- Clustering Runs for Diversity (New Constant) ---
CLUSTERING_RUNS = int(os.environ.get("CLUSTERING_RUNS", "1000")) # Default to 100 runs for evolutionary search

# --- Per-server auto-calibration of clustering parameters and sampling percentile ---
CLUSTERING_AUTO_CALIBRATION = os.environ.get("CLUSTERING_AUTO_CALIBRATION", "True").lower() == "true" # Automatic parameter discovery per server; False = always use the configured defaults as-is
CLUSTERING_MAX_PLAYLIST_SONGS = int(os.environ.get("CLUSTERING_MAX_PLAYLIST_SONGS", "200")) # Calibration tries to keep playlists at or under this many songs (soft goal; big beats empty)
CLUSTERING_CALIBRATION_MAX_TRIES = int(os.environ.get("CLUSTERING_CALIBRATION_MAX_TRIES", "3")) # Quick single-iteration probes per server before the real run
CLUSTERING_SUBSET_SONGS = int(os.environ.get("CLUSTERING_SUBSET_SONGS", "10000")) # Exact per-iteration sample cap; all per-genre quotas are calculated before selecting tracks, and smaller libraries contribute every clusterable song
CLUSTERING_EARLY_STOP_BATCHES = int(os.environ.get("CLUSTERING_EARLY_STOP_BATCHES", "3")) # Stop enqueuing new batches after this many consecutive batches that brought back nothing better; a CRASHED batch counts as one of them, so this is also the number of failures that ends a run with the best result it holds. In-flight batches still drain
MAX_QUEUED_ANALYSIS_JOBS = int(os.environ.get("MAX_QUEUED_ANALYSIS_JOBS", "25")) # Max album analysis jobs to keep in task queue (reduced from 100 to prevent resource exhaustion)
# The analysis twin of CLUSTERING_STALL_TIMEOUT_MINUTES, and the same sliding
# window: an album job whose worker is alive but whose native code never returns
# holds its advisory lock, so reclaim cannot take it and the parent would wait on
# it forever. Any sign of life restarts the clock, a live album merely advancing
# one track included, so only a genuinely wedged album runs it out; it is then
# failed and reported in the album failure tally. 0 disables it.
ANALYSIS_STALL_TIMEOUT_MINUTES = int(os.environ.get("ANALYSIS_STALL_TIMEOUT_MINUTES", "60")) # Minutes without ANY change anywhere in the album drain - none finished, failed, and no live album advanced a track - before the parent gives up on the albums it is waiting for
# The bound on how OFTEN the valve above may fire in one run, and the analysis
# counterpart of CLUSTERING_EARLY_STOP_BATCHES. A worker that wedges on every
# album it claims makes the valve fire once per album forever - one stall window
# each - and the parent's own progress writes keep the wedged-main nudge blind to
# it, so without this bound a run never ends. 0 disables it.
ANALYSIS_MAX_STALL_GIVE_UPS = int(os.environ.get("ANALYSIS_MAX_STALL_GIVE_UPS", "3")) # How many times an analysis run may give up on a wedged album before it stops dispatching and finishes with what it has analysed

# --- Batching Constants for Clustering Runs ---
ITERATIONS_PER_BATCH_JOB = int(os.environ.get("ITERATIONS_PER_BATCH_JOB", "20")) # Number of clustering iterations per queued batch job
MAX_CONCURRENT_BATCH_JOBS = int(os.environ.get("MAX_CONCURRENT_BATCH_JOBS", "10")) # Max number of batch jobs to run concurrently

# IMPORTANT: Lower MAX_QUEUED_ANALYSIS_JOBS if experiencing resource exhaustion or server crashes
# Recommended values: 10-25 for servers with limited resources, 50-100 for powerful servers

# --- Clustering Batch Timeout and Failure Recovery ---
CLUSTERING_MAX_FAILED_BATCHES = int(os.environ.get("CLUSTERING_MAX_FAILED_BATCHES", "10")) # Upper bound on failed batches. Failures also count toward CLUSTERING_EARLY_STOP_BATCHES, so while that stays lower this bound is only reached when successes keep resetting the early-stop counter between failures
# Last-resort safety valve for the clustering parent's drain loop, NOT a per-batch
# budget: it measures the wall time during which NOTHING in the whole run changed
# (no batch finished, none failed, none was launched, no live batch appeared or
# disappeared). A batch wedged in non-returning native code keeps its worker alive,
# so the worker still holds the advisory lock, reclaim correctly leaves it alone and
# an unattended cron run would wait at a frozen generation count forever. When this
# expires the parent ends the batches a worker is HOLDING and launches the next one;
# only CLUSTERING_MAX_STALL_GIVE_UPS of those end the run. A live batch's own iteration counter counts as change,
# so a slow batch and one a fresh worker restarted after a worker death both keep the
# window open; only a batch producing nothing at all runs it out. Same 60 minutes as
# the predecessor CLUSTERING_BATCH_TIMEOUT_MINUTES, which was a per-batch budget that
# a merely slow batch could trip. 0 disables it.
CLUSTERING_STALL_TIMEOUT_MINUTES = int(os.environ.get("CLUSTERING_STALL_TIMEOUT_MINUTES", "60")) # Minutes without ANY change anywhere in a clustering run - no batch finished, failed, launched, and no live batch advanced even one iteration - before the parent gives up on the batches it is waiting for and launches the next one (0 = never give up)
# The clustering twin of ANALYSIS_MAX_STALL_GIVE_UPS, and the two are deliberately the
# same number. This used to be hard-wired to 1: the FIRST wedged batch ended the whole
# search, so an overnight run of fifty batches could return the result of five. One
# wedged batch is a wedged batch, not a wedged run - the parent ends it, launches the
# next one, and only gives up on the search after this many. It costs nothing to be
# generous here because a given-up batch is also counted as failed, so
# CLUSTERING_EARLY_STOP_BATCHES and CLUSTERING_MAX_FAILED_BATCHES still end a run whose
# batches are genuinely all dying. 0 = never stop launching over stalls.
CLUSTERING_MAX_STALL_GIVE_UPS = int(os.environ.get("CLUSTERING_MAX_STALL_GIVE_UPS", "3")) # How many times a clustering run may give up on a wedged batch before it stops launching new ones and finishes with its best result

# --- Batching Constants for Analysis ---
REBUILD_INDEX_BATCH_SIZE = int(os.environ.get("REBUILD_INDEX_BATCH_SIZE", "1000")) # Rebuild IVF index after this many albums are analyzed.
AUDIO_LOAD_TIMEOUT = int(os.getenv("AUDIO_LOAD_TIMEOUT", "600")) # Timeout in seconds for loading a single audio file (0 = no limit).
AUDIO_MIN_DECODED_FRACTION = float(os.getenv("AUDIO_MIN_DECODED_FRACTION", "0.5")) # Applies to the PyAV fallback only, never to a plain librosa load. When PyAV has to skip corrupt packets, at least this fraction of the duration the container declares must survive, otherwise the track counts as not decodable and is marked as such.
ANALYSIS_MONITOR_DB_INTERVAL = int(os.environ.get("ANALYSIS_MONITOR_DB_INTERVAL", "10")) # Min seconds between DB child-status reconciliations in the analysis monitor (0 = every poll; active jobs drain via the queue every poll regardless).

# --- Guided Evolutionary Clustering Constants ---
TOP_N_ELITES = int(os.environ.get("CLUSTERING_TOP_N_ELITES", "10")) # Number of best solutions to keep as elites
EXPLOITATION_START_FRACTION = float(os.environ.get("CLUSTERING_EXPLOITATION_START_FRACTION", "0.2")) # Fraction of runs before starting to use elites (e.g., 0.2 means after 20% of runs)
EXPLOITATION_PROBABILITY_CONFIG = float(os.environ.get("CLUSTERING_EXPLOITATION_PROBABILITY", "0.7")) # Probability of mutating an elite vs. random generation, once exploitation starts
MUTATION_INT_ABS_DELTA = int(os.environ.get("CLUSTERING_MUTATION_INT_ABS_DELTA", "3")) # Max absolute change for integer parameter mutation
MUTATION_FLOAT_ABS_DELTA = float(os.environ.get("CLUSTERING_MUTATION_FLOAT_ABS_DELTA", "0.05")) # Max absolute change for float parameter mutation (e.g., for DBSCAN eps)
MUTATION_KMEANS_COORD_FRACTION = float(os.environ.get("CLUSTERING_MUTATION_KMEANS_COORD_FRACTION", "0.05")) # Fractional change for KMeans centroid coordinates based on data range

# --- Scoring Weights for Enhanced Diversity Score ---
SCORE_WEIGHT_DIVERSITY = float(os.environ.get("SCORE_WEIGHT_DIVERSITY", "2.0")) # Weight for the base diversity (inter-playlist mood diversity)
SCORE_WEIGHT_PURITY = float(os.environ.get("SCORE_WEIGHT_PURITY", "1.0"))    # Weight for playlist purity (intra-playlist mood consistency)
SCORE_WEIGHT_OTHER_FEATURE_DIVERSITY = float(os.environ.get("SCORE_WEIGHT_OTHER_FEATURE_DIVERSITY", "0.0")) # New: Weight for inter-playlist other feature diversity
SCORE_WEIGHT_OTHER_FEATURE_PURITY = float(os.environ.get("SCORE_WEIGHT_OTHER_FEATURE_PURITY", "0.0"))       # New: Weight for intra-playlist other feature consistency
# --- Weights for Internal Validation Metrics ---
SCORE_WEIGHT_SILHOUETTE = float(os.environ.get("SCORE_WEIGHT_SILHOUETTE", "0.0")) # ex 0.6 - Weight for Silhouette Score - This metric measures how similar an object is to its own cluster compared to other clusters.
SCORE_WEIGHT_DAVIES_BOULDIN = float(os.environ.get("SCORE_WEIGHT_DAVIES_BOULDIN", "0.0")) # Set to 0 to effectively disable - This index quantifies the average similarity between each cluster and its most similar one
SCORE_WEIGHT_CALINSKI_HARABASZ = float(os.environ.get("SCORE_WEIGHT_CALINSKI_HARABASZ", "0.0")) # Set to 0 to effectively disable - This metric focuses on the ratio of between-cluster dispersion to within-cluster dispersion
TOP_K_MOODS_FOR_PURITY_CALCULATION = int(os.environ.get("TOP_K_MOODS_FOR_PURITY_CALCULATION", "3")) # Number of centroid's top moods to consider for purity

# --- Statistics for Raw Score Scaling (Mood Diversity and Purity) ---
# These are based on observed typical ranges for the raw scores.
# The 'sd' (standard deviation) is stored as requested but not used in the current LN + MinMax scaling.
# Constants for Log-Transformed and Standardized Mood Diversity
LN_MOOD_DIVERSITY_STATS = {
    "min": float(os.environ.get("LN_MOOD_DIVERSITY_MIN", "-0.1863")),
    "max": float(os.environ.get("LN_MOOD_DIVERSITY_MAX", "1.5518")),
    "mean": float(os.environ.get("LN_MOOD_DIVERSITY_MEAN", "0.9995")),
    "sd": float(os.environ.get("LN_MOOD_DIVERSITY_SD", "0.3541"))
}

# Constants for Log-Transformed and Standardized Mood Diversity WHEN EMBEDDINGS ARE USED
LN_MOOD_DIVERSITY_EMBEDING_STATS = { # Corrected spelling to "EMBEDING"
    "min": float(os.environ.get("LN_MOOD_DIVERSITY_EMBEDDING_MIN", "-0.174")),
    "max": float(os.environ.get("LN_MOOD_DIVERSITY_EMBEDDING_MAX", "0.570")),
    "mean": float(os.environ.get("LN_MOOD_DIVERSITY_EMBEDDING_MEAN", "-0.101")),
    "sd": float(os.environ.get("LN_MOOD_DIVERSITY_EMBEDDING_SD", "0.245")) # Kept env var name consistent for now
}

# Constants for Log-Transformed and Standardized Mood Purity
LN_MOOD_PURITY_STATS = {
    "min": float(os.environ.get("LN_MOOD_PURITY_MIN", "0.6981")),
    "max": float(os.environ.get("LN_MOOD_PURITY_MAX", "7.2848")),
    "mean": float(os.environ.get("LN_MOOD_PURITY_MEAN", "5.8679")),
    "sd": float(os.environ.get("LN_MOOD_PURITY_SD", "1.1557"))
}

# Constants for Log-Transformed and Standardized Mood Purity WHEN EMBEDDINGS ARE USED
LN_MOOD_PURITY_EMBEDING_STATS = { # Note: User provided "EMBEDING" spelling
    "min": float(os.environ.get("LN_MOOD_PURITY_EMBEDDING_MIN", "-0.494")),
    "max": float(os.environ.get("LN_MOOD_PURITY_EMBEDDING_MAX", "2.583")),
    "mean": float(os.environ.get("LN_MOOD_PURITY_EMBEDDING_MEAN", "0.673")),
    "sd": float(os.environ.get("LN_MOOD_PURITY_EMBEDDING_SD", "1.063"))
}

# --- Statistics for Log-Transformed and Standardized "Other Features" Scores ---
# IMPORTANT: Replace these placeholder values with actual statistics derived from your data.
# These are used for Z-score standardization of the "other features" diversity and purity.
LN_OTHER_FEATURES_DIVERSITY_STATS = {
    "min": float(os.environ.get("LN_OTHER_FEAT_DIV_MIN", "-0.19")), # Placeholder
    "max": float(os.environ.get("LN_OTHER_FEAT_DIV_MAX", "2.06")), # Placeholder
    "mean": float(os.environ.get("LN_OTHER_FEAT_DIV_MEAN", "1.5")), # Placeholder
    "sd": float(os.environ.get("LN_OTHER_FEAT_DIV_SD", "0.46"))      # Placeholder
}

LN_OTHER_FEATURES_PURITY_STATS = {
    "min": float(os.environ.get("LN_OTHER_FEAT_PUR_MIN", "8.67")),   # Updated value
    "max": float(os.environ.get("LN_OTHER_FEAT_PUR_MAX", "8.95")),   # Updated value
    "mean": float(os.environ.get("LN_OTHER_FEAT_PUR_MEAN", "8.84")),  # Updated value
    "sd": float(os.environ.get("LN_OTHER_FEAT_PUR_SD", "0.07"))     # Updated value
}

# Threshold for considering an "other feature" predominant in a playlist for purity calculation
OTHER_FEATURE_PREDOMINANCE_THRESHOLD_FOR_PURITY = float(os.environ.get("OTHER_FEATURE_PREDOMINANCE_THRESHOLD_FOR_PURITY", "0.3"))

# --- AI Playlist Naming ---
# USE_AI_PLAYLIST_NAMING is replaced by AI_MODEL_PROVIDER
OLLAMA_SERVER_URL = os.environ.get("OLLAMA_SERVER_URL", "http://localhost:11434/api/generate") # URL for your Ollama instance
OLLAMA_MODEL_NAME = os.environ.get("OLLAMA_MODEL_NAME", "qwen3.5:9b") # Ollama model to use

# Maximum number of songs to include in AI naming prompts (to avoid token limit issues)
# Large playlists will use only the first N songs for naming
MAX_SONGS_IN_AI_PROMPT = int(os.environ.get("MAX_SONGS_IN_AI_PROMPT", "25"))

# OpenAI API (also used for OpenRouter) - uses same API standard as Ollama
OPENAI_SERVER_URL = os.environ.get("OPENAI_SERVER_URL", os.environ.get("OLLAMA_SERVER_URL", "http://localhost:11434/api/generate"))
OPENAI_MODEL_NAME = os.environ.get("OPENAI_MODEL_NAME", os.environ.get("OLLAMA_MODEL_NAME", "llama3.1:8b"))
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "no-key-needed") # Set to "no-key-needed" for Ollama, or your actual API key for OpenAI/OpenRouter

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "") # Default API key
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-2.5-pro") # Default Gemini model gemini-2.5-pro, alternative gemini-2.5-flash

MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
MISTRAL_MODEL_NAME = os.environ.get("MISTRAL_MODEL_NAME", "ministral-3b-latest")

# AI Request Timeout Configuration
# Timeout in seconds for AI API requests. Increase this value if using slower hardware or larger models.
# For CPU-only Ollama instances or large models that take longer to generate responses, consider setting to 300-600 seconds.
# Default: 120 seconds for Ollama (tool calling/instant playlist), 60 seconds for OpenAI/Mistral
AI_REQUEST_TIMEOUT_SECONDS = int(os.environ.get("AI_REQUEST_TIMEOUT_SECONDS", "300"))

# Sampling temperature for the tool-calling (playlist planning) LLM request.
# Qwen3-family models officially warn against greedy decoding, so this stays above 0.
# It is well below the vendor's general-chat 0.7 because tool selection has to be
# reproducible: measured on qwen3.5:9b over a 40-query benchmark, the same prompt run
# twice picked a different tool set 7 times out of 40 at 0.7 and once out of 40 at 0.2,
# with the same plan quality and no repetition loops (the structured-output grammar
# bounds every array, so a loop cannot run away).
AI_TOOLCALL_TEMPERATURE = float(os.environ.get("AI_TOOLCALL_TEMPERATURE", "0.2"))

# Remaining sampling knobs for the tool-calling request, shared by both Ollama paths
# (native /api/chat and structured format=schema) so a plan does not depend on which
# path served it.
AI_TOOLCALL_TOP_P = float(os.environ.get("AI_TOOLCALL_TOP_P", "0.8"))
AI_TOOLCALL_TOP_K = int(os.environ.get("AI_TOOLCALL_TOP_K", "20"))
AI_TOOLCALL_MIN_P = float(os.environ.get("AI_TOOLCALL_MIN_P", "0.0"))
AI_TOOLCALL_NUM_PREDICT = int(os.environ.get("AI_TOOLCALL_NUM_PREDICT", "1536"))

# Maximum tool calls kept from one plan. Bounds both the planner cap and the
# structured-output grammar, which must agree or the grammar allows a call the
# planner would silently drop.
AI_MAX_TOOL_CALLS = int(os.environ.get("AI_MAX_TOOL_CALLS", "4"))

# Playlist naming asks the model for several one-word candidates in a single call and
# keeps the first one that passes validation. Resolving a rejected concept inside one
# response is far cheaper than a second round trip, and it defuses the name-collision
# rule that otherwise burns every retry once many playlists are already named.
AI_NAMING_CANDIDATES = int(os.environ.get("AI_NAMING_CANDIDATES", "10"))
# Number of multi-candidate rounds before naming gives up on the AI and composes a name
# locally. Each extra round re-prompts with every concept rejected so far.
# Naming deliberately sends no output-token cap: thinking models spend tokens on thought
# parts first, and a low cap makes them return nothing at all.
AI_NAMING_MAX_ATTEMPTS = int(os.environ.get("AI_NAMING_MAX_ATTEMPTS", "3"))

# Playlist naming mode. "concept" (the default) asks the AI for one grounded word and
# builds the title locally as "<Word> <Genre>". "title" is the classic behaviour: the AI
# writes the whole title from a sample of the playlist songs, following
# AI_NAMING_TITLE_PROMPT.
AI_NAMING_PROMPT_MODE = os.environ.get("AI_NAMING_PROMPT_MODE", "concept").strip().lower()

# Instructions sent in the "title" naming mode. Only these instructions are editable: the
# playlist song sample, capped by MAX_SONGS_IN_AI_PROMPT, is always appended after them.
# The _DEFAULT copy keeps a leading underscore so it is never persisted nor overridden by
# the database, which gives the setup wizard a pristine value to reset to.
_AI_NAMING_TITLE_PROMPT_DEFAULT = (
    'You are an expert music collector and MUST give a title to this playlist.\n'
    'The title MUST represent the mood and the activity of when you are listening to the playlist.\n'
    "The title MUST use ONLY standard ASCII (a-z, A-Z, 0-9, spaces, and - & ' ! . , ? ( ) [ ]).\n"
    'The title MUST be within the range of 5 to 40 characters long.\n'
    'No special fonts or emojis.\n'
    "* BAD EXAMPLES: 'Ambient Electronic Space - Electric Soundscapes - Emotional Waves' (Too long/descriptive)\n"
    "* BAD EXAMPLES: 'Blues Rock Fast Tracks' (Too direct/literal, not evocative enough)\n"
    "* BAD EXAMPLES: '\U0001d5dd\U0001d5c2\U0001d5c8 \U0001d5c2\U0001d5cb\U0001d5c8\U0001d5c7\U0001d5c2 \U0001d5c9\U0001d5cb\U0001d5c8\U0001d5c7\U0001d5c2' (Non-standard characters)\n"
    '\n'
    "CRITICAL: Your response MUST be ONLY the single playlist name. No explanations, no 'Playlist Name:', no numbering, no extra text or formatting whatsoever.\n"
    '\n'
)
AI_NAMING_TITLE_PROMPT = os.environ.get(
    "AI_NAMING_TITLE_PROMPT", _AI_NAMING_TITLE_PROMPT_DEFAULT
)

# Loopback URL the app answers on. Used by anything that has to wait for Flask to
# come back after restarting it (the restore runner, the native supervisors).
# NOT env-tunable: every actual bind (gunicorn in supervisord.conf, app.run, the
# native supervisors' health URL) is fixed at 8000, so an env override here could
# only point the readiness poll at a port Flask never answers on.
FLASK_BIND_PORT = 8000
FLASK_LOCAL_URL = f"http://127.0.0.1:{FLASK_BIND_PORT}/"
# Browsers hand the microphone only to pages on HTTPS or localhost, and a self-hosted
# app is reached as http://<ip>:8000, so the SAME port also answers HTTPS: the first
# byte of a connection tells a TLS handshake from an HTTP request, TLS is terminated
# in the web process with a self-signed certificate it generates once into
# FLASK_HTTPS_CERT_DIR, and the Search by Recording page sends its record button to
# https://<host>:8000. No extra port, nothing to publish. false switches it off.
FLASK_BUILTIN_HTTPS = os.environ.get("FLASK_BUILTIN_HTTPS", "true").lower() == "true"
# How long that wait may take before giving up and continuing anyway.
FLASK_READY_TIMEOUT_SECONDS = float(os.environ.get("FLASK_READY_TIMEOUT_SECONDS", "3600"))
# Web process idle heap trim: seconds of quiet before freed heap returns to the
# OS (glibc malloc_trim). 0 disables it.
FLASK_IDLE_HEAP_TRIM_SECONDS = float(os.environ.get("FLASK_IDLE_HEAP_TRIM_SECONDS", "60"))

# --- Postgres task queue (taskqueue/) ---
# The two queue names ('high' carries the user-facing coordinators so a fan-out
# of album children on 'default' can never starve them) and the jump-the-queue
# priority live in queue_names.py, NOT here. They are wire identifiers rather
# than tunables - supervisord's --queue argument has to match them - and this
# module is layer 0 at the MAX_CHAIN ceiling, so it cannot import them either.
# The queue lives in task_status itself: one row is both the job and its status,
# so the two can never drift. LISTEN/NOTIFY wakes an idle worker instantly and
# this poll is only the fallback for a notification lost to a dropped connection.
QUEUE_POLL_INTERVAL_SECONDS = float(os.getenv('QUEUE_POLL_INTERVAL_SECONDS', '15'))

# Kwargs that must NEVER be written into task_status.payload. A queue row is a
# durable database row: it is WAL-logged, replicated, and lands verbatim in every
# pg_dump the user downloads from the Backup page. Clustering is enqueued with the
# configured OpenAI/Gemini/Mistral keys as ordinary kwargs, so without this the
# user's API keys sat on up to 20 completed roots and shipped inside their backups.
# The queue strips these at enqueue and the worker re-reads them from config by the
# same name at run time, so the job still receives them and the row never holds one.
# Both queue connections spend most of their life blocked: the LISTEN socket
# sits in select() indefinitely, and the claim connection sits idle for the
# whole job whose advisory lock it is holding. The OS is the only thing that can
# tell either one that the peer is gone, and the app-wide 600s default meant a
# dropped link went unnoticed for over ten minutes on the two connections that
# carry cancels, reclaim notices and liveness itself.
# The same schedule is pushed to the SERVER side in database.py, and that half is
# the load-bearing one: the advisory lock that proves a worker is alive is
# released by Postgres, not by the client. A worker whose host vanished without a
# FIN/RST - a powered-off VM, a partitioned network - kept that lock for the
# Linux default of 7200 + 9*75 seconds, and for those two hours every reclaim
# cycle silently skipped the task. That is the one path that never recovered.
# Distinguishes multiple worker containers on ONE host in the control-plane ack
# rows; empty means the hostname alone is the listener identity.
AUDIO_MUSE_LISTENER_ID = os.environ.get('AUDIO_MUSE_LISTENER_ID', '')
QUEUE_KEEPALIVE_IDLE_SECONDS = int(os.getenv('QUEUE_KEEPALIVE_IDLE_SECONDS', '20'))
QUEUE_KEEPALIVE_INTERVAL_SECONDS = int(os.getenv('QUEUE_KEEPALIVE_INTERVAL_SECONDS', '10'))
QUEUE_KEEPALIVE_COUNT = int(os.getenv('QUEUE_KEEPALIVE_COUNT', '2'))


# A shared payload is cached in the worker so sibling jobs of one fan-out read it
# once instead of once each - but ONLY while it is small enough that holding it
# is cheaper than re-reading it. The clustering genre map is over a gigabyte of
# JSON on a large library and the batch parses it into an even larger dict, so
# caching that would pin both at once for the whole run. Above this size the body
# is read per job and freed with the job, which is exactly what the queue did
# before the shared slot existed.
QUEUE_SHARED_CACHE_MAX_BYTES = int(os.getenv('QUEUE_SHARED_CACHE_MAX_BYTES', str(8 * 1024 * 1024)))


# How long a RUNNING row must have gone without any write before reclaim will
# even probe its advisory lock. It is a tiebreak, not the signal: the authority
# is the advisory lock, which Postgres drops the instant the worker's connection
# does. This was 120s, which is most of why a dead worker took 2-3 minutes to
# notice, and it measured the wrong thing - `timestamp` is bumped by every
# progress write, so the more often a task reported the SLOWER its death was
# found, while a quiet task (a clustering batch, a migration fetch) sat past the
# grace for its whole run and got no protection from it at all.
QUEUE_ORPHAN_GRACE_SECONDS = int(os.getenv('QUEUE_ORPHAN_GRACE_SECONDS', '5'))

QUEUE_SECRET_KWARGS = (
    'openai_api_key_param',
    'gemini_api_key_param',
    'mistral_api_key_param',
)

# How many RESTARTS a task gets before it fails for good: 3 means the first
# attempt plus three more, the way worker-death reclaim always read it. ONE counter
# covers a worker death AND a task that raised - a media-server 502, an LLM
# timeout, a deadlock, a job child the kernel killed for memory - which is what
# every comparable queue does. A task that raises taskqueue.TaskFailed is
# never retried; everything else is. The wedged-main nudge spends from this same
# budget: it ends the worker and reclaim then charges the attempt.
# It counts ATTEMPTS THAT ENDED BADLY, not claims. The counter used to be
# incremented by the claim itself, so the first, healthy claim already spent one:
# a long root task that had merely been restarted twice was failed for good on
# the third restart, and a FAIL row is unreachable afterwards because the claim
# only looks at NEW rows and the reclaim only at RUNNING ones.
# A child (album, clustering batch, index rebuild) declares a smaller budget of
# ONE restart on its type in task_types.py: the next run re-queues whatever it
# missed, so three restarts only made its parent wait out three backoffs.
QUEUE_MAX_ATTEMPTS = max(1, int(os.getenv('QUEUE_MAX_ATTEMPTS', '3')))
# The wait before a task that raised is attempted again: doubles per attempt
# from the base, capped at the max, with a small jitter so a burst of failures
# does not retry in lockstep. Worker-death reclaim is NOT delayed by this - a
# task whose worker died resumes at once, as it always has. Sized for overnight
# batch work, where a few minutes of waiting is nothing and a media server that
# is down for two of them is the case the retry exists for.
QUEUE_RETRY_BASE_SECONDS = float(os.getenv('QUEUE_RETRY_BASE_SECONDS', '30'))
QUEUE_RETRY_MAX_SECONDS = float(os.getenv('QUEUE_RETRY_MAX_SECONDS', '600'))
# How often a running task re-reads its own row, and its parent's, to notice it
# was cancelled. Every task shares one cancel check (tasks.task_run) and this is
# its only cadence.
QUEUE_CANCEL_CHECK_SECONDS = float(os.getenv('QUEUE_CANCEL_CHECK_SECONDS', '2'))
# A main task whose worker process is ALIVE but whose row has not changed for this
# long is wedged, not working: reclaim deliberately will not touch it, because its
# advisory lock is still held, so it would block every other main task forever.
# Maintenance sends it a cancel, which ends that worker's process tree; supervisord
# restarts the worker and the normal reclaim then requeues the task, so it RESUMES
# from its persisted progress rather than being thrown away. Well above any silence
# a healthy run has (clustering's AI naming phase is the longest). 0 disables it.
QUEUE_WEDGED_MAIN_TASK_MINUTES = int(os.environ.get("QUEUE_WEDGED_MAIN_TASK_MINUTES", "180")) # Minutes a RUNNING main task row may stay unchanged while its worker is still alive before maintenance restarts that worker
# A wedged task that has ignored the cancel for this many multiples of the limit
# above has provably not run Python since (a worker that can hear the NOTIFY
# dies within seconds), so maintenance terminates its database backends instead,
# which drops the advisory lock that is holding the queue. A global timing ratio,
# deliberately not a per-task-type property.
QUEUE_WEDGED_ESCALATE_FACTOR = max(
    1.0, float(os.getenv('QUEUE_WEDGED_ESCALATE_FACTOR', '2'))
)
# Jobs a worker runs before recycling itself, bounding native-extension leaks the
# same way the queue worker's max_jobs did.
QUEUE_MAX_JOBS = int(os.getenv('QUEUE_MAX_JOBS', '50'))
QUEUE_MAX_JOBS_HIGH = int(os.getenv('QUEUE_MAX_JOBS_HIGH', '100'))
# How often the elected maintenance process reclaims tasks whose worker died.
# One indexed scan plus one pg_try_advisory_lock per RUNNING candidate, so this
# is cheap enough to run every few seconds. It used to be 60s AND to drag the
# slow passes below along with it, which is why it could not be lowered.
QUEUE_ORPHAN_SCAN_SECONDS = float(os.getenv('QUEUE_ORPHAN_SCAN_SECONDS', '5'))
# How often the same elected process runs the slow half: failing stale
# in-process rows, resuming a migration handshake, and dropping the shared
# payload a terminal row still holds. Nothing here prunes; see below.
QUEUE_RETENTION_SCAN_SECONDS = float(os.getenv('QUEUE_RETENTION_SCAN_SECONDS', '300'))
# How long a worker or listener waits before retrying a dropped Postgres
# connection. One definition for both halves; it used to be a literal 2.0 in
# each file.
QUEUE_RECONNECT_DELAY_SECONDS = float(os.getenv('QUEUE_RECONNECT_DELAY_SECONDS', '2'))
# How long a row written by an in-process owner (inline alchemy radio, a staged
# migration alignment) must sit untouched before maintenance fails it. Worker
# rows are reclaimed by advisory lock instead and never reach this.
QUEUE_INLINE_STALE_SECONDS = float(os.getenv('QUEUE_INLINE_STALE_SECONDS', '1800'))
# Retention needs NO knob and has no code. A starting run empties the table, a
# Cancel empties it, and a finishing run empties it apart from its own one-line
# recap - so task_status holds the run happening now or the recap of the last
# one, and never more than that. There is nothing to cap, age, rank or prune.
# SIGTERM to SIGKILL window when a worker kills its own process tree, long enough
# for loky to release its /dev/shm segments.
QUEUE_KILL_GRACE_SECONDS = float(os.getenv('QUEUE_KILL_GRACE_SECONDS', '5'))
# One budget for ask-and-confirm on a worker restart/stop/start request. It is how
# long a CALLER waits for the acknowledgement and nothing else: a caller may stop
# waiting long before the action itself ends, the request row is left RUNNING on
# purpose, and the late acknowledgements still land on it. How long the ACTION may
# legitimately RUN is QUEUE_CONTROL_ACTION_WINDOW_SECONDS below, and the two must
# never be aliased again - reclaim used to stand down for this ack-wait budget, so
# a restart that legitimately took 45s charged a worker-loss attempt from t=30.
QUEUE_CONTROL_TIMEOUT_SECONDS = float(os.getenv('QUEUE_CONTROL_TIMEOUT_SECONDS', '30'))
# A restart that is only ADVISORY - saving the wizard, changing the default
# server, installing a plugin - is answered on a request thread, so it must not
# hold that thread for the full deadline above just to report an acknowledgement
# the user is not waiting on.
QUEUE_CONTROL_ADVISORY_TIMEOUT_SECONDS = min(
    5.0, float(os.getenv('QUEUE_CONTROL_ADVISORY_TIMEOUT_SECONDS', '5'))
)
# How often the publisher re-counts acknowledgements while it waits.
QUEUE_CONTROL_POLL_INTERVAL_SECONDS = float(
    os.getenv('QUEUE_CONTROL_POLL_INTERVAL_SECONDS', '0.25')
)
# Native builds drive the tray supervisor over a unix socket / loopback port.
# This is the LOCAL IPC action timeout - the analogue of the hardcoded
# subprocess timeout run_supervisorctl_detail uses for supervisorctl - NOT the
# queue's ask-and-confirm budget above, so the two must not be aliased.
# The control server answers only AFTER synchronously stopping and starting all
# three worker children, and a worst-case stop is 15s TERM plus kill plus 5s per
# child on Windows (10 plus 5 elsewhere), so three busy workers need 45-60s. A
# timeout below that makes a CORRECT restart report failure, the listener records
# a FAIL and skips the uncharged requeue, and the tasks this deliberate restart
# killed are reclaimed WITH an attempt charge - three wizard saves during one long
# analysis then exhaust QUEUE_MAX_ATTEMPTS and fail the run for good. The floor is
# not negotiable downwards; it was already raised once after that incident.
CONTROL_IPC_TIMEOUT_SECONDS = max(
    75.0, float(os.getenv('AUDIO_MUSE_CONTROL_IPC_TIMEOUT_SECONDS', '120'))
)
# The ONE truth about how long a DELIBERATE control action can still be running,
# and therefore the only window in which a task whose worker is being restarted on
# purpose must not be charged a worker-loss attempt. The listener runs the
# supervisor action SYNCHRONOUSLY - bounded by the IPC budget above, which is the
# 45-60s a three-worker stop really costs - and only then requeues the stopped
# workers' tasks and records its acknowledgement, so the request row is in flight
# for the action plus one handshake round trip.
# Three consumers read this and they MUST read the same number: maintenance's
# reclaim stand-down, the exemption that spares a handshake somebody is still
# waiting on from the next publisher's cleanup, and the restore's stop request. A
# stand-down shorter than the action lets the first worker back charge attempts for
# workers that are still being restarted; an exemption shorter than the stand-down
# lets a second publisher delete the very request row the stand-down reads; a
# restore stop shorter than the action answers 503 while the fleet is still
# legitimately stopping.
# DERIVED, deliberately not a knob of its own: a window an operator could set below
# the action it has to cover would silently reopen exactly that bug, and widening
# the IPC budget widens this with it.
# It still EXPIRES, and this is precisely what bounds it: the request row's
# timestamp is written once when the action is published and is never refreshed
# while it runs, so a control row a crashed listener left RUNNING suspends reclaim
# for this long and not one second longer. Refreshing that timestamp as the action
# progressed would need a heartbeat thread in the listener, and a heartbeat that
# outlived a wedged action is the unbounded stand-down this must never have.
QUEUE_CONTROL_ACTION_WINDOW_SECONDS = (
    CONTROL_IPC_TIMEOUT_SECONDS + QUEUE_CONTROL_TIMEOUT_SECONDS
)
# Errors kept on a failed root row. The user needs a sample, not a transcript.
QUEUE_MAX_ERRORS_KEPT = max(1, int(os.getenv('QUEUE_MAX_ERRORS_KEPT', '5')))
# The web process's hourly blob-table space sweep (see taskqueue.maintenance).
# Autovacuum's threshold counts ROWS, so a table of a few huge blobs never
# qualifies; this sweep VACUUMs what autovacuum cannot reach. Plain VACUUM only,
# so readers and writers are never blocked. MIN_BYTES is the floor below which a
# non-bytea table is left to autovacuum; a table is swept however big it is.
BLOB_RECLAIM_MIN_BYTES = int(os.getenv('BLOB_RECLAIM_MIN_BYTES', str(1024 * 1024)))
BLOB_RECLAIM_STARTUP_DELAY_SECONDS = float(os.getenv('BLOB_RECLAIM_STARTUP_DELAY_SECONDS', '120'))
BLOB_RECLAIM_INTERVAL_SECONDS = float(os.getenv('BLOB_RECLAIM_INTERVAL_SECONDS', '3600'))
BLOB_RECLAIM_LOCK_TIMEOUT = os.getenv('BLOB_RECLAIM_LOCK_TIMEOUT', '2s')
BLOB_RECLAIM_STATEMENT_TIMEOUT = os.getenv('BLOB_RECLAIM_STATEMENT_TIMEOUT', '10min')
BLOB_RECLAIM_SNAPSHOT_GRACE_SECONDS = float(os.getenv('BLOB_RECLAIM_SNAPSHOT_GRACE_SECONDS', '30'))

# Construct DATABASE_URL from individual components for better security in K8s
POSTGRES_USER = os.environ.get("POSTGRES_USER", "audiomuse")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "audiomusepassword")
POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "postgres-service.playlist") # Default for K8s
POSTGRES_PORT = os.environ.get("POSTGRES_PORT", "5432")
POSTGRES_DB = os.environ.get("POSTGRES_DB", "audiomusedb")

from urllib.parse import quote

# Percent-encode username and password to safely include special characters like '@' in the URI
_pg_user_esc = quote(POSTGRES_USER, safe='')
_pg_pass_esc = quote(POSTGRES_PASSWORD, safe='')

# The host has three shapes and each needs different treatment.
# A Unix socket directory (the standalone builds use one) is percent-encoded whole,
# INCLUDING any ':', which is how libpq expects a socket path inside a URI; leaving
# ':' unescaped let a path like /run/pg:1 split into host "/run/pg" and port "1".
# A bare IPv6 literal must be bracketed or its own colons are read as the port
# separator. Anything already bracketed, or a plain name or IPv4, passes through.
if POSTGRES_HOST.startswith('/'):
    _pg_host_esc = quote(POSTGRES_HOST, safe='')
elif ':' in POSTGRES_HOST and not POSTGRES_HOST.startswith('['):
    _pg_host_esc = '[' + quote(POSTGRES_HOST, safe=':') + ']'
else:
    _pg_host_esc = quote(POSTGRES_HOST, safe='[]:')

# Database name and port are escaped too. Every part has to be, or a stray '/',
# '?' or '#' in one of them re-splits the URI: a port of "5432/evil" silently
# moves the connection to a database named "evil/<db>" instead of failing.
_pg_db_esc = quote(POSTGRES_DB, safe='')
_pg_port_esc = quote(POSTGRES_PORT, safe='')

_DERIVED_DATABASE_URL = (
    f"postgresql://{_pg_user_esc}:{_pg_pass_esc}@{_pg_host_esc}:{_pg_port_esc}/{_pg_db_esc}"
)

DATABASE_TYPE = os.environ.get("DATABASE_TYPE", "postgres").lower()
APP_DATA_DIR = os.environ.get("APP_DATA_DIR", "")
# Where CoreML keeps the compiled models it reuses across sessions; the macOS launcher hands
# each worker its own folder, emptied when the worker starts. Empty (everywhere else) = no cache.
COREML_MODEL_CACHE_DIR = os.environ.get("COREML_MODEL_CACHE_DIR", "")
AUDIOMUSE_PLATFORM = os.environ.get("AUDIOMUSE_PLATFORM", "").lower()
AUDIOMUSE_CONTROL_SOCKET = os.environ.get("AUDIOMUSE_CONTROL_SOCKET", "")
AUDIOMUSE_CONTROL_HOST = os.environ.get("AUDIOMUSE_CONTROL_HOST", "")
AUDIOMUSE_CONTROL_PORT = os.environ.get("AUDIOMUSE_CONTROL_PORT", "")

# Container builds drive supervisord instead of the native control endpoint above:
# where its client binary and its config file live, plus the escape hatch that
# stops Flask from restarting itself at all (for a process supervised by something
# that has no supervisorctl). All three are per-container plumbing, so they stay
# in SETUP_BOOTSTRAP_EXCLUDED_KEYS and are never mirrored into app_config.
SUPERVISORCTL_CMD = os.environ.get("SUPERVISORCTL_CMD", "/usr/bin/supervisorctl")
SUPERVISOR_CONF = os.environ.get("SUPERVISOR_CONF", "/etc/supervisor/conf.d/supervisord.conf")
DISABLE_FLASK_RESTART = os.environ.get("DISABLE_FLASK_RESTART", "false").lower() == "true"

# DATABASE_URL is DERIVED, never configured. Every deployment sets the five
# POSTGRES_* parts and this is the single place that assembles them, so a
# DATABASE_URL in the environment is deliberately ignored: two config sources for
# one connection is what broke pg_dump when only one of them was set (#832).
DATABASE_URL = _DERIVED_DATABASE_URL

# --- Classifier Constant ---
MOOD_LABELS = [
    'rock', 'pop', 'alternative', 'indie', 'electronic', 'female vocalists', 'dance', '00s', 'alternative rock', 'jazz',
    'beautiful', 'metal', 'chillout', 'male vocalists', 'classic rock', 'soul', 'indie rock', 'Mellow', 'electronica', '80s',
    'folk', '90s', 'chill', 'instrumental', 'punk', 'oldies', 'blues', 'hard rock', 'ambient', 'acoustic', 'experimental',
    'female vocalist', 'guitar', 'Hip-Hop', '70s', 'party', 'country', 'easy listening', 'sexy', 'catchy', 'funk', 'electro',
    'heavy metal', 'Progressive rock', '60s', 'rnb', 'indie pop', 'sad', 'House', 'happy'
]

TOP_N_MOODS = int(os.environ.get("TOP_N_MOODS", "5"))  # Number of top moods to consider (configurable via env)
EMBEDDING_MODEL_PATH = os.environ.get("EMBEDDING_MODEL_PATH", "/app/model/musicnn_embedding.onnx")
PREDICTION_MODEL_PATH = os.environ.get("PREDICTION_MODEL_PATH", "/app/model/musicnn_prediction.onnx")
EMBEDDING_DIMENSION = 200

# --- Hyperbolic Explorer (Poincare ball over the MusiCNN embeddings) ---
# proj(x) = tanh(||x|| / s) * (x / ||x||), R = ||proj(x)||. The scale s is
# calibrated from the catalogue's real norm distribution (percentile
# HYPERBOLIC_RADIUS_PERCENTILE) instead of hardcoded, because the bare formula
# saturates tanh past ||x|| ~= 3 and flattens all radial separation. A value of
# None means auto-calibrate once and persist the result in app_config.
HYPERBOLIC_RADIUS_SCALE = float(os.environ.get("HYPERBOLIC_RADIUS_SCALE") or "0") or None
HYPERBOLIC_RADIUS_PERCENTILE = float(os.environ.get("HYPERBOLIC_RADIUS_PERCENTILE", "95"))
# Candidate over-fetch multiplier applied before the hyperbolic re-ranking and
# de-duplication pass (roots / niche radius windows and the similar mode's
# pre-dedup slice over the projected catalogue).
HYPERBOLIC_CANDIDATE_OVERFETCH = int(os.environ.get("HYPERBOLIC_CANDIDATE_OVERFETCH", "4"))
# Fraction of the radial range that roots/niche modes must move before a
# candidate qualifies, so the two modes visibly differ from plain similar.
# Roots only returns tracks at least this fraction deeper toward the origin
# (radius < seed_radius * (1 - spread)); niche only tracks at least this
# fraction of the remaining distance toward the boundary (radius >
# seed_radius + (1 - seed_radius) * spread). The candidates are then ranked by
# exact Poincare distance within that window. At 0 roots/niche return the tracks
# nearest the seed (Poincare distance) on the chosen side of the seed radius.
HYPERBOLIC_RADIAL_SPREAD = float(os.environ.get("HYPERBOLIC_RADIAL_SPREAD", "0.15"))
HYPERBOLIC_DEFAULT_LIMIT = int(os.environ.get("HYPERBOLIC_DEFAULT_LIMIT", "50"))
# Directory tree shape: when genre_subgenre.json is present and dimensionally
# usable the root is a MAIN GENRE partition (nearest genre centroid), then a
# SUBGENRE partition (nearest of that genre's subgenres), then named k-means
# clusters for any subgenre still above the target leaf size - exactly three
# levels (GENRE -> SUBGENRE -> NAMED CLUSTER), nothing deeper. Without usable
# genre data the tree falls back to a legacy mood partition
# (mood_centroids_real_080_clap.json) followed by a main-genre partition, then
# the same named-cluster level. Only TARGET sizes are derived from the
# catalogue size at cache-build time, so a 500-track library and a 500,000-track
# library each get a browsable tree instead of one fixed shape.
# Below this many tracks, a folder (mood, genre, subgenre) stops splitting and
# lists its tracks directly instead of generating clusters.
HYPERBOLIC_TARGET_LEAF_SIZE = int(os.environ.get("HYPERBOLIC_TARGET_LEAF_SIZE", "150"))
# Minimum songs a named cluster must hold to survive tree build. Clusters below
# this are pruned, and any subgenre left without at least one surviving cluster
# is hidden entirely (a genre with no subgenres is hidden too). The tree is
# built per server, so each server only shows genres/subgenres it can actually
# back with a real cluster of songs.
HYPERBOLIC_MIN_CLUSTER_SIZE = int(os.environ.get("HYPERBOLIC_MIN_CLUSTER_SIZE", "20"))

# Duration (in seconds) to keep the Hyperbolic Explorer tree cache loaded after
# last use. Unlike the other indexes it is a fully materialized Python object
# tree (not disk-paged), so it is lazy-loaded when the /hyperbolic page opens
# and auto-unloads after this idle period to free RAM.
HYPERBOLIC_TREE_WARMUP_DURATION = int(os.environ.get("HYPERBOLIC_TREE_WARMUP_DURATION", "300"))

# Geodesic Journey: the walk along the exact Poincare geodesic between two
# songs. A geodesic in negatively curved space bows toward the origin, so the
# walk descends through the region general enough to contain both endpoints
# (the continuous analogue of their lowest common ancestor) and climbs back
# out - which is what makes it different from the Sonic Path page's straight
# line through raw space.
# Number of songs in the walk INCLUDING both endpoints. Evenly spaced t on a
# Poincare geodesic is evenly spaced hyperbolic arc length, so every step
# covers the same musical distance.
HYPERBOLIC_JOURNEY_DEFAULT_LENGTH = int(os.environ.get("HYPERBOLIC_JOURNEY_DEFAULT_LENGTH", "25"))
# The walk ranks the whole projected catalogue by exact Poincare distance
# directly against the embedding table - no IVF index and no cosine shortcut.
# How much deeper than the true geodesic the walk dips toward the origin,
# through a bump that is zero at both endpoints. 0 is the exact (shortest)
# geodesic; higher values buy a longer detour through more general territory
# without moving where the walk starts or ends.
HYPERBOLIC_JOURNEY_ANCESTRY_DIVE = float(os.environ.get("HYPERBOLIC_JOURNEY_ANCESTRY_DIVE", "0.20"))
# Samples of the ideal geodesic returned for the Poincare disk drawing. The
# whole geodesic lies in the 2-plane spanned by its endpoints, so these are an
# exact picture of it, not an approximation of a higher-dimensional curve.
HYPERBOLIC_JOURNEY_PATH_SAMPLES = int(os.environ.get("HYPERBOLIC_JOURNEY_PATH_SAMPLES", "96"))
# Disk-paged Poincare IVF index for the Hyperbolic Explorer: the projected
# catalogue is partitioned by hyperbolic k-means into 8*sqrt(n) cells (the same
# rule and the same IVF_NLIST_MAX / IVF_TRAIN_POINTS_PER_CELL / IVF_NPROBE knobs
# as the other IVF indexes above), so the cell count grows with the library.
# The cell directory and the coarse centroids live in memory; the cell vectors
# stay in ivf_dir and are decoded on demand, bounded by HYPERBOLIC_INDEX_CACHE_MB
# so the full projected set never sits in RAM.
HYPERBOLIC_INDEX_CACHE_MB = int(os.environ.get("HYPERBOLIC_INDEX_CACHE_MB", "256"))
# Exact nearest candidates per journey waypoint pulled from the Poincare index.
HYPERBOLIC_JOURNEY_CANDIDATES_PER_STEP = int(os.environ.get("HYPERBOLIC_JOURNEY_CANDIDATES_PER_STEP", "60"))

# --- CLAP Model Constants (for text search) ---
CLAP_ENABLED = os.environ.get("CLAP_ENABLED", "true").lower() == "true"
# Lyrics analysis feature toggle. When false, the lyrics step is skipped entirely.
LYRICS_ENABLED = os.environ.get("LYRICS_ENABLED", "true").lower() == "true"
# When true, look up lyrics from user-configured external APIs before falling back to the audio.
LYRICS_API_ENABLE = os.environ.get("LYRICS_API_ENABLE", "true").lower() == "true"
# When true, a song without written lyrics is listened to: the lyrics student hears
# the lyrics embedding in the audio.
LYRICS_ASR_ENABLE = os.environ.get("LYRICS_ASR_ENABLE", "true").lower() == "true"
# How sure the lyrics student must be that somebody sings (0 to 1). Below this the
# song is treated as instrumental and gets the instrumental sentinel. At 0.7 about
# 99% of the songs with lyrics are kept and 95% of the instrumental ones recognised.
LYRICS_STUDENT_MIN_SINGING = float(os.environ.get("LYRICS_STUDENT_MIN_SINGING", "0.7"))
# From this value on the lyrics student is trusted alone. Between the two values the
# voice detection (VAD_VOICE_RECOGNITION) decides if the song is instrumental.
LYRICS_STUDENT_SURE_SINGING = float(os.environ.get("LYRICS_STUDENT_SURE_SINGING", "0.9"))
# Free memory (GB) needed to load the lyrics student. With less it is not loaded and the
# song is stored as instrumental, so it is not analyzed again at every run.
LYRICS_STUDENT_MIN_FREE_RAM_GB = float(os.environ.get("LYRICS_STUDENT_MIN_FREE_RAM_GB", "1.5"))
LYRICS_MUSICNN_SKIP = os.environ.get("LYRICS_MUSICNN_SKIP", "false").lower() == "true"
# Timeout (seconds) for fetching embedded lyrics from the configured media server
# (Jellyfin / Emby / Navidrome / Lyrion). Increase if your server fetches lyrics
# on-the-fly via plugins (e.g. Navidrome lyrics plugins) that may take several
# seconds to respond. Set 0 to disable the lookup.
MUSICSERVER_LYRICS_TIMEOUT = float(os.environ.get("MUSICSERVER_LYRICS_TIMEOUT", "2.5"))
# User-configurable lyrics API slots (up to 2).
# Each slot stores: url_template, lyrics_field, artist_param, title_param, api_key_param, api_key_value
# e.g. LYRICS_API_1_URL_TEMPLATE = "https://example.com/api/get?{artist_param}={artist}&{title_param}={title}"
LYRICS_API_1_URL_TEMPLATE  = os.environ.get("LYRICS_API_1_URL_TEMPLATE",  "")
LYRICS_API_1_ARTIST_PARAM  = os.environ.get("LYRICS_API_1_ARTIST_PARAM",  "artist_name")
LYRICS_API_1_TITLE_PARAM   = os.environ.get("LYRICS_API_1_TITLE_PARAM",   "track_name")
LYRICS_API_1_LYRICS_FIELD  = os.environ.get("LYRICS_API_1_LYRICS_FIELD",  "plainLyrics")
LYRICS_API_1_APIKEY_PARAM  = os.environ.get("LYRICS_API_1_APIKEY_PARAM",  "")
LYRICS_API_1_APIKEY_VALUE  = os.environ.get("LYRICS_API_1_APIKEY_VALUE",  "")
LYRICS_API_1_TIMEOUT       = float(os.environ.get("LYRICS_API_1_TIMEOUT",   "5.0"))
LYRICS_API_2_URL_TEMPLATE  = os.environ.get("LYRICS_API_2_URL_TEMPLATE",  "")
LYRICS_API_2_ARTIST_PARAM  = os.environ.get("LYRICS_API_2_ARTIST_PARAM",  "artist")
LYRICS_API_2_TITLE_PARAM   = os.environ.get("LYRICS_API_2_TITLE_PARAM",   "title")
LYRICS_API_2_LYRICS_FIELD  = os.environ.get("LYRICS_API_2_LYRICS_FIELD",  "lyrics")
LYRICS_API_2_APIKEY_PARAM  = os.environ.get("LYRICS_API_2_APIKEY_PARAM",  "")
LYRICS_API_2_APIKEY_VALUE  = os.environ.get("LYRICS_API_2_APIKEY_VALUE",  "")
LYRICS_API_2_TIMEOUT       = float(os.environ.get("LYRICS_API_2_TIMEOUT",   "5.0"))
LYRICS_ASR_MIN_AVG_LOGPROB = float(os.environ.get("LYRICS_ASR_MIN_AVG_LOGPROB", "-1.0"))
LYRICS_ASR_NON_ENGLISH_MIN_LOGPROB = float(os.environ.get("LYRICS_ASR_NON_ENGLISH_MIN_LOGPROB", "-0.85"))
# Root the image unpacks its model bundles under. Every model directory below
# defaults inside it, so the path is written here once and referenced after.
LYRICS_MODEL_DIR = os.environ.get("LYRICS_MODEL_DIR", "/app/model")
# Where the lyrics student (Whisper-small encoder + the student that turns what it
# hears into a lyrics embedding) is extracted. Pre-bundled in the official Docker
# image and the native apps from lyrics_model_student_v2.tar.gz (project release).
LYRICS_STUDENT_MODEL_DIR = os.environ.get(
    "LYRICS_STUDENT_MODEL_DIR",
    os.path.join(LYRICS_MODEL_DIR, "lyrics-student-onnx"),
)
LYRICS_MAX_SONGS_TO_ANALYZE = 1000
LYRICS_SUPPORTED_AUDIO_EXTENSIONS = {
    '.wav', '.mp3', '.m4a', '.flac', '.ogg', '.opus', '.aac', '.aiff', '.aif', '.mp4'
}
# Minimum seconds of voiced audio Silero VAD must detect in a song. Below this, the
# song is treated as instrumental and the instrumental embedding sentinel is used
# instead. It decides when the lyrics student is unsure, and always before the ASR
# backend of a plugin.
VAD_VOICE_RECOGNITION = int(os.environ.get("VAD_VOICE_RECOGNITION", "25"))

LYRICS_DEFAULT_SAMPLE_RATE = 16000
LYRICS_DEFAULT_SEGMENT_DURATION = 60.0
LYRICS_DEFAULT_TOPIC_EMBEDDING_MODEL = 'Alibaba-NLP/gte-multilingual-base'
LYRICS_DEFAULT_TOPIC_EMBEDDING_CACHE_DIR = os.path.join(LYRICS_MODEL_DIR, 'gte-multilingual-base')
# Dimension of the gte-multilingual-base sentence embedding stored in
# lyrics_embedding.embedding and used to build the lyrics ivf index.
LYRICS_EMBEDDING_DIMENSION = int(os.environ.get("LYRICS_EMBEDDING_DIMENSION", "768"))

# Minimum number of CHARACTERS (not words) a transcript must have for the
# lyrics pipeline to compute an embedding. Below this, the song is treated
# as having no usable lyrics and gets the instrumental sentinel. Char-based
# instead of word-based so CJK / Thai / Lao scripts - which have no spaces
# between words - aren't all collapsed to "1 word" by str.split() and
# spuriously dropped. 250 chars ~ 50 English words at 5 chars/word average,
# or ~150 CJK chars (roughly equivalent lyrical content).
LYRICS_MIN_CHARS_FOR_EMBEDDING = int(os.environ.get("LYRICS_MIN_CHARS_FOR_EMBEDDING", "250"))
# Repetition gate for text-source lyrics (media server / external API). Pure
# ad-lib or filler content ("woo woo woo...") compresses far more than real
# lyrics, so a high zlib compression ratio flags it. Above this ratio the text
# is dropped before embedding, preventing nonsensical content from polluting
# embeddings (issue #543). Set deliberately high so genuinely chorus-heavy real
# songs (~7-8) survive while extreme ad-lib repetition (~30-40+) is removed.
# Set to 0 to disable the gate.
LYRICS_TEXT_MAX_COMPRESSION_RATIO = float(os.environ.get("LYRICS_TEXT_MAX_COMPRESSION_RATIO", "15.0"))
# Minimum langdetect confidence (API / music-server lyrics) to accept the text as
# real lyrics. Below this the lyrics are dropped to the instrumental sentinel rather
# than let unidentifiable junk (garbled API responses, mojibake, filler) pollute the
# embedding (issue #543). Embedding is multilingual now, so this is purely a quality
# gate - no translation is performed.
LYRICS_LANG_CONFIDENCE_MIN = float(os.environ.get("LYRICS_LANG_CONFIDENCE_MIN", "0.70"))
# Minimum fraction of letters that must be CJK script (Hangul / kana / Han) for the
# lyrics to be treated as genuine CJK regardless of what langdetect reports. Code-mixed
# K-pop / J-pop is frequently scored low-confidence by langdetect because of its
# Latin-script bias; script presence is a far more reliable CJK signal, letting real
# CJK lyrics bypass the confidence gate instead of being dropped (issue #553). Set 0
# to disable.
LYRICS_CJK_SCRIPT_MIN_RATIO = float(os.environ.get("LYRICS_CJK_SCRIPT_MIN_RATIO", "0.10"))
# Maximum number of tokens fed to the gte-multilingual-base embedding model per
# track. The model supports up to 8192; lyrics are truncated here (default 512,
# roughly a full song - ~500 tokens for English, fewer characters for CJK which
# fragments into more tokens). Higher values embed more of long songs at extra
# CPU cost. Changing this alters the embeddings, so re-embed (drop the lyrics
# tables) afterwards for consistency.
LYRICS_GTE_MAX_TOKENS = int(os.environ.get("LYRICS_GTE_MAX_TOKENS", "512"))

# Silero VAD tuning for the voice check of the lyrics (16 kHz only). The retry floor is
# a second, more permissive threshold tried only when the primary pass finds no
# speech. Durations are in milliseconds.
LYRICS_VAD_THRESHOLD = float(os.environ.get("LYRICS_VAD_THRESHOLD", "0.2"))
# Hysteresis floor; derived from the primary threshold when unset.
LYRICS_VAD_NEG_THRESHOLD = (float(os.environ["LYRICS_VAD_NEG_THRESHOLD"])
    if "LYRICS_VAD_NEG_THRESHOLD" in os.environ
    else max(0.01, LYRICS_VAD_THRESHOLD - 0.15))
LYRICS_VAD_RETRY_FLOOR = float(os.environ.get("LYRICS_VAD_RETRY_FLOOR", "0.15"))
LYRICS_VAD_MIN_SILENCE_MS = int(os.environ.get("LYRICS_VAD_MIN_SILENCE_MS", "1000"))
LYRICS_VAD_MIN_SPEECH_MS = int(os.environ.get("LYRICS_VAD_MIN_SPEECH_MS", "250"))
LYRICS_VAD_SPEECH_PAD_MS = int(os.environ.get("LYRICS_VAD_SPEECH_PAD_MS", "400"))

# --- SemGrove (Semantic + Groove) merged index weights ---
# Controls how much each signal contributes to the merged cosine similarity.
# Values are the squared scale factors so that:
#   merged cosine = WEIGHT_LYRICS * cos(lyrics) + WEIGHT_AUDIO * cos(audio)
# Both values must be in [0.0, 1.0]. They are baked into the index at build
# time; changing them requires rebuilding the SemGrove index.
SEM_GROVE_WEIGHT_LYRICS = float(os.environ.get("SEM_GROVE_WEIGHT_LYRICS", "0.75"))
SEM_GROVE_WEIGHT_AUDIO  = float(os.environ.get("SEM_GROVE_WEIGHT_AUDIO",  "0.25"))
# Default result count when the lyrics / SemGrove search APIs are called
# without an explicit limit. Each mirrors its own input box on the search page.
LYRICS_AXES_DEFAULT_LIMIT = int(os.environ.get("LYRICS_AXES_DEFAULT_LIMIT", "50"))
LYRICS_TEXT_DEFAULT_LIMIT = int(os.environ.get("LYRICS_TEXT_DEFAULT_LIMIT", "50"))
SEM_GROVE_DEFAULT_LIMIT = int(os.environ.get("SEM_GROVE_DEFAULT_LIMIT", "50"))

# --- Sentinel vectors for tracks with no detectable lyrics ("instrumental") ---
# These give us three things at once:
#   1. analyze_lyrics() can still write a row, so future runs skip the track
#      instead of re-attempting transcription every time.
#   2. The vectors are non-zero so cosine similarity is always well-defined.
#   3. Querying the index with the same sentinel lists every instrumental at
#      the top, while real songs cannot match them: the embedding sentinel sits on
#      a single basis axis (cosine to typical text embeddings is ~0), and the
#      axis sentinel is uniformly negative, which a softmax-derived axis_vector
#      can never produce.
import numpy as _np

LYRICS_INSTRUMENTAL_EMBEDDING = _np.zeros(LYRICS_EMBEDDING_DIMENSION, dtype=_np.float32)
LYRICS_INSTRUMENTAL_EMBEDDING[0] = 1.0
LYRICS_INSTRUMENTAL_EMBEDDING.flags.writeable = False

# Fill value used for every entry of the instrumental axis_vector. Any negative
# constant works because real axis_vectors come from softmax (always >= 0), so
# they cannot occupy the negative orthant. Hardcoded so we never compute
# sqrt() at runtime.
LYRICS_INSTRUMENTAL_AXIS_FILL = -0.19245009  # = -1 / sqrt(27), precomputed

# Split CLAP models: audio model for analysis, text model for search
# Default points to the distilled student model (EfficientAT, epoch 36).
# The companion external-data file (model_epoch_36.onnx.data) must sit next to it.
# To revert to the original teacher model set CLAP_AUDIO_MODEL_PATH=/app/model/clap_audio_model.onnx
# and override the mel params (see CLAP_AUDIO_* variables below).
CLAP_AUDIO_MODEL_PATH = os.environ.get("CLAP_AUDIO_MODEL_PATH", "/app/model/model_epoch_36.onnx")

# Mel-spectrogram parameters for the CLAP audio model.
# Defaults match the distilled student model (EfficientAT, model_epoch_36.onnx).
# For the original teacher model (clap_audio_model.onnx) override to:
#   CLAP_AUDIO_N_MELS=64  CLAP_AUDIO_N_FFT=1024  CLAP_AUDIO_HOP_LENGTH=480
#   CLAP_AUDIO_FMIN=50    CLAP_AUDIO_MEL_TRANSPOSE=true
CLAP_AUDIO_N_MELS = int(os.environ.get("CLAP_AUDIO_N_MELS", "128"))
CLAP_AUDIO_N_FFT = int(os.environ.get("CLAP_AUDIO_N_FFT", "2048"))
CLAP_AUDIO_HOP_LENGTH = int(os.environ.get("CLAP_AUDIO_HOP_LENGTH", "480"))
CLAP_AUDIO_FMIN = int(os.environ.get("CLAP_AUDIO_FMIN", "0"))
CLAP_AUDIO_FMAX = int(os.environ.get("CLAP_AUDIO_FMAX", "14000"))
# Teacher model (HTSAT) transposes mel to (time, mels); student does not.
CLAP_AUDIO_MEL_TRANSPOSE = os.environ.get("CLAP_AUDIO_MEL_TRANSPOSE", "false").lower() == "true"

CLAP_TEXT_MODEL_PATH = os.environ.get("CLAP_TEXT_MODEL_PATH", "/app/model/clap_text_model.onnx")
CLAP_EMBEDDING_DIMENSION = 512

# Root of the files that ship inside the application: the source directory in a
# normal checkout, and the unpacked bundle when running as a frozen build.
def _bundle_data_root():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.dirname(os.path.abspath(__file__))


# Sparse-autoencoder concept steering over the DCLAP space (arXiv:2608.08757).
# Equations 6 and 7: the query embedding is encoded into sparse concept latents,
# the chosen concept's coordinates are moved by alpha times a unit norm mask, and
# the edited code is decoded back. Only the difference between the edited and the
# unedited reconstruction is applied, because the autoencoder does not round trip
# a text embedding exactly. The index is never touched: only the query moves, so
# storage dtype and paging are unaffected.
# The two ONNX graphs are downloaded into model/ by the Dockerfile from the
# AudioMuse-AI-SAE release, like the other models. The concept catalogue is small
# and ships in the repository at the project root, which is /app in the container.
CLAP_SAE_STEERING_ENABLED = os.environ.get("CLAP_SAE_STEERING_ENABLED", "true").lower() == "true"
CLAP_SAE_MODEL_PATH = os.environ.get(
    "CLAP_SAE_MODEL_PATH", "/app/model/dclap_sae_k20_d1024_best_decoder.onnx"
)
CLAP_SAE_ENCODER_PATH = os.environ.get(
    "CLAP_SAE_ENCODER_PATH", "/app/model/dclap_sae_k20_d1024_best_encoder.onnx"
)
# The concept catalogue ships inside the repository, so it resolves from the
# bundle root the same way the other shipped JSON files do. Only the two ONNX
# graphs are fetched from the AudioMuse-AI-SAE release.
CLAP_SAE_CONCEPTS_PATH = os.environ.get(
    "CLAP_SAE_CONCEPTS_PATH", os.path.join(_bundle_data_root(), "dclap_sae_concepts.json")
)
# A refinement may stack at most this many concepts; the paper steers one at a
# time, so beyond a handful the edits start fighting each other.
CLAP_SAE_MAX_TERMS = int(os.environ.get("CLAP_SAE_MAX_TERMS", "10"))

# Neural audio fingerprint (Search by Recording, identify from any part of a
# song): the ONNX encoder exported from the neural music fingerprinter of Araz,
# Serra and Bogdanov (ISMIR 2025, triplet checkpoint). Like the MusiCNN graphs it
# is downloaded from the model release into /app/model by the Dockerfiles, and the
# native builds ship it in their model directory and point this variable there
# (native-build/native_common/child_env.py). A missing file simply disables the
# analysis stage and the page.
# Runs through the same ONNX provider chain as MusiCNN and CLAP: CUDA on the GPU
# images, the CPU everywhere else.
# Master switch like CLAP_ENABLED, OFF by default: the stage adds 10 to 25 s of CPU
# per track, so an installation opts in from the setup wizard (Machine Learning
# Models) or with this variable. Like every wizard parameter it is written to
# app_config on the first web start that lacks it and read from there afterwards
# (setup_manager.persist_missing_config_values), so an upgrade never flips a choice
# already made; a library that already holds neural fingerprints counts as having
# chosen this one on (_apply_db_overrides infers it before that write). False skips
# the neural fingerprint stage of the analysis and its index build, and the Search by
# Recording page says it is off.
NEURAL_FINGERPRINT_ENABLED = os.environ.get("NEURAL_FINGERPRINT_ENABLED", "false").lower() == "true"
NEURAL_FINGERPRINT_MODEL_PATH = os.environ.get(
    "NEURAL_FINGERPRINT_MODEL_PATH", "/app/model/neural_fingerprint.onnx"
)
# Product-quantisation codebook that turns each 128-number fingerprint vector into
# 32 bytes (32 slices of 4 numbers, 256 centroids each), trained once on library
# fingerprints (scripts/onnx_export/train_neural_fingerprint_codebook.py) and shipped
# next to the model. Every stored blob carries the codebook's checksum: changing the
# file invalidates the stored fingerprints, so keep the one the library was encoded with.
NEURAL_FINGERPRINT_CODEBOOK_PATH = os.environ.get(
    "NEURAL_FINGERPRINT_CODEBOOK_PATH", "/app/model/neural_fingerprint_pq.npz"
)
# Coarse cells probed per query vector when the fingerprint index is searched
# (the index has about sqrt(rows) cells); more cells = better recall, slower query.
NEURAL_FINGERPRINT_NPROBE = int(os.environ.get("NEURAL_FINGERPRINT_NPROBE", "12"))
# Rows the k-means that places the cells is trained on, sampled 100 per track from
# random tracks, and never fewer than 20 per cell (a million tracks gets about 22k
# cells, so about 440k rows). Every track contributes hundreds of rows, so the cap the
# other indexes use for whole-track vectors would mean training on the full library.
NEURAL_FINGERPRINT_TRAIN_ROWS = int(os.environ.get("NEURAL_FINGERPRINT_TRAIN_ROWS", "200000"))
# Index every n-th stored half-second row of a track: 1 indexes them all, 2 indexes
# one per second, which halves the local pack (about 19 GB per million tracks at 1)
# and the query work, at a recall cost on degraded clips that must be measured on
# real recordings first. The stored fingerprints keep every row and the alignment
# check reads them all whatever the stride. Changing it triggers a full rebuild.
NEURAL_FINGERPRINT_INDEX_STRIDE = int(os.environ.get("NEURAL_FINGERPRINT_INDEX_STRIDE", "1"))
# Threads that score a clip's segments in parallel in the web process; 0 = one per
# CPU core, at most 8.
NEURAL_FINGERPRINT_QUERY_THREADS = int(os.environ.get("NEURAL_FINGERPRINT_QUERY_THREADS", "0"))
# RAM (MB) the web process keeps for fingerprint cells read from the ivf_cell table on
# demand, like IVF_GLOBAL_CACHE_MB for the other indexes; least recently used cells are
# dropped past it, and the whole cache is dropped when the recording search has been
# idle for RECORDING_SEARCH_WARMUP_DURATION seconds. A query touches a few hundred
# cells; a cell is about 40 bytes per indexed half second of the tracks it holds.
NEURAL_FINGERPRINT_CACHE_MB = int(os.environ.get("NEURAL_FINGERPRINT_CACHE_MB", "1024"))
# The worker appends new tracks to the existing cells; the centroids are retrained
# (a full rebuild) once the library has grown this many times since they were trained.
NEURAL_FINGERPRINT_RETRAIN_GROWTH = float(os.environ.get("NEURAL_FINGERPRINT_RETRAIN_GROWTH", "4.0"))
# The best track counts as identified when the clip's segments, aligned on it, reach
# this mean cosine similarity AND lead the next track by this much. Measured on four
# real phone recordings: scores 0.48 to 0.68, leads 0.33 to 0.51; on a synthetic
# degradation harsher than a phone the wrong top candidates stayed below 0.26 with
# leads under 0.09.
NEURAL_FINGERPRINT_MIN_SCORE = float(os.environ.get("NEURAL_FINGERPRINT_MIN_SCORE", "0.4"))
NEURAL_FINGERPRINT_MIN_LEAD = float(os.environ.get("NEURAL_FINGERPRINT_MIN_LEAD", "0.15"))
# Strength grid (alpha). Each concept mask is L2 normalised, so alpha is a fixed
# length step in latent space and means the same for every concept. The grid stops
# at 5: beyond that the edit stops refining the query and starts replacing it, and
# an instrument concept begins returning instrumental material that has lost the
# genre and the vocals the query asked for.
# Strength values the refinement UI offers. A step moves the query by the same
# amount whatever the concept or the collection: measured across queries and
# concepts, a step of 3 lands at cosine 0.992 to 0.994 of the original, a spread
# of 0.002, so the scale needs no per-collection calibration. Within this range a
# concept reorders the results it is given; past roughly 8 it stops refining the
# query and substitutes its own, which is why the range stops at 5. The reference
# implementation's own grid stops at 2.0.
CLAP_SAE_ALPHA_STEPS = [1.0, 2.0, 3.0, 5.0, 10.0]
CLAP_SAE_DEFAULT_ALPHA = float(os.environ.get("CLAP_SAE_DEFAULT_ALPHA", "3.0"))
# Idle unload follows the CLAP/GTE pattern: warm on first use, free when unused.
CLAP_SAE_IDLE_UNLOAD_SECONDS = int(os.environ.get("CLAP_SAE_IDLE_UNLOAD_SECONDS", "300"))
# CPU threading for CLAP analysis:
# - False (default): Use ONNX internal threading (auto-detects all CPU cores, recommended)
# - True: Use Python ThreadPoolExecutor with auto-calculated threads: (physical_cores - 1) + (logical_cores // 2)
CLAP_PYTHON_MULTITHREADS = os.environ.get("CLAP_PYTHON_MULTITHREADS", "False").lower() == "true"

# Model reloading strategy to prevent GPU VRAM accumulation
# - true (default): Unload both MusiCNN and CLAP models after each song
#   Pros: Stable memory usage, prevents VRAM leaks
#   Cons: Slower (~2-3 seconds overhead per song for model loading)
# - false: MusiCNN reloads every 20 songs, CLAP at album end (faster but may accumulate memory)
#   Pros: Faster processing (no per-song reload overhead)
#   Cons: May see gradual VRAM growth on some systems
PER_SONG_MODEL_RELOAD = os.environ.get("PER_SONG_MODEL_RELOAD", "true").lower() == "true"

# Maximum number of spectrogram patches sent through the MusiCNN embedding
# model in a single ONNX inference call. Running a whole track as one batch
# (the previous behavior) makes the convolution activations peak at several
# GB of RAM/VRAM on long tracks; small batches keep peak memory flat with no
# measurable speed cost. Set to 0 to disable chunking (one whole-track batch).
MUSICNN_BATCH_SIZE = int(os.environ.get("MUSICNN_BATCH_SIZE", 8))

# Category weights for CLAP query generation (affects random query sampling probabilities)
# Higher weights favor categories where CLAP excels (Genre, Instrumentation)
# Format: JSON string with category names as keys and float weights as values
CLAP_CATEGORY_WEIGHTS_DEFAULT = {
    "Genre_Style": 1.0,           # CLAP excels at genre detection
    "Instrumentation_Vocal": 1.0, # CLAP excels at instrument detection
    "Emotion_Mood": 1.0,
    "Voice_Type": 1.0
}
import json
CLAP_CATEGORY_WEIGHTS = json.loads(
    os.environ.get("CLAP_CATEGORY_WEIGHTS", json.dumps(CLAP_CATEGORY_WEIGHTS_DEFAULT))
)

# Number of random queries to generate for top query recommendations
CLAP_TOP_QUERIES_COUNT = int(os.environ.get("CLAP_TOP_QUERIES_COUNT", "1000"))

# Duration (in seconds) to keep CLAP model loaded for text search after last use
# Model auto-unloads after this period of inactivity to free ~500MB RAM
CLAP_TEXT_SEARCH_WARMUP_DURATION = int(os.environ.get("CLAP_TEXT_SEARCH_WARMUP_DURATION", "300"))
# Default result count when /api/clap/search is called without an explicit
# limit. Mirrors the value the CLAP search page ships in its own input box.
CLAP_SEARCH_DEFAULT_LIMIT = int(os.environ.get("CLAP_SEARCH_DEFAULT_LIMIT", "50"))

# --- Search by Recording ---
# Result count when /api/recording_search/search is called without one; also the
# value the page's count box starts on.
RECORDING_SEARCH_DEFAULT_N_RESULTS = int(os.environ.get("RECORDING_SEARCH_DEFAULT_N_RESULTS", "100"))
# Seconds the browser records before it stops by itself.
RECORDING_SEARCH_RECORD_SECONDS = int(os.environ.get("RECORDING_SEARCH_RECORD_SECONDS", "20"))
# An uploaded clip longer than this is cut to its first seconds before embedding.
RECORDING_SEARCH_MAX_CLIP_SECONDS = int(os.environ.get("RECORDING_SEARCH_MAX_CLIP_SECONDS", "60"))
# Upload size ceiling for one clip. The upload is streamed to a temporary file and
# only the first RECORDING_SEARCH_MAX_CLIP_SECONDS are embedded, so a big file costs
# transfer time and disk, never RAM.
RECORDING_SEARCH_MAX_UPLOAD_MB = int(os.environ.get("RECORDING_SEARCH_MAX_UPLOAD_MB", "1024"))
# RMS level (dBFS) every clip is normalised to before embedding. The mel front ends
# carry no per-clip normalisation, so a quiet recording lands far from its own song;
# -14 dBFS is the median level of an analysed library.
RECORDING_SEARCH_TARGET_LEVEL_DB = float(os.environ.get("RECORDING_SEARCH_TARGET_LEVEL_DB", "-14.0"))
# Seconds the neural fingerprint pack and its encoder session stay loaded in the web
# process after the last recording search before they are unloaded to free RAM.
RECORDING_SEARCH_WARMUP_DURATION = int(os.environ.get("RECORDING_SEARCH_WARMUP_DURATION", "300"))

# Prefer this audible tail; ending recovery may use some of it after quality checks.
SMART_FADE_END_MARGIN_SECONDS = float(os.environ.get("SMART_FADE_END_MARGIN_SECONDS", "2"))
SMART_FADE_SEARCH_SECONDS = float(os.environ.get("SMART_FADE_SEARCH_SECONDS", "32"))
SMART_FADE_ENERGY_DROP_DB = float(os.environ.get("SMART_FADE_ENERGY_DROP_DB", "3"))
# Recover this much source audio in total through small, quality-checked cue shifts.
SMART_FADE_RECOVER_SECONDS = float(os.environ.get("SMART_FADE_RECOVER_SECONDS", "4"))
# Additional ending-only recovery toward the requested cue, retaining a small tail.
SMART_FADE_END_RECOVER_SECONDS = float(os.environ.get("SMART_FADE_END_RECOVER_SECONDS", "4"))
# Keep small loudness/peak and energy records, keyed by audio content; 0 disables.
SMART_FADE_LEVEL_CACHE_SIZE = int(os.environ.get("SMART_FADE_LEVEL_CACHE_SIZE", "128"))
SMART_FADE_IDLE_SECONDS = int(os.environ.get("SMART_FADE_IDLE_SECONDS", "300"))
# Bound cuts into the audible opening and long vocal overlaps, retaining a sustained blend.
SMART_FADE_ENTRY_LIMIT_SECONDS = float(os.environ.get("SMART_FADE_ENTRY_LIMIT_SECONDS", "12"))
SMART_FADE_VOCAL_MIX_SECONDS = float(os.environ.get("SMART_FADE_VOCAL_MIX_SECONDS", "14"))
SMART_FADE_VOCAL_DUCK_DB = float(os.environ.get("SMART_FADE_VOCAL_DUCK_DB", "6"))
# Extra outgoing mids reduction late in a vocal clash; highs and fader use half.
SMART_FADE_VOCAL_TAIL_DB = float(os.environ.get("SMART_FADE_VOCAL_TAIL_DB", "6"))
# Transitions smart fade may choose (setup wizard, Smart Fade). The default crossfade is
# always on. A transition switched off gives its pair the next one that fits: a lock tries
# the percussion mix, the beat rise, then the beat mix; without one (or with all three
# off) the pair plays at its own speed as an EQ blend, filter rise, vocal handoff or the
# crossfade. With the vocal handoff off the crossfade never filters the voices.
SMART_FADE_BEAT_MIX_ENABLED = os.environ.get("SMART_FADE_BEAT_MIX_ENABLED", "true").lower() == "true"
SMART_FADE_BEAT_RISE_ENABLED = os.environ.get("SMART_FADE_BEAT_RISE_ENABLED", "true").lower() == "true"
SMART_FADE_PERCUSSION_MIX_ENABLED = os.environ.get("SMART_FADE_PERCUSSION_MIX_ENABLED", "true").lower() == "true"
SMART_FADE_EQ_BLEND_ENABLED = os.environ.get("SMART_FADE_EQ_BLEND_ENABLED", "true").lower() == "true"
SMART_FADE_FILTER_RISE_ENABLED = os.environ.get("SMART_FADE_FILTER_RISE_ENABLED", "true").lower() == "true"
SMART_FADE_VOCAL_HANDOFF_ENABLED = os.environ.get("SMART_FADE_VOCAL_HANDOFF_ENABLED", "true").lower() == "true"
# Smart Fade Advanced (setup wizard, Machine Learning Models; needs the neural fingerprint).
# On: the analysis saves each song's beats, BPM and keys (overlapping 8-second windows,
# intro, outro), about 6 s for a 4-minute song, and the next run revisits every song once.
# Off, or for a song not revisited yet: the song-wide tempo and key and the online tracker.
SMART_FADE_ADVANCED = os.environ.get("SMART_FADE_ADVANCED", "false").lower() == "true"
SMART_FADE_DJUSTIFY = os.environ.get("SMART_FADE_DJUSTIFY", "true").lower() == "true"
# Beat and downbeat tracker of smart fade: the transition runs it on its two 30-second
# windows, and the analysis over the whole song with SMART_FADE_ADVANCED (Beat This! small,
# ISMIR 2024, code and weights under the MIT licence; exported by
# scripts/onnx_export/export_beat_this_to_onnx.py), downloaded from the model release.
# Without it a pair has no known bar position and plays the default crossfade.
BEAT_THIS_MODEL_PATH = os.environ.get("BEAT_THIS_MODEL_PATH", "/app/model/beat_this_small.onnx")

# --- Song demo ---
# Seconds of each song the song player plays when Demo is ticked, around its chorus
# or drop (also POST /api/demo's length when the request sends none). At least 5; a
# song that is not longer plays whole. 30 s holds a chorus most often on songs with
# hand-made section labels; 60 and 100 s gain little.
SONG_DEMO_SECONDS = float(os.environ.get("SONG_DEMO_SECONDS", "30"))

# Duration (in seconds) to keep the gte-multilingual-base lyrics-search model
# loaded after last use. Auto-unloads after this idle period to free RAM.
LYRICS_GTE_WARMUP_DURATION = int(os.environ.get("LYRICS_GTE_WARMUP_DURATION", "300"))

# --- IVF Index Constants ---
INDEX_NAME = os.environ.get("IVF_INDEX_NAME", "music_library")  # The primary key for our index in the DB
IVF_METRIC = os.environ.get("IVF_METRIC", "angular")  # Options: 'angular' (Cosine), 'euclidean', 'dot' (InnerProduct)

# --- Disk-Paged IVF Index Constants ---
# The large per-song similarity indexes (audio, CLAP, lyrics, SemGrove)
# are stored as an inverted-file (IVF) index whose cells live in Postgres rows. A
# query reads only the nearest IVF_NPROBE cells, so the Flask container's resident
# index memory is bounded by IVF_QUERY_CACHE_MB per index instead of growing with
# the library size. Cell vectors are quantized per IVF_STORAGE_DTYPE (coarse
# centroids stay float32, so cell selection / recall is unaffected). The same
# setting also sizes the Hyperbolic Explorer's disk-paged Poincare index bands,
# which take it literally (i8 stays i8 there, no f16 downgrade) and absorb the
# coarser grid by overfetching the band scan and re-ranking those candidates on
# the exact float32 poincare_embedding rows before returning.
IVF_STORAGE_DTYPE = os.environ.get("IVF_STORAGE_DTYPE", "i8").lower()  # Stored vector precision for EVERY index: 'i8' (int8; the IVF indexes fall back to f16 for euclidean/dot, the Poincare index keeps i8), 'f16', or 'f32' (no quantization). Smaller = less RAM/IO; distances are computed directly in that dtype via NumKong with a NumPy fallback. Changing this takes effect on the next index rebuild.
IVF_NLIST_MAX = int(os.environ.get("IVF_NLIST_MAX", "8192"))  # Upper cap on number of IVF cells (coarse centroids)
IVF_TRAIN_POINTS_PER_CELL = int(os.environ.get("IVF_TRAIN_POINTS_PER_CELL", "50"))  # Target training vectors per cell; sample = this x nlist, capped at n_items (FAISS floor ~39)
IVF_MAX_CELL_MB = int(os.environ.get("IVF_MAX_CELL_MB", "12"))  # Oversized cells are split so no single cell exceeds this
IVF_MAX_PART_SIZE_MB = int(os.environ.get("IVF_MAX_PART_SIZE_MB", "50"))  # Hard cap (MB) on every stored BYTEA value (cells and directory parts)
IVF_NPROBE = int(os.environ.get("IVF_NPROBE", "1024"))  # Cells probed per query (X): the dominant recall/latency knob
IVF_RERANK_OVERFETCH = int(os.environ.get("IVF_RERANK_OVERFETCH", "4"))  # int8 is the coarse stage; the similarity query over-fetches this multiple of the candidate pool and re-ranks it with exact float32 (read from the source embedding table) so top-K ordering matches full precision. Higher = more exact tail recall, more per-query f32 reads.
IVF_QUERY_CACHE_MB = int(os.environ.get("IVF_QUERY_CACHE_MB", "128"))  # Hard cap (Y) on the per-request vector cache, in MB
IVF_READ_BATCH_CELLS = int(os.environ.get("IVF_READ_BATCH_CELLS", "16"))  # Cells fetched per DB round-trip during a query
IVF_QUERY_PARALLEL_MIN_VECTORS = int(os.environ.get("IVF_QUERY_PARALLEL_MIN_VECTORS", "8192"))  # Only fan the per-cell distance scan across threads when a query's probed cells hold at least this many vectors; smaller queries stay serial
INDEX_BUILD_WORKERS = int(os.environ.get("INDEX_BUILD_WORKERS", "0"))  # Worker PROCESSES for the CPU-bound parts of an index rebuild (the per-artist GMM fits, which are pure-Python EM and so cannot be threaded). 0 = auto (half the cores, capped at 8); 1 = fit in-process
IVF_GLOBAL_CACHE_MB = int(os.environ.get("IVF_GLOBAL_CACHE_MB", "1024"))  # Hard cap (MB) on the process-wide cross-request decoded-cell cache shared by all indexes; 0 disables it
IVF_PRELOAD_ALL = os.environ.get("IVF_PRELOAD_ALL", "false").lower() == "true"  # When true, stream every cell into the global cache at load time (in-memory IVF), still bounded by IVF_GLOBAL_CACHE_MB
IVF_LAZY_LOAD_RETRY_SECONDS = int(os.environ.get("IVF_LAZY_LOAD_RETRY_SECONDS", "60"))  # Only the Flask process loads the indexes at startup; a worker task that queries one loads it on first query. Minimum seconds between retries when that load finds no index in the database, so a library with no analysis yet is not re-queried per call
IVF_GLOBAL_CACHE_IDLE_SECONDS = int(os.environ.get("IVF_GLOBAL_CACHE_IDLE_SECONDS", "300"))  # Drop the whole global cell cache after this many seconds with no access (frees idle RAM); 0 = never drop
IVF_RESULT_CACHE_SECONDS = int(os.environ.get("IVF_RESULT_CACHE_SECONDS", "300"))  # TTL (s) for cached similar-song / max-distance results so repeated identical queries are instant; 0 = disable
IVF_RESULT_CACHE_MAX = int(os.environ.get("IVF_RESULT_CACHE_MAX", "2048"))  # Max distinct cached query results per result cache
IVF_MAX_DISTANCE_NPROBE = int(os.environ.get("IVF_MAX_DISTANCE_NPROBE", "256"))  # Farthest cells probed for the max-distance display value (reverse-IVF); 0 or >= nlist = exact full scan
IVF_DISK_CACHE_ENABLED = os.environ.get("IVF_DISK_CACHE_ENABLED", "true").lower() == "true"  # Export each index's cells to a local file at load and serve queries via mmap (OS page cache), instead of reading from Postgres per query; false = read from Postgres
IVF_DISK_CACHE_IDLE_SECONDS = int(os.environ.get("IVF_DISK_CACHE_IDLE_SECONDS", "300"))  # Drop the resident (RSS) pages of every disk-cache mmap after this many seconds with no query (MADV_DONTNEED; mapping stays, next query re-faults from disk); frees idle RAM; 0 = never drop
# Local dir for the mmap cell files: native build data dir, else /app/ivf_cache in containers, else a temp dir
if APP_DATA_DIR:
    _ivf_disk_cache_default = os.path.join(APP_DATA_DIR, "ivf_cache")
elif os.path.isdir("/app"):
    _ivf_disk_cache_default = "/app/ivf_cache"
else:
    _ivf_disk_cache_default = os.path.join(tempfile.gettempdir(), "audiomuse_ivf_cache")
IVF_DISK_CACHE_DIR = os.environ.get("IVF_DISK_CACHE_DIR", "") or _ivf_disk_cache_default
# Where the self-signed certificate of the built-in HTTPS lives; same placement
# rule as the IVF cache so a native build keeps it across restarts.
if APP_DATA_DIR:
    _https_cert_dir_default = os.path.join(APP_DATA_DIR, "tls")
elif os.path.isdir("/app"):
    _https_cert_dir_default = "/app/tls"
else:
    _https_cert_dir_default = os.path.join(tempfile.gettempdir(), "audiomuse_tls")
FLASK_HTTPS_CERT_DIR = os.environ.get("FLASK_HTTPS_CERT_DIR", "") or _https_cert_dir_default

# --- Pathfinding Constants ---
# The distance metric to use for pathfinding. Options: 'angular', 'euclidean'.
PATH_DISTANCE_METRIC = os.environ.get("PATH_DISTANCE_METRIC", "angular").lower()
# Default number of songs in the path if not specified in the API request.
PATH_DEFAULT_LENGTH = int(os.environ.get("PATH_DEFAULT_LENGTH", "25"))
# Ceiling the API clamps max_steps to, matching the cap the Song Path page puts
# on its own input. Without it one GET can hold a request thread for minutes:
# this is one gunicorn worker with a handful of threads, so a few such calls
# starve the dashboard, the task poll and every other page.
PATH_MAX_LENGTH = int(os.environ.get("PATH_MAX_LENGTH", "200"))
# Number of random songs to sample for calculating the average jump distance.
PATH_AVG_JUMP_SAMPLE_SIZE = int(os.environ.get("PATH_AVG_JUMP_SAMPLE_SIZE", "200"))
# Number of candidate songs to retrieve from IVF for each step in the path.
PATH_CANDIDATES_PER_STEP = int(os.environ.get("PATH_CANDIDATES_PER_STEP", "25"))
# Multiplier for the core number of steps (Lcore) to generate more backbone centroids.
PATH_LCORE_MULTIPLIER = int(os.environ.get("PATH_LCORE_MULTIPLIER", "3"))

# When True (default) the path generation attempts to produce exactly the requested
# path length using centroid merging and backfilling. When False, the algorithm
# will *not* perform centroid merging: it will attempt a single best pick per
# centroid and skip centroids that don't yield a non-duplicate song (resulting
# in potentially shorter paths). Can be overridden via env var PATH_FIX_SIZE.
PATH_FIX_SIZE = os.environ.get("PATH_FIX_SIZE", "False").lower() == 'true'



# Path to the JSON file containing mood centroids for the path-to-mood feature.
MOOD_CENTROIDS_FILE = os.path.join(_bundle_data_root(), 'mood_centroids_real_080_clap.json')

# Path to the JSON file containing genre -> subgenre centroids used by the
# Hyperbolic Explorer tree's genre levels (main genre, then subgenre). Built
# offline by query/brainstorm_genre_subgenre_080.py from the live catalogue.
GENRE_SUBGENRE_FILE = os.path.join(_bundle_data_root(), 'genre_subgenre.json')

# --- Song Alchemy Defaults ---
# Number of similar songs to return when creating the Alchemy result (default 100, max 200)
ALCHEMY_DEFAULT_N_RESULTS = int(os.environ.get("ALCHEMY_DEFAULT_N_RESULTS", "50"))
ALCHEMY_MAX_N_RESULTS = int(os.environ.get("ALCHEMY_MAX_N_RESULTS", "200"))
# Temperature for probabilistic sampling in Song Alchemy (softmax temperature)
ALCHEMY_TEMPERATURE = float(os.environ.get("ALCHEMY_TEMPERATURE", "1.0"))
# Minimum distance from the subtract-centroid to keep a candidate (metric-dependent).
# For angular (cosine-derived) distances this is in [0,1] where higher means more distant.
ALCHEMY_SUBTRACT_DISTANCE_ANGULAR = float(os.environ.get("ALCHEMY_SUBTRACT_DISTANCE_ANGULAR", "0.2"))
ALCHEMY_SUBTRACT_DISTANCE_EUCLIDEAN = float(os.environ.get("ALCHEMY_SUBTRACT_DISTANCE_EUCLIDEAN", "5.0"))

# --- Song Alchemy Playlist Input ---
ALCHEMY_PLAYLIST_MAX_SONGS = int(os.environ.get("ALCHEMY_PLAYLIST_MAX_SONGS", "500"))
ALCHEMY_PLAYLIST_MAX_CENTROIDS = int(os.environ.get("ALCHEMY_PLAYLIST_MAX_CENTROIDS", "10"))
ALCHEMY_MAX_ANCHOR_POINTS = int(os.environ.get("ALCHEMY_MAX_ANCHOR_POINTS", "16"))
ALCHEMY_ANCHOR_MAX_STORED_POINTS = 50 * ALCHEMY_MAX_ANCHOR_POINTS


# --- Other Feature Labels (computed via CLAP text-audio similarity) ---
# These features are computed by comparing CLAP audio embeddings against
# cached CLAP text embeddings for each label (no separate ONNX models needed).
# Mood-specific models (danceability, mood_aggressive, etc.) have been removed.

# --- Energy Normalization Range ---
# The stored energy value is a mean per-frame loudness on a dBFS-linear 0..1 scale
# (a -60 dBFS frame is 0.0, a full-scale frame is 1.0), so these bounds are the
# music-like band of that scale, not raw RMS amplitude. Measured over quiet
# ambient through modern loud masters, real material lands in roughly 0.32..0.93;
# the bounds below cover that band unclipped so consumers get the full 0..1 spread.
ENERGY_MIN = float(os.getenv("ENERGY_MIN", "0.30"))
ENERGY_MAX = float(os.getenv("ENERGY_MAX", "0.95"))

# --- Mood/Feature Score Matching ---
# A 0-1 mood/other-feature score at or above this counts as the tag applying.
MOOD_SCORE_MATCH_THRESHOLD = float(os.environ.get("MOOD_SCORE_MATCH_THRESHOLD", "0.5"))

# --- Plugin System ---
# Master switch for the plugin subsystem (discovery, loading, admin UI).
PLUGINS_ENABLED = os.environ.get("PLUGINS_ENABLED", "true").lower() == "true"
# Where installed plugin code and its pip dependencies live. The `plugins` DB table
# keeps only metadata plus a re-download URL, not the zip, so mount this on a
# persistent volume to keep plugins across restarts. If it is empty at boot the app
# re-downloads each plugin from its source URL and reinstalls its deps (logged as a
# warning). Native/standalone builds set APP_DATA_DIR; containers fall back to
# <repo>/plugin/installed.
if APP_DATA_DIR:
    _plugins_dir_default = os.path.join(APP_DATA_DIR, "plugins")
else:
    _plugins_dir_default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plugin", "installed")
PLUGINS_DIR = os.environ.get("PLUGINS_DIR", "") or _plugins_dir_default
# Default community catalog (a static Jellyfin-style manifest.json hosted on GitHub raw).
PLUGIN_DEFAULT_REPO_URL = os.environ.get(
    "PLUGIN_DEFAULT_REPO_URL",
    "https://raw.githubusercontent.com/NeptuneHub/AudioMuse-AI-plugins/main/manifest.json",
)
# Hard cap on a downloaded plugin package (MB) to bound the DB blob and extraction.
PLUGIN_MAX_DOWNLOAD_MB = int(os.environ.get("PLUGIN_MAX_DOWNLOAD_MB", "50"))
# Allow pip-installing plugin requirements into PLUGINS_DIR/_lib (Docker/k8s only;
# auto-disabled on frozen PyInstaller builds which cannot pip into the bundle).
PLUGIN_ALLOW_PIP = os.environ.get("PLUGIN_ALLOW_PIP", "true").lower() == "true"
# Plugin catalog/manifest HTTP timeouts (seconds). PLUGIN_HTTP_FORCE_IPV4 (default true)
# already avoids the broken-IPv6 stall, so CONNECT no longer needs to be tiny: a container's
# egress to GitHub's CDN often needs several seconds to complete the TCP handshake even when
# a browser on the same LAN connects instantly, so a 2s bound was rejecting working hosts.
PLUGIN_HTTP_CONNECT_TIMEOUT = float(os.environ.get("PLUGIN_HTTP_CONNECT_TIMEOUT", "10"))
PLUGIN_HTTP_READ_TIMEOUT = float(os.environ.get("PLUGIN_HTTP_READ_TIMEOUT", "20"))
# Plugin downloads retry transient failures with exponential backoff before giving up.
# GitHub's raw/Fastly and release CDNs drop connections, rate-limit with 429, and are
# flaky over IPv6, so one click should not fail on the first hiccup. backoff_factor 0.5
# with 4 retries waits ~0, 0.5, 1, 2, 4s between attempts.
PLUGIN_HTTP_RETRIES = int(os.environ.get("PLUGIN_HTTP_RETRIES", "4"))
PLUGIN_HTTP_BACKOFF = float(os.environ.get("PLUGIN_HTTP_BACKOFF", "0.5"))
# raw.githubusercontent.com is often unreachable over IPv6 from a container whose pod
# has an IPv6 address but no IPv6 egress (Errno 101 Network is unreachable). Default true
# pins all outbound HTTP to IPv4 so the broken AAAA path is never tried; set this to false
# only on an IPv6-only host.
PLUGIN_HTTP_FORCE_IPV4 = os.environ.get("PLUGIN_HTTP_FORCE_IPV4", "true").lower() == "true"
# Concurrency for resolving per-plugin manifests when building the catalog.
PLUGIN_CATALOG_FETCH_WORKERS = int(os.environ.get("PLUGIN_CATALOG_FETCH_WORKERS", "8"))
# How long (seconds) the catalog's latest-version map is reused to flag "update available"
# on the Installed tab before a background refresh re-checks the repos. This is what lets
# the Installed list show updates instantly instead of blocking on a live GitHub fetch.
PLUGIN_CATALOG_CACHE_TTL = int(os.environ.get("PLUGIN_CATALOG_CACHE_TTL", "900"))
# The web process also refreshes the catalog cache on its own: once at startup and then
# every this many seconds (default 1 hour), so update buttons appear even when nobody
# opens the Catalog tab. Opening the Catalog tab or clicking Refresh also triggers it.
PLUGIN_CATALOG_REFRESH_INTERVAL = int(os.environ.get("PLUGIN_CATALOG_REFRESH_INTERVAL", "3600"))
# How long plugin boot waits for the database to accept connections before giving
# up (the queue workers boot plugins before the Postgres pod is guaranteed ready; a
# transient 'connection refused' would otherwise disable plugins until restart).
PLUGIN_BOOT_DB_WAIT_SECONDS = int(os.environ.get("PLUGIN_BOOT_DB_WAIT_SECONDS", "60"))
PLUGIN_BOOT_DB_WAIT_INTERVAL = float(os.environ.get("PLUGIN_BOOT_DB_WAIT_INTERVAL", "2"))

# --- Tempo Normalization Range (BPM) ---
TEMPO_MIN_BPM = float(os.getenv("TEMPO_MIN_BPM", "40.0"))
TEMPO_MAX_BPM = float(os.getenv("TEMPO_MAX_BPM", "200.0"))
OTHER_FEATURE_LABELS = ['danceable', 'aggressive', 'happy', 'party', 'relaxed', 'sad']

# Voice vocabulary used in MCP system prompts
VOICE_VOCAB = ["female vocalists", "female vocalist", "male vocalists"]

# Fallback genre list used when library context has no top genres
AI_FALLBACK_GENRES = (
    "rock, pop, metal, jazz, electronic, dance, alternative, indie, punk, blues, "
    "hard rock, heavy metal, hip-hop, funk, country, soul"
)

# The fixed CLAP label set is encoded once per container and cached beside the
# models - NOT in TEMP_DIR, which every analysis run empties at its start, so the
# cache was thrown away and re-encoded on each run for nothing. It is a model
# artefact, not scratch space, and the whisper/gte caches already live here.
CLAP_OTHER_FEATURES_CACHE_DIR = os.environ.get(
    "CLAP_OTHER_FEATURES_CACHE_DIR", LYRICS_MODEL_DIR
)
CLAP_OTHER_FEATURES_CACHE_FILE = os.environ.get(
    "CLAP_OTHER_FEATURES_CACHE_FILE", "clap_other_feature_text_embeddings.npz"
)

# --- Sonic Fingerprint Constants ---
SONIC_FINGERPRINT_TOP_N_SONGS = int(os.environ.get("SONIC_FINGERPRINT_TOP_N_SONGS", "20"))
# Max tracks a single album may contribute to the seed pool, so one large album
# (e.g. a 100+ track DJ mix) cannot dominate the fingerprint - see issue #603.
SONIC_FINGERPRINT_MAX_SONGS_PER_ALBUM = int(os.environ.get("SONIC_FINGERPRINT_MAX_SONGS_PER_ALBUM", "3"))
SONIC_FINGERPRINT_NEIGHBORS = int(os.environ.get("SONIC_FINGERPRINT_NEIGHBORS", "50"))
SONIC_FINGERPRINT_CRON_PLAYLIST_NAME = os.environ.get(
    "SONIC_FINGERPRINT_CRON_PLAYLIST_NAME",
    "Sonic Fingerprint by AudioMuse-AI",
)

# --- Album Creation Constants ---
# Tracks in a created album: the CD format measured on real albums (12 tracks, about 48 minutes).
ALBUM_CREATION_TRACKS = int(os.environ.get("ALBUM_CREATION_TRACKS", "12"))
# Share of MusiCNN in the space the album is measured in; the rest is DCLAP. Half and
# half is calibrated: DCLAP alone knows an album's instruments and voices better
# (it finds 55% more tracks of the same real album), MusiCNN alone keeps the genre
# tighter, and the mix matches real albums on both. 1.0 turns DCLAP off.
ALBUM_CREATION_MUSICNN_SHARE = float(os.environ.get("ALBUM_CREATION_MUSICNN_SHARE", "0.5"))
# Target mean pairwise cosine between the album's tracks in that mixed space
# (nearest-neighbour sets sit at 0.92). 0.86 is calibrated: there an album of several
# artists matches real albums on instrument and voice coherence. Lower is more
# eclectic and 0.80 already changes genre; on MusiCNN alone the same point is 0.90.
ALBUM_CREATION_COHESION = float(os.environ.get("ALBUM_CREATION_COHESION", "0.86"))
# Share of the candidates kept by what their lyrics are about: the tracks whose
# lyrics embedding sits nearest the seed's. Real albums are only slightly tighter
# in their lyrics than the same artist's other songs, so this is a preference and
# not a rule: it applies while enough candidates remain, never to a track without
# lyrics, and it does not change the sound of the album. Measured on 120 seeds it
# lifts lyric cohesion from 0.16 to 0.21 (real albums sit at 0.22) and leaves the
# audio measures untouched. 1.0 turns it off.
ALBUM_CREATION_LYRIC_SHARE = float(os.environ.get("ALBUM_CREATION_LYRIC_SHARE", "0.25"))
# Playlist the scheduled Album of the Week run cleans and refills on every server.
ALBUM_OF_THE_WEEK_PLAYLIST_NAME = os.environ.get(
    "ALBUM_OF_THE_WEEK_PLAYLIST_NAME",
    "Album of the Week by AudioMuse-AI",
)

# --- Cron Scheduler Retry ---
# A scheduled run that is blocked by a live queue-guard task is retried every
# CRON_RETRY_INTERVAL_MINUTES up to CRON_RETRY_MAX_MINUTES after the first
# block, then recorded as skipped (fail-safe: never run on expiry).
CRON_RETRY_MAX_MINUTES = int(os.environ.get("CRON_RETRY_MAX_MINUTES", "240")) # Max minutes a blocked scheduled run waits in the retry list
CRON_RETRY_INTERVAL_MINUTES = int(os.environ.get("CRON_RETRY_INTERVAL_MINUTES", "10")) # Minutes between re-attempts of blocked scheduled runs

# --- Database Cleaning Safety ---
# Per-run album caps for unbinding stale server mappings and for deleting orphans.
CLEANING_SAFETY_LIMIT = int(os.environ.get("CLEANING_SAFETY_LIMIT", "100"))
# Enables deletion of catalogue tracks bound to no server during scheduled cleaning.
# The manual cleaning checkbox starts with this value and can override it for one run.
CLEANING_CATALOGUE = os.environ.get("CLEANING_CATALOGUE", "False").lower() == "true"
# --- Stratified Sampling Constants (New) ---
# Genres for which to enforce equal representation during stratified sampling
STRATIFIED_GENRES = [
    'rock', 'pop', 'alternative', 'indie', 'electronic', 'jazz', 'metal', 'classic rock', 'soul',
    'indie rock', 'electronica', 'folk', 'punk', 'blues', 'hard rock', 'ambient', 'acoustic',
    'experimental', 'Hip-Hop', 'country', 'funk', 'electro', 'heavy metal', 'Progressive rock',
    'rnb', 'indie pop', 'House'
]

# Minimum number of songs to target per genre for stratified sampling.
# This will be dynamically adjusted based on actual available songs.
MIN_SONGS_PER_GENRE_FOR_STRATIFICATION = int(os.getenv("MIN_SONGS_PER_GENRE_FOR_STRATIFICATION", "100"))

# Percentile to use for determining the target number of songs per genre in stratified sampling.
# E.g., 75 means the target will be based on the 75th percentile of song counts among stratified genres.
STRATIFIED_SAMPLING_TARGET_PERCENTILE = int(os.getenv("STRATIFIED_SAMPLING_TARGET_PERCENTILE", "50"))

# Percentage of songs to change in the stratified sample between clustering runs (0.0 to 1.0)
SAMPLING_PERCENTAGE_CHANGE_PER_RUN = float(os.getenv("SAMPLING_PERCENTAGE_CHANGE_PER_RUN", "0.2"))


# --- NEW: Duplicate Detection by Distance ---
# Threshold for considering songs as duplicates based on their distance in the vector space.
# This helps catch identical songs with slightly different metadata (e.g., from different albums).
DUPLICATE_DISTANCE_THRESHOLD_COSINE = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_COSINE", "0.01"))
DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS", "0.05"))
DUPLICATE_DISTANCE_THRESHOLD_EUCLIDEAN = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_EUCLIDEAN", "0.15"))
DUPLICATE_DISTANCE_CHECK_LOOKBACK = int(os.getenv("DUPLICATE_DISTANCE_CHECK_LOOKBACK", "1"))
# Per-space duplicate thresholds for the searches that had no distance filter at all.
# Each index lives in its own geometry, so one shared number cannot serve them: the values
# below were measured on a 199915 track catalogue by comparing, per space, how many genuinely
# different neighbours a threshold drops against how many known same-recording pairs it
# catches. The audio filter above (0.01 cosine) drops 0.24% of real neighbours, and that is
# the tolerance each value here was matched to.
# Lyrics text search (768-dim GTE embedding, cosine). 0.01 catches only half of the known
# duplicates for the same cost as 0.05, which catches three quarters, so 0.05 it is. Note
# that most of the effect is collapsing tracks whose lyrics embedding is byte-identical
# (instrumentals and failed transcriptions, 17.9% of that catalogue): they are one single
# point in this space, so a run of them can only ever be ranked arbitrarily.
DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_TEXT = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_TEXT", "0.05"))
# Lyrics axis search (27-dim axis vector, cosine). DISABLED ON PURPOSE, and 0.0 means off.
# Axis distances are compressed into a very narrow band (median gap between consecutive
# results 0.014), so even 0.0025 drops 18% of real neighbours and 0.01 drops 28%. Songs that
# share an axis profile exactly are what a By Axis search is asking for, not duplicates.
DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_AXIS = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_AXIS", "0.0"))
# Hyperbolic search and hyperbolic journey (Poincare disk, arccosh distance, NOT cosine).
# Distances here run an order of magnitude larger: the closest two distinct neighbours ever
# come is 0.093, so 0.01 never fires. 0.30 drops 0.22% of real neighbours, matching the audio
# filter, and catches 95% of known same-recording pairs.
DUPLICATE_DISTANCE_THRESHOLD_HYPERBOLIC = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_HYPERBOLIC", "0.30"))
# CLAP text search (512-dim CLAP embedding, cosine). CLAP is an audio-derived space and
# measures almost identically to the plain audio index, so it takes the same 0.01: that drops
# 0.12% of real neighbours (nothing at all on real text queries) and catches 75% of known
# same-recording pairs. 0.02 would catch 90% but costs 0.67%, over the audio budget.
DUPLICATE_DISTANCE_THRESHOLD_COSINE_CLAP = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_COSINE_CLAP", "0.01"))
# Search by Recording, Search by Song tab: two songs are the same song when the cosine
# distance between their whole-song neural fingerprints (the mean of every half-second row)
# is under this AND sliding a 20 s piece of one along the other confirms it (alignment score
# 0.5, the by_track measure). Every kept song is compared, not a lookback: the fingerprint
# ranking puts copies far apart. Measured on 20 real 100-song lists (101,000 pairs): 0.25
# (cosine 0.75) drops every same title and author copy, 10 of 18 other versions (remix,
# extended, instrumental) and no unrelated song; the two different-title drops were the same
# piece under another title. 0.30 also drops one unrelated song. 0.0 disables it.
DUPLICATE_DISTANCE_THRESHOLD_NEURAL_FINGERPRINT = float(os.getenv("DUPLICATE_DISTANCE_THRESHOLD_NEURAL_FINGERPRINT", "0.25"))
# Max track-length difference (seconds) for two same-embedding tracks to count as the SAME
# recording for catalogue identity. Tightened to 1s: two songs that merely sound alike but
# differ in length by more than this are kept separate. Unknown duration = not the same.
DURATION_TOLERANCE_SECONDS = float(os.getenv("DURATION_TOLERANCE_SECONDS", "1.0"))
# Version of the fp_<n> content-id scheme. New ids are minted as fp_<this>, and the startup
# migration relabels every older-version fp_ id up to it exactly once (fp_2 -> fp_3 added track
# duration; fp_3 -> fp_4 re-verifies existing merges at the tightened DURATION_TOLERANCE_SECONDS,
# splitting any group whose files now differ in length by more than it). To force a one-time
# catalogue re-migration in the future, bump ONLY this number.
CATALOGUE_ID_SCHEME_VERSION = int(os.getenv("CATALOGUE_ID_SCHEME_VERSION", "4"))

# --- Chromaprint acoustic fingerprint (optional dedup confirmation) ---
# Real Chromaprint (computed by the fpcalc binary) stored per file in the chromaprint table and
# used as an EXTRA agreement check on top of the MusiCNN embedding + duration when deciding two
# files are the same recording. If either file lacks a fingerprint the check is skipped and the
# behaviour is identical to before, so legacy libraries roll in gradually as fingerprints backfill.
# Path to the fpcalc binary: found on PATH inside Docker, set by the standalone launcher when bundled.
FPCALC_BINARY = os.getenv("FPCALC", "fpcalc")
# Compute and store a fingerprint for every newly analyzed track.
CHROMAPRINT_COLLECTION_ENABLED = os.getenv("CHROMAPRINT_COLLECTION_ENABLED", "True").lower() == "true"
# Mappings handed a stored fingerprint per statement. The hand-over is one set-based
# INSERT..SELECT, but an unbounded one over a large catalogue copies gigabytes of BYTEA and
# exceeds the 10 minute statement_timeout, which cancels it and leaves swept tracks with no
# fingerprint at all. Chunking keeps every statement short, so a slow database makes the
# hand-over take longer instead of making it fail. It does NOT commit as it goes and cannot:
# the whole hand-over shares the one transaction that writes the mappings, on a temp table
# that is ON COMMIT DROP. A failure mid-loop unwinds to the savepoint and the mappings still
# stand; the next sweep retries the hand-over.
CHROMAPRINT_INHERIT_BATCH_SIZE = int(os.getenv("CHROMAPRINT_INHERIT_BATCH_SIZE", "2000"))
# Use stored fingerprints in the duplicate/identity decision (skipped per-pair when either is absent).
CHROMAPRINT_GATE_ENABLED = os.getenv("CHROMAPRINT_GATE_ENABLED", "True").lower() == "true"
# Fraction of matching bits (best alignment) at or above which two fingerprints are the same recording.
# High (0.95) = split aggressively: only near-identical audio merges, minimizing false "duplicate".
CHROMAPRINT_MATCH_THRESHOLD = float(os.getenv("CHROMAPRINT_MATCH_THRESHOLD", "0.95"))
# Max +/- frame offset searched when aligning two fingerprints of slightly different length.
CHROMAPRINT_MAX_ALIGN_OFFSET = int(os.getenv("CHROMAPRINT_MAX_ALIGN_OFFSET", "12"))
# Minimum overlapping frames required to trust a comparison; below this the check abstains.
CHROMAPRINT_MIN_OVERLAP = int(os.getenv("CHROMAPRINT_MIN_OVERLAP", "40"))

# --- Dashboard "Browse" listing view ---
# Rows per page in the Song/Artist/Album browse view opened from the dashboard.
DASHBOARD_BROWSE_PAGE_SIZE = int(os.environ.get("DASHBOARD_BROWSE_PAGE_SIZE", "100"))
# The deepest OFFSET a browse query may reach. Guards a 1M-row catalogue from a
# pathological deep-page scan: past this the API stops paging and asks the user to
# refine with search/filters (every query is always LIMIT-bounded regardless).
DASHBOARD_BROWSE_MAX_OFFSET = int(os.environ.get("DASHBOARD_BROWSE_MAX_OFFSET", "50000"))

# --- Dashboard "Recent tasks" history ---
# The dashboard shows one line per task type from task_history. Each type keeps
# its own newest runs, so a task scheduled every minute cannot push a daily
# analysis out, and each type stays bounded: its oldest run goes first. A
# value below 1 is treated as 1.
TASK_HISTORY_MAX_ROWS_PER_TYPE = int(os.environ.get("TASK_HISTORY_MAX_ROWS_PER_TYPE", "100")) # Max rows task_history keeps per task type

# --- Mood Similarity Filtering ---
# Threshold for mood similarity filtering. Lower values = stricter filtering (more similar moods required).
# Range: 0.0 (identical moods only) to 1.0 (any mood difference allowed)
MOOD_SIMILARITY_THRESHOLD = float(os.getenv("MOOD_SIMILARITY_THRESHOLD", "0.15"))
# Enable or disable mood similarity filtering globally (default: disabled for radius experiments)
MOOD_SIMILARITY_ENABLE = os.environ.get("MOOD_SIMILARITY_ENABLE", "False").lower() == 'true'

# --- Enable Proxy Fix for Flask when behind a reverse proxy ---
# Actually only one proxy is allowed between client and app.
# Example nginx configuration:
# location /audiomuseai/ {
#   proxy_pass http://127.0.0.1:8000/;
#   proxy_http_version 1.1;
#   proxy_set_header X-Forwarded-Host myhostname;
#   proxy_set_header X-Forwarded-For $remote_addr;
#   proxy_set_header X-Forwarded-Port 443;
#   proxy_set_header X-Forwarded-Proto https;
#   proxy_set_header X-Forwarded-Prefix /audiomuseai;
# }
# The trailing slash on BOTH 'location /audiomuseai/' and 'proxy_pass .../' is
# required: it makes nginx strip the subpath before forwarding. Without it the
# full path reaches the app while X-Forwarded-Prefix is still sent, doubling the
# prefix; the app now collapses that duplication (StripDuplicatedScriptName) so
# it no longer loops to /audiomuseai/setup, but stripping at the proxy is correct.
ENABLE_PROXY_FIX = os.environ.get("ENABLE_PROXY_FIX", "False").lower() == "true"

# --- Instant Playlist Optimization ---
# How many songs the instant playlist targets when the caller sends no count, and
# the ceiling the chat page puts on its own input box. The max is a FRONTEND-only
# bound (the input's max= attribute): the API applies the default and the floor of
# 1 but never the ceiling, so a direct API caller can ask for any number.
INSTANT_PLAYLIST_DEFAULT_N_RESULTS = int(os.environ.get("INSTANT_PLAYLIST_DEFAULT_N_RESULTS", "50"))
INSTANT_PLAYLIST_MAX_N_RESULTS = int(os.environ.get("INSTANT_PLAYLIST_MAX_N_RESULTS", "200"))
# Longest chat request (userInput, in characters) the chat endpoints accept. Unlike
# the song-count max above this one IS enforced by the API (400 before any parsing);
# the chat page also uses it as its textarea's maxlength.
INSTANT_PLAYLIST_MAX_INPUT_CHARS = int(os.environ.get("INSTANT_PLAYLIST_MAX_INPUT_CHARS", "2000"))
# Max songs from a single artist in the instant playlist (diversity enforcement)
MAX_SONGS_PER_ARTIST_PLAYLIST = int(os.environ.get("MAX_SONGS_PER_ARTIST_PLAYLIST", "5"))
# Enable energy-arc shaping for playlist ordering (gentle start -> peak -> cool down)
PLAYLIST_ENERGY_ARC = os.environ.get("PLAYLIST_ENERGY_ARC", "False").lower() == "true"

# --- Instant Playlist AI Brainstorm ---
AI_BRAINSTORM_SOUND_DESCRIPTIONS_MAX = int(os.environ.get("AI_BRAINSTORM_SOUND_DESCRIPTIONS_MAX", "3"))
AI_BRAINSTORM_SEED_ARTISTS_MAX = int(os.environ.get("AI_BRAINSTORM_SEED_ARTISTS_MAX", "4"))
AI_BRAINSTORM_USE_ARTIST_SEEDS = os.environ.get("AI_BRAINSTORM_USE_ARTIST_SEEDS", "true").lower() == "true"
AI_BRAINSTORM_SIMILAR_ARTISTS_PER_SEED = int(os.environ.get("AI_BRAINSTORM_SIMILAR_ARTISTS_PER_SEED", "8"))
AI_BRAINSTORM_LYRIC_THEMES_MAX = int(os.environ.get("AI_BRAINSTORM_LYRIC_THEMES_MAX", "2"))
AI_BRAINSTORM_GENRE_SCORE_THRESHOLD = float(os.environ.get("AI_BRAINSTORM_GENRE_SCORE_THRESHOLD", "0.3"))
AI_BRAINSTORM_POOL_FLOOR = int(os.environ.get("AI_BRAINSTORM_POOL_FLOOR", "40"))
AI_BRAINSTORM_RELAX_YEAR_PAD = int(os.environ.get("AI_BRAINSTORM_RELAX_YEAR_PAD", "5"))

# --- Authentication ---
# Set all three to enable authentication. Leave any blank to disable (legacy mode).
AUDIOMUSE_USER = os.environ.get("AUDIOMUSE_USER", "")
AUDIOMUSE_PASSWORD = os.environ.get("AUDIOMUSE_PASSWORD", "")
API_TOKEN = os.environ.get("API_TOKEN", "")

# JWT secret for signing session tokens. Auto-generated if not set (sessions lost on restart).
# Note: the warning for missing JWT_SECRET is emitted in app.py after logging is configured
JWT_SECRET = os.environ.get("JWT_SECRET", "")

def _env_flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


# Enable or disable authentication independently of whether credentials are set.
# Default is True to preserve the current secure behavior.
AUTH_ENABLED = _env_flag("AUTH_ENABLED", True)

# --- Single sign-on (OIDC) ---
# Keep the provider defaults together so disabling SSO can forget every saved
# provider value and the wizard can start from a clean configuration again.
_OIDC_PROVIDER_DEFAULTS = {
    'OIDC_ISSUER_URL': '',
    'OIDC_CLIENT_ID': '',
    'OIDC_CLIENT_SECRET': '',
    'OIDC_SCOPES': 'openid profile email',
    'OIDC_USERNAME_CLAIM': 'preferred_username',
    'OIDC_GROUPS_CLAIM': 'groups',
    'OIDC_USER_GROUP': 'audiomuseai-users',
    'OIDC_ADMIN_GROUP': 'audiomuseai-admin',
    'OIDC_BUTTON_LABEL': 'Sign in with SSO',
    'OIDC_REDIRECT_URI': '',
    'OIDC_CA_CERT': '',
    'OIDC_VERIFY_TLS': True,
}
# Optional login through an external OpenID Connect (OIDC) provider. Only used
# when AUTH_ENABLED is True; local password login stays.
OIDC_ENABLED = os.environ.get("OIDC_ENABLED", "False").lower() == "true"
# Issuer URL of the provider, e.g. https://auth.example.com/application/o/audiomuse/
OIDC_ISSUER_URL = os.environ.get("OIDC_ISSUER_URL", _OIDC_PROVIDER_DEFAULTS['OIDC_ISSUER_URL'])
# Client ID registered at the provider for AudioMuse-AI.
OIDC_CLIENT_ID = os.environ.get("OIDC_CLIENT_ID", _OIDC_PROVIDER_DEFAULTS['OIDC_CLIENT_ID'])
# Client secret; blank for a public client.
OIDC_CLIENT_SECRET = os.environ.get("OIDC_CLIENT_SECRET", _OIDC_PROVIDER_DEFAULTS['OIDC_CLIENT_SECRET'])
# Space-separated scopes requested at login.
OIDC_SCOPES = os.environ.get("OIDC_SCOPES", _OIDC_PROVIDER_DEFAULTS['OIDC_SCOPES'])
# Claim that becomes the AudioMuse-AI username.
OIDC_USERNAME_CLAIM = os.environ.get("OIDC_USERNAME_CLAIM", _OIDC_PROVIDER_DEFAULTS['OIDC_USERNAME_CLAIM'])
# Claim that lists the user's groups.
OIDC_GROUPS_CLAIM = os.environ.get("OIDC_GROUPS_CLAIM", _OIDC_PROVIDER_DEFAULTS['OIDC_GROUPS_CLAIM'])
# Only members of either configured group may sign in through OIDC.
OIDC_USER_GROUP = os.environ.get("OIDC_USER_GROUP", _OIDC_PROVIDER_DEFAULTS['OIDC_USER_GROUP'])
OIDC_ADMIN_GROUP = os.environ.get("OIDC_ADMIN_GROUP", _OIDC_PROVIDER_DEFAULTS['OIDC_ADMIN_GROUP'])
# Text of the SSO button on the login page.
OIDC_BUTTON_LABEL = os.environ.get("OIDC_BUTTON_LABEL", _OIDC_PROVIDER_DEFAULTS['OIDC_BUTTON_LABEL'])
# Public callback URL registered at the provider; entered in the setup wizard
# and sent verbatim as redirect_uri.
OIDC_REDIRECT_URI = os.environ.get("OIDC_REDIRECT_URI", _OIDC_PROVIDER_DEFAULTS['OIDC_REDIRECT_URI'])
# PEM certificate of an https provider with a self-signed or private-CA certificate;
# a single certificate is pinned even on an IP it does not name, while a private
# CA certificate or bundle requires the provider hostname to match.
OIDC_CA_CERT = os.environ.get("OIDC_CA_CERT", _OIDC_PROVIDER_DEFAULTS['OIDC_CA_CERT'])
# Check the provider's HTTPS certificate. False accepts any certificate: last resort only.
OIDC_VERIFY_TLS = _env_flag("OIDC_VERIFY_TLS", bool(_OIDC_PROVIDER_DEFAULTS['OIDC_VERIFY_TLS']))
# Provider HTTP timeouts (seconds) for OIDC discovery, token, JWKS and userinfo calls.
# Self-hosted providers on slow hardware or a lossy network can need several seconds
# just to complete the TCP handshake; raise these instead of disabling certificate checks.
OIDC_HTTP_CONNECT_TIMEOUT = float(os.environ.get("OIDC_HTTP_CONNECT_TIMEOUT", "10"))
OIDC_HTTP_READ_TIMEOUT = float(os.environ.get("OIDC_HTTP_READ_TIMEOUT", "30"))

# True once the database overrides and the default music server were projected
# onto these globals. False means this process is running on env values only.
# NOTE: every SetupManager read swallows connection failures (table check ->
# False, overrides -> {}, default row -> None), so this flag is True even when
# Postgres was unreachable and nothing actually arrived.
DB_OVERRIDES_LOADED = False

# True only when the music_servers default row was found and projected, which
# proves the database was actually reached. This is the only reliable "the
# projection is real" signal; MEDIASERVER_TYPE cannot serve because its env
# default ('jellyfin') makes it non-empty on a blind env-only boot too.
DB_DEFAULT_SERVER_PROJECTED = False


# Reload this module from the current database and environment.
def refresh_config():
    import importlib
    import sys
    importlib.reload(sys.modules[__name__])


def _apply_db_overrides():
    global HEADERS, DB_OVERRIDES_LOADED, DB_DEFAULT_SERVER_PROJECTED
    DB_OVERRIDES_LOADED = False
    DB_DEFAULT_SERVER_PROJECTED = False
    try:
        from tasks.setup_manager import SetupManager
        _setup_manager = SetupManager()
        worker_mode = os.environ.get('AUDIOMUSE_ROLE', '').lower() == 'worker'
        if worker_mode:
            if _setup_manager.config_table_exists():
                _overrides = _setup_manager.get_raw_overrides(ensure_table=False)
            else:
                _overrides = {}
        else:
            _setup_manager.ensure_table()
            _overrides = _setup_manager.get_raw_overrides()
        _excluded_override_keys = globals().get('SETUP_BOOTSTRAP_EXCLUDED_KEYS', set())
        _unusable_rows = []
        for _key, _value in _overrides.items():
            # Skip any keys that are explicitly excluded from overrides (Postgres)
            if _key in _excluded_override_keys or _key not in globals():
                continue
            # A row may only replace a value it can be cast back to. A tuple or set
            # constant, or the literal 'None' that str(None) leaves behind, would
            # turn the global into a string (TASK_STATUS_LIVE as a string once broke
            # every queue SQL at startup): such rows are ignored here and deleted by
            # the web process in prune_obsolete_config_values.
            if not _setup_manager.is_persistable_value(globals()[_key]) or (
                globals()[_key] is None and _value == 'None'
            ):
                _unusable_rows.append(_key)
                continue
            # Read the value from the db and override the variable
            globals()[_key] = _setup_manager.cast_config_value(_key, globals()[_key], _value)
        if _unusable_rows:
            import logging
            logging.getLogger(__name__).warning(
                "Ignoring %d app_config rows that cannot replace their config value: %s",
                len(_unusable_rows), ", ".join(sorted(_unusable_rows)),
            )

        # A library that already holds neural fingerprints ran the stage under the
        # old default: it keeps Search by Recording on until its owner turns it off.
        # Only an unset flag is inferred (no app_config row, no environment value);
        # the web process writes every parameter still missing from app_config at
        # startup (setup_manager.persist_missing_config_values), so this check runs
        # only on the boots before that row exists, in the worker and in Flask alike.
        if 'NEURAL_FINGERPRINT_ENABLED' not in _overrides and 'NEURAL_FINGERPRINT_ENABLED' not in os.environ:
            if _setup_manager.neural_fingerprints_exist():
                globals()['NEURAL_FINGERPRINT_ENABLED'] = True

        # Media-server settings live ONLY in the music_servers registry: project
        # its default row onto the module globals so every legacy config read
        # (providers, HEADERS, wizard display) sees the registry values. Legacy
        # app_config rows may still have applied above on a not-yet-migrated
        # install; the registry wins whenever its row exists.
        _default_ms = _setup_manager.get_default_music_server()
        if _default_ms:
            globals()['MEDIASERVER_TYPE'] = (_default_ms.get('server_type') or '').lower()
            globals()['MUSIC_LIBRARIES'] = _default_ms.get('music_libraries') or ''
            _ms_creds = _default_ms.get('creds') or {}
            for _field in MEDIASERVER_FIELDS_BY_TYPE.get(globals()['MEDIASERVER_TYPE'], []):
                _cred_key = MEDIASERVER_CRED_KEY_BY_FIELD.get(_field)
                if _cred_key:
                    globals()[_field] = _ms_creds.get(_cred_key, '') or ''
            DB_DEFAULT_SERVER_PROJECTED = True

        globals()['ALCHEMY_ANCHOR_MAX_STORED_POINTS'] = 50 * globals()['ALCHEMY_MAX_ANCHOR_POINTS']
        HEADERS = _compute_headers()
        DB_OVERRIDES_LOADED = True
    except Exception:
        # A dead database must never fail config import: the process keeps its
        # env-only values and a later refresh_config() can still heal it.
        import logging
        logging.getLogger(__name__).warning("Could not load config overrides from DB", exc_info=True)
    finally:
        # A disabled provider must remain cleared even if old environment
        # settings or legacy database overrides are present.
        if not AUTH_ENABLED:
            globals()['OIDC_ENABLED'] = False
        if not OIDC_ENABLED:
            globals().update(_OIDC_PROVIDER_DEFAULTS)


_apply_db_overrides()
